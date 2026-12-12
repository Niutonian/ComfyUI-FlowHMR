"""ComfyUI nodes for FlowHMR: image or video -> SMPL-H motion (.npz / .fbx) + mesh preview.

Pipeline (same as run_v2m_demo_generation.py): 30 fps transcode -> YOLOX person detection &
tracking -> VGGT-Omega camera (or a static camera) -> SAM-3D-Body tokens -> FlowHMR generation.
"""
import contextlib
import gc
import hashlib
import os
import shutil
import subprocess
import sys
import tempfile
import threading

import numpy as np
import torch

import comfy.model_management as mm
import comfy.utils
import folder_paths

from . import model_paths

NODE_DIR = os.path.dirname(os.path.realpath(__file__))
MOTION_TYPE = "FLOWHMR_MOTION"
MODEL_TYPE = "FLOWHMR_MODEL"
# Overall progress share per pipeline stage: (start, end) in percent.
STAGE_SPAN = {"detection": (0, 20), "camera": (20, 35), "feature_extract": (35, 85), "generation": (85, 100)}

_ENGINES = {}
_MESH_MODELS = {}
_CWD_LOCK = threading.RLock()


# --------------------------------------------------------------------------- repo helpers
def _is_repo(path):
    return os.path.isfile(os.path.join(path, "flowhmr", "pipeline", "v2m_inference.py"))


def repo_root():
    """FlowHMR code: $FLOWHMR_ROOT, else the bundled flowhmr_repo/, else the folder containing this pack."""
    candidates = [os.environ.get("FLOWHMR_ROOT"), os.path.join(NODE_DIR, "flowhmr_repo"), os.path.dirname(NODE_DIR)]
    root = next((os.path.abspath(c) for c in candidates if c and _is_repo(c)), None)
    if root is None:
        raise RuntimeError(
            "FlowHMR code not found. Expected it in "
            f"{os.path.join(NODE_DIR, 'flowhmr_repo')} (see README), or set FLOWHMR_ROOT to a FlowHMR checkout."
        )
    if root not in sys.path:
        sys.path.insert(0, root)
    return root


@contextlib.contextmanager
def in_repo():
    """FlowHMR resolves body-model assets relative to the repo root; chdir there temporarily."""
    root = repo_root()
    with _CWD_LOCK:
        prev = os.getcwd()
        os.chdir(root)
        try:
            yield root
        finally:
            os.chdir(prev)


VENDOR_DIR = os.path.join(NODE_DIR, "_vendor")
_PRIVATE_SUPERVISION = {}


def _is_supervision(name):
    return name == "supervision" or name.startswith("supervision.")


@contextlib.contextmanager
def private_supervision():
    """Run FlowHMR with its own supervision (0.25-0.30, ByteTrack) from _vendor/.

    Other custom nodes may need a different supervision version (e.g. GroundingDINO pins 0.6),
    so the private copy is swapped into sys.modules only while a FlowHMR node is running and
    the original modules are restored afterwards.
    """
    if not os.path.isdir(os.path.join(VENDOR_DIR, "supervision")):
        yield  # no private copy: use whatever supervision is installed
        return
    saved = {k: sys.modules.pop(k) for k in [k for k in sys.modules if _is_supervision(k)]}
    sys.modules.update(_PRIVATE_SUPERVISION)
    sys.path.insert(0, VENDOR_DIR)
    try:
        yield
    finally:
        if VENDOR_DIR in sys.path:
            sys.path.remove(VENDOR_DIR)
        _PRIVATE_SUPERVISION.clear()
        _PRIVATE_SUPERVISION.update({k: sys.modules.pop(k) for k in [k for k in sys.modules if _is_supervision(k)]})
        sys.modules.update(saved)


@contextlib.contextmanager
def on_device(device):
    """YOLOX builds its grids on the *current* CUDA device; switch it for the call only."""
    if not (device.startswith("cuda:") and torch.cuda.is_available()):
        yield
        return
    prev = torch.cuda.current_device()
    torch.cuda.set_device(device)
    try:
        yield
    finally:
        torch.cuda.set_device(prev)


def list_checkpoints():
    try:
        root = repo_root()
    except RuntimeError:
        root = None
    return model_paths.list_checkpoints(root)


def list_devices():
    if not torch.cuda.is_available():
        return ["cuda"]
    n = torch.cuda.device_count()
    return ["cuda"] + ([f"cuda:{i}" for i in range(n)] if n > 1 else [])


def work_root():
    path = os.path.join(folder_paths.get_temp_directory(), "flowhmr")
    os.makedirs(path, exist_ok=True)
    return path


# --------------------------------------------------------------------------- input -> video file
def _ffmpeg():
    """Same lookup as FlowHMR: $FFMPEG, then PATH, then the imageio-ffmpeg binary."""
    exe = os.environ.get("FFMPEG") or shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception as e:
        raise RuntimeError("ffmpeg not found: install it system-wide or `pip install imageio-ffmpeg`") from e


def _frames_to_uint8(images):
    """ComfyUI IMAGE (T, H, W, C) float [0, 1] -> (T, H, W, 3) uint8 numpy."""
    if images.dim() == 3:
        images = images.unsqueeze(0)
    images = images[..., :3]
    return (images.clamp(0, 1) * 255.0).round().to(torch.uint8).cpu().numpy()


def _write_video(frames, fps, out_path):
    """Encode uint8 RGB frames to an mp4 (dimensions padded to even for yuv420p)."""
    T, H, W, _ = frames.shape
    tmp = out_path + ".part.mp4"
    last_err = ""
    for codec in (["-c:v", "libx264", "-preset", "fast", "-crf", "12"], ["-c:v", "mpeg4", "-q:v", "2"]):
        cmd = [_ffmpeg(), "-y", "-loglevel", "error",
               "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", f"{fps:.6f}", "-i", "-",
               "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", *codec, "-pix_fmt", "yuv420p", "-an", tmp]
        with tempfile.TemporaryFile() as err:
            proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=err)
            try:
                for frame in frames:
                    proc.stdin.write(np.ascontiguousarray(frame).tobytes())
            except (BrokenPipeError, OSError):
                pass
            finally:
                proc.stdin.close()
            code = proc.wait()
            err.seek(0)
            last_err = err.read().decode(errors="replace").strip()
        if code == 0 and os.path.isfile(tmp):
            os.replace(tmp, out_path)
            return out_path
    if os.path.exists(tmp):
        os.remove(tmp)
    raise RuntimeError(f"FlowHMR: could not encode input frames with ffmpeg: {last_err}")


def _video_from_frames(frames, fps):
    """Write frames to a content-addressed mp4 so re-running the same input reuses FlowHMR caches."""
    h = hashlib.sha1()
    h.update(f"{frames.shape}|{fps:.6f}".encode())
    for frame in frames:
        h.update(frame.tobytes())
    key = h.hexdigest()[:16]
    in_dir = os.path.join(work_root(), "inputs")
    os.makedirs(in_dir, exist_ok=True)
    path = os.path.join(in_dir, f"{key}.mp4")
    if not os.path.isfile(path):
        _write_video(frames, fps, path)
    return path, key


def _video_from_comfy_video(video):
    """ComfyUI VIDEO input: use its source file directly when untrimmed, else save/encode trimmed clip."""
    source = None
    try:
        source = video.get_stream_source()
    except Exception:
        pass

    start_time, duration = 0.0, 0.0
    try:
        start_time, duration = video.get_active_trim_window()
    except Exception:
        pass

    crop = getattr(video, "_VideoFromFile__crop", None)
    is_trimmed_or_cropped = (start_time > 0.0 or duration > 0.0 or crop is not None)

    if isinstance(source, str) and os.path.isfile(source) and not is_trimmed_or_cropped:
        st = os.stat(source)
        key = hashlib.sha1(f"{os.path.abspath(source)}|{st.st_size}|{st.st_mtime_ns}".encode()).hexdigest()[:16]
        return source, key

    in_dir = os.path.join(work_root(), "inputs")
    os.makedirs(in_dir, exist_ok=True)

    if hasattr(video, "save_to"):
        try:
            if isinstance(source, str) and os.path.isfile(source):
                st = os.stat(source)
                key_src = f"{os.path.abspath(source)}|{st.st_size}|{st.st_mtime_ns}|{start_time:.6f}|{duration:.6f}|{crop}"
            else:
                key_src = f"{type(video).__name__}|{start_time:.6f}|{duration:.6f}|{crop}"
                try:
                    key_src += f"|{video.get_duration()}|{video.get_frame_count()}"
                except Exception:
                    pass
            key = hashlib.sha1(key_src.encode()).hexdigest()[:16]
            path = os.path.join(in_dir, f"{key}.mp4")
            if not os.path.isfile(path) or os.path.getsize(path) == 0:
                tmp = path + ".part.mp4"
                if os.path.isfile(tmp):
                    os.remove(tmp)
                video.save_to(tmp)
                if os.path.isfile(tmp) and os.path.getsize(tmp) > 0:
                    os.replace(tmp, path)
            if os.path.isfile(path) and os.path.getsize(path) > 0:
                return path, key
        except Exception as e:
            print(f"[FlowHMR] video.save_to failed ({e}), falling back to decoding frames")

    comps = video.get_components()
    fps = float(comps.frame_rate) if comps.frame_rate else 30.0
    return _video_from_frames(_frames_to_uint8(comps.images), fps)


# --------------------------------------------------------------------------- motion helpers
def _load_motion(npz_path, fbx_path="", source=""):
    data = np.load(npz_path, allow_pickle=True)
    poses = np.asarray(data["poses"], dtype=np.float32)
    T = poses.shape[0]
    kp = os.path.splitext(npz_path)[0] + "sam_keypoints.npz"  # written by Reconstruct, used by Align Camera
    return {
        "poses": poses.reshape(T, -1, 3),
        "betas": np.asarray(data["betas"], dtype=np.float32).reshape(1, -1),
        "trans": np.asarray(data["trans"], dtype=np.float32).reshape(T, 3),
        "fps": float(data["mocap_framerate"]) if "mocap_framerate" in data else 30.0,
        "num_frames": int(T),
        "npz_path": npz_path,
        "fbx_path": fbx_path if fbx_path and os.path.isfile(fbx_path) else "",
        "source": source,
        "source_info": {"keypoints": kp if os.path.isfile(kp) else "", "video": ""},
    }


def _mesh_model(device):
    key = str(device)
    if key not in _MESH_MODELS:
        with in_repo() as root:
            from flowhmr.core.bodymodels.smpl_skeleton import SMPLMesh
            smplh = model_paths.ensure("smplh", root)
            _MESH_MODELS[key] = SMPLMesh(model_path=smplh).to(device).eval()
    return _MESH_MODELS[key]


def motion_vertices(motion, device):
    mesh = _mesh_model(device)
    poses = torch.from_numpy(motion["poses"]).to(device)
    trans = torch.from_numpy(motion["trans"]).to(device)
    betas = torch.from_numpy(motion["betas"]).to(device)[:, :mesh.shapedirs.shape[-1]]
    out = []
    with torch.no_grad():
        for s in range(0, poses.shape[0], 64):
            e = min(poses.shape[0], s + 64)
            out.append(mesh({"poses": poses[s:e], "shapes": betas, "trans": trans[s:e]})["vertices"].float().cpu())
    return torch.cat(out).numpy(), np.asarray(mesh.faces, dtype=np.int64)


# --------------------------------------------------------------------------- nodes
class FlowHMRLoadModel:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "checkpoint": (list_checkpoints(), {"tooltip": "FlowHMR checkpoint in models/flowhmr/checkpoints. "
                                                           "flowhmr_latest is recommended."}),
            "device": (list_devices(),),
            "auto_download": ("BOOLEAN", {"default": True, "tooltip": "Download missing models into "
                                          "ComfyUI/models/flowhmr (SAM 3D Body and VGGT-Omega are gated on "
                                          "Hugging Face: request access and `huggingface-cli login` first)."}),
        }}

    RETURN_TYPES = (MODEL_TYPE,)
    RETURN_NAMES = ("flowhmr_model",)
    FUNCTION = "load"
    CATEGORY = "FlowHMR"
    DESCRIPTION = ("Loads YOLOX, SAM 3D Body and FlowHMR from ComfyUI/models/flowhmr, downloading missing ones "
                   "(VGGT-Omega is fetched on the first moving-camera run).")

    def load(self, checkpoint, device, auto_download):
        key = (checkpoint, device)
        if key not in _ENGINES:
            with in_repo() as root, private_supervision():
                ckpt, model_cfg = model_paths.ensure_checkpoint(checkpoint, root, auto_download)
                paths = {k: model_paths.ensure(k, root, auto_download)
                         for k in ("smplh", "j_regressor", "yolox", "sam", "smplh_uv")}
                model_paths.apply_paths(paths, root, auto_download)
                if model_cfg is None:
                    model_cfg = os.path.join(root, "configs", "base", "model_basic05B.yml")
                with on_device(device):
                    engine = _build_engine(ckpt, model_cfg, device, paths)
            _ENGINES.clear()  # keep a single engine resident
            _ENGINES[key] = {"engine": engine, "device": device, "ckpt": ckpt, "postprocess": None,
                             "paths": paths, "default_steps": engine.pipeline.validation_steps,
                             "checkpoint": checkpoint}
        entry = _ENGINES[key]
        entry["auto_download"] = auto_download
        return (entry,)


@contextlib.contextmanager
def capture_sam_keypoints(engine):
    """Record SAM 3D Body's per-frame body predictions (computed for FlowHMR's tokens anyway).

    Yields a list that receives one dict per body forward pass, frames in video order.
    """
    records = []
    try:
        model = engine.sam_extractor.estimator.model
        original = model.forward_step
    except AttributeError as e:
        print(f"[FlowHMR] SAM keypoint capture unavailable ({e}); Align Camera will not work for this run")
        yield records
        return

    def forward_step(batch, decoder_type="body"):
        out = original(batch, decoder_type=decoder_type)
        if decoder_type == "body":
            try:
                m = out["mhr"]
                records.append({
                    "kp3d": (m["pred_keypoints_3d"] + m["pred_cam_t"][:, None]).detach().float().cpu().numpy(),
                    "kp2d": m["pred_keypoints_2d"].detach().float().cpu().numpy(),
                })
            except Exception as e:  # never break reconstruction because of the alignment extras
                print(f"[FlowHMR] could not record SAM keypoints: {e}")
                records.append(None)
        return out

    model.forward_step = forward_step
    try:
        yield records
    finally:
        if "forward_step" in model.__dict__:
            del model.forward_step


def _save_sam_keypoints(records, bbox_npz, camera_npz, out_path):
    if not records or any(r is None for r in records):
        return False
    kp3d = np.concatenate([r["kp3d"] for r in records])
    kp2d = np.concatenate([r["kp2d"] for r in records])
    with np.load(bbox_npz) as b:
        s, e = (int(x) for x in b["start_end"])
    with np.load(camera_npz) as c:
        K = np.asarray(c["K"], dtype=np.float32)
    if kp3d.shape[0] < e + 1 or K.shape[0] != e - s + 1:
        print(f"[FlowHMR] SAM keypoints not saved: got {kp3d.shape[0]} frames, track {s}-{e}, K {K.shape[0]}")
        return False
    with np.load(camera_npz) as c:
        hw = np.asarray(c["image_size_hw"], dtype=np.int64)
    np.savez(out_path, kp3d_cam=kp3d[s:e + 1], kp2d=kp2d[s:e + 1], K=K, image_size_hw=hw,
             frame_offset=np.int64(s))
    return True


def _build_engine(ckpt, model_cfg, device, paths):
    """V2MInferenceEngine.build, with body-model paths from models/flowhmr instead of the repo."""
    from flowhmr.core.bodymodels.smpl_skeleton import SMPLMesh, SMPLSkeleton
    from flowhmr.pipeline.v2m_inference import V2MInferenceEngine, build_pipeline, load_yaml
    from flowhmr.utils.runtime_sam_features import build_sam3d_extractor
    from flowhmr.utils.runtime_video_processing import VideoProcessor, build_human_detector

    dev = torch.device(device)
    proc = VideoProcessor(detector=build_human_detector(dev))
    sam_extractor = build_sam3d_extractor(dev)
    pipeline = build_pipeline(load_yaml(model_cfg), device=device, ckpt=ckpt,
                              smpl_model_path=paths["smplh"], j_regressor_path=paths["j_regressor"])
    body_model = SMPLSkeleton(model_path=paths["smplh"]).to(dev)
    smpl_mesh = SMPLMesh(model_path=paths["smplh"]).to(dev)
    return V2MInferenceEngine(pipeline=pipeline, proc=proc, sam_extractor=sam_extractor, body_model=body_model,
                              smpl_mesh=smpl_mesh, postprocess=None, device=dev)


class FlowHMRReconstruct:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "flowhmr_model": (MODEL_TYPE,),
                "seed": ("INT", {"default": 0, "min": 0, "max": 2 ** 31 - 1, "control_after_generate": True}),
                "steps": ("INT", {"default": 20, "min": 1, "max": 100, "tooltip": "Flow-matching ODE steps."}),
                "cfg_scale": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 10.0, "step": 0.1}),
                "static_camera": ("BOOLEAN", {"default": False, "tooltip": "Skip VGGT-Omega camera estimation "
                                              "(fixed camera). Always on for a single image."}),
                "vggt_interval": ("INT", {"default": 1, "min": 1, "max": 120, "tooltip": "Estimate the camera every "
                                          "N frames; 10-30 for long videos / low VRAM."}),
                "max_frames": ("INT", {"default": 0, "min": 0, "max": 100000, "tooltip": "Limit processed frames "
                                       "(at 30 fps). 0 = whole video."}),
                "person_index": ("INT", {"default": -1, "min": -1, "max": 255, "tooltip": "Which tracked person to "
                                         "reconstruct when several are detected (-1 = longest/largest track). "
                                         "Candidates are printed to the console."}),
                "sam_chunk_size": ("INT", {"default": 4, "min": 1, "max": 64, "tooltip": "Frames per SAM 3D Body "
                                           "batch. VRAM: 4 = ~5 GiB, 8 = ~6 GiB, 16 = ~8 GiB, 32 = ~12 GiB."}),
                "postprocess": ("BOOLEAN", {"default": False, "tooltip": "RGBMocap contact planning + anatomical IK "
                                            "(optional install, see docs/install.md)."}),
                "single_image_frames": ("INT", {"default": 30, "min": 1, "max": 300, "tooltip": "A single image is "
                                                "held for this many frames to form a short static clip."}),
                "frame_rate": ("FLOAT", {"default": 30.0, "min": 1.0, "max": 240.0, "step": 0.01, "tooltip":
                                         "Frame rate of an IMAGE batch used as a video (ignored for VIDEO input)."}),
                "unload_comfy_models": ("BOOLEAN", {"default": True, "tooltip": "Free VRAM held by other ComfyUI "
                                                    "models before running."}),
                "filename_prefix": ("STRING", {"default": "flowhmr/motion"}),
            },
            "optional": {
                "image": ("IMAGE", {"tooltip": "One image, or a batch of frames treated as a video."}),
                "video": ("VIDEO", {"tooltip": "Video input (takes precedence over image)."}),
                "release_flowhmr_after_run": ("BOOLEAN", {"default": True, "tooltip":
                    "Release FlowHMR's reconstruction engine after the run. The next reconstruction reloads it."}),
            },
        }

    RETURN_TYPES = (MOTION_TYPE, "STRING", "STRING")
    RETURN_NAMES = ("motion", "npz_path", "fbx_path")
    FUNCTION = "run"
    CATEGORY = "FlowHMR"
    OUTPUT_NODE = True
    DESCRIPTION = "Reconstructs SMPL-H motion of a person from an image or video and saves .npz (+ .fbx)."

    def run(self, flowhmr_model, seed, steps, cfg_scale, static_camera, vggt_interval, max_frames,
            person_index, sam_chunk_size, postprocess, single_image_frames, frame_rate, unload_comfy_models,
            filename_prefix, image=None, video=None, release_flowhmr_after_run=True):
        if video is not None:
            video_path, key = _video_from_comfy_video(video)
            source = "video"
        elif image is not None:
            frames = _frames_to_uint8(image)
            if frames.shape[0] == 1:
                frames = np.repeat(frames, single_image_frames, axis=0)
                video_path, key = _video_from_frames(frames, 30.0)
                source = "image"
                static_camera = True  # nothing to estimate from repeated frames
            else:
                video_path, key = _video_from_frames(frames, float(frame_rate))
                source = "video"
        else:
            raise ValueError("FlowHMR Reconstruct needs an `image` or a `video` input.")

        if unload_comfy_models:
            mm.unload_all_models()
            mm.soft_empty_cache()

        device = flowhmr_model["device"]
        auto_download = flowhmr_model.get("auto_download", True)
        with private_supervision():
            model_paths.apply_paths(flowhmr_model["paths"], repo_root(), auto_download)
        if not static_camera:  # fetch VGGT-Omega up front so a missing/gated model fails before detection
            model_paths.ensure("vggt", repo_root(), auto_download)

        # Detection/camera caches depend on the chosen person, VGGT interval, and frame limit.
        run_dir = os.path.join(work_root(), "runs", f"{key}_p{person_index}_v{vggt_interval}_m{max_frames}")
        stem = os.path.splitext(os.path.basename(video_path))[0]

        pbar = comfy.utils.ProgressBar(100)

        def on_progress(stage, progress, desc):
            lo, hi = STAGE_SPAN.get(getattr(stage, "value", str(stage)), (0, 100))
            pbar.update_absolute(int(lo + (hi - lo) * min(max(progress, 0), 100) / 100), 100)

        def select_person(result, candidates, default):
            print(f"[FlowHMR] {len(candidates)} people detected (default #{default}):")
            for c in candidates:
                print(f"  #{c['index']}: frames {c['start']}-{c['end']} ({c['num_frames']} frames), "
                      f"avg box area {c['avg_area']:.0f}px")
            if person_index >= len(candidates):
                print(f"[FlowHMR] person_index {person_index} out of range, using #{default}")
            return person_index if 0 <= person_index < len(candidates) else None

        # SAM keypoints (for FlowHMR Align Camera) are captured while SAM runs. Older cached runs
        # have features but no keypoints: drop the cached features once so SAM runs again.
        sub_dir = os.path.join(run_dir, stem)
        suffix = "_static" if static_camera else ""
        kp_npz = os.path.join(sub_dir, f"{stem}_sam_keypoints{suffix}.npz")
        feat_pt = os.path.join(sub_dir, f"{stem}_sam3d_feat{suffix}.pt")
        if os.path.isfile(feat_pt) and not os.path.isfile(kp_npz):
            os.remove(feat_pt)

        model_key = (flowhmr_model["checkpoint"], device)
        if flowhmr_model["engine"] is None:
            flowhmr_model.update(FlowHMRLoadModel().load(
                flowhmr_model["checkpoint"], device, auto_download)[0])
            _ENGINES[model_key] = flowhmr_model
        engine = flowhmr_model["engine"]
        try:
            with in_repo(), on_device(device), private_supervision(), capture_sam_keypoints(engine) as sam_records:
                if postprocess and flowhmr_model["postprocess"] is None:
                    from flowhmr.utils.runtime_v2m_postprocess_simple import PostprocessPipeline
                    flowhmr_model["postprocess"] = PostprocessPipeline.default(
                        body_model=engine.body_model, smpl_mesh=engine.smpl_mesh)
                engine.postprocess = flowhmr_model["postprocess"] if postprocess else None
                engine.pipeline.validation_steps = int(steps)
                try:
                    sub_dir = engine.process_video(
                        video_path, run_dir, seed=int(seed), cfg_scale=float(cfg_scale),
                        max_frames=int(max_frames) or None, vggt_frame_interval=int(vggt_interval),
                        static_camera=bool(static_camera), sam_chunk_size=int(sam_chunk_size),
                        person_selector=select_person,
                        progress_callback=on_progress,
                        cancel_check=mm.throw_exception_if_processing_interrupted,
                    )
                finally:
                    engine.pipeline.validation_steps = flowhmr_model["default_steps"]
                    mm.soft_empty_cache()
        finally:
            if release_flowhmr_after_run:
                flowhmr_model["engine"] = None
                flowhmr_model["postprocess"] = None
                if _ENGINES.get(model_key) is flowhmr_model:
                    del _ENGINES[model_key]
                del engine
                gc.collect()
                mm.soft_empty_cache()

        result = os.path.join(sub_dir, f"{stem}_seed{seed}" + ("" if postprocess else "_origin"))
        if not os.path.isfile(result + ".npz"):
            raise FileNotFoundError(f"FlowHMR generation output missing: {result}.npz")
        bbox_npz = os.path.join(sub_dir, f"{stem}_bbox.npz")
        camera_npz = os.path.join(sub_dir, f"{stem}_{'static' if static_camera else 'vggt'}_camera.npz")
        if sam_records:
            _save_sam_keypoints(sam_records, bbox_npz, camera_npz, kp_npz)
        source_info = {
            "video": os.path.join(sub_dir, f"{stem}_30fps.mp4"),
            "keypoints": kp_npz if os.path.isfile(kp_npz) else "",
            "camera_npz": camera_npz,
            "static_camera": bool(static_camera),
        }

        out_dir, filename, counter, _, _ = folder_paths.get_save_image_path(
            filename_prefix, folder_paths.get_output_directory())
        base = os.path.join(out_dir, f"{filename}_{counter:05}_")
        shutil.copy2(result + ".npz", base + ".npz")
        fbx_path = ""
        if os.path.isfile(result + ".fbx"):
            shutil.copy2(result + ".fbx", base + ".fbx")
            fbx_path = base + ".fbx"
        if source_info["keypoints"]:  # keep alignment data next to the result (ComfyUI clears temp/ on start)
            shutil.copy2(source_info["keypoints"], base + "sam_keypoints.npz")
        motion = _load_motion(base + ".npz", fbx_path, source)
        motion["source_info"]["video"] = source_info["video"]
        print(f"[FlowHMR] {motion['num_frames']} frames -> {base}.npz" + (f" / {fbx_path}" if fbx_path else ""))
        return {"ui": {"text": [base + ".npz"]}, "result": (motion, base + ".npz", fbx_path)}


class FlowHMRLoadMotion:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"npz_path": ("STRING", {"default": "", "tooltip": "A FlowHMR .npz file (absolute, "
                                                     "or relative to the ComfyUI output folder)."})}}

    RETURN_TYPES = (MOTION_TYPE,)
    RETURN_NAMES = ("motion",)
    FUNCTION = "load"
    CATEGORY = "FlowHMR"

    def load(self, npz_path):
        path = npz_path.strip().strip('"')
        if not os.path.isabs(path):
            path = os.path.join(folder_paths.get_output_directory(), path)
        if not os.path.isfile(path):
            raise FileNotFoundError(f"motion file not found: {path}")
        return (_load_motion(path, os.path.splitext(path)[0] + ".fbx", "file"),)

    @classmethod
    def IS_CHANGED(cls, npz_path):
        path = npz_path.strip().strip('"')
        if not os.path.isabs(path):
            path = os.path.join(folder_paths.get_output_directory(), path)
        return os.path.getmtime(path) if os.path.isfile(path) else ""


class FlowHMRRenderMotion:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "motion": (MOTION_TYPE,),
            "width": ("INT", {"default": 512, "min": 64, "max": 4096, "step": 8}),
            "height": ("INT", {"default": 512, "min": 64, "max": 4096, "step": 8}),
            "azimuth": ("FLOAT", {"default": 0.0, "min": -180.0, "max": 180.0, "step": 5.0,
                                  "tooltip": "Camera angle around the person; 0 = facing the person's initial front."}),
            "elevation": ("FLOAT", {"default": 10.0, "min": -30.0, "max": 89.0, "step": 5.0}),
            "follow_root": ("BOOLEAN", {"default": True, "tooltip": "Camera tracks the person; off = fixed camera "
                                        "framing the whole trajectory."}),
            "draw_floor": ("BOOLEAN", {"default": True}),
            "view_reference": (["auto", "person front", "source camera"], {"tooltip": "What azimuth 0 looks from. "
                               "person front: the person's initial facing direction. source camera: the input "
                               "video's camera (needs FlowHMR Align Camera), so 90 = side view relative to the "
                               "video. auto: source camera when the motion is aligned, else person front."}),
        }}

    RETURN_TYPES = ("IMAGE", "FLOAT")
    RETURN_NAMES = ("images", "fps")
    FUNCTION = "render"
    CATEGORY = "FlowHMR"
    DESCRIPTION = "Renders the SMPL-H mesh sequence to an IMAGE batch (connect to a video/preview node)."

    def render(self, motion, width, height, azimuth, elevation, follow_root, draw_floor, view_reference="auto"):
        from .render import render_sequence

        device = mm.get_torch_device()
        verts, faces = motion_vertices(motion, device)
        front_dir = None
        cam = motion.get("camera")
        if view_reference == "source camera" and cam is None:
            raise ValueError("view_reference 'source camera' needs a motion from FlowHMR Align Camera.")
        if cam is not None and view_reference != "person front":
            # Direction from the body to the video camera at frame 0, horizontal.
            centre = -cam["R"][0].T @ cam["t"][0]
            front_dir = centre - verts[0].mean(0)
            front_dir[1] = 0.0
            if np.linalg.norm(front_dir) < 1e-6:
                front_dir = None
        pbar = comfy.utils.ProgressBar(verts.shape[0])
        frames = render_sequence(
            verts, faces, motion["poses"][0, 0], width=width, height=height, azimuth=azimuth,
            elevation=elevation, follow=follow_root, floor=draw_floor, front_dir=front_dir,
            progress=lambda i, n: (mm.throw_exception_if_processing_interrupted(), pbar.update_absolute(i, n)),
        )
        return (torch.from_numpy(frames).float() / 255.0, float(motion.get("fps", 30.0)))


class FlowHMRRenderCharacterSheet:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "motion": (MOTION_TYPE,),
                "width": ("INT", {"default": 512, "min": 64, "max": 4096, "step": 8, "tooltip": "Width per camera view."}),
                "height": ("INT", {"default": 512, "min": 64, "max": 4096, "step": 8, "tooltip": "Height per camera view."}),
                "frame_index": ("INT", {"default": 0, "min": -1, "max": 100000,
                                        "tooltip": "Frame to render (-1 = all frames as animated sheet, >= 0 = specific single frame). "
                                                   "Character turnaround sheets are typically a single frame."}),
                "layout": (["1x4 horizontal", "2x2 grid", "4x1 vertical", "batch (separate frames)"],
                           {"default": "1x4 horizontal", "tooltip": "How the 4 camera views are assembled into the composite sheet."}),
                "azimuth_front": ("FLOAT", {"default": 0.0, "min": -180.0, "max": 180.0, "step": 5.0,
                                            "tooltip": "Front camera azimuth in degrees (0 = facing person/camera)."}),
                "azimuth_right": ("FLOAT", {"default": 90.0, "min": -180.0, "max": 180.0, "step": 5.0,
                                            "tooltip": "Right side camera azimuth in degrees (90 = 90 deg clockwise)."}),
                "azimuth_back": ("FLOAT", {"default": 180.0, "min": -180.0, "max": 180.0, "step": 5.0,
                                           "tooltip": "Back camera azimuth in degrees (180 = looking from behind)."}),
                "azimuth_left": ("FLOAT", {"default": -90.0, "min": -180.0, "max": 180.0, "step": 5.0,
                                           "tooltip": "Left side camera azimuth in degrees (-90 = 90 deg counter-clockwise)."}),
                "elevation": ("FLOAT", {"default": 0.0, "min": -30.0, "max": 89.0, "step": 5.0,
                                        "tooltip": "Camera elevation angle (0 = eye level, standard for character sheets)."}),
                "draw_floor": ("BOOLEAN", {"default": True, "tooltip": "Draw reference grid floor."}),
                "draw_labels": ("BOOLEAN", {"default": False, "tooltip": "Overlay FRONT, RIGHT, BACK, LEFT badges."}),
                "view_reference": (["auto", "person front", "source camera"],
                                   {"default": "auto", "tooltip": "What azimuth 0 looks from. person front: initial facing direction. "
                                                                  "source camera: input video camera (needs FlowHMR Align Camera). "
                                                                  "auto: source camera if aligned, else person front."}),
                "zoom": ("FLOAT", {"default": 1.0, "min": 0.2, "max": 5.0, "step": 0.05,
                                   "tooltip": "Camera zoom factor (1.0 = fit full body)."}),
            },
            "optional": {
                "pan_x": ("FLOAT", {"default": 0.0, "min": -5.0, "max": 5.0, "step": 0.01,
                                    "tooltip": "Horizontal pan offset across all 4 cameras (0 = center, or inherits from Interactive Camera)."}),
                "pan_y": ("FLOAT", {"default": 0.0, "min": -5.0, "max": 5.0, "step": 0.01,
                                    "tooltip": "Vertical pan offset across all 4 cameras (0 = center, +0.38 = upper body, +0.65 = portrait, or inherits from Interactive Camera)."}),
            },
        }

    RETURN_TYPES = ("IMAGE", "IMAGE", "IMAGE", "IMAGE", "IMAGE", "FLOAT")
    RETURN_NAMES = ("sheet", "front", "right", "back", "left", "fps")
    FUNCTION = "render"
    CATEGORY = "FlowHMR"
    DESCRIPTION = ("Renders four camera angles (Front, Right, Back, Left) simultaneously with matched framing "
                   "and scale for character turnaround sheets. Outputs the assembled composite sheet as well as "
                   "each individual camera view.")

    def render(self, motion, width, height, frame_index, layout, azimuth_front, azimuth_right,
               azimuth_back, azimuth_left, elevation, draw_floor, draw_labels, view_reference="auto",
               zoom=1.0, pan_x=0.0, pan_y=0.0):
        from .render import render_character_sheet

        framing = motion.get("framing") or {}
        used_pan_x = pan_x if pan_x is not None and pan_x != 0.0 else float(framing.get("pan_x", 0.0))
        used_pan_y = pan_y if pan_y is not None and pan_y != 0.0 else float(framing.get("pan_y", 0.0))
        used_zoom = zoom if zoom != 1.0 else float(framing.get("zoom", 1.0))
        used_elevation = elevation if elevation != 0.0 else float(framing.get("elevation", 0.0))

        device = mm.get_torch_device()
        verts, faces = motion_vertices(motion, device)
        T = verts.shape[0]

        cam = motion.get("camera")
        if view_reference == "source camera" and cam is None:
            raise ValueError("view_reference 'source camera' needs a motion from FlowHMR Align Camera.")

        if motion.get("num_frames") == 1:
            sel_verts = verts
            root_rot = motion["poses"][0, 0]
            ref_idx = 0
        elif frame_index >= 0:
            idx = min(max(0, int(frame_index)), T - 1)
            sel_verts = verts[idx:idx + 1]
            root_rot = motion["poses"][idx, 0]
            ref_idx = idx
        else:
            sel_verts = verts
            root_rot = motion["poses"][0, 0]
            ref_idx = 0

        front_dir = None
        if cam is not None and view_reference != "person front":
            cam_idx = min(ref_idx, len(cam["R"]) - 1)
            centre = -cam["R"][cam_idx].T @ cam["t"][cam_idx]
            front_dir = centre - verts[ref_idx].mean(0)
            front_dir[1] = 0.0
            if np.linalg.norm(front_dir) < 1e-6:
                front_dir = None

        total_steps = 4 * sel_verts.shape[0]
        pbar = comfy.utils.ProgressBar(total_steps)

        sheet, views = render_character_sheet(
            sel_verts, faces, root_rot, width=width, height=height,
            azimuths=(azimuth_front, azimuth_right, azimuth_back, azimuth_left),
            elevation=used_elevation, follow=True, floor=draw_floor, front_dir=front_dir,
            zoom=used_zoom, pan_x=used_pan_x, pan_y=used_pan_y,
            draw_labels=draw_labels, layout=layout,
            progress=lambda i, n: (mm.throw_exception_if_processing_interrupted(), pbar.update_absolute(i, n)),
        )

        sheet_t = torch.from_numpy(sheet).float() / 255.0
        v1_t = torch.from_numpy(views[0]).float() / 255.0
        v2_t = torch.from_numpy(views[1]).float() / 255.0
        v3_t = torch.from_numpy(views[2]).float() / 255.0
        v4_t = torch.from_numpy(views[3]).float() / 255.0
        fps = float(motion.get("fps", 30.0))

        return (sheet_t, v1_t, v2_t, v3_t, v4_t, fps)


# --------------------------------------------------------------------------- 3D export
def _comfy_types():
    try:
        from comfy_api.latest import Types
        return Types
    except ImportError as e:
        raise RuntimeError("This ComfyUI is too old for the core 3D types (MESH / FILE_3D); update ComfyUI.") from e


PLACEMENT_INPUTS = {
    "root_motion": (["world", "in place"], {"tooltip": "world = keep the travelled path; in place = remove the "
                                            "horizontal root movement (the body stays where it starts)."}),
    "start_at_origin": ("BOOLEAN", {"default": True, "tooltip": "Move the body so it starts at x = z = 0."}),
    "place_on_floor": ("BOOLEAN", {"default": True, "tooltip": "Shift up/down so the lowest point of the whole "
                                   "sequence touches the floor (y = 0)."}),
}


def _placed_trans(motion, verts, root_motion, start_at_origin, place_on_floor):
    """Root translation after the placement options; verts are the unmodified (T, V, 3) vertices."""
    trans = motion["trans"].astype(np.float64).copy()
    if root_motion == "in place":
        trans[:, [0, 2]] = trans[0, [0, 2]]
    if start_at_origin:
        v0 = verts[0]
        trans[:, [0, 2]] -= 0.5 * (v0[:, [0, 2]].min(axis=0) + v0[:, [0, 2]].max(axis=0))
    if place_on_floor:
        trans[:, 1] -= float(verts[..., 1].min())
    return trans


def _placed_camera(motion, trans):
    """The aligned camera (if any), moved along with the body placement so the view still matches."""
    if "camera" not in motion:
        return None
    from . import align
    return align.shift_world(motion["camera"], trans - motion["trans"].astype(np.float64))


class FlowHMRMotionTo3D:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "motion": (MOTION_TYPE,), **PLACEMENT_INPUTS,
            "camera_frame": ("INT", {"default": 0, "min": 0, "max": 1_000_000, "tooltip": "With an aligned motion "
                                     "(FlowHMR Align Camera): the frame whose source camera camera_info shows."}),
        }}

    RETURN_TYPES = ("FILE_3D_GLB", "LOAD3D_CAMERA")
    RETURN_NAMES = ("model_3d", "camera_info")
    FUNCTION = "export"
    CATEGORY = "FlowHMR"
    DESCRIPTION = ("Animated, rigged GLB: SMPL-H skinned body with the 52-joint skeleton and the motion as a "
                   "keyframe animation. Connect to the core Preview 3D, Save GLB or Save 3D nodes. Imports into "
                   "Blender / Unreal / Unity / three.js. After FlowHMR Align Camera, the GLB also contains the "
                   "source video camera ('source_camera') and camera_info looks through it.")

    def export(self, motion, root_motion, start_at_origin, place_on_floor, camera_frame=0):
        from io import BytesIO

        from . import align, export3d

        Types = _comfy_types()
        verts, _ = motion_vertices(motion, mm.get_torch_device())
        trans = _placed_trans(motion, verts, root_motion, start_at_origin, place_on_floor)
        rig = export3d.load_rig(model_paths.ensure("smplh", repo_root()), motion["betas"])
        cam = _placed_camera(motion, trans)
        glb = export3d.build_glb(motion["poses"], trans, motion.get("fps", 30.0), rig,
                                 camera=align.gltf_camera(cam) if cam is not None else None)
        info = None
        if cam is not None:
            f = min(int(camera_frame), verts.shape[0] - 1)
            center = verts[f].mean(0) + (trans[f] - motion["trans"][f])
            info = align.camera_info(cam, f, center)
        return (Types.File3D(BytesIO(glb), file_format="glb"), info)


class FlowHMRAlignCamera:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "motion": (MOTION_TYPE,),
            "camera": (["static", "moving (per frame)"], {"tooltip": "static: one camera for the whole clip "
                       "(tripod shots, single images). moving: a camera per frame (handheld / panning), "
                       "smoothed over time."}),
            "smoothing": ("INT", {"default": 5, "min": 1, "max": 61, "tooltip": "Moving camera only: temporal "
                          "smoothing window in frames (1 = none)."}),
        }}

    RETURN_TYPES = (MOTION_TYPE, "STRING")
    RETURN_NAMES = ("motion", "report")
    FUNCTION = "align"
    CATEGORY = "FlowHMR"
    DESCRIPTION = ("Finds the camera that sees the reconstructed body the way the input video shows the person "
                   "(from SAM 3D Body's per-frame keypoints, recorded during Reconstruct). The body is not moved: "
                   "the motion gets a camera that Render Overlay, Motion to 3D (GLB camera + camera_info) use.")

    def align(self, motion, camera, smoothing):
        from . import align

        kp_path = (motion.get("source_info") or {}).get("keypoints", "")
        if not kp_path or not os.path.isfile(kp_path):
            raise ValueError("This motion has no SAM keypoints to align with. Run FlowHMR Reconstruct again with "
                             "this version of the nodes (motions reconstructed before the update don't have them).")
        with np.load(kp_path) as d:
            kp = {k: d[k] for k in d.files}
        T = motion["num_frames"]
        if kp["kp2d"].shape[0] != T:
            raise ValueError(f"SAM keypoints have {kp['kp2d'].shape[0]} frames but the motion has {T}.")
        device = mm.get_torch_device()
        verts, _ = motion_vertices(motion, device)
        J_regressor = _mesh_model(device).J_regressor.detach().float().cpu().numpy()
        world_kp = align.body_keypoints(verts.astype(np.float64), J_regressor)
        K = kp["K"].astype(np.float64)
        R, t, err = align.solve_camera(world_kp, kp["kp3d_cam"][:, align.SAM_IDX].astype(np.float64),
                                       kp["kp2d"][:, align.SAM_IDX].astype(np.float64), K,
                                       mode="static" if camera == "static" else "per_frame", smoothing=smoothing)
        h, w = (int(x) for x in kp["image_size_hw"])
        out = dict(motion)
        out["camera"] = {"R": R, "t": t, "K": K, "image_size_hw": (h, w), "error_px": err,
                         "frame_offset": int(kp["frame_offset"])}
        report = (f"camera: {camera}; keypoint reprojection error mean {err.mean():.1f}px, worst frame "
                  f"{err.max():.1f}px ({100 * err.mean() / np.hypot(h, w):.2f}% of the {w}x{h} image diagonal)")
        print(f"[FlowHMR] {report}")
        return {"ui": {"text": [report]}, "result": (out, report)}


class FlowHMRRenderOverlay:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "motion": (MOTION_TYPE, {"tooltip": "An aligned motion (FlowHMR Align Camera)."}),
                "width": ("INT", {"default": 960, "min": 64, "max": 8192, "step": 8, "tooltip": "Output width; the "
                                  "height follows the source aspect ratio."}),
                "opacity": ("FLOAT", {"default": 0.6, "min": 0.0, "max": 1.0, "step": 0.05}),
            },
            "optional": {
                "images": ("IMAGE", {"tooltip": "Background frames. Default: the 30 fps copy of the input video "
                                     "made by Reconstruct. One image = same background for every frame."}),
            },
        }

    RETURN_TYPES = ("IMAGE", "FLOAT")
    RETURN_NAMES = ("images", "fps")
    FUNCTION = "render"
    CATEGORY = "FlowHMR"
    DESCRIPTION = "Draws the reconstructed body through the aligned source camera over the input frames."

    def render(self, motion, width, opacity, images=None):
        import cv2

        from .render import render_with_camera

        cam = motion.get("camera")
        if cam is None:
            raise ValueError("Connect the motion through FlowHMR Align Camera first.")
        T = motion["num_frames"]
        bgs = None
        if images is not None:
            bgs = _frames_to_uint8(images)
            if len(bgs) >= cam["frame_offset"] + T and len(bgs) != T:
                bgs = bgs[cam["frame_offset"]:cam["frame_offset"] + T]
        else:
            video = (motion.get("source_info") or {}).get("video", "")
            if video and os.path.isfile(video):
                cap = cv2.VideoCapture(video)
                cap.set(cv2.CAP_PROP_POS_FRAMES, cam["frame_offset"])
                frames = []
                while len(frames) < T:
                    ok, fr = cap.read()
                    if not ok:
                        break
                    frames.append(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB))
                cap.release()
                bgs = np.stack(frames) if frames else None
            if bgs is None:
                print("[FlowHMR] source video not available (ComfyUI clears temp/ on restart): connect `images`")
        verts, faces = motion_vertices(motion, mm.get_torch_device())
        pbar = comfy.utils.ProgressBar(T)
        frames = render_with_camera(
            verts, faces, cam["R"], cam["t"], cam["K"], cam["image_size_hw"], out_width=width, backgrounds=bgs,
            opacity=opacity,
            progress=lambda i, n: (mm.throw_exception_if_processing_interrupted(), pbar.update_absolute(i, n)))
        return (torch.from_numpy(frames).float() / 255.0, float(motion.get("fps", 30.0)))


class FlowHMRMotionToMesh:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "motion": (MOTION_TYPE,),
            "frame": ("INT", {"default": 0, "min": 0, "max": 1_000_000, "tooltip": "First frame (30 fps frames)."}),
            "frame_count": ("INT", {"default": 1, "min": 0, "max": 100_000, "tooltip": "Number of frames to output "
                                    "as a MESH batch; 0 = all remaining. Save GLB writes one .glb per frame."}),
            "stride": ("INT", {"default": 1, "min": 1, "max": 1000, "tooltip": "Take every Nth frame."}),
            **PLACEMENT_INPUTS,
        }}

    RETURN_TYPES = ("MESH",)
    RETURN_NAMES = ("mesh",)
    FUNCTION = "convert"
    CATEGORY = "FlowHMR"
    DESCRIPTION = ("Posed SMPL-H body of selected frames as a core MESH batch (static geometry, no rig), for the "
                   "built-in mesh nodes: Save GLB, Mesh to File 3D, Render Mesh, Decimate, ...")

    def convert(self, motion, frame, frame_count, stride, root_motion, start_at_origin, place_on_floor):
        from . import export3d

        Types = _comfy_types()
        verts, faces = motion_vertices(motion, mm.get_torch_device())
        trans = _placed_trans(motion, verts, root_motion, start_at_origin, place_on_floor)
        verts = verts + (trans - motion["trans"])[:, None, :].astype(np.float32)
        T = verts.shape[0]
        if frame >= T:
            raise ValueError(f"frame {frame} is out of range: the motion has {T} frames (0..{T - 1})")
        end = T if frame_count == 0 else min(T, frame + frame_count * stride)
        sel = verts[frame:end:stride]
        faces = export3d._outward_faces(verts[0].astype(np.float64), faces)
        B = sel.shape[0]
        return (Types.MESH(torch.from_numpy(np.ascontiguousarray(sel)).float(),
                           torch.from_numpy(faces).long().unsqueeze(0).expand(B, -1, -1).contiguous()),)


NODE_CLASS_MAPPINGS = {
    "FlowHMRLoadModel": FlowHMRLoadModel,
    "FlowHMRReconstruct": FlowHMRReconstruct,
    "FlowHMRLoadMotion": FlowHMRLoadMotion,
    "FlowHMRRenderMotion": FlowHMRRenderMotion,
    "FlowHMRRenderCharacterSheet": FlowHMRRenderCharacterSheet,
    "FlowHMRMotionTo3D": FlowHMRMotionTo3D,
    "FlowHMRMotionToMesh": FlowHMRMotionToMesh,
    "FlowHMRAlignCamera": FlowHMRAlignCamera,
    "FlowHMRRenderOverlay": FlowHMRRenderOverlay,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "FlowHMRLoadModel": "FlowHMR Load Model",
    "FlowHMRReconstruct": "FlowHMR Reconstruct (Image / Video)",
    "FlowHMRLoadMotion": "FlowHMR Load Motion (.npz)",
    "FlowHMRRenderMotion": "FlowHMR Render Motion",
    "FlowHMRRenderCharacterSheet": "FlowHMR Render Character Sheet (4 Cameras)",
    "FlowHMRMotionTo3D": "FlowHMR Motion to 3D (animated GLB)",
    "FlowHMRMotionToMesh": "FlowHMR Motion to Mesh (frames)",
    "FlowHMRAlignCamera": "FlowHMR Align Camera (match input)",
    "FlowHMRRenderOverlay": "FlowHMR Render Overlay (on input)",
}

"""Model locations for the FlowHMR nodes: ComfyUI/models/flowhmr/, with auto-download.

Layout (relative to each registered "flowhmr" model folder, default ComfyUI/models/flowhmr):

    checkpoints/flowhmr_latest/{flowhmr_latest.ckpt, config.yml}
    checkpoints/flowhmr_base/{flowhmr_base.ckpt, config.yml}
    yolox/yolox_l.pth
    sam-3d-body-dinov3/{model.ckpt, model_config.yaml, assets/mhr_model.pt}
    vggt-omega/vggt_omega_1b_512.pt
    body_models/smplh/neutral/model.npz          (manual: license)
    body_models/smpl_neutral_J_regressor.pt

Files still in the FlowHMR repo's own locations (ckpts/, checkpoints/, assets/body_models/)
are used as a fallback, so an existing install keeps working without re-downloading.
"""
import os

import folder_paths

FOLDER = "flowhmr"
folder_paths.add_model_folder_path(FOLDER, os.path.join(folder_paths.models_dir, FOLDER))

FLOWHMR_HF_REPO = "fafsaf1/flowhmr-0.46B"
KNOWN_CHECKPOINTS = ["flowhmr_latest/flowhmr_latest.ckpt", "flowhmr_base/flowhmr_base.ckpt"]

# key -> (path in models/flowhmr, path in the FlowHMR repo, how to obtain it)
ASSETS = {
    "yolox": ("yolox/yolox_l.pth", "ckpts/yolox/yolox_l.pth",
              {"url": "https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_l.pth"}),
    "sam": ("sam-3d-body-dinov3/model.ckpt", "ckpts/sam-3d-body-dinov3/model.ckpt",
            {"hf_snapshot": "facebook/sam-3d-body-dinov3", "dir": "sam-3d-body-dinov3"}),
    "vggt": ("vggt-omega/vggt_omega_1b_512.pt", "ckpts/vggt-omega/vggt_omega_1b_512.pt",
             {"hf_file": ("facebook/VGGT-Omega", "vggt_omega_1b_512.pt"), "dir": "vggt-omega"}),
    "smplh": ("body_models/smplh/neutral/model.npz", "assets/body_models/smplh/neutral/model.npz",
              {"manual": "SMPL-H neutral body model: register at https://mano.is.tue.mpg.de/, download the "
                         "AMASS `smplh_amass_neutral` model and save it as"}),
    "j_regressor": ("body_models/smpl_neutral_J_regressor.pt", "assets/body_models/smpl_neutral_J_regressor.pt",
                    {"url": "https://raw.githubusercontent.com/zju3dv/GVHMR/main/hmr4d/utils/body_model/"
                            "smpl_neutral_J_regressor.pt"}),
    "smplh_uv": ("body_models/smplh/textures/male_smplh.obj", "assets/body_models/smplh/textures/male_smplh.obj",
                 {"optional": True}),
}


def model_dirs():
    return [os.path.normpath(d) for d in folder_paths.get_folder_paths(FOLDER)]


def _join(base, rel):
    return os.path.normpath(os.path.join(base, *rel.split("/")))


def download_dir():
    return model_dirs()[0]


def _find(rel, legacy_rel, repo_root):
    for d in model_dirs():
        path = _join(d, rel)
        if os.path.isfile(path):
            return path
    if repo_root and legacy_rel:
        path = _join(repo_root, legacy_rel)
        if os.path.isfile(path):
            return path
    return None


def _download_url(url, dst):
    import torch
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    print(f"[FlowHMR] downloading {url}\n           -> {dst}")
    torch.hub.download_url_to_file(url, dst, progress=True)


def _download_hf(repo_id, local_dir, filename=None, allow_patterns=None):
    try:
        from huggingface_hub import hf_hub_download, snapshot_download
    except ImportError as e:
        raise RuntimeError("huggingface_hub is required to download FlowHMR models: pip install huggingface_hub") from e
    os.makedirs(local_dir, exist_ok=True)
    print(f"[FlowHMR] downloading huggingface.co/{repo_id}{'/' + filename if filename else ''}\n           -> {local_dir}")
    try:
        if filename:
            hf_hub_download(repo_id, filename, local_dir=local_dir)
        else:
            snapshot_download(repo_id, local_dir=local_dir, allow_patterns=allow_patterns)
    except Exception as e:
        text = f"{type(e).__name__}: {e}"
        if any(s in text for s in ("Gated", "401", "403", "Unauthorized", "restricted")):
            raise RuntimeError(
                f"{repo_id} is a gated model. Request access at https://huggingface.co/{repo_id}, then run "
                "`huggingface-cli login` (or set HF_TOKEN) and restart ComfyUI. Or download it manually to "
                f"{local_dir}"
            ) from e
        raise


def ensure(key, repo_root, auto_download=True):
    """Absolute path of a required asset, downloading it into models/flowhmr if allowed."""
    rel, legacy, how = ASSETS[key]
    path = _find(rel, legacy, repo_root)
    if path or how.get("optional"):
        return path
    dst = _join(download_dir(), rel)
    if "manual" in how:
        raise FileNotFoundError(f"{how['manual']}\n  {dst}")
    if not auto_download:
        raise FileNotFoundError(f"FlowHMR model missing (auto_download is off): {dst}")
    if "url" in how:
        _download_url(how["url"], dst)
    elif "hf_snapshot" in how:
        _download_hf(how["hf_snapshot"], os.path.join(download_dir(), how["dir"]))
    elif "hf_file" in how:
        repo_id, filename = how["hf_file"]
        _download_hf(repo_id, os.path.join(download_dir(), how["dir"]), filename=filename)
    if not os.path.isfile(dst):
        raise FileNotFoundError(f"FlowHMR download finished but {dst} is missing")
    return dst


def list_checkpoints(repo_root):
    roots = [os.path.join(d, "checkpoints") for d in model_dirs()]
    if repo_root:
        roots.append(os.path.join(repo_root, "checkpoints"))
    found = set()
    for root in roots:
        for dirpath, _, files in os.walk(root):
            for f in files:
                if f.endswith(".ckpt"):
                    found.add(os.path.relpath(os.path.join(dirpath, f), root).replace(os.sep, "/"))
    return KNOWN_CHECKPOINTS + sorted(found - set(KNOWN_CHECKPOINTS))


def ensure_checkpoint(name, repo_root, auto_download=True):
    """(ckpt path, config.yml path or None) for a dropdown entry such as flowhmr_latest/flowhmr_latest.ckpt."""
    rel = "checkpoints/" + name
    path = _find(rel, rel, repo_root)
    if path is None:
        dst = _join(download_dir(), rel)
        if name not in KNOWN_CHECKPOINTS:
            raise FileNotFoundError(f"FlowHMR checkpoint not found: {dst}")
        if not auto_download:
            raise FileNotFoundError(f"FlowHMR checkpoint missing (auto_download is off): {dst}")
        sub = name.split("/")[0]
        _download_hf(FLOWHMR_HF_REPO, os.path.join(download_dir(), "checkpoints"), allow_patterns=[f"{sub}/*"])
        if not os.path.isfile(dst):
            raise FileNotFoundError(f"FlowHMR download finished but {dst} is missing")
        path = dst
    cfg = os.path.join(os.path.dirname(path), "config.yml")
    if not os.path.isfile(cfg) and name in KNOWN_CHECKPOINTS and auto_download:
        # The inference config belongs next to the .ckpt; fetch just that small file.
        _download_hf(FLOWHMR_HF_REPO, os.path.dirname(os.path.dirname(path)),
                     filename=name.split("/")[0] + "/config.yml")
    if not os.path.isfile(cfg):
        print(f"[FlowHMR] WARNING: {cfg} not found, falling back to configs/base/model_basic05B.yml")
    return path, (cfg if os.path.isfile(cfg) else None)


def apply_paths(paths, repo_root, auto_download):
    """Point FlowHMR's hard-coded model paths at the resolved files."""
    import flowhmr.utils.runtime_sam_features as rsf
    import flowhmr.utils.runtime_vggt_camera as rvc
    import flowhmr.utils.runtime_video_processing as rvp

    rvp._YOLOX_CKPT_PATH = paths["yolox"]
    rsf.SAM3D_CKPT_PATH = paths["sam"]
    rsf.SAM3D_MHR_PATH = os.path.join(os.path.dirname(paths["sam"]), "assets", "mhr_model.pt")

    # VGGT's path is a default argument; wrap the function so the checkpoint is resolved
    # (and downloaded) only when a moving-camera run actually needs it.
    original = getattr(rvc, "_comfy_original_extract", rvc.extract_vggt_camera)
    rvc._comfy_original_extract = original

    def extract_vggt_camera(*args, **kwargs):
        kwargs.setdefault("checkpoint_path", ensure("vggt", repo_root, auto_download))
        return original(*args, **kwargs)

    rvc.extract_vggt_camera = extract_vggt_camera

    # The FBX exporter loads the body model from a relative default path.
    try:
        import flowhmr.core.export.smplh2fbx as fbx
    except Exception:  # FBX SDK not installed: npz only
        return
    base = getattr(fbx, "_comfy_original_cls", fbx.SMPLH2FBX)
    fbx._comfy_original_cls = base
    smplh, uv = paths["smplh"], paths.get("smplh_uv")

    class SMPLH2FBX(base):
        def __init__(self, smplh_model_path=smplh, obj_template_path=uv):
            super().__init__(smplh_model_path=smplh_model_path, obj_template_path=obj_template_path)

    fbx.SMPLH2FBX = SMPLH2FBX

# ComfyUI-FlowHMR

<video src="assets/flowhmr.mp4" autoplay loop muted playsinline controls>
  <a href="assets/flowhmr.mp4">Watch the FlowHMR demo</a>
</video>

[Watch or download the demo](assets/flowhmr.mp4). GitHub may show a link instead of the looping player.

ComfyUI nodes for [FlowHMR](https://github.com/flowhmr/flowhmr): reconstruct a person's 3D SMPL-H motion from an
**image or a video**, save it as `.npz` (+ `.fbx` when the FBX SDK is installed), and preview
the mesh as an image sequence.

> **Licensing first:** the pack's code can be shared, but several models it needs have their own terms,
> and some of them are **non-commercial** (SMPL-H, VGGT-Omega). Read [Licenses](#licenses) before you use it
> in client or commercial work.

## Quick start

1. Clone the complete pack into `ComfyUI/custom_nodes/` and install the Python packages
   ([Install](#install)):
   `git clone <repo-url> ComfyUI-FlowHMR`
2. Request access to the gated Hugging Face models (SAM 3D Body; VGGT-Omega only if you need a moving camera),
   then run `huggingface-cli login`.
3. Register at [MANO](https://mano.is.tue.mpg.de/), download SMPL-H and place `neutral/model.npz` in
   `ComfyUI/models/flowhmr/body_models/smplh/neutral/` (the only model that cannot be auto-downloaded).
4. Put an input in `ComfyUI/input/`: the workflows expect `flowhmr_example.mp4` / `flowhmr_example.jpg`, or pick
   your own file in the Load node. Example media is not included in this repository; FlowHMR's own example is
   `assets/example/example.mp4` in the [FlowHMR repository](https://github.com/flowhmr/flowhmr).
5. Restart ComfyUI and open **Workflow → Browse Templates → ComfyUI-FlowHMR → FlowHMR_video_to_motion**.
   The first run downloads about 5 GB of weights.

## Nodes

### Interactive camera framing

Connect `FLOWHMR_MOTION` to **FlowHMR Interactive Camera** (or **FlowHMR Interactive Pose & Camera**), then connect its outputs where needed. With `pause_for_camera` enabled, execution waits at the viewer until you click **Apply camera & continue**. Later queue items wait behind the current execution.

Drag to orbit, Shift/right-drag to pan, scroll to zoom anchored to cursor, and double-click to center on any point. Quick framing buttons (`Full Body`, `Upper Body`, `Portrait`, `Reset`) instantly focus the camera at standard framing heights. Scrub or play the preview to pick the ideal frame or check motion framing. Apply saves the camera values in the node.

**FlowHMR Interactive Pose & Camera** outputs the posed `FLOWHMR_MOTION` (single frame or full motion) carrying the interactive framing metadata (`zoom`, `pan_x`, `pan_y`, `elevation`), designed specifically to plug directly into **FlowHMR Render Character Sheet (4 Cameras)** for custom poses, bust shots, headshots, or full-body turnarounds.

### Ollama prompt for MiniMax H3

**FlowHMR → MiniMax H3 Ollama Prompt** uses a locally running Ollama vision model to turn a character reference image, a FlowHMR motion object, the rendered motion-frame batch, and an optional scene/style request into a MiniMax H3 prompt. It does not generate video: connect its `prompt`, `reference_image`, and `motion_reference_frames` outputs to the matching inputs on ComfyUI's **MiniMax H3 Reference to Video** node.

The node uses the **model selector + Refresh models** pattern: choose from installed Ollama models, set the server URL, GPU/CPU mode, context length, and unload-after-run behavior. It also has an **Unload selected now** button. Ollama must be running (default `http://127.0.0.1:11434`) with an installed vision model; the node does not download models. The request disables separate thinking output so the model returns the plain text prompt in its final answer field. The node samples up to eight frames from the motion batch for Ollama while passing the full image and frame batches through unchanged to H3. Its fixed instructions make the motion video authoritative for pose, path, screen position, orientation, timing, and framing; the still image supplies identity and appearance. Style requests are constrained to compatible scene and visual treatment.

Open `example_workflows/FlowHMR_to_MiniMax_H3_Ollama.json` for a ready-wired FlowHMR → Ollama prompt → MiniMax H3 graph. The prompt follows MiniMax's `<Picture 1>` / `<Video 1>` reference notation and its reference-to-video guidance. See [MiniMax H3 reference-to-video](https://github.com/Comfy-Org/docs/blob/main/built-in-nodes/MiniMaxH3ReferenceToVideo.mdx), [H3 prompt writing guide](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/docs/VIDEO_PROMPT_WRITING_GUIDE_ref_en.md), and Ollama's [vision](https://docs.ollama.com/capabilities/vision) and [structured outputs](https://docs.ollama.com/capabilities/structured-outputs) docs.

| Node | Inputs → Outputs |
|---|---|
| **FlowHMR Load Model** | checkpoint, device → `FLOWHMR_MODEL` |
| **FlowHMR Reconstruct (Image / Video)** | model + `image` *or* `video` → `FLOWHMR_MOTION`, `npz_path`, `fbx_path` |
| **FlowHMR Interactive Camera** | motion → `images`, `fps` (interactive browser framing & preview) |
| **FlowHMR Interactive Pose & Camera** | motion → `motion`, `images`, `fps`, `selected_frame` (interactive custom pose & framing output) |
| **FlowHMR Render Motion** | motion → `IMAGE` batch, `fps` (feed into Create Video / Video Combine / Preview Image) |
| **FlowHMR Render Character Sheet (4 Cameras)** | motion → `sheet`, `front`, `right`, `back`, `left`, `fps` (turnaround sheets in 1x4 horizontal, 2x2 grid, 4x1, or batch) |
| **FlowHMR Load Motion (.npz)** | path to a saved `.npz` → motion (re-render without re-running) |
| **FlowHMR Motion to 3D (animated GLB)** | motion → `FILE_3D_GLB`: rigged, animated body for the core **Save GLB / Preview 3D / Save 3D** nodes |
| **FlowHMR Motion to Mesh (frames)** | motion + frame range → core `MESH` batch (posed body, static) |
| **FlowHMR Align Camera (match input)** | motion → motion + the source camera that makes the body line up with the person, `report` |
| **FlowHMR → MiniMax H3 Ollama Prompt** | character image + FlowHMR motion + rendered motion frames + optional style prompt → pass-through references, H3 prompt, report |
| **FlowHMR Render Overlay (on input)** | aligned motion (+ optional background `images`) → `IMAGE` batch of the body over the input, `fps` |

### Matching the input (Align Camera)

FlowHMR generates motion in its own world: gravity-aligned and starting at the origin. On its own the body
never lines up with the video. **Align Camera** doesn't move the body. Instead it finds the camera that sees the
body the way the video shows the person:

1. During **Reconstruct**, SAM 3D Body's per-frame predictions are recorded at no extra cost. These are the
   person's keypoints in the source camera (3D) and in the image (2D). They are saved as
   `output/…_XXXXX_sam_keypoints.npz` next to the motion, so **Load Motion** can align them later too.
2. A rigid fit of FlowHMR's body to those 3D keypoints, then a robust fit of the 2D reprojection with the video's
   intrinsics, gives the camera. The `report` output gives the remaining keypoint error in pixels.

Options:
- `camera` *static*: one camera for the whole clip. Use it for tripod shots and single images.
- `camera` *moving (per frame)*: one camera per frame, smoothed over `smoothing` frames. Use it for handheld or
  panning shots.

After alignment:
- **Render Motion** with `view_reference` *auto* (default) or *source camera* measures `azimuth` from the
  video camera: 0 is the video's viewpoint and 90 is a side view relative to the video. *person front* keeps
  the person's own facing direction.
- **Render Overlay** draws the body over the input frames. It uses the 30 fps copy of the video by default. That
  copy lives in `temp/`, which ComfyUI clears on restart, so otherwise connect `images` yourself.
- **Motion to 3D** adds a `source_camera` (glTF perspective camera, animated when it moves) to the GLB. Its
  `camera_info` output looks through that camera in **Preview 3D**. In Blender, set the scene camera to
  `source_camera` and add the video as the camera background: the body sits on the person.
- The placement options (`start_at_origin`, `place_on_floor`, `root_motion` in place) move the camera together
  with the body, so the view still matches.

Limits:
- The focal length of the video isn't known, and FlowHMR estimates it from the image diagonal. The body
  therefore lines up in the image, but its absolute depth can be off by the same factor.
- Motions reconstructed before this version have no keypoints. Run **Reconstruct** again; SAM reruns once for
  cached clips.

### Character turnaround sheets (4 Cameras)

**FlowHMR Render Character Sheet (4 Cameras)** renders four viewpoints (Front, Right, Back, Left by default) simultaneously with matched framing, scale, and floor level:

- `frame_index`: select a specific frame (default: `0` for an instant turnaround of a single pose, or `-1` to render all frames as an animated turnaround sheet across the motion).
- `layout`:
  - `1x4 horizontal`: 4 views side-by-side in a wide strip (ideal for character turnaround sheets and direct preview).
  - `2x2 grid`: 4 views in a balanced 2x2 grid (Top: Front, Right; Bottom: Back, Left).
  - `4x1 vertical`: 4 views stacked vertically.
  - `batch (separate frames)`: 4 views output as separate frames in an image batch.
- `azimuth_front`, `azimuth_right`, `azimuth_back`, `azimuth_left`: customize angles (e.g. 0, 45, 180, 225 for 3/4 views).
- `elevation`: camera tilt angle (default: 0° eye level).
- `draw_labels`: overlays clean badges (`FRONT`, `RIGHT`, `BACK`, `LEFT`).
- `view_reference`: `auto`, `person front`, or `source camera` (when aligned with Align Camera).
- Outputs: `sheet` (composite image for Preview Image / Save Image), plus individual camera outputs `front`, `right`, `back`, `left` for multi-view generation pipelines (e.g. ControlNet, IP-Adapter).

### 3D export (core ComfyUI 3D nodes)

**Motion to 3D** writes a standard glTF binary (`.glb`) with no FBX SDK required. It contains:

- the SMPL-H body mesh (6890 vertices) at the reconstructed body shape;
- a 52-joint skeleton named after the SMPL-H joints (`pelvis`, `left_hip`, …, `right_thumb3`), skinned with
  the 4 strongest weights per vertex (within 0.5 mm of FlowHMR's own mesh);
- the motion as a keyframe animation at 30 fps (root translation plus a rotation for every joint).

Connect `model_3d` to **Save GLB** (saves it and shows a 3D viewer with play controls), **Preview 3D**,
or **Save 3D (Advanced)**. The `.glb` imports into Blender (File → Import → glTF 2.0) with the armature and the
action, and also into Unreal, Unity and three.js. The axes are Y-up and in metres.

**Motion to Mesh** returns the posed body of `frame_count` frames, starting at `frame`, as a `MESH` batch
(0 = all frames). Use it with the built-in mesh nodes: Save GLB writes one `.glb` per frame, and Render
Mesh, Decimate Mesh and Mesh to File 3D work too. These meshes have no rig.

Both nodes have placement options:
- `root_motion`: *world* keeps the travelled path; *in place* removes the horizontal movement.
- `start_at_origin`: moves the body so it starts at x = z = 0.
- `place_on_floor`: puts the lowest point of the sequence on y = 0.

### Inputs to *Reconstruct*

- `video` (core `VIDEO`, e.g. from **Load Video**): used as-is. Takes precedence over `image`. Trimming (via ComfyUI's core **Trim Video** / `VideoSlice` or `VideoTrim`) and cropping are fully supported: Reconstruct detects the active trim/crop window and processes only the trimmed clip.
- `image` (`IMAGE`):
  - **1 image** → held for `single_image_frames` frames to form a short static clip, static camera
    forced. The result is a (near-constant) pose sequence of that length.
  - **batch of frames** (e.g. from VHS *Load Video*) → treated as a video at `frame_rate`.

Everything is resampled to 30 fps internally, so the output motion is 30 fps.

Other options mirror the CLI (`docs/inference.md`): `seed`, `steps`, `cfg_scale`,
`static_camera`, `vggt_interval`, `max_frames` (0 = all), `postprocess`. `person_index` picks
the person when several are tracked (-1 = longest/largest; candidates are printed to the
console). `unload_comfy_models` frees VRAM held by other ComfyUI models first.

Results go to `ComfyUI/output/<filename_prefix>_00001_.npz` (and `.fbx`). Intermediate
detection / camera / SAM features are cached in `ComfyUI/temp/flowhmr/` keyed on the input
content, so re-running with another seed or step count only redoes generation.

## Models — `ComfyUI/models/flowhmr/`

**Required for every reconstruction:** FlowHMR checkpoint and config, YOLOX-L, SAM 3D Body DINOv3 (including its config and MHR asset), SMPL joint regressor, and the SMPL-H neutral body model. Exact filenames and download links are listed below.

**Manual setup required:** obtain the SMPL-H neutral model yourself; it cannot be auto-downloaded. SAM 3D Body requires access approval and Hugging Face authentication before auto-download.

**Moving camera only:** VGGT-Omega is additionally required when `static_camera` is off. FlowHMR base is an optional alternative to the latest checkpoint.

All weights live in ComfyUI's model folder (a `flowhmr:` entry in `extra_model_paths.yaml` also
works). With `auto_download` on (default) the loader fetches whatever is missing; you can also
download everything by hand and place it as below.

### Folder layout

```
ComfyUI/models/flowhmr/
├── checkpoints/
│   └── flowhmr_latest/
│       ├── flowhmr_latest.ckpt          1.8 GB
│       └── config.yml                   must sit next to the .ckpt
├── yolox/
│   └── yolox_l.pth                      434 MB
├── sam-3d-body-dinov3/
│   ├── model.ckpt                       2.1 GB
│   ├── model_config.yaml
│   └── assets/                          plural: "assets", not "asset"
│       └── mhr_model.pt                 696 MB
├── vggt-omega/
│   └── vggt_omega_1b_512.pt             4.6 GB  (only needed when static_camera is off)
└── body_models/
    ├── smpl_neutral_J_regressor.pt      647 KB
    └── smplh/
        └── neutral/
            └── model.npz                87 MB   (NEUTRAL model, not male/female)
```

### Models to download

| Model | File(s) → destination in `models/flowhmr/` | Source | Auto-download |
|---|---|---|---|
| FlowHMR (motion generator) | `flowhmr_latest/flowhmr_latest.ckpt`, `flowhmr_latest/config.yml` → `checkpoints/flowhmr_latest/` | [fafsaf1/flowhmr-0.46B](https://huggingface.co/fafsaf1/flowhmr-0.46B/tree/main/flowhmr_latest) | yes |
| FlowHMR base (optional alternative) | `flowhmr_base/*` → `checkpoints/flowhmr_base/` | [fafsaf1/flowhmr-0.46B](https://huggingface.co/fafsaf1/flowhmr-0.46B/tree/main/flowhmr_base) | yes, when selected |
| YOLOX-L (person detection) | `yolox_l.pth` → `yolox/` | [YOLOX release 0.1.1rc0](https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_l.pth) | yes |
| SAM 3D Body DINOv3 (body features) | `model.ckpt`, `model_config.yaml`, `assets/mhr_model.pt` → `sam-3d-body-dinov3/` | [facebook/sam-3d-body-dinov3](https://huggingface.co/facebook/sam-3d-body-dinov3) | yes, **gated** |
| VGGT-Omega (camera estimation) | `vggt_omega_1b_512.pt` → `vggt-omega/` | [facebook/VGGT-Omega](https://huggingface.co/facebook/VGGT-Omega) | yes, **gated** |
| SMPL joint regressor | `smpl_neutral_J_regressor.pt` → `body_models/` | [GVHMR](https://raw.githubusercontent.com/zju3dv/GVHMR/main/hmr4d/utils/body_model/smpl_neutral_J_regressor.pt) | yes |
| SMPL-H neutral body model | `neutral/model.npz` → `body_models/smplh/neutral/` | [MANO](https://mano.is.tue.mpg.de/) → Downloads → *Extended SMPL+H model (used in AMASS)* (`smplh.tar.xz`) | **no (license)** |

Notes:

- **Gated models** (SAM 3D Body, VGGT-Omega): request access on their Hugging Face pages, then
  run `huggingface-cli login` (or set `HF_TOKEN`) before starting ComfyUI. Manual download:
  `huggingface-cli download facebook/sam-3d-body-dinov3 --local-dir <ComfyUI>/models/flowhmr/sam-3d-body-dinov3`.
  Auto-download only fetches SAM when `model.ckpt` is missing; if you add files by hand, include
  `assets/mhr_model.pt` yourself.
- **SMPL-H** cannot be redistributed. Extract `smplh.tar.xz` and use only `neutral/model.npz`
  (16 shape parameters, 52 joints). The gendered `male/`/`female/` files and the MANO
  `SMPLH_*.pkl` files are not used.
- If only `config.yml` is missing next to a known checkpoint, it is downloaded on its own (a
  few KB, no login).
- Not needed: MANO hand models, SMPL/SMPL-X, the PHC+ controllers (training only).
- Files already in the FlowHMR repo's old locations (`ckpts/`, `checkpoints/`,
  `assets/body_models/`) are still found, so an existing install is not re-downloaded.

## Install

The pack is self-contained: everything lives in `ComfyUI/custom_nodes/ComfyUI-FlowHMR/`.

```
custom_nodes/ComfyUI-FlowHMR/
├── __init__.py, nodes.py, model_paths.py, render.py, export3d.py, align.py
├── flowhmr_repo/            FlowHMR code (flowhmr/, configs/, assets/motion_stats.json)
│   └── third_party/         sam-3d-body @ b5c765a, vggt-omega @ 48b23c8, YOLOX @ 6ddff48,
│                            RGBMocapCorrection, KimodoMotionCorrection
└── _vendor/                 private supervision 0.30 (+ defusedxml, pydeprecate)
```

1. Clone or copy the complete pack into ComfyUI/custom_nodes/ComfyUI-FlowHMR. The repository includes flowhmr_repo/ and its populated third_party/ source directories as ordinary files. No submodule initialization is required. FLOWHMR_ROOT can point to an existing complete FlowHMR checkout instead.
2. Install the missing Python packages into ComfyUI's Python, **without** letting pip change
   torch/numpy (the nodes run on ComfyUI's newer torch/numpy, not FlowHMR's tested 2.5.1/<2 pins):

   ```powershell
   cd <ComfyUI-Easy-Install or ComfyUI_windows_portable>
   .\python_embeded\python.exe -m pip freeze | Select-String "==" | Out-File -Encoding ascii constraints.txt
   .\python_embeded\python.exe -m pip install -r ComfyUI\custom_nodes\ComfyUI-FlowHMR\requirements.txt -c constraints.txt
   ```

   `requirements.txt` lists the packages FlowHMR needs on top of ComfyUI: torchdiffeq, transforms3d, tabulate,
   thop, roma, braceexpand and pytorch-lightning, plus packages ComfyUI installs usually already have
   (opencv-python, scipy, einops, omegaconf, …). ComfyUI-Manager installs the same file on its own, without the
   constraints. `supervision` is not in it on purpose (step 3).
3. ComfyUI-Manager runs install.py automatically to install the private dependencies listed in requirements-private.txt into _vendor/. For a manual installation, run this after installing requirements.txt:

   ```powershell
   .\python_embeded\python.exe ComfyUI\custom_nodes\ComfyUI-FlowHMR\install.py
   ```

   The installer checks that the FlowHMR code bundle is complete before installing supervision 0.30, defusedxml and pydeprecate privately. It does not download model weights. The generated _vendor/ directory is excluded from Git.
4. Put the models in `ComfyUI/models/flowhmr/` (see above) and restart ComfyUI. Nodes appear
   under the **FlowHMR** category.

Tested: Python 3.12.10, torch 2.11.0+cu130, numpy 2.3.2, RTX 4060 Laptop (8 GB).

### GPU memory

| Setting | Peak VRAM |
|---|---|
| Models loaded (YOLOX + SAM 3D Body + FlowHMR) | ~5.3 GiB |
| Static camera, `sam_chunk_size` 4 (60 frames) | ~5.9 GiB (measured, RTX 4060 8 GB) |
| `sam_chunk_size` 8 / 16 / 32 | ~6 / 8 / 12 GiB (A100 figures from docs/performance.md) |
| Moving camera (VGGT-Omega), interval 10 / 1 | ~17 / ~32 GiB (A100 figures) |

On an **8 GB GPU** keep `static_camera` on and `sam_chunk_size` at 4. VGGT-Omega does not fit.
SAM runs at about 1 frame/s on an RTX 4060 Laptop, so a 10 s clip (300 frames) takes about 5 min.

Acceleration env vars from `docs/inference.md` (`FLOWHMR_SAM_COMPILE`,
`FLOWHMR_ATTENTION_BACKEND`, …) work when set before launching ComfyUI.

## Example workflows

In `example_workflows/` (ComfyUI lists them under **Workflow → Browse Templates → ComfyUI-FlowHMR**,
or drag the `.json` onto the canvas):

| Workflow | Graph |
|---|---|
| `FlowHMR_video_to_motion.json` | Load Video → **Reconstruct** → **Render Motion** → Create Video (fps linked) → Save Video |
| `FlowHMR_image_to_pose.json` | Load Image → **Reconstruct** → **Render Motion** front + side → Image From Batch (frame 15) → Preview Image |
| `FlowHMR_video_to_3d.json` | Load Video → **Reconstruct** → **Motion to 3D** → Save GLB (animated); **Motion to Mesh** (frame 45) → Save GLB |
| `FlowHMR_video_aligned.json` | Load Video → **Reconstruct** → **Align Camera** → **Render Overlay** → Create Video → Save Video; → **Motion to 3D** → Save GLB (with the source camera) |
| `FlowHMR_alignment_test.json` | Alignment test bench (image by default; un-bypass Load Video with Ctrl+B for a clip): **Align Camera** report, **Render Overlay** frame + video, **Render Motion** from the source camera at azimuth 0 and 90, **Motion to 3D** → Preview 3D through the solved camera with the input as background, + Save GLB |

They all use `flowhmr_example.mp4` / `flowhmr_example.jpg` from `ComfyUI/input/`. Example media is not
included (see [Quick start](#quick-start)): add these files or pick your own in the Load node. All workflows are set up for an 8 GB GPU
(`static_camera` on, `sam_chunk_size` 4). Motion files go to `output/flowhmr/`.

## Troubleshooting

| Symptom | Fix |
|---|---|
| "… is a gated model. Request access …" | Access to SAM 3D Body / VGGT-Omega not granted yet, or not logged in: `huggingface-cli login` (or `HF_TOKEN`), then restart ComfyUI. |
| `FileNotFoundError` naming `body_models/smplh/neutral/model.npz` | Place `neutral/model.npz` by hand (see [Models](#models--comfyuimodelsflowhmr)); it is never downloaded. |
| CUDA out of memory | Turn `static_camera` on, set `sam_chunk_size` to 4, keep `unload_comfy_models` on, and close other GPU apps. |
| Wrong person reconstructed | Set `person_index`; the candidate tracks are printed to the console. |
| *Align Camera*: "no SAM keypoints" | The motion was made before alignment existed: run **Reconstruct** again. |
| Overlay has a grey background | The 30 fps copy in `temp/` was cleared by a restart: connect `images` to the overlay. |
| Align report above ~3 % of the diagonal | Try `camera` *moving* for handheld clips; check that the right person was tracked; occluded or cropped bodies fit worse. |
| GroundingDINO / rmbg nodes break after installing | Something upgraded `supervision` globally: reinstall their version and keep FlowHMR's copy in `_vendor/` ([Install](#install), step 3). |

## Notes

- The renderer is a lightweight numpy/OpenCV preview (no lighting tricks, no textures). Use the
  `.glb` (Motion to 3D), `.fbx` or `.npz` in Blender etc. for production.
- Only one FlowHMR engine is kept loaded; switching checkpoint/device in the loader replaces it.

## Sharing this pack

**Share:** the git repository. It holds the node code, `flowhmr_repo/` and `example_workflows/`
(about 4 MB), with every `LICENSE` / `NOTICE` file. YOLOX, sam-3d-body and vggt-omega are submodules, fetched
from their upstream repositories by `git clone --recursive`. To share without git, zip the pack folder after
`git submodule update --init` (about 160 MB).

**Don't share:**
- anything from `ComfyUI/models/flowhmr/`, which each user downloads under their own account and license
  (this is mandatory for SMPL-H and the gated Meta models);
- `__pycache__/`, `output/` and `temp/` files, and example media (`.mp4`, images): `.gitignore` keeps them out;
- reconstructions of real people (your `.npz`, `.glb`, videos) without the consent of the people filmed.

**Publishing:** push the repository (with `.gitmodules`) to GitHub. For the [Comfy Registry](https://registry.comfy.org),
fill in `Repository` and `PublisherId` in `pyproject.toml`, bump `version` for each release and run `comfy node publish`.

## Licenses

| Component | License | Commercial use |
|---|---|---|
| ComfyUI-FlowHMR node code (this repository, outside `flowhmr_repo/` and `_vendor/`) | MIT OR Apache-2.0, at your option ([LICENSE](LICENSE)) | yes |
| FlowHMR code (`flowhmr_repo/`) | Apache-2.0 | yes |
| YOLOX code + weights | Apache-2.0 | yes |
| KimodoMotionCorrection / RGBMocapCorrection (optional post-processing) | Apache-2.0 / MIT | yes |
| supervision (`_vendor/`) | MIT | yes |
| SAM 3D Body code + weights | Meta SAM License | allowed under its terms; read them |
| VGGT-Omega code + weights (moving camera only) | FAIR Noncommercial Research License | **no** |
| SMPL-H body model (MANO) | MPI research license | **no** without a commercial license from Meshcapade |
| FlowHMR checkpoints (Hugging Face) | see the model card | check before use |

Exported motion and meshes use the SMPL-H topology and skeleton, so the SMPL-H terms apply to them as well.
With `static_camera` on, VGGT-Omega is never loaded.

If you use FlowHMR in research, cite the paper: [arXiv:2610.03691](https://arxiv.org/abs/2610.03691).

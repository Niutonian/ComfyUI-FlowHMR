"""Camera alignment: find the camera that sees FlowHMR's world-space motion the way the input
video shows the person.

FlowHMR generates motion in its own gravity-aligned world (starting at the origin), so the
link to the source camera is lost. SAM 3D Body, which FlowHMR runs on every frame anyway,
predicts the person's keypoints in the source camera's space (3D) and in the image (2D).
Matching FlowHMR's body to those keypoints gives the camera extrinsics:

  1. Kabsch (rigid, no scale) between FlowHMR world keypoints and SAM camera-space keypoints
     over all frames -> initial world->camera rotation + translation.
  2. Robust least squares on the 2D reprojection error with the video's intrinsics K.

Camera convention: OpenCV, x right, y down, z forward; X_cam = R @ X_world + t.
"""
import math

import numpy as np

# SAM 3D Body "MHR70" keypoint index -> ("joint", SMPL-H joint) or ("vertex", SMPL vertex id), weight.
# Vertex ids are the standard SMPL/SMPL-H OpenPose landmarks (same topology for SMPL-H).
CORRESPONDENCES = [
    (0, "vertex", 332, 1.0),     # nose
    (1, "vertex", 2800, 0.7),    # left eye
    (2, "vertex", 6260, 0.7),    # right eye
    (3, "vertex", 583, 0.7),     # left ear
    (4, "vertex", 4071, 0.7),    # right ear
    (5, "joint", 16, 1.0),       # left shoulder
    (6, "joint", 17, 1.0),       # right shoulder
    (7, "joint", 18, 1.0),       # left elbow
    (8, "joint", 19, 1.0),       # right elbow
    (62, "joint", 20, 1.0),      # left wrist
    (41, "joint", 21, 1.0),      # right wrist
    (9, "joint", 1, 0.6),        # left hip (SMPL hip joints sit lower/inside COCO hips)
    (10, "joint", 2, 0.6),       # right hip
    (11, "joint", 4, 1.0),       # left knee
    (12, "joint", 5, 1.0),       # right knee
    (13, "joint", 7, 1.0),       # left ankle
    (14, "joint", 8, 1.0),       # right ankle
    (15, "vertex", 3216, 0.8),   # left big toe
    (16, "vertex", 3226, 0.6),   # left small toe
    (17, "vertex", 3387, 0.8),   # left heel
    (18, "vertex", 6617, 0.8),   # right big toe
    (19, "vertex", 6624, 0.6),   # right small toe
    (20, "vertex", 6787, 0.8),   # right heel
]
SAM_IDX = np.array([c[0] for c in CORRESPONDENCES])
WEIGHTS = np.array([c[3] for c in CORRESPONDENCES])


def body_keypoints(vertices, J_regressor):
    """(T, V, 3) FlowHMR vertices -> (T, K, 3) points matching CORRESPONDENCES."""
    out = np.empty((vertices.shape[0], len(CORRESPONDENCES), 3), dtype=np.float64)
    for k, (_, kind, idx, _) in enumerate(CORRESPONDENCES):
        if kind == "vertex":
            out[:, k] = vertices[:, idx]
        else:
            out[:, k] = np.einsum("v,tvc->tc", J_regressor[idx], vertices)  # (V,) x (T, V, 3) -> (T, 3)
    return out


def rotvec_to_matrix(rv):
    from scipy.spatial.transform import Rotation
    return Rotation.from_rotvec(rv).as_matrix()


def kabsch(src, dst, w=None):
    """Rigid R, t minimising sum w |R src + t - dst|^2. src/dst (N, 3)."""
    w = np.ones(len(src)) if w is None else w
    w = w / w.sum()
    ms, md = (w[:, None] * src).sum(0), (w[:, None] * dst).sum(0)
    H = ((src - ms) * w[:, None]).T @ (dst - md)
    U, _, Vt = np.linalg.svd(H)
    D = np.diag([1.0, 1.0, np.sign(np.linalg.det(Vt.T @ U.T))])
    R = Vt.T @ D @ U.T
    return R, md - R @ ms


def project(Xc, K):
    """(..., 3) camera points, (..., 3, 3) intrinsics -> (..., 2) pixels."""
    z = np.maximum(Xc[..., 2:3], 1e-6)
    uv = Xc[..., :2] / z
    return np.stack([K[..., 0, 0] * uv[..., 0] + K[..., 0, 2],
                     K[..., 1, 1] * uv[..., 1] + K[..., 1, 2]], axis=-1)


def _refine(world_kp, kp2d, K, rv0, t0, scale_px, w):
    """6-DoF robust reprojection fit. world_kp (T, K, 3), kp2d (T, K, 2), K (T, 3, 3)."""
    from scipy.optimize import least_squares

    sw = np.sqrt(w)[None, :, None]

    def residual(x):
        R = rotvec_to_matrix(x[:3])
        Xc = world_kp @ R.T + x[3:]
        return ((project(Xc, K[:, None]) - kp2d) * sw / scale_px).ravel()

    res = least_squares(residual, np.concatenate([rv0, t0]), loss="soft_l1", f_scale=1.0, method="trf",
                        max_nfev=200)
    return res.x[:3], res.x[3:]


def _smooth(x, window):
    if window <= 1 or len(x) < 3:
        return x
    sigma = window / 3.0
    r = int(math.ceil(2 * sigma))
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    k /= k.sum()
    pad = np.pad(x, [(r, r)] + [(0, 0)] * (x.ndim - 1), mode="edge")
    return np.stack([np.tensordot(k, pad[i:i + 2 * r + 1], axes=(0, 0)) for i in range(len(x))])


def solve_camera(world_kp, sam_kp3d_cam, sam_kp2d, K, mode="static", smoothing=5):
    """Camera extrinsics for each frame.

    world_kp     (T, K, 3)  FlowHMR keypoints in its world
    sam_kp3d_cam (T, K, 3)  SAM keypoints in the source camera (pred_keypoints_3d + pred_cam_t)
    sam_kp2d     (T, K, 2)  SAM keypoints in image pixels
    K            (T, 3, 3)  intrinsics used by SAM
    Returns R (T, 3, 3), t (T, 3), per-frame mean reprojection error in pixels (T,).
    """
    from scipy.spatial.transform import Rotation

    T = world_kp.shape[0]
    w = WEIGHTS
    diag = float(np.hypot(K[0, 0, 2] * 2, K[0, 1, 2] * 2))
    scale_px = 0.01 * diag  # residuals in % of the image diagonal; soft_l1 knee at 1 %

    R0, t0 = kabsch(world_kp.reshape(-1, 3), sam_kp3d_cam.reshape(-1, 3), np.tile(w, T))
    rv, t = _refine(world_kp, sam_kp2d, K, Rotation.from_matrix(R0).as_rotvec(), t0, scale_px, w)

    if mode == "static":
        R_all = np.repeat(rotvec_to_matrix(rv)[None], T, axis=0)
        t_all = np.repeat(t[None], T, axis=0)
    else:  # per-frame: independent fits from the static solution, then smoothed over time
        rvs, ts = [], []
        for f in range(T):
            a, b = _refine(world_kp[f:f + 1], sam_kp2d[f:f + 1], K[f:f + 1], rv, t, scale_px, w)
            rvs.append(a)
            ts.append(b)
        q = Rotation.from_rotvec(np.array(rvs)).as_quat()
        for f in range(1, T):
            if np.dot(q[f], q[f - 1]) < 0:
                q[f] = -q[f]
        q = _smooth(q, smoothing)
        q /= np.linalg.norm(q, axis=1, keepdims=True)
        R_all = Rotation.from_quat(q).as_matrix()
        t_all = _smooth(np.array(ts), smoothing)

    Xc = np.einsum("tij,tkj->tki", R_all, world_kp) + t_all[:, None]
    err = np.linalg.norm(project(Xc, K[:, None]) - sam_kp2d, axis=-1)  # (T, K)
    return R_all, t_all, (err * w).sum(1) / w.sum()


def shift_world(camera, d):
    """Camera that sees the body moved by d (X' = X + d, d (3,) or per frame (T, 3)) like before: t' = t - R d."""
    d = np.broadcast_to(np.asarray(d, dtype=np.float64), camera["t"].shape)
    cam = dict(camera)
    cam["t"] = camera["t"] - np.einsum("tij,tj->ti", camera["R"], d)
    return cam


def opencv_to_gltf_camera(R, t):
    """World->camera (OpenCV) -> camera node (position, rotation matrix) in glTF's Y-up, -Z-forward camera."""
    R_c2w = np.swapaxes(R, -1, -2)
    pos = -np.einsum("...ij,...j->...i", R_c2w, t)
    rot = R_c2w @ np.diag([1.0, -1.0, -1.0])
    return pos, rot


def gltf_camera(camera):
    """Camera dict for export3d.build_glb."""
    pos, rot = opencv_to_gltf_camera(camera["R"], camera["t"])
    h, w = (float(x) for x in camera["image_size_hw"])
    fy = float(camera["K"][0, 1, 1])
    return {"position": pos, "rotation": rot, "yfov": 2 * math.atan(h / (2 * fy)), "aspect": w / h}


def camera_info(camera, frame, look_at_world):
    """ComfyUI LOAD3D_CAMERA (Y-up, camera looks down -Z) for one frame of an aligned camera."""
    from scipy.spatial.transform import Rotation

    f = int(np.clip(frame, 0, len(camera["R"]) - 1))
    pos, rot = opencv_to_gltf_camera(camera["R"][f], camera["t"][f])
    q = Rotation.from_matrix(rot).as_quat()
    fwd = rot @ np.array([0.0, 0.0, -1.0])
    dist = max(float(np.dot(np.asarray(look_at_world) - pos, fwd)), 0.5)
    target = pos + fwd * dist
    g = gltf_camera({**camera, "R": camera["R"][f:f + 1], "t": camera["t"][f:f + 1], "K": camera["K"][f:f + 1]})
    xyz = lambda v: {"x": float(v[0]), "y": float(v[1]), "z": float(v[2])}  # noqa: E731
    return {"position": xyz(pos), "target": xyz(target), "zoom": 1, "cameraType": "perspective",
            "quaternion": {"x": float(q[0]), "y": float(q[1]), "z": float(q[2]), "w": float(q[3])},
            "useCustomUp": True, "fov": math.degrees(g["yfov"]), "aspect": g["aspect"], "near": 0.01, "far": 1000.0}

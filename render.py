"""Dependency-free (numpy + OpenCV) mesh renderer for previewing FlowHMR motion in ComfyUI.

Painter's algorithm with back-face culling and Lambert shading: good enough for a quick
look at the reconstructed motion, not a replacement for Blender.
"""
import math

import cv2
import numpy as np

BODY_RGB = np.array([170, 190, 235], dtype=np.float32)
BG_RGB = (245, 245, 245)
GRID_RGB = (200, 200, 200)
NEAR = 0.05
SHIFT = 2  # subpixel bits for cv2 polygon drawing


def _rotvec_to_matrix(rv):
    rv = np.asarray(rv, dtype=np.float64)
    theta = np.linalg.norm(rv)
    if theta < 1e-8:
        return np.eye(3)
    k = rv / theta
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(theta) * K + (1 - math.cos(theta)) * K @ K


def _look_at(eye, target, world_up=(0.0, 1.0, 0.0)):
    """World -> camera rotation (rows: right, down, forward); camera looks along +z."""
    f = target - eye
    f = f / max(np.linalg.norm(f), 1e-8)
    up = np.asarray(world_up, dtype=np.float64)
    r = np.cross(f, up)
    if np.linalg.norm(r) < 1e-6:  # looking straight up/down
        r = np.cross(f, np.array([0.0, 0.0, 1.0]))
    r = r / np.linalg.norm(r)
    u = np.cross(r, f)
    return np.stack([r, -u, f], axis=0)


def winding_sign(vertices, faces):
    """+1 if faces are counter-clockwise seen from outside (outward normals), else -1."""
    v0, v1, v2 = vertices[faces[:, 0]], vertices[faces[:, 1]], vertices[faces[:, 2]]
    c = vertices.mean(axis=0)
    vol = np.einsum("ij,ij->i", v0 - c, np.cross(v1 - c, v2 - c)).sum()
    return 1.0 if vol >= 0 else -1.0


def _draw_floor(img, R, eye, focal, cx, cy, center_xz, floor_y, extent, spacing=0.5):
    n = int(math.ceil(extent / spacing))
    cx0 = round(center_xz[0] / spacing) * spacing
    cz0 = round(center_xz[1] / spacing) * spacing
    lines = []
    for i in range(-n, n + 1):
        x = cx0 + i * spacing
        lines.append(((x, floor_y, cz0 - n * spacing), (x, floor_y, cz0 + n * spacing)))
        z = cz0 + i * spacing
        lines.append(((cx0 - n * spacing, floor_y, z), (cx0 + n * spacing, floor_y, z)))
    for a, b in lines:
        pa = R @ (np.asarray(a) - eye)
        pb = R @ (np.asarray(b) - eye)
        if pa[2] < NEAR and pb[2] < NEAR:
            continue
        if pa[2] < NEAR or pb[2] < NEAR:  # clip the segment to the near plane
            t = (NEAR - pa[2]) / (pb[2] - pa[2])
            p = pa + t * (pb - pa)
            if pa[2] < NEAR:
                pa = p
            else:
                pb = p
        ua = (focal * pa[0] / pa[2] + cx, focal * pa[1] / pa[2] + cy)
        ub = (focal * pb[0] / pb[2] + cx, focal * pb[1] / pb[2] + cy)
        s = 1 << SHIFT
        try:
            cv2.line(img, (int(ua[0] * s), int(ua[1] * s)), (int(ub[0] * s), int(ub[1] * s)),
                     GRID_RGB, 1, cv2.LINE_AA, SHIFT)
        except (OverflowError, cv2.error):
            continue


def render_with_camera(vertices, faces, R, t, K, image_size_hw, *, out_width, backgrounds=None,
                       opacity=0.7, progress=None):
    """Render (T, V, 3) world vertices through per-frame OpenCV cameras (X_cam = R X + t, pixels = K X_cam)
    over optional background frames. Returns (T, H, W, 3) uint8 at out_width (aspect of image_size_hw)."""
    vertices = np.asarray(vertices, dtype=np.float64)
    faces = np.asarray(faces, dtype=np.int64)
    T = vertices.shape[0]
    H0, W0 = int(image_size_hw[0]), int(image_size_hw[1])
    scale = out_width / float(W0)
    W, H = int(round(W0 * scale)), int(round(H0 * scale))
    sign = winding_sign(vertices[0], faces)
    s = float(1 << SHIFT)
    frames = np.empty((T, H, W, 3), dtype=np.uint8)
    for f in range(T):
        if backgrounds is not None:
            bg = backgrounds[min(f, len(backgrounds) - 1)]
            bg = cv2.resize(bg, (W, H), interpolation=cv2.INTER_AREA) if bg.shape[:2] != (H, W) else bg
            img = np.ascontiguousarray(bg)
        else:
            img = np.full((H, W, 3), BG_RGB, dtype=np.uint8)
        layer = img.copy()
        mask = np.zeros((H, W), dtype=np.uint8)

        pc = vertices[f] @ R[f].T + t[f]
        tri = pc[faces]
        normals = sign * np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        centroids = tri.mean(1)
        facing = np.einsum("ij,ij->i", normals, -centroids) > 0
        z = pc[:, 2]
        visible = facing & (z[faces] > NEAR).all(1)
        idx = np.nonzero(visible)[0]
        if idx.size:
            order = idx[np.argsort(-z[faces[idx]].mean(1))]
            k = K[f]
            uv = np.empty((pc.shape[0], 2))
            uv[:, 0] = (k[0, 0] * pc[:, 0] / np.maximum(z, NEAR) + k[0, 2]) * scale
            uv[:, 1] = (k[1, 1] * pc[:, 1] / np.maximum(z, NEAR) + k[1, 2]) * scale
            pts = np.round(uv[faces[order]] * s).astype(np.int32)
            n = normals[order]
            n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
            light = np.array([0.0, -0.4, -1.0]) / math.hypot(0.4, 1.0)  # from the camera, slightly above
            shade = 0.3 + 0.7 * np.clip(n @ light, 0.0, 1.0)
            colors = np.clip(BODY_RGB[None] * shade[:, None], 0, 255).astype(np.int32).tolist()
            for p, c in zip(pts, colors):
                cv2.fillConvexPoly(layer, p, c, cv2.LINE_8, SHIFT)
                cv2.fillConvexPoly(mask, p, 255, cv2.LINE_8, SHIFT)
        a = (mask.astype(np.float32) / 255.0 * float(opacity))[..., None]
        frames[f] = np.clip(img * (1 - a) + layer * a, 0, 255).astype(np.uint8)
        if progress is not None:
            progress(f + 1, T)
    return frames


def render_sequence(vertices, faces, root_rotvec, *, width=512, height=512, azimuth=0.0,
                    elevation=10.0, fov=35.0, follow=True, floor=True, progress=None, front_dir=None):
    """Render (T, V, 3) y-up vertices to a (T, H, W, 3) uint8 RGB array.

    The camera faces the person's initial facing direction (from the first root rotation),
    or sits in direction ``front_dir`` (world vector from the body) when given, rotated by
    ``azimuth`` degrees around the vertical axis.
    """
    vertices = np.asarray(vertices, dtype=np.float64)
    faces = np.asarray(faces, dtype=np.int64)
    T = vertices.shape[0]
    sign = winding_sign(vertices[0], faces)

    if front_dir is not None:
        fwd = np.asarray(front_dir, dtype=np.float64)
    else:
        fwd = _rotvec_to_matrix(root_rotvec) @ np.array([0.0, 0.0, 1.0])
    az = math.atan2(fwd[0], fwd[2]) + math.radians(azimuth)
    el = math.radians(elevation)
    view_dir = np.array([math.sin(az) * math.cos(el), math.sin(el), math.cos(az) * math.cos(el)])

    vmin = vertices.reshape(-1, 3).min(0)
    vmax = vertices.reshape(-1, 3).max(0)
    floor_y = float(vmin[1])
    center = (vmin + vmax) / 2
    per_frame_center = (vertices.min(1) + vertices.max(1)) / 2  # (T, 3)
    if follow:
        extent = float(np.max(np.linalg.norm(vertices.max(1) - vertices.min(1), axis=-1)))
        extent = max(extent, 1.0)
    else:
        extent = max(float(np.linalg.norm(vmax - vmin)), 1.0)

    half_fov = math.radians(fov) / 2
    dist = (extent / 2) / math.tan(half_fov) * 1.1
    focal = 0.5 * min(width, height) / math.tan(half_fov)
    cx, cy = width / 2.0, height / 2.0
    light = view_dir + np.array([0.0, 0.6, 0.0])
    light /= np.linalg.norm(light)

    frames = np.empty((T, height, width, 3), dtype=np.uint8)
    s = float(1 << SHIFT)
    for t in range(T):
        target = per_frame_center[t].copy() if follow else center.copy()
        target[1] = center[1]
        eye = target + dist * view_dir
        R = _look_at(eye, target)

        img = np.empty((height, width, 3), dtype=np.uint8)
        img[:] = BG_RGB
        if floor:
            _draw_floor(img, R, eye, focal, cx, cy, (target[0], target[2]), floor_y, extent)

        v = vertices[t]
        tri = v[faces]  # (F, 3, 3)
        normals = sign * np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        centroids = tri.mean(1)
        facing = np.einsum("ij,ij->i", normals, eye - centroids) > 0

        pc = (v - eye) @ R.T  # camera space
        z = pc[:, 2]
        visible = facing & (z[faces] > NEAR).all(1)
        idx = np.nonzero(visible)[0]
        if idx.size:
            order = idx[np.argsort(-z[faces[idx]].mean(1))]  # far -> near
            uv = np.empty((v.shape[0], 2))
            uv[:, 0] = focal * pc[:, 0] / np.maximum(z, NEAR) + cx
            uv[:, 1] = focal * pc[:, 1] / np.maximum(z, NEAR) + cy
            pts = np.round(uv[faces[order]] * s).astype(np.int32)  # (F, 3, 2)
            n = normals[order]
            n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
            shade = 0.3 + 0.7 * np.clip(n @ light, 0.0, 1.0)
            colors = np.clip(BODY_RGB[None] * shade[:, None], 0, 255).astype(np.int32).tolist()
            for p, c in zip(pts, colors):
                cv2.fillConvexPoly(img, p, c, cv2.LINE_8, SHIFT)
        frames[t] = img
        if progress is not None:
            progress(t + 1, T)
    return frames

"""Animated, skinned glTF (.glb) export of FlowHMR SMPL-H motion (numpy only, no FBX SDK).

The SMPL-H model in FlowHMR uses plain linear blend skinning (no pose blend shapes), so a
glTF skin with the 52 SMPL-H joints reproduces the reconstructed mesh exactly, up to the
4-influences-per-vertex limit that glTF viewers (three.js, ComfyUI's 3D preview) support.
"""
import json
import math
import struct

import numpy as np

SMPLH_JOINT_NAMES = [
    "pelvis", "left_hip", "right_hip", "spine1", "left_knee", "right_knee", "spine2",
    "left_ankle", "right_ankle", "spine3", "left_foot", "right_foot", "neck", "left_collar",
    "right_collar", "head", "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist",
    "left_index1", "left_index2", "left_index3", "left_middle1", "left_middle2", "left_middle3",
    "left_pinky1", "left_pinky2", "left_pinky3", "left_ring1", "left_ring2", "left_ring3",
    "left_thumb1", "left_thumb2", "left_thumb3",
    "right_index1", "right_index2", "right_index3", "right_middle1", "right_middle2", "right_middle3",
    "right_pinky1", "right_pinky2", "right_pinky3", "right_ring1", "right_ring2", "right_ring3",
    "right_thumb1", "right_thumb2", "right_thumb3",
]

BODY_COLOR = [0.67, 0.75, 0.92, 1.0]

# glTF constants
_FLOAT, _USHORT, _UINT, _UBYTE = 5126, 5123, 5125, 5121
_ARRAY_BUFFER, _ELEMENT_ARRAY_BUFFER = 34962, 34963


def load_rig(smplh_path, betas):
    """Shaped rest mesh + skeleton of the SMPL-H model for the given shape parameters."""
    m = np.load(smplh_path, allow_pickle=True)
    shapedirs = np.asarray(m["shapedirs"], dtype=np.float64)
    betas = np.asarray(betas, dtype=np.float64).reshape(-1)
    nb = min(shapedirs.shape[-1], betas.shape[0])
    verts = np.asarray(m["v_template"], dtype=np.float64) + shapedirs[..., :nb] @ betas[:nb]
    joints = np.asarray(m["J_regressor"], dtype=np.float64) @ verts
    parents = np.asarray(m["kintree_table"], dtype=np.int64)[0].copy()
    parents[0] = -1
    parents[parents > len(parents)] = -1
    return {
        "verts": verts,
        "joints": joints,
        "parents": parents,
        "faces": np.asarray(m["f"], dtype=np.int64),
        "weights": np.asarray(m["weights"], dtype=np.float64),
    }


def axis_angle_to_quat(rv):
    """(..., 3) axis-angle -> (..., 4) quaternions in glTF order (x, y, z, w)."""
    rv = np.asarray(rv, dtype=np.float64)
    theta = np.linalg.norm(rv, axis=-1, keepdims=True)
    half = 0.5 * theta
    small = theta < 1e-8
    k = np.where(small, 0.5 - theta ** 2 / 48.0, np.sin(half) / np.where(small, 1.0, theta))
    return np.concatenate([rv * k, np.cos(half)], axis=-1)


def _continuous(q):
    """Flip quaternion signs over time so neighbouring keys interpolate the short way."""
    q = q.copy()
    for t in range(1, q.shape[0]):
        flip = np.sum(q[t] * q[t - 1], axis=-1) < 0
        q[t, flip] *= -1
    return q


def _top_k_weights(weights, k=4):
    idx = np.argsort(-weights, axis=1)[:, :k]
    w = np.take_along_axis(weights, idx, axis=1)
    w = w / np.maximum(w.sum(axis=1, keepdims=True), 1e-12)
    w[w < 1e-6] = 0.0
    w = w / w.sum(axis=1, keepdims=True)
    idx[w == 0] = 0
    return idx, w


def _vertex_normals(verts, faces):
    fn = np.cross(verts[faces[:, 1]] - verts[faces[:, 0]], verts[faces[:, 2]] - verts[faces[:, 0]])
    n = np.zeros_like(verts)
    for i in range(3):
        np.add.at(n, faces[:, i], fn)
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)


def _outward_faces(verts, faces):
    """glTF front faces are counter-clockwise; flip the winding if the model is inside-out."""
    v0, v1, v2 = verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]
    c = verts.mean(axis=0)
    vol = np.einsum("ij,ij->i", v0 - c, np.cross(v1 - c, v2 - c)).sum()
    return faces if vol >= 0 else faces[:, [0, 2, 1]]


class _Buffer:
    def __init__(self):
        self.data = bytearray()
        self.views, self.accessors = [], []

    def add(self, array, component, type_, target=None, minmax=False):
        array = np.ascontiguousarray(array)
        while len(self.data) % 4:
            self.data.append(0)
        view = {"buffer": 0, "byteOffset": len(self.data), "byteLength": array.nbytes}
        if target:
            view["target"] = target
        self.data += array.tobytes()
        self.views.append(view)
        acc = {"bufferView": len(self.views) - 1, "componentType": component,
               "count": int(array.shape[0]), "type": type_}
        if minmax:
            flat = array.reshape(array.shape[0], -1)
            acc["min"] = [float(x) for x in flat.min(axis=0)]
            acc["max"] = [float(x) for x in flat.max(axis=0)]
        self.accessors.append(acc)
        return len(self.accessors) - 1


def build_glb(poses, trans, fps, rig, offset=(0.0, 0.0, 0.0), name="FlowHMR", camera=None):
    """Animated skinned GLB bytes.

    poses (T, 52, 3) axis-angle, trans (T, 3) in metres, Y-up (FlowHMR's world frame, which
    is also glTF's). `offset` is added to the root translation (e.g. to put feet on y=0).
    camera: optional {"position": (T, 3), "rotation": (T, 3, 3) glTF camera-to-world, "yfov": rad,
    "aspect": w/h} -> a "source_camera" node (animated when it moves).
    """
    poses = np.asarray(poses, dtype=np.float64)
    trans = np.asarray(trans, dtype=np.float64) + np.asarray(offset, dtype=np.float64)
    T, J = poses.shape[0], poses.shape[1]
    joints, parents = rig["joints"][:J], rig["parents"][:J]
    verts, faces = rig["verts"], _outward_faces(rig["verts"], rig["faces"])

    quats = _continuous(axis_angle_to_quat(poses)).astype(np.float32)          # (T, J, 4)
    root_t = (joints[0] + trans).astype(np.float32)                           # (T, 3)
    local_t = joints - np.where(parents[:, None] >= 0, joints[np.maximum(parents, 0)], 0.0)

    buf = _Buffer()
    pos_acc = buf.add(verts.astype(np.float32), _FLOAT, "VEC3", _ARRAY_BUFFER, minmax=True)
    nrm_acc = buf.add(_vertex_normals(verts, faces).astype(np.float32), _FLOAT, "VEC3", _ARRAY_BUFFER)
    jidx, jw = _top_k_weights(rig["weights"][:, :J])
    jnt_acc = buf.add(jidx.astype(np.uint8 if J < 256 else np.uint16), _UBYTE if J < 256 else _USHORT,
                      "VEC4", _ARRAY_BUFFER)
    wgt_acc = buf.add(jw.astype(np.float32), _FLOAT, "VEC4", _ARRAY_BUFFER)
    idx_acc = buf.add(faces.reshape(-1).astype(np.uint32 if len(verts) > 65535 else np.uint16),
                      _UINT if len(verts) > 65535 else _USHORT, "SCALAR", _ELEMENT_ARRAY_BUFFER)

    ibm = np.tile(np.eye(4, dtype=np.float32), (J, 1, 1))
    ibm[:, :3, 3] = -joints
    # glTF matrices are column-major.
    ibm_acc = buf.add(ibm.transpose(0, 2, 1).reshape(J, 16), _FLOAT, "MAT4")

    names = SMPLH_JOINT_NAMES if J == len(SMPLH_JOINT_NAMES) else [f"joint_{i}" for i in range(J)]
    nodes = []
    for j in range(J):
        node = {"name": names[j], "rotation": [float(x) for x in quats[0, j]],
                "translation": [float(x) for x in (root_t[0] if j == 0 else local_t[j])]}
        children = [int(c) for c in np.nonzero(parents == j)[0]]
        if children:
            node["children"] = children
        nodes.append(node)
    mesh_node = len(nodes)
    nodes.append({"name": f"{name}_body", "mesh": 0, "skin": 0})
    root_node = len(nodes)
    nodes.append({"name": name, "children": [0, mesh_node]})

    times = (np.arange(T, dtype=np.float32) / float(fps)).astype(np.float32)
    time_acc = buf.add(times, _FLOAT, "SCALAR", minmax=True)
    samplers = [{"input": time_acc, "output": buf.add(root_t, _FLOAT, "VEC3"), "interpolation": "LINEAR"}]
    channels = [{"sampler": 0, "target": {"node": 0, "path": "translation"}}]
    for j in range(J):
        samplers.append({"input": time_acc, "output": buf.add(quats[:, j], _FLOAT, "VEC4"),
                         "interpolation": "LINEAR"})
        channels.append({"sampler": len(samplers) - 1, "target": {"node": j, "path": "rotation"}})

    scene_nodes = [root_node]
    cameras = []
    if camera is not None:
        from scipy.spatial.transform import Rotation

        cpos = np.asarray(camera["position"], dtype=np.float32).reshape(-1, 3)
        cquat = _continuous(Rotation.from_matrix(np.asarray(camera["rotation"]).reshape(-1, 3, 3)).as_quat()[:, None])[:, 0]
        cquat = cquat.astype(np.float32)
        cameras.append({"name": "source_camera", "type": "perspective", "perspective": {
            "yfov": float(camera["yfov"]), "aspectRatio": float(camera["aspect"]), "znear": 0.01, "zfar": 1000.0}})
        cam_node = len(nodes)
        nodes.append({"name": "source_camera", "camera": 0, "translation": [float(x) for x in cpos[0]],
                      "rotation": [float(x) for x in cquat[0]]})
        scene_nodes.append(cam_node)
        if len(cpos) == T and (np.ptp(cpos, axis=0).max() > 1e-5 or np.ptp(cquat, axis=0).max() > 1e-6):
            for path, data in (("translation", cpos), ("rotation", cquat)):
                samplers.append({"input": time_acc, "output": buf.add(data, _FLOAT, "VEC3" if path == "translation"
                                                                       else "VEC4"), "interpolation": "LINEAR"})
                channels.append({"sampler": len(samplers) - 1, "target": {"node": cam_node, "path": path}})

    gltf = {
        "asset": {"version": "2.0", "generator": "ComfyUI-FlowHMR",
                  "extras": {"fps": float(fps), "frames": int(T), "body_model": "SMPL-H neutral"}},
        "scene": 0,
        "scenes": [{"name": name, "nodes": scene_nodes}],
        "nodes": nodes,
        "meshes": [{"name": f"{name}_body", "primitives": [{
            "attributes": {"POSITION": pos_acc, "NORMAL": nrm_acc, "JOINTS_0": jnt_acc, "WEIGHTS_0": wgt_acc},
            "indices": idx_acc, "material": 0, "mode": 4}]}],
        "materials": [{"name": "body", "pbrMetallicRoughness": {
            "baseColorFactor": BODY_COLOR, "metallicFactor": 0.0, "roughnessFactor": 0.8}}],
        "skins": [{"name": f"{name}_skeleton", "joints": list(range(J)), "skeleton": 0,
                   "inverseBindMatrices": ibm_acc}],
        "animations": [{"name": f"{name}_motion", "samplers": samplers, "channels": channels}],
        "accessors": buf.accessors,
        "bufferViews": buf.views,
        "buffers": [{"byteLength": len(buf.data)}],
    }
    if cameras:
        gltf["cameras"] = cameras
    return _pack_glb(gltf, bytes(buf.data))


def _pack_glb(gltf, binary):
    js = json.dumps(gltf, separators=(",", ":")).encode("utf-8")
    js += b" " * (-len(js) % 4)
    binary += b"\x00" * (-len(binary) % 4)
    total = 12 + 8 + len(js) + 8 + len(binary)
    return (struct.pack("<III", 0x46546C67, 2, total)
            + struct.pack("<II", len(js), 0x4E4F534A) + js
            + struct.pack("<II", len(binary), 0x004E4942) + binary)


def skin_numpy(rig, poses, trans, offset=(0.0, 0.0, 0.0), top4=True):
    """Reference LBS of the glTF rig (for tests): (T, V, 3) world vertices."""
    from scipy.spatial.transform import Rotation

    J = poses.shape[1]
    joints, parents = rig["joints"][:J], rig["parents"][:J]
    if top4:
        idx, w = _top_k_weights(rig["weights"][:, :J])
        W = np.zeros((len(rig["verts"]), J))
        for k in range(idx.shape[1]):  # padded slots repeat joint 0 with weight 0: accumulate
            np.add.at(W, (np.arange(len(W)), idx[:, k]), w[:, k])
    else:
        W = rig["weights"][:, :J]
    out = []
    for t in range(poses.shape[0]):
        R = Rotation.from_rotvec(poses[t]).as_matrix()
        G = np.zeros((J, 4, 4))
        for j in range(J):
            L = np.eye(4)
            L[:3, :3] = R[j]
            L[:3, 3] = joints[j] + trans[t] + offset if j == 0 else joints[j] - joints[parents[j]]
            G[j] = L if j == 0 else G[parents[j]] @ L
        A = G.copy()
        A[:, :3, 3] -= np.einsum("jab,jb->ja", G[:, :3, :3], joints)
        M = np.einsum("vj,jab->vab", W, A)
        out.append(np.einsum("vab,vb->va", M[:, :3, :3], rig["verts"]) + M[:, :3, 3])
    return np.stack(out)


def floor_offset(vertices):
    """Y offset that puts the lowest point of the whole sequence on y = 0."""
    return -float(np.min(vertices[..., 1])) if math.isfinite(float(np.min(vertices[..., 1]))) else 0.0

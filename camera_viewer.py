"""Execution-scoped browser camera controls for the FlowHMR renderer."""
import asyncio
from concurrent.futures import Future
import math
import queue
import struct
import json
import uuid

from aiohttp import web
import numpy as np
import torch

import comfy.model_management as mm
import comfy.utils
from comfy_api.latest import io
from server import PromptServer

from .render import render_sequence, _rotvec_to_matrix


_sessions = {}  # Only small command queues; geometry stays in the executing node.
_camera_fields = ("azimuth", "elevation", "zoom", "pan_x", "pan_y")
_limits = ((-180, 180), (-89, 89), (0.1, 10), (-5, 5), (-5, 5))


@PromptServer.instance.routes.get("/flowhmr/camera/sessions")
async def camera_sessions(request):
    return web.json_response([s["info"] for s in _sessions.values()])


@PromptServer.instance.routes.post("/flowhmr/camera/{token}")
async def camera_command(request):
    session = _sessions.get(request.match_info["token"])
    if session is None:
        raise web.HTTPGone(text="Camera session has ended.")
    data = await request.json()
    if not isinstance(data, dict):
        raise web.HTTPBadRequest(text="Expected a camera command object.")
    action = data.get("action")
    if action not in ("geometry", "apply", "cancel"):
        raise web.HTTPBadRequest(text="Unknown camera action.")
    camera = {}
    if action != "cancel":
        for key, (low, high) in zip(_camera_fields, _limits):
            value = data.get(key)
            if isinstance(value, bool) or not isinstance(value, (float, int)) or not math.isfinite(value) or not low <= value <= high:
                raise web.HTTPBadRequest(text=f"Invalid camera value: {key}")
            camera[key] = float(value)
    frame = data.get("frame", 0)
    if not isinstance(frame, int) or not 0 <= frame < session["info"]["frames"]:
        raise web.HTTPBadRequest(text="Invalid preview frame.")
    future = Future()
    try:
        session["commands"].put_nowait((action, camera, frame, future))
    except queue.Full:
        raise web.HTTPConflict(text="A camera request is already pending.")
    result = await asyncio.wrap_future(future)
    if action == "geometry":
        return web.Response(body=result, content_type="application/octet-stream", headers={"Cache-Control": "no-store"})
    return web.json_response({"ok": True})


def _run_camera_session(node_id, vertices, faces, motion, width, height,
                        pause_for_camera, camera, options, initial_frame=0):
    """Orchestrates interactive camera session with the browser frontend."""
    token = uuid.uuid4().hex
    selected_camera = dict(camera)
    selected_frame = int(initial_frame)
    if pause_for_camera:
        commands = queue.Queue(maxsize=1)
        info = {
            "token": token,
            "node_id": str(node_id),
            "frames": len(vertices),
            "width": width,
            "height": height,
            "fps": float(motion.get("fps", 30)),
            "frame": selected_frame,
            **selected_camera,
        }
        _sessions[token] = {"commands": commands, "info": info}
        try:
            PromptServer.instance.send_sync("flowhmr-camera-open", info)
            while True:
                mm.throw_exception_if_processing_interrupted()
                try:
                    action, selected, frame, future = commands.get(timeout=0.1)
                except queue.Empty:
                    continue
                if future.cancelled():
                    continue
                try:
                    if action == "geometry":
                        bounds_min = vertices.reshape(-1, 3).min(0)
                        bounds_max = vertices.reshape(-1, 3).max(0)
                        frame_min, frame_max = vertices.min(1), vertices.max(1)
                        extent = (float(np.max(np.linalg.norm(frame_max - frame_min, axis=-1))) if options.get("follow", True)
                                  else float(np.linalg.norm(bounds_max - bounds_min)))
                        forward = options.get("front_dir")
                        if forward is None:
                            forward = _rotvec_to_matrix(motion["poses"][0, 0]) @ np.array([0., 0., 1.])
                        metadata = json.dumps({
                            "vertex_count": vertices.shape[1],
                            "index_count": faces.size,
                            "center": ((bounds_min + bounds_max) / 2).tolist(),
                            "centers": ((frame_min + frame_max) / 2).tolist(),
                            "floor_y": float(bounds_min[1]),
                            "extent": max(extent, 1.0),
                            "base_azimuth": math.atan2(forward[0], forward[2]),
                            "follow": options.get("follow", True),
                            "floor": options.get("floor", True),
                        }).encode()
                        # Pad the JSON header so typed-array offsets stay aligned to four bytes.
                        metadata += b" " * (-len(metadata) % 4)
                        payload = (struct.pack("<I", len(metadata)) + metadata +
                                   np.asarray(faces, dtype="<u4").tobytes() +
                                   np.asarray(vertices, dtype="<f4").tobytes())
                        if not future.done():
                            future.set_result(payload)
                        del payload
                    else:
                        if not future.done():
                            future.set_result(None)
                        if action == "cancel":
                            raise mm.InterruptProcessingException()
                        selected_camera = selected
                        selected_frame = int(frame)
                        break
                except Exception as exc:
                    if not future.done():
                        future.set_exception(exc)
                    raise
                future = None
        finally:
            _sessions.pop(token, None)
            while not commands.empty():
                _, _, _, pending = commands.get_nowait()
                if not pending.done():
                    pending.set_exception(web.HTTPGone(text="Camera session has ended."))
            PromptServer.instance.send_sync("flowhmr-camera-close", {"token": token})
    return selected_camera, selected_frame


class FlowHMRCameraViewer(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="FlowHMRCameraViewer", display_name="FlowHMR Interactive Camera",
            category="FlowHMR", description="Waits for browser camera framing, then renders the motion batch. Open this node and click Apply camera & continue.",
            inputs=[
                io.Custom("FLOWHMR_MOTION").Input("motion"),
                io.Int.Input("width", default=480, min=64, max=4096, step=8),
                io.Int.Input("height", default=864, min=64, max=4096, step=8),
                io.Boolean.Input("pause_for_camera", default=True),
                io.Float.Input("azimuth", default=0, min=-180, max=180, step=1),
                io.Float.Input("elevation", default=10, min=-89, max=89, step=1),
                io.Float.Input("zoom", default=1, min=0.1, max=10, step=0.05),
                io.Float.Input("pan_x", default=0, min=-5, max=5, step=0.01),
                io.Float.Input("pan_y", default=0, min=-5, max=5, step=0.01),
                io.Boolean.Input("follow_root", default=True),
                io.Boolean.Input("draw_floor", default=True),
                io.Combo.Input("view_reference", options=["auto", "person front", "source camera"], default="auto"),
            ], outputs=[io.Image.Output(display_name="images"), io.Float.Output(display_name="fps")],
            hidden=[io.Hidden.unique_id],
        )

    @classmethod
    def fingerprint_inputs(cls, pause_for_camera=True, **kwargs):
        return float("nan") if pause_for_camera else None

    @classmethod
    def execute(cls, motion, width, height, pause_for_camera, azimuth, elevation, zoom, pan_x, pan_y, follow_root, draw_floor, view_reference="auto"):
        from .nodes import motion_vertices

        vertices, faces = motion_vertices(motion, mm.get_torch_device())
        camera = dict(zip(_camera_fields, (azimuth, elevation, zoom, pan_x, pan_y)))
        options = {"follow": follow_root, "floor": draw_floor}
        source_camera = motion.get("camera")
        if view_reference == "source camera" and source_camera is None:
            raise ValueError("view_reference 'source camera' needs a motion from FlowHMR Align Camera.")
        if source_camera is not None and view_reference != "person front":
            center = -source_camera["R"][0].T @ source_camera["t"][0]
            front_dir = center - vertices[0].mean(0)
            front_dir[1] = 0
            if np.linalg.norm(front_dir) >= 1e-6:
                options["front_dir"] = front_dir

        node_id = getattr(cls.hidden, "unique_id", None) or uuid.uuid4().hex
        camera, selected_frame = _run_camera_session(
            node_id, vertices, faces, motion, width, height,
            pause_for_camera, camera, options, initial_frame=0
        )

        pbar = comfy.utils.ProgressBar(len(vertices))
        frames = render_sequence(
            vertices, faces, motion["poses"][0, 0], width=width, height=height,
            **options, **camera, progress=lambda i, n: (mm.throw_exception_if_processing_interrupted(), pbar.update_absolute(i, n))
        )
        return io.NodeOutput(torch.from_numpy(frames).float() / 255.0, float(motion.get("fps", 30)))


class FlowHMRInteractivePoseCamera(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="FlowHMRInteractivePoseCamera",
            display_name="FlowHMR Interactive Pose & Camera",
            category="FlowHMR",
            description="Interactive 3D camera and pose picker. Scrub to find your custom pose, frame the camera (full body, upper body, portrait), and click Apply to output the posed motion with camera framing for Character Sheet rendering.",
            inputs=[
                io.Custom("FLOWHMR_MOTION").Input("motion"),
                io.Int.Input("width", default=512, min=64, max=4096, step=8),
                io.Int.Input("height", default=512, min=64, max=4096, step=8),
                io.Boolean.Input("pause_for_camera", default=True),
                io.Combo.Input("pose_mode", options=["selected pose (single frame)", "all frames (full motion)"], default="selected pose (single frame)"),
                io.Int.Input("selected_frame", default=0, min=0, max=100000),
                io.Float.Input("azimuth", default=0, min=-180, max=180, step=1),
                io.Float.Input("elevation", default=0, min=-89, max=89, step=1),
                io.Float.Input("zoom", default=1.0, min=0.1, max=10, step=0.05),
                io.Float.Input("pan_x", default=0.0, min=-5, max=5, step=0.01),
                io.Float.Input("pan_y", default=0.0, min=-5, max=5, step=0.01),
                io.Boolean.Input("follow_root", default=True),
                io.Boolean.Input("draw_floor", default=True),
                io.Combo.Input("view_reference", options=["auto", "person front", "source camera"], default="auto"),
            ],
            outputs=[
                io.Custom("FLOWHMR_MOTION").Output(display_name="motion"),
                io.Image.Output(display_name="images"),
                io.Float.Output(display_name="fps"),
                io.Int.Output(display_name="selected_frame"),
            ],
            hidden=[io.Hidden.unique_id],
        )

    @classmethod
    def fingerprint_inputs(cls, pause_for_camera=True, **kwargs):
        return float("nan") if pause_for_camera else None

    @classmethod
    def execute(cls, motion, width, height, pause_for_camera, pose_mode, selected_frame,
                azimuth, elevation, zoom, pan_x, pan_y, follow_root, draw_floor, view_reference="auto"):
        from .nodes import motion_vertices

        vertices, faces = motion_vertices(motion, mm.get_torch_device())
        T = len(vertices)
        camera = dict(zip(_camera_fields, (azimuth, elevation, zoom, pan_x, pan_y)))
        options = {"follow": follow_root, "floor": draw_floor}
        source_camera = motion.get("camera")
        if view_reference == "source camera" and source_camera is None:
            raise ValueError("view_reference 'source camera' needs a motion from FlowHMR Align Camera.")
        if source_camera is not None and view_reference != "person front":
            center = -source_camera["R"][0].T @ source_camera["t"][0]
            front_dir = center - vertices[0].mean(0)
            front_dir[1] = 0
            if np.linalg.norm(front_dir) >= 1e-6:
                options["front_dir"] = front_dir

        init_frame = min(max(0, int(selected_frame)), T - 1)
        node_id = getattr(cls.hidden, "unique_id", None) or uuid.uuid4().hex
        camera, chosen_frame = _run_camera_session(
            node_id, vertices, faces, motion, width, height,
            pause_for_camera, camera, options, initial_frame=init_frame
        )

        framing = {
            "azimuth": float(camera["azimuth"]),
            "elevation": float(camera["elevation"]),
            "zoom": float(camera["zoom"]),
            "pan_x": float(camera["pan_x"]),
            "pan_y": float(camera["pan_y"]),
            "frame": int(chosen_frame),
        }

        if pose_mode == "selected pose (single frame)":
            idx = min(max(0, int(chosen_frame)), T - 1)
            out_motion = {
                "poses": motion["poses"][idx:idx + 1].copy(),
                "betas": motion["betas"].copy(),
                "trans": motion["trans"][idx:idx + 1].copy(),
                "fps": float(motion.get("fps", 30.0)),
                "num_frames": 1,
                "source": motion.get("source", ""),
                "source_info": dict(motion.get("source_info", {})),
                "camera": motion.get("camera"),
                "framing": framing,
            }
            render_verts = vertices[idx:idx + 1]
            render_root_rot = motion["poses"][idx, 0]
        else:
            out_motion = {
                **motion,
                "framing": framing,
            }
            render_verts = vertices
            render_root_rot = motion["poses"][0, 0]

        pbar = comfy.utils.ProgressBar(len(render_verts))
        frames = render_sequence(
            render_verts, faces, render_root_rot, width=width, height=height,
            **options, **camera,
            progress=lambda i, n: (mm.throw_exception_if_processing_interrupted(), pbar.update_absolute(i, n))
        )
        return io.NodeOutput(
            out_motion,
            torch.from_numpy(frames).float() / 255.0,
            float(motion.get("fps", 30.0)),
            int(chosen_frame),
        )

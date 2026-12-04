"""Ollama prompt helper for FlowHMR motion -> MiniMax H3 reference video."""
import base64
import asyncio
import io
import json
import time
import urllib.error
import urllib.request

import numpy as np
import torch
from PIL import Image
from aiohttp import web
from server import PromptServer
import comfy.model_management as mm

from .nodes import MOTION_TYPE


_MODEL_CACHE = {}
_MODEL_CACHE_SECONDS = 10
_NO_MODELS = "No Ollama models — start Ollama and click Refresh models"


def _list_models(base_url="http://127.0.0.1:11434", force=False):
    base_url = base_url.strip().rstrip("/")
    cached = _MODEL_CACHE.get(base_url)
    if not force and cached and time.monotonic() - cached[0] < _MODEL_CACHE_SECONDS:
        return cached[1]
    url = base_url + "/api/tags"
    request = urllib.request.Request(url, headers={"Accept": "application/json"})
    with urllib.request.urlopen(request, timeout=5) as response:
        models = json.loads(response.read().decode("utf-8")).get("models", [])
    names = sorted({m["name"] for m in models if isinstance(m, dict) and m.get("name")})
    _MODEL_CACHE[base_url] = (time.monotonic(), names)
    return names


def _model_choices():
    try:
        names = _list_models()
    except (OSError, ValueError, urllib.error.URLError):
        names = []
    return names or [_NO_MODELS]


@PromptServer.instance.routes.get("/flowhmr/ollama/models")
async def flowhmr_ollama_models(request):
    base_url = request.query.get("base_url", "http://127.0.0.1:11434")
    try:
        names = await asyncio.to_thread(_list_models, base_url, True)
        return web.json_response({"models": names})
    except Exception as exc:
        return web.json_response({"error": f"Could not list Ollama models: {exc}"}, status=502)


@PromptServer.instance.routes.post("/flowhmr/ollama/unload")
async def flowhmr_ollama_unload(request):
    try:
        payload = await request.json()
        base_url = str(payload.get("base_url", "http://127.0.0.1:11434")).rstrip("/")
        model = str(payload.get("model", ""))
        if not model or model == _NO_MODELS:
            raise ValueError("Select an installed model first.")
        body = json.dumps({"model": model, "keep_alive": 0}).encode("utf-8")
        req = urllib.request.Request(base_url + "/api/generate", data=body,
                                     headers={"Content-Type": "application/json"}, method="POST")
        await asyncio.to_thread(lambda: urllib.request.urlopen(req, timeout=30).read())
        return web.json_response({"model": model})
    except Exception as exc:
        return web.json_response({"error": f"Could not unload Ollama model: {exc}"}, status=502)


def _image_b64(image):
    array = image.detach().float().cpu().numpy()
    array = np.clip(array * 255.0, 0, 255).astype(np.uint8)
    if array.ndim == 3 and array.shape[-1] == 1:
        array = array[:, :, 0]
    output = io.BytesIO()
    Image.fromarray(array).convert("RGB").save(output, format="JPEG", quality=88)
    return base64.b64encode(output.getvalue()).decode("ascii")


def _motion_summary(motion, samples):
    frames = max(1, int(motion.get("num_frames", len(motion.get("trans", [])) or 1)))
    fps = float(motion.get("fps", 30.0))
    indices = sorted(set(int(round(i * (frames - 1) / max(samples - 1, 1))) for i in range(min(samples, frames))))
    trans = np.asarray(motion.get("trans", []), dtype=np.float64)
    sampled = []
    if trans.ndim == 2 and trans.shape[1] >= 3:
        for i in indices:
            sampled.append({"frame": i, "time_s": round(i / fps, 3), "root_translation": [round(float(v), 4) for v in trans[i, :3]]})
    return {"frames": frames, "fps": fps, "duration_seconds": round(frames / fps, 3), "sampled_root_translation": sampled}


class FlowHMRMiniMaxH3OllamaPrompt:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "reference_image": ("IMAGE",),
            "flowhmr_motion": (MOTION_TYPE,),
            "motion_reference_frames": ("IMAGE",),
            "additional_prompt": ("STRING", {"multiline": True, "default": ""}),
            "ollama_model": (_model_choices(),),
            "ollama_url": ("STRING", {"default": "http://127.0.0.1:11434"}),
            "device": (["GPU", "CPU"], {"default": "GPU"}),
            "context_length": ("INT", {"default": 8192, "min": 2048, "max": 32768, "step": 1024}),
            "unload_after": ("BOOLEAN", {"default": True, "tooltip": "Unload Ollama after generating the prompt."}),
            "refresh_models": ("INT", {"default": 0, "min": 0, "max": 2147483647,
                                          "tooltip": "Updated by the Refresh models button."}),
            "sample_frames": ("INT", {"default": 6, "min": 2, "max": 8}),
            "timeout_seconds": ("INT", {"default": 180, "min": 10, "max": 900}),
        }}

    RETURN_TYPES = ("IMAGE", "IMAGE", "STRING", "STRING")
    RETURN_NAMES = ("reference_image", "motion_reference_frames", "prompt", "report")
    FUNCTION = "build_prompt"
    CATEGORY = "FlowHMR/MiniMax H3"
    DESCRIPTION = ("Choose an installed Ollama vision model from the refreshed selector. Uses it to write a "
                   "MiniMax H3 prompt from a character image and FlowHMR-rendered motion, passing both visual "
                   "references through unchanged.")

    def build_prompt(self, reference_image, flowhmr_motion, motion_reference_frames, additional_prompt,
                     ollama_model, ollama_url, device, context_length, unload_after, refresh_models,
                     sample_frames, timeout_seconds):
        if reference_image.ndim != 4 or reference_image.shape[0] < 1:
            raise ValueError("reference_image must contain at least one IMAGE frame.")
        if motion_reference_frames.ndim != 4 or motion_reference_frames.shape[0] < 1:
            raise ValueError("motion_reference_frames must contain the rendered FlowHMR motion sequence.")

        count = int(motion_reference_frames.shape[0])
        indices = sorted(set(int(round(i * (count - 1) / max(sample_frames - 1, 1)))
                             for i in range(min(sample_frames, count))))
        images = [_image_b64(reference_image[0])]
        images.extend(_image_b64(motion_reference_frames[i]) for i in indices)
        summary = _motion_summary(flowhmr_motion, len(indices))
        system = (
            "You write concise prompts for MiniMax H3 reference-to-video. "
            "Return only the finished prompt as plain text in one paragraph of at most 180 words. "
            "There is one identity reference image followed by sampled frames from a FlowHMR-rendered motion video. "
            "The rendered video is the authority for the full-body pose at every moment, movement, facing direction, "
            "screen position, trajectory, framing, camera viewpoint, timing, and sequence. Preserve these exactly. "
            "Do not add, remove, reposition, re-pose, or change the action of the person. The still image supplies "
            "identity and appearance only; never use its pose, crop, or background to change the video. Additional user "
            "instructions may shape appearance, environment, lighting, and style only where they do not conflict with "
            "the motion reference. Refer to the references as <Picture 1> and <Video 1>. Do not invent dialogue, cuts, "
            "camera moves, extra people, or actions. Keep full body and source framing visible."
        )
        user = (
            "Write one MiniMax H3 prompt that directs <Picture 1> to take the identity/appearance of the person in "
            "<Video 1> while preserving its exact motion, pose sequence, position, trajectory, orientation, timing, "
            "and camera framing. Clearly assign the still and video reference roles.\n\n"
            f"FlowHMR motion metadata: {json.dumps(summary, ensure_ascii=False)}\n\n"
            f"Additional style/scene request: {additional_prompt.strip() or '(none)'}"
        )
        try:
            installed = _list_models(ollama_url, True)
        except Exception as exc:
            raise RuntimeError(f"Could not connect to Ollama at {ollama_url}: {exc}") from exc
        if ollama_model not in installed:
            raise ValueError(f"Model '{ollama_model}' is not installed at {ollama_url}. Click Refresh models.")

        body = json.dumps({
            "model": ollama_model.strip(),
            "stream": False,
            # Thinking-capable models can otherwise spend their token budget in `thinking`
            # and return an empty `message.content`, which is the field carrying the prompt.
            "think": False,
            "keep_alive": 0 if unload_after else "5m",
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user, "images": images},
            ],
            "options": {"temperature": 0.1, "num_predict": 1200, "num_ctx": int(context_length),
                        **({"num_gpu": 0} if device == "CPU" else {})},
        }).encode("utf-8")
        url = ollama_url.strip().rstrip("/") + "/api/chat"
        request = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"}, method="POST")
        try:
            if device == "GPU":
                mm.unload_all_models()
                mm.soft_empty_cache()
            with urllib.request.urlopen(request, timeout=int(timeout_seconds)) as response:
                result = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            details = exc.read().decode("utf-8", "replace")[:1200]
            raise RuntimeError(f"Ollama returned HTTP {exc.code}: {details}") from exc
        except (urllib.error.URLError, TimeoutError) as exc:
            raise RuntimeError(f"Could not reach Ollama at {url}: {exc}") from exc

        message = result.get("message") or {}
        content = str(message.get("content") or "").strip()
        if not content:
            thinking_chars = len(message.get("thinking") or "")
            done_reason = result.get("done_reason", "unknown")
            raise RuntimeError(
                "Ollama returned an empty final answer (message.content). "
                f"The request asked think=false; Ollama reported done_reason={done_reason!r} "
                f"and {thinking_chars} thinking characters. Update Ollama if this model does not "
                "honor think=false, or select another installed vision model."
            )
        if result.get("done_reason") == "length":
            raise RuntimeError(
                f"Ollama model '{ollama_model}' reached the output token limit before finishing the H3 prompt."
            )
        # Hard constraints are appended outside model generation so a creative/style request cannot weaken them.
        final_prompt = (
            f"{content}\n\n"
            "Motion lock: <Video 1> is authoritative. Preserve the subject's exact frame-by-frame body pose, "
            "screen position, path, facing direction, timing, and the reference camera framing. Use <Picture 1> "
            "only for the subject's identity and appearance. Do not change the movement or introduce another subject."
        )
        report = (f"Ollama model: {ollama_model}\n"
                  f"Ollama server: {ollama_url.rstrip('/')} ({device}, context {context_length})\n"
                  f"Motion: {summary['frames']} frames at {summary['fps']:g} fps "
                  f"({summary['duration_seconds']:g}s); vision samples: {len(indices)} of {count}.\n"
                  f"Unload after run requested: {bool(unload_after)}. Image and motion-frame batches are passed through unchanged.")
        return (reference_image, motion_reference_frames, final_prompt, report)


NODE_CLASS_MAPPINGS = {"FlowHMRMiniMaxH3OllamaPrompt": FlowHMRMiniMaxH3OllamaPrompt}
NODE_DISPLAY_NAME_MAPPINGS = {"FlowHMRMiniMaxH3OllamaPrompt": "FlowHMR → MiniMax H3 Ollama Prompt"}

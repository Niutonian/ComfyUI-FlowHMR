import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";
import { MeshPreview } from "./mesh_preview.js";

const viewers = new Set();
const fields = ["azimuth", "elevation", "zoom", "pan_x", "pan_y"];
const limits = { azimuth: [-180, 180], elevation: [-89, 89], zoom: [0.1, 10], pan_x: [-5, 5], pan_y: [-5, 5] };
const clamp = (key, value) => Math.max(limits[key][0], Math.min(limits[key][1], value));

class CameraViewer {
    constructor(node) {
        this.node = node;
        this.session = null;
        this.camera = {};
        this.frame = 0;
        this.playing = false;
        this.element = document.createElement("div");
        this.element.addEventListener("pointerdown", e => e.stopPropagation());
        Object.assign(this.element.style, { background: "#20242a", color: "#eee", padding: "8px", boxSizing: "border-box", width: "100%", height: "100%", display: "flex", flexDirection: "column", gap: "6px" });
        this.status = document.createElement("div");
        this.status.textContent = "Queue the workflow to frame the camera here.";
        this.canvas = document.createElement("canvas");
        Object.assign(this.canvas.style, { width: "100%", flex: "1", minHeight: "180px", objectFit: "contain", touchAction: "none", background: "#ddd", cursor: "grab" });
        this.canvas.width = 400; this.canvas.height = 300;
        const hint = document.createElement("div");
        hint.textContent = "Drag: orbit · Shift/right drag: pan · Wheel: zoom to cursor · Dbl-click: center";
        hint.style.fontSize = "11px";
        this.slider = document.createElement("input");
        this.slider.type = "range"; this.slider.min = "0"; this.slider.max = "0";
        this.slider.oninput = () => { this.frame = Number(this.slider.value); this.schedule(); };

        const presets = document.createElement("div");
        Object.assign(presets.style, { display: "flex", gap: "4px", flexWrap: "wrap", alignItems: "center" });
        const presetLabel = document.createElement("span");
        presetLabel.textContent = "Framing:";
        presetLabel.style.fontSize = "11px";
        presetLabel.style.color = "#aaa";
        presetLabel.style.marginRight = "2px";
        presets.appendChild(presetLabel);

        const presetBtn = (text, z, px, py, el) => {
            const b = document.createElement("button");
            b.textContent = text;
            b.style.fontSize = "11px";
            b.style.padding = "2px 6px";
            b.onclick = () => {
                this.camera.zoom = z;
                this.camera.pan_x = px;
                this.camera.pan_y = py;
                if (typeof el === "number") this.camera.elevation = el;
                this.schedule();
            };
            presets.appendChild(b);
            return b;
        };

        this.btnFull = presetBtn("Full Body", 1.0, 0.0, 0.0, 5.0);
        this.btnUpper = presetBtn("Upper Body", 1.8, 0.0, 0.38, 0.0);
        this.btnPortrait = presetBtn("Portrait", 3.2, 0.0, 0.65, 0.0);
        this.btnReset = presetBtn("Reset", 1.0, 0.0, 0.0, 0.0);
        this.btnReset.onclick = () => { this.camera = { ...this.initial }; this.schedule(); };

        const controls = document.createElement("div");
        Object.assign(controls.style, { display: "flex", gap: "6px", flexWrap: "wrap" });
        const button = (text, action) => {
            const b = document.createElement("button"); b.textContent = text;
            b.onclick = action; controls.appendChild(b); return b;
        };
        this.play = button("Play", () => {
            this.playing = !this.playing;
            this.playStart = performance.now(); this.playFrame = this.frame;
            this.play.textContent = this.playing ? "Pause preview" : "Play";
        });
        this.apply = button("Apply camera & continue", () => this.finish("apply"));
        this.cancel = button("Cancel run", () => this.finish("cancel"));
        this.element.append(this.status, this.canvas, hint, this.slider, presets, controls);

        this.canvas.oncontextmenu = e => e.preventDefault();
        this.canvas.ondblclick = e => {
            if (!this.session) return;
            const rect = this.canvas.getBoundingClientRect();
            const mx = (e.clientX - rect.left) - rect.width / 2;
            const my = (e.clientY - rect.top) - rect.height / 2;
            this.camera.pan_x = clamp("pan_x", this.camera.pan_x + mx / (rect.width * this.camera.zoom));
            this.camera.pan_y = clamp("pan_y", this.camera.pan_y - my / (rect.height * this.camera.zoom));
            this.schedule();
        };
        this.canvas.onpointerdown = e => {
            if (!this.session) return;
            this.canvas.setPointerCapture(e.pointerId);
            this.drag = { x: e.clientX, y: e.clientY, pan: e.shiftKey || e.button === 2 };
            e.preventDefault();
        };
        this.canvas.onpointermove = e => {
            if (!this.drag || !this.session) return;
            const dx = e.clientX - this.drag.x, dy = e.clientY - this.drag.y;
            this.drag.x = e.clientX; this.drag.y = e.clientY;
            if (this.drag.pan) {
                this.camera.pan_x = clamp("pan_x", this.camera.pan_x - dx / (this.canvas.clientWidth * this.camera.zoom));
                this.camera.pan_y = clamp("pan_y", this.camera.pan_y + dy / (this.canvas.clientHeight * this.camera.zoom));
            } else {
                this.camera.azimuth = ((this.camera.azimuth + dx * 0.5 + 540) % 360) - 180;
                this.camera.elevation = clamp("elevation", this.camera.elevation + dy * 0.4);
            }
            this.schedule();
        };
        this.canvas.onpointerup = this.canvas.onpointercancel = () => { this.drag = null; };
        this.timer = setInterval(() => {
            if (!this.playing || !this.session || !this.mesh) return;
            this.frame = (this.playFrame + Math.floor((performance.now() - this.playStart) * this.session.fps / 1000)) % this.session.frames;
            this.slider.value = String(this.frame); this.schedule();
        }, 16);
        viewers.add(this);
        this.enabled(false);
    }
    enabled(value) {
        for (const el of [this.slider, this.play, this.apply, this.cancel, this.btnFull, this.btnUpper, this.btnPortrait, this.btnReset]) {
            if (el) el.disabled = !value;
        }
    }
    open(session) {
        if (session.token === this.session?.token) return;
        this.session = session;
        this.camera = Object.fromEntries(fields.map(k => [k, session[k]]));
        this.initial = { ...this.camera };
        this.slider.max = String(session.frames - 1);
        if (typeof session.frame === "number") {
            this.frame = Math.min(Math.max(0, session.frame), session.frames - 1);
        } else {
            this.frame = 0;
        }
        this.slider.value = String(this.frame);
        this.enabled(false); this.status.textContent = "Loading 3D motion into the GPU…";
        this.loadGeometry(session);
    }
    schedule() {
        if (this.drawRequest) return;
        this.drawRequest = requestAnimationFrame(() => {
            this.drawRequest = null;
            if (!this.mesh || !this.session) return;
            this.mesh.draw(this.camera, this.frame, this.session.width, this.session.height);
            this.status.textContent = `Waiting for camera · frame ${this.frame + 1}/${this.session.frames} · zoom ${this.camera.zoom.toFixed(2)}×`;
        });
    }
    async loadGeometry(session) {
        try {
            const response = await api.fetchApi(`/flowhmr/camera/${session.token}`, {
                method: "POST", headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ action: "geometry", frame: this.frame, ...this.camera }),
            });
            if (!response.ok) throw new Error(await response.text());
            const buffer = await response.arrayBuffer();
            if (this.session?.token !== session.token) return;
            this.mesh?.dispose();
            this.mesh = new MeshPreview(this.canvas, buffer);
            this.enabled(true); this.schedule();
        } catch (error) {
            if (this.session?.token === session.token) {
                this.status.textContent = error.message;
                this.cancel.disabled = false;
            }
        }
    }
    async finish(action) {
        if (!this.session) return;
        this.playing = false; this.play.textContent = "Play";
        this.enabled(false);
        try {
            const response = await api.fetchApi(`/flowhmr/camera/${this.session.token}`, {
                method: "POST", headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ action, frame: this.frame, ...this.camera }),
            });
            if (!response.ok) throw new Error(await response.text());
            if (action === "apply") {
                for (const key of fields) {
                    const widget = this.node.widgets?.find(w => w.name === key);
                    if (widget) widget.value = this.camera[key];
                }
                const frameWidget = this.node.widgets?.find(w => w.name === "selected_frame");
                if (frameWidget) frameWidget.value = this.frame;
                app.graph.setDirtyCanvas(true, true);
            }
            this.close(action === "apply" ? "Camera applied. Rendering the image batch…" : "Run cancelled.");
        } catch (error) { this.status.textContent = error.message; this.enabled(!!this.session); }
    }
    close(text = "Camera session ended.") {
        this.mesh?.dispose(); this.mesh = null;
        cancelAnimationFrame(this.drawRequest); this.drawRequest = null;
        this.session = null; this.playing = false; this.play.textContent = "Play";
        this.enabled(false); this.status.textContent = text;
    }
    destroy() {
        clearInterval(this.timer); viewers.delete(this);
        if (this.session) this.finish("cancel");
        this.mesh?.dispose(); this.mesh = null;
    }
}

// ComfyUI handles wheel events during capture, before a canvas listener runs.
window.addEventListener("wheel", e => {
    for (const viewer of viewers) {
        if (!viewer.session || !viewer.mesh || !viewer.canvas.isConnected) continue;
        const rect = viewer.canvas.getBoundingClientRect();
        if (e.clientX < rect.left || e.clientX >= rect.right || e.clientY < rect.top || e.clientY >= rect.bottom) continue;
        e.preventDefault();
        e.stopImmediatePropagation();
        const unit = e.deltaMode === 1 ? 16 : e.deltaMode === 2 ? rect.height : 1;
        const oldZoom = viewer.camera.zoom;
        const factor = Math.exp(-e.deltaY * unit * 0.001);
        const newZoom = clamp("zoom", oldZoom * factor);
        if (newZoom !== oldZoom) {
            const mx = (e.clientX - rect.left) - rect.width / 2;
            const my = (e.clientY - rect.top) - rect.height / 2;
            const zoomDelta = 1 / oldZoom - 1 / newZoom;
            viewer.camera.pan_x = clamp("pan_x", viewer.camera.pan_x + (mx / rect.width) * zoomDelta);
            viewer.camera.pan_y = clamp("pan_y", viewer.camera.pan_y - (my / rect.height) * zoomDelta);
            viewer.camera.zoom = newZoom;
            viewer.schedule();
        }
        break;
    }
}, { capture: true, passive: false });

api.addEventListener("flowhmr-camera-open", e => {
    for (const viewer of viewers) if (String(viewer.node.id) === e.detail.node_id) viewer.open(e.detail);
});
api.addEventListener("flowhmr-camera-close", e => {
    for (const viewer of viewers) if (viewer.session?.token === e.detail.token) viewer.close();
});

app.registerExtension({
    name: "FlowHMR.InteractiveCamera",
    async beforeRegisterNodeDef(nodeType, nodeData) {
        if (nodeData.name !== "FlowHMRCameraViewer" && nodeData.name !== "FlowHMRInteractivePoseCamera") return;
        const created = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function () {
            created?.apply(this, arguments);
            const viewer = new CameraViewer(this);
            const widget = this.addDOMWidget("camera_viewer", "camera_viewer", viewer.element, { serialize: false });
            widget.computeSize = () => [420, 520];
            this.setSize([460, Math.max(this.size[1], 880)]);
            const removed = this.onRemoved;
            this.onRemoved = function () { viewer.destroy(); removed?.apply(this, arguments); };
        };
    },
});

// Recover a waiting session after the browser reconnects or the page reloads.
setInterval(async () => {
    if (!viewers.size) return;
    try {
        const response = await api.fetchApi("/flowhmr/camera/sessions");
        if (!response.ok) return;
        for (const session of await response.json()) {
            for (const viewer of viewers) if (String(viewer.node.id) === session.node_id) viewer.open(session);
        }
    } catch { /* The server may be restarting. */ }
}, 3000);

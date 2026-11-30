from .nodes import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS
from .camera_viewer import FlowHMRCameraViewer, FlowHMRInteractivePoseCamera

NODE_CLASS_MAPPINGS["FlowHMRCameraViewer"] = FlowHMRCameraViewer
NODE_DISPLAY_NAME_MAPPINGS["FlowHMRCameraViewer"] = "FlowHMR Interactive Camera"

NODE_CLASS_MAPPINGS["FlowHMRInteractivePoseCamera"] = FlowHMRInteractivePoseCamera
NODE_DISPLAY_NAME_MAPPINGS["FlowHMRInteractivePoseCamera"] = "FlowHMR Interactive Pose & Camera"

WEB_DIRECTORY = "./web"

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS", "WEB_DIRECTORY"]

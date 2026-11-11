"""ComfyUI-Manager install hook for FlowHMR's private tracking dependencies."""
import os
from pathlib import Path
import subprocess
import sys


def main():
    node_dir = Path(__file__).resolve().parent
    root = Path(os.environ.get("FLOWHMR_ROOT") or node_dir / "flowhmr_repo")
    required = (
        "flowhmr/pipeline/v2m_inference.py",
        "configs/base/model_basic05B.yml",
        "assets/motion_stats.json",
        "third_party/sam-3d-body/sam_3d_body/__init__.py",
        "third_party/vggt-omega/vggt_omega/models/vggt_omega.py",
        "third_party/YOLOX/yolox/__init__.py",
    )
    missing = [str(root / name) for name in required if not (root / name).is_file()]
    if missing:
        raise RuntimeError("FlowHMR code bundle is incomplete. Reinstall the complete pack or set "
                           "FLOWHMR_ROOT to a populated checkout. Missing:\n" + "\n".join(missing))
    subprocess.check_call([
        sys.executable, "-m", "pip", "install", "--target", str(node_dir / "_vendor"),
        "--upgrade", "--no-deps", "-r", str(node_dir / "requirements-private.txt"),
    ])


if __name__ == "__main__":
    main()

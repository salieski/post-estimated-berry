from pathlib import Path

from ultralytics import YOLO

# nano pose model: the smallest one, which suits a Pi 4 with 2GB of RAM
MODEL_NAME = "yolo26n-pose"
NCNN_DIR = Path(f"{MODEL_NAME}_ncnn_model")


def load_model():
    """Load the NCNN export if main.py has made it (much faster on the Pi), else the PyTorch weights."""
    if NCNN_DIR.exists():
        return YOLO(str(NCNN_DIR), task="pose")
    return YOLO(f"{MODEL_NAME}.pt")

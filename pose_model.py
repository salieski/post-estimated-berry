from pathlib import Path

from ultralytics import YOLO

# nano pose model: the smallest one, which suits a Pi 4 with 2GB of RAM
MODEL_NAME = "yolo26n-pose"

# input size the model runs at; 320 is about 4x faster than 640 on a Pi 4,
# at the cost of missing small or far-away people
IMGSZ = 320

HERE = Path(__file__).resolve().parent
WEIGHTS = HERE / f"{MODEL_NAME}.pt"


def ncnn_dir(imgsz=IMGSZ):
    """NCNN models have a fixed input size, so each size gets its own folder."""
    return HERE / f"{MODEL_NAME}_{imgsz}_ncnn_model"


def export_ncnn(imgsz=IMGSZ):
    """Convert the PyTorch weights to NCNN, the fastest format on the Pi's CPU."""
    exported = Path(YOLO(str(WEIGHTS)).export(format="ncnn", imgsz=imgsz))
    target = ncnn_dir(imgsz)
    exported.rename(target)
    return target


def load_model(imgsz=IMGSZ):
    """Load the NCNN model for this input size, exporting it first if it doesn't exist yet."""
    model_dir = ncnn_dir(imgsz)
    if not model_dir.exists():
        print(f"No NCNN model for imgsz={imgsz} yet, exporting it (takes a few minutes once)...")
        export_ncnn(imgsz)
    return YOLO(str(model_dir), task="pose")

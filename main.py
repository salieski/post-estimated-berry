from ultralytics import YOLO

from pose_model import MODEL_NAME, NCNN_DIR, load_model

# export to NCNN once; later runs reuse the folder instead of exporting again
if not NCNN_DIR.exists():
    YOLO(f"{MODEL_NAME}.pt").export(format="ncnn")

ncnn_model = load_model()

# run inference on a sample image to check the export works
results = ncnn_model("https://ultralytics.com/images/bus.jpg")

for result in results:
    print(f"found {len(result.boxes)} people")
    result.save(filename="bus_pose.jpg")

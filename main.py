"""One-time setup and self-test: exports the NCNN model and checks it on a sample image."""
import time

from pose_model import IMGSZ, load_model

model = load_model()

source = "https://ultralytics.com/images/bus.jpg"
model(source, imgsz=IMGSZ, verbose=False)  # warm-up: the first run is always slow

start = time.perf_counter()
results = model(source, imgsz=IMGSZ, verbose=False)
elapsed = time.perf_counter() - start

for result in results:
    print(f"found {len(result.boxes)} people in {elapsed * 1000:.0f} ms (about {1 / elapsed:.1f} FPS)")
    result.save(filename="bus_pose.jpg")

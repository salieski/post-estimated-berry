"""Run pose tracking on a TCP video stream from the Pi camera.

Start the stream first in another terminal:
    rpicam-vid -n -t 0 --inline --width 640 --height 480 --listen -o tcp://127.0.0.1:8888
"""
import time

from pose_model import IMGSZ, load_model

model = load_model()

prev_time = time.perf_counter()
last_print = prev_time
fps = 0.0

# stream=True handles one frame at a time, so results don't pile up in the Pi's 2GB of RAM;
# ByteTrack is much lighter than the default BoT-SORT tracker
for result in model.track("tcp://127.0.0.1:8888", imgsz=IMGSZ, conf=0.4, tracker="bytetrack.yaml",
                          stream=True, persist=True, verbose=False):
    now = time.perf_counter()
    instant_fps = 1 / (now - prev_time)
    prev_time = now
    fps = instant_fps if fps == 0 else 0.9 * fps + 0.1 * instant_fps

    if now - last_print >= 1:
        ids = result.boxes.id
        print(f"FPS: {fps:.1f}  people: {len(result.boxes)}  ids: {ids.int().tolist() if ids is not None else []}")
        last_print = now

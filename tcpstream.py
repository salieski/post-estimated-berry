"""Run pose tracking on a TCP video stream from the Pi camera.

Start the stream first in another terminal:
    rpicam-vid -n -t 0 --inline --listen -o tcp://127.0.0.1:8888
"""
from pose_model import load_model

model = load_model()

# stream=True handles one frame at a time, so results don't pile up in the Pi's 2GB of RAM
for result in model.track("tcp://127.0.0.1:8888", stream=True, persist=True, verbose=False):
    ids = result.boxes.id
    print(f"people: {len(result.boxes)}  ids: {ids.int().tolist() if ids is not None else []}")

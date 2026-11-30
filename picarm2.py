import time

import cv2
from picamera2 import Picamera2

from pose_model import load_model

picam2 = Picamera2()

picam2.preview_configuration.main.size = (1280, 720)
picam2.preview_configuration.main.format = "RGB888"
picam2.preview_configuration.align()
picam2.configure("preview")
picam2.start()


model = load_model()

prev_time = time.perf_counter()

try:
    while True:
        frame = picam2.capture_array()

        # track instead of predict so each person keeps the same ID across frames
        results = model.track(frame, persist=True, verbose=False)

        annotated_frame = results[0].plot()

        now = time.perf_counter()
        fps = 1 / (now - prev_time)
        prev_time = now

        people = len(results[0].boxes)
        cv2.putText(annotated_frame, f"FPS: {fps:.1f}  people: {people}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

        cv2.imshow("Camera", annotated_frame)

        if cv2.waitKey(1) == ord("q"):
            break
finally:
    picam2.stop()
    cv2.destroyAllWindows()

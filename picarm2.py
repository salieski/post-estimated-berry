"""Live pose tracking from the Pi camera, tuned for a Raspberry Pi 4.

On the Pi's desktop:          python picarm2.py
Over SSH, window on the Pi:   DISPLAY=:0 python picarm2.py
Watch from another computer:  python picarm2.py --web    then open http://<pi-ip>:8000
Text only (no window):        python picarm2.py --headless
"""
import argparse
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2
from picamera2 import Picamera2

from pose_model import IMGSZ, load_model


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--width", type=int, default=640, help="camera width (default 640)")
    parser.add_argument("--height", type=int, default=480, help="camera height (default 480)")
    parser.add_argument("--imgsz", type=int, default=IMGSZ, help=f"model input size (default {IMGSZ})")
    parser.add_argument("--conf", type=float, default=0.4, help="minimum confidence for a person (default 0.4)")
    parser.add_argument("--web", type=int, nargs="?", const=8000, metavar="PORT",
                        help="serve the annotated video in a browser (default port 8000)")
    parser.add_argument("--headless", action="store_true", help="never open a window")
    return parser.parse_args()


class FrameBroadcaster:
    """Hands the newest JPEG frame to every connected browser."""

    def __init__(self):
        self._cond = threading.Condition()
        self._jpeg = None

    def publish(self, jpeg):
        with self._cond:
            self._jpeg = jpeg
            self._cond.notify_all()

    def wait_for_frame(self):
        with self._cond:
            self._cond.wait(timeout=5)
            return self._jpeg


def start_web_server(port, broadcaster):
    class MjpegHandler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path != "/":
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            try:
                while True:
                    jpeg = broadcaster.wait_for_frame()
                    if jpeg is None:
                        continue
                    self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\n")
                    self.wfile.write(f"Content-Length: {len(jpeg)}\r\n\r\n".encode())
                    self.wfile.write(jpeg)
                    self.wfile.write(b"\r\n")
            except (BrokenPipeError, ConnectionResetError):
                pass  # browser tab closed

        def log_message(self, *args):
            pass  # keep the terminal quiet

    server = ThreadingHTTPServer(("0.0.0.0", port), MjpegHandler)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


def main():
    args = parse_args()
    show_window = not args.headless and bool(os.environ.get("DISPLAY"))

    model = load_model(args.imgsz)

    picam2 = Picamera2()
    config = picam2.create_video_configuration(
        # "RGB888" is BGR byte order in memory, which is what OpenCV and YOLO expect
        main={"size": (args.width, args.height), "format": "RGB888"},
        # always hand back the newest frame instead of an old queued one, so the
        # picture doesn't lag behind when inference is slower than the camera
        queue=False,
    )
    picam2.configure(config)
    picam2.start()

    broadcaster = None
    if args.web:
        broadcaster = FrameBroadcaster()
        start_web_server(args.web, broadcaster)
        print(f"Streaming on http://<pi-ip>:{args.web}  (anyone on this network can open it)")
    if not show_window and not args.web:
        print("No display found: printing stats only. Use DISPLAY=:0 or --web to see the video.")

    fps = 0.0
    prev_time = time.perf_counter()
    last_print = prev_time

    try:
        while True:
            frame = picam2.capture_array()

            # ByteTrack is much lighter than the default BoT-SORT tracker, which
            # spends extra CPU estimating camera motion every frame
            result = model.track(frame, imgsz=args.imgsz, conf=args.conf, tracker="bytetrack.yaml",
                                 persist=True, verbose=False)[0]

            now = time.perf_counter()
            instant_fps = 1 / (now - prev_time)
            prev_time = now
            fps = instant_fps if fps == 0 else 0.9 * fps + 0.1 * instant_fps  # smoothed so it doesn't flicker

            people = len(result.boxes)

            if show_window or broadcaster:
                annotated = result.plot(line_width=1)
                cv2.putText(annotated, f"FPS: {fps:.1f}  people: {people}", (10, 25),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

                if broadcaster:
                    ok, jpeg = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 70])
                    if ok:
                        broadcaster.publish(jpeg.tobytes())

                if show_window:
                    cv2.imshow("Pose tracking", annotated)
                    if cv2.waitKey(1) == ord("q"):
                        break

            if now - last_print >= 1:
                ids = result.boxes.id
                print(f"FPS: {fps:.1f}  people: {people}  ids: {ids.int().tolist() if ids is not None else []}")
                last_print = now
    except KeyboardInterrupt:
        pass
    finally:
        picam2.stop()
        if show_window:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Minimal MJPEG live focus preview server for Raspberry Pi HQ Camera."""
import io
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2
import numpy as np
from picamera2 import Picamera2

HTML = b"""<!doctype html>
<html>
<head>
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Slow Lamp Live Focus</title>
  <style>
    body { margin: 0; background: #111; color: #eee; font-family: system-ui, sans-serif;
           display: flex; flex-direction: column; align-items: center; justify-content: center; min-height: 100vh; }
    img { max-width: 98vw; max-height: 88vh; border: 1px solid #333; background: #000; }
    p { margin: 8px 0; font-size: 14px; color: #aaa; }
  </style>
</head>
<body>
  <img src="/stream.mjpg" alt="Live camera preview">
  <p>Twist the focus ring until the image is crisp and the Sharpness score peaks, then tighten the thumbscrew.</p>
</body>
</html>
"""

latest_jpeg = None
frame_cond = threading.Condition()


def capture_loop():
    global latest_jpeg
    picam2 = Picamera2()
    cfg = picam2.create_video_configuration(
        main={"size": (1014, 760), "format": "RGB888"},
        controls={"FrameRate": 15},
    )
    picam2.configure(cfg)
    picam2.start()
    try:
        while True:
            # Picamera2 RGB888 is BGR in memory — ready directly for cv2.imencode
            bgr = picam2.capture_array()
            h, w = bgr.shape[:2]
            roi = cv2.cvtColor(bgr[h // 4 : 3 * h // 4, w // 4 : 3 * w // 4], cv2.COLOR_BGR2GRAY)
            sharpness = float(cv2.Laplacian(roi, cv2.CV_64F).var())

            # Subtle center guide + sharpness badge
            cv2.rectangle(bgr, (w // 4, h // 4), (3 * w // 4, 3 * h // 4), (0, 220, 255), 1)
            cv2.rectangle(bgr, (12, 12), (270, 52), (0, 0, 0), -1)
            cv2.putText(
                bgr,
                f"Sharpness: {sharpness:6.1f}",
                (22, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 160),
                2,
                cv2.LINE_AA,
            )

            ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
            if ok:
                with frame_cond:
                    latest_jpeg = buf.tobytes()
                    frame_cond.notify_all()
    finally:
        picam2.stop()
        picam2.close()


class Handler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        pass

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(HTML)))
            self.end_headers()
            self.wfile.write(HTML)
        elif self.path == "/stream.mjpg":
            self.send_response(200)
            self.send_header("Cache-Control", "no-cache, private")
            self.send_header("Pragma", "no-cache")
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=FRAME")
            self.end_headers()
            try:
                while True:
                    with frame_cond:
                        frame_cond.wait(timeout=2.0)
                        jpg = latest_jpeg
                    if not jpg:
                        continue
                    self.wfile.write(b"--FRAME\r\nContent-Type: image/jpeg\r\nContent-Length: ")
                    self.wfile.write(str(len(jpg)).encode() + b"\r\n\r\n" + jpg + b"\r\n")
            except (BrokenPipeError, ConnectionResetError):
                pass
        else:
            self.send_error(404)


if __name__ == "__main__":
    t = threading.Thread(target=capture_loop, daemon=True)
    t.start()
    print("Preview server listening on http://0.0.0.0:8080", flush=True)
    ThreadingHTTPServer(("0.0.0.0", 8080), Handler).serve_forever()

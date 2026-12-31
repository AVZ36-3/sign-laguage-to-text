"""Open the webcam the same way in the recorder and in the app.

On Windows the default camera backend (MSMF) can take 20-30 seconds to open or fail on some laptops;
DirectShow (CAP_DSHOW) opens quickly. We try DirectShow first on Windows, then fall back to the default.
"""
import sys

import cv2


def open_camera(index=0, width=640, height=480):
    """Return an opened cv2.VideoCapture (check .isOpened()). 640x480 keeps the frame rate high."""
    index = int(index)
    backends = [cv2.CAP_DSHOW, cv2.CAP_ANY] if sys.platform.startswith("win") else [cv2.CAP_ANY]
    cap = None
    for backend in backends:
        cap = cv2.VideoCapture(index, backend)
        if cap.isOpened():
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
            return cap
        cap.release()
    return cv2.VideoCapture(index)  # not opened: caller shows a friendly message

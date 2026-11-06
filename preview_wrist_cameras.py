#!/usr/bin/env python3
"""Continuous side-by-side preview of the two SO-101 wrist cameras."""

import cv2
import numpy as np


CAMERAS = (
    ("left_wrist", "/dev/video8"),
    ("right_wrist", "/dev/video4"),
)


def main() -> None:
    captures = []
    try:
        for name, path in CAMERAS:
            cap = cv2.VideoCapture(path, cv2.CAP_V4L2)
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            cap.set(cv2.CAP_PROP_FPS, 30)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            if not cap.isOpened():
                raise RuntimeError(f"Cannot open {name}: {path}")
            captures.append((name, path, cap))

        print("Wrist-camera preview running. Focus the window and press q to stop.", flush=True)
        while True:
            panels = []
            for name, path, cap in captures:
                ok, frame = cap.read()
                if not ok:
                    frame = np.zeros((480, 640, 3), dtype=np.uint8)
                    cv2.putText(frame, "NO FRAME", (210, 250), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 0, 255), 3)
                else:
                    frame = cv2.flip(frame, -1)
                cv2.putText(frame, f"{name}  {path}", (14, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0, 255, 0), 2)
                panels.append(frame)
            cv2.imshow("SO-101 wrist cameras - press q to close", np.hstack(panels))
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        for _, _, cap in captures:
            cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Live preview for the currently detected SO-101 RGB cameras."""

import cv2
import numpy as np


CAMERAS = (
    ("scene", "/dev/v4l/by-path/pci-0000:00:14.0-usb-0:3.3:1.0-video-index0"),
    ("left_wrist", "/dev/v4l/by-path/pci-0000:00:14.0-usb-0:1.1:1.0-video-index0"),
    ("right_wrist", "/dev/v4l/by-path/pci-0000:00:14.0-usb-0:3.2:1.0-video-index0"),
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
            if not cap.isOpened():
                raise RuntimeError(f"Cannot open {name}: {path}")
            captures.append((name, cap))

        print("Live RGB preview running. Press q in the window or Ctrl-C to stop.")
        while True:
            panels = []
            for name, cap in captures:
                ok, frame = cap.read()
                if not ok:
                    frame = np.zeros((480, 640, 3), dtype=np.uint8)
                    cv2.putText(frame, "NO FRAME", (200, 250), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 0, 255), 3)
                else:
                    frame = cv2.flip(frame, 0)
                    frame = cv2.flip(frame, 1)
                cv2.putText(frame, name, (15, 38), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                panels.append(frame)
            cv2.imshow("SO-101 live RGB preview", np.hstack(panels))
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    except KeyboardInterrupt:
        pass
    finally:
        for _, cap in captures:
            cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

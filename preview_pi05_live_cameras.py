#!/usr/bin/env python3
"""Live preview of the three PI0.5 camera channels without touching robots."""

import cv2
import numpy as np

from real_pi05_continuous_chunks import open_cameras


def main() -> None:
    caps = open_cameras()
    window = "PI0.5 camera mapping - q/Esc to close"
    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    try:
        while True:
            panels = []
            for name in ("scene", "left_wrist", "right_wrist"):
                ok, frame = caps[name].read()
                if not ok:
                    raise RuntimeError(f"Camera read failed: {name}")
                frame = cv2.flip(frame, -1)
                panel = cv2.resize(frame, (426, 320), interpolation=cv2.INTER_AREA)
                cv2.putText(
                    panel,
                    name,
                    (10, 28),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 0),
                    2,
                    cv2.LINE_AA,
                )
                panels.append(panel)
            cv2.imshow(window, np.hstack(panels))
            if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                break
    finally:
        for cap in caps.values():
            cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

"""데모 영상의 표지 그림(재생 전에 보이는 장면)을 만든다.

저장소 맨 위에서:  .venv\\Scripts\\python.exe tools\\manual\\video_cover.py [초]
media/demo.mp4에서 [초](기본 3초) 장면을 media/demo_cover.png로 저장한다.
"""
import os
import sys

import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
VIDEO = os.path.join(HERE, "media", "demo.mp4")
COVER = os.path.join(HERE, "media", "demo_cover.png")


def main(sec: float = 3.0) -> None:
    cap = cv2.VideoCapture(VIDEO)
    if not cap.isOpened():
        raise SystemExit(f"영상을 열 수 없음: {VIDEO}")
    try:
        cap.set(cv2.CAP_PROP_POS_MSEC, sec * 1000.0)
        ok, frame = cap.read()
        if not ok:                                   # 영상이 그보다 짧으면 첫 장면
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, frame = cap.read()
        if not ok:
            raise SystemExit("영상에서 장면을 읽지 못함")
    finally:
        cap.release()
    cv2.imwrite(COVER, frame)
    print(COVER, frame.shape[1], "x", frame.shape[0])


if __name__ == "__main__":
    main(float(sys.argv[1]) if len(sys.argv) > 1 else 3.0)

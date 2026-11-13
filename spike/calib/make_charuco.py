"""Generate a printable ChArUco calibration board on A4 landscape, at exact scale.

Default: 7 x 5 squares, 25 mm squares, 18 mm markers, DICT_5X5_100 -> 175 x 125 mm pattern.
At ~390 mm the NANO-GL sees ~276 x 221 mm, so this leaves room for the robot to move.
Print the PDF at 100% / "Actual size" and check the 100 mm scale bar with a ruler.

Usage: python spike/calib/make_charuco.py [--out-dir spike/calib/board]
"""
import argparse
import json
import os

import cv2
import numpy as np
from PIL import Image

DPI = 300
PAGE_MM = (297.0, 210.0)  # A4 landscape
COLS, ROWS = 7, 5
SQUARE_MM, MARKER_MM = 25.0, 18.0
DICT = cv2.aruco.DICT_5X5_100


def mm2px(mm):
    return int(round(mm / 25.4 * DPI))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=os.path.join(os.path.dirname(__file__), "board"))
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    board = cv2.aruco.CharucoBoard((COLS, ROWS), SQUARE_MM / 1000, MARKER_MM / 1000,
                                   cv2.aruco.getPredefinedDictionary(DICT))
    bw, bh = mm2px(COLS * SQUARE_MM), mm2px(ROWS * SQUARE_MM)
    pattern = board.generateImage((bw, bh), marginSize=0, borderBits=1)

    pw, ph = mm2px(PAGE_MM[0]), mm2px(PAGE_MM[1])
    page = np.full((ph, pw), 255, np.uint8)
    x0, y0 = (pw - bw) // 2, mm2px(25)
    page[y0:y0 + bh, x0:x0 + bw] = pattern

    # 100 mm scale bar with 10 mm ticks, below the pattern
    sy = y0 + bh + mm2px(15)
    sx = x0
    cv2.line(page, (sx, sy), (sx + mm2px(100), sy), 0, 4)
    for t in range(11):
        tx = sx + mm2px(10 * t)
        cv2.line(page, (tx, sy - mm2px(3 if t % 5 else 5)), (tx, sy), 0, 4)
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(page, "100 mm - check with a ruler (print at 100% / Actual size)",
                (sx + mm2px(105), sy + 10), font, 1.2, 0, 3, cv2.LINE_AA)
    cv2.putText(page, f"ChArUco {COLS}x{ROWS}  square {SQUARE_MM:g} mm  marker {MARKER_MM:g} mm  DICT_5X5_100",
                (x0, y0 - mm2px(6)), font, 1.3, 0, 3, cv2.LINE_AA)

    png = os.path.join(args.out_dir, "charuco_7x5_25mm_A4.png")
    pdf = os.path.join(args.out_dir, "charuco_7x5_25mm_A4.pdf")
    cv2.imwrite(png, page)
    Image.fromarray(page).save(pdf, "PDF", resolution=DPI)
    with open(os.path.join(args.out_dir, "board.json"), "w", encoding="utf-8") as f:
        json.dump({"cols": COLS, "rows": ROWS, "square_mm": SQUARE_MM, "marker_mm": MARKER_MM,
                   "dictionary": "DICT_5X5_100"}, f, indent=2)
    print("saved", pdf)
    print("saved", png)
    print(f"pattern {COLS * SQUARE_MM:g} x {ROWS * SQUARE_MM:g} mm on A4 landscape")


if __name__ == "__main__":
    main()

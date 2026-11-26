"""한화 HCR-3A 드라이버(검증 구성).

치수: CAD 조립품 관절 위치 → UR형 표준 DH. 실물 6자세 + 손눈 보정 56쌍에서 플랜지 위치 0.5mm 안.
"""
import math

from .base import RobotModel

HCR3A_MODEL = RobotModel(
    name="hcr3a",
    dh=((0.0, math.pi / 2, 139.6), (-201.0, 0.0, 0.0), (-281.5, 0.0, 0.0),
        (0.0, math.pi / 2, 148.6), (0.0, -math.pi / 2, 147.5), (0.0, 0.0, 152.5)),
    home_joint=[6.7873, -62.0631, -63.1912, -144.7374, 89.9983, 27.4338],
    elbow_margin=5.0,
    j3_limit=160.0,
)

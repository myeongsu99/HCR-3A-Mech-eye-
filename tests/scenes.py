"""시험용 가짜 장면: 홈 카메라와 작업대(z = -20)에 축 정렬 상자를 놓고 광선 추적.

상자는 눕힌 캔 대용(길이 x, 폭 y, 높이 = 지름). 물건별 마스크는 광선이 처음 맞은 상자 번호로 만든다.
"""
import numpy as np

from trashsort.core import geometry as hm
from trashsort.core import grasp_plan as gp

K = np.array([[1809.73, 0, 637.53], [0, 1810.08, 535.47], [0, 0, 1]])
X = hm.pose_to_T([24.1, -93.0, -102.7], [-0.43, -5.70, -0.37])
HOME = ([285.0, -150.0, 315.0], [180.0, 0.0, -110.65])
T_CAM = hm.wrist_T(hm.pose_to_T(*HOME), 4.0, 1) @ X
TABLE_Z = -20.0
H, W = 1024, 1280


def rays_base():
    v, u = np.mgrid[0:H, 0:W]
    rays = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones(u.shape)], -1)
    return rays @ T_CAM[:3, :3].T            # 카메라 z 성분이 1인 광선의 베이스 방향


def ground(u, v):
    """픽셀 (u, v)가 작업대에서 가리키는 베이스 점."""
    d = T_CAM[:3, :3] @ [(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], 1.0]
    s = (TABLE_Z - T_CAM[2, 3]) / d[2]
    return T_CAM[:3, 3] + s * d


def render(boxes, noise=0.0, holes=0.0, seed=0):
    """boxes: (cx, cy, 길이x, 폭y, 높이) 베이스 좌표 mm. 작업대 위에 축 정렬 상자."""
    d = rays_base()
    o = T_CAM[:3, 3]
    depth = (TABLE_Z - o[2]) / d[..., 2]
    for box in boxes:                         # (cx, cy, lx, ly, h[, 바닥 z]) 바닥 기본은 작업대
        cx, cy, lx, ly, h = box[:5]
        z0 = box[5] if len(box) > 5 else TABLE_Z
        lo = np.array([cx - lx / 2, cy - ly / 2, z0])
        hi = np.array([cx + lx / 2, cy + ly / 2, z0 + h])
        with np.errstate(divide="ignore", invalid="ignore"):
            t1 = (lo - o) / d
            t2 = (hi - o) / d
        tnear = np.nanmax(np.minimum(t1, t2), axis=-1)
        tfar = np.nanmin(np.maximum(t1, t2), axis=-1)
        hit = (tnear <= tfar) & (tnear > 0)
        depth = np.where(hit & (tnear < depth), tnear, depth)
    depth = depth.astype(np.float32)
    rng = np.random.default_rng(seed)
    if noise:
        depth += rng.normal(0, noise, depth.shape).astype(np.float32)
    if holes:
        depth[rng.random(depth.shape) < holes] = np.nan
    return depth


CENTER = ground(640, 512)       # 화면 가운데의 작업대 점
BOXES = [
    (CENTER[0] - 50, CENTER[1] + 40, 40, 40, 30),     # 정육면체에 가까운 상자
    (CENTER[0] + 45, CENTER[1] + 35, 60, 25, 50),     # 길쭉하고 높은 상자 (x 방향으로 김)
    (CENTER[0] + 10, CENTER[1] - 55, 30, 50, 15),     # 낮은 상자 (y 방향으로 김)
]


def match(objects, box):
    cx, cy = box[0], box[1]
    return min(objects, key=lambda o: np.hypot(o.center[0] - cx, o.center[1] - cy))



# ---- 잡기 장면 ----
TABLE = (np.array([0.0, 0.0, 1.0]), -TABLE_Z)          # n·p + d = 0
GRASP_C = ground(640, 600)                                  # 화면 가운데보다 조금 아래(로봇 쪽)
R = gp.SHAPES["can"].radius               # 실측 캔 지름 65 → 32.5
CAN = dict(lx=120.0, ly=2 * R, h=R)       # 윗면 = 잡는 높이: 상자 모서리가 원근으로 바깥에 투영되지 않게(원통 테두리는 중간 높이)


def render_ids(boxes):
    """(뎁스, 화소마다 처음 맞은 상자 번호 또는 -1)."""
    d = rays_base()
    o = T_CAM[:3, 3]
    depth = (TABLE_Z - o[2]) / d[..., 2]
    ids = np.full(depth.shape, -1, np.int32)
    for k, box in enumerate(boxes):
        cx, cy, lx, ly, h = box[:5]
        z0 = TABLE_Z + (box[5] if len(box) > 5 else 0.0)      # 6번째 값: 바닥에서 띄운 높이(다른 물건 위에 쌓임)
        lo = np.array([cx - lx / 2, cy - ly / 2, z0])
        hi = np.array([cx + lx / 2, cy + ly / 2, z0 + h])
        with np.errstate(divide="ignore", invalid="ignore"):
            t1, t2 = (lo - o) / d, (hi - o) / d
        tn = np.nanmax(np.minimum(t1, t2), axis=-1)
        tfar = np.nanmin(np.maximum(t1, t2), axis=-1)
        hit = (tn <= tfar) & (tn > 0) & (tn < depth)
        depth = np.where(hit, tn, depth)
        ids = np.where(hit, k, ids)
    return depth.astype(np.float32), ids


def run(boxes, classes, walls=None):
    """classes[k] = 상자 k의 종류, None이면 검출 안 된 물체(통 벽 등). walls = 집는 통 벽 점(뎁스에 없는 벽)."""
    depth, ids = render_ids(boxes)
    dets = [gp.Detection(c, 0.9, ids == k) for k, c in enumerate(classes) if c is not None]
    return gp.plan(dets, depth, K, T_CAM, TABLE, gp.GripperSpec(), walls=walls)


def can_at(dx=0.0, dy=0.0, **kw):
    s = dict(CAN, **kw)
    return (GRASP_C[0] + dx, GRASP_C[1] + dy, s["lx"], s["ly"], s["h"])


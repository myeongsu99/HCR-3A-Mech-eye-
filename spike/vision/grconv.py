"""후보 생성기 B: 이전 프로젝트(SO-101 + AmazingHand, Downloads/ggcnn)의 GR-ConvNet(Cornell, RGB만).

모델 구조는 그 저장소 models/grconvnet.py를 그대로 옮겼다(Kumra et al. 2020, 업샘플 변형). 가중치는 그 폴더에서 읽기만 한다.
물건마다: 마스크 밖을 흰색으로 지운 정사각형 잘라내기(Cornell처럼 흰 책상 위 물건 하나) → 300×300
→ 품질·각도·폭 지도 → 마스크 안 품질 최고점 → 사진 각도를 베이스 닫는 방향으로.
"""
import math
import os

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import grasp_plan as gp

WEIGHTS = r"C:\Users\135\Downloads\ggcnn\pretrained\grconvnet_rgb\weights.pt"
SIZE = 300
CROP_PAD = 1.5           # 잘라낼 정사각형 = 마스크 상자 긴 변 × 1.5 (물건이 300 화면의 약 2/3)


class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size, padding=1)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size, padding=1)
        self.bn2 = nn.BatchNorm2d(out_channels)

    def forward(self, x_in):
        x = F.relu(self.bn1(self.conv1(x_in)))
        return self.bn2(self.conv2(x)) + x_in


class GRConvNet(nn.Module):
    def __init__(self, input_channels=3, channel_size=32, dropout=False, prob=0.0):
        super().__init__()
        c = channel_size
        self.conv1 = nn.Conv2d(input_channels, c, kernel_size=9, stride=1, padding=4)
        self.bn1 = nn.BatchNorm2d(c)
        self.conv2 = nn.Conv2d(c, c * 2, kernel_size=4, stride=2, padding=1)
        self.bn2 = nn.BatchNorm2d(c * 2)
        self.conv3 = nn.Conv2d(c * 2, c * 4, kernel_size=4, stride=2, padding=1)
        self.bn3 = nn.BatchNorm2d(c * 4)
        self.res1, self.res2, self.res3, self.res4, self.res5 = (ResidualBlock(c * 4, c * 4) for _ in range(5))
        self.conv4 = nn.Conv2d(c * 4, c * 2, kernel_size=3, stride=1, padding=1)
        self.bn4 = nn.BatchNorm2d(c * 2)
        self.conv5 = nn.Conv2d(c * 2, c, kernel_size=3, stride=1, padding=1)
        self.bn5 = nn.BatchNorm2d(c)
        self.conv6 = nn.Conv2d(c, c, kernel_size=9, stride=1, padding=4)
        self.bn6 = nn.BatchNorm2d(c)
        self.dropout = dropout
        self.dropout_pos = nn.Dropout(p=prob)
        self.dropout_cos = nn.Dropout(p=prob)
        self.dropout_sin = nn.Dropout(p=prob)
        self.dropout_wid = nn.Dropout(p=prob)
        self.pos_output = nn.Conv2d(c, 1, kernel_size=1)
        self.cos_output = nn.Conv2d(c, 1, kernel_size=1)
        self.sin_output = nn.Conv2d(c, 1, kernel_size=1)
        self.width_output = nn.Conv2d(c, 1, kernel_size=1)

    def forward(self, x):
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        x = F.relu(self.bn3(self.conv3(x)))
        x = self.res5(self.res4(self.res3(self.res2(self.res1(x)))))
        x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
        x = F.relu(self.bn4(self.conv4(x)))
        x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
        x = F.relu(self.bn5(self.conv5(x)))
        x = F.relu(self.bn6(self.conv6(x)))
        return self.pos_output(x), self.cos_output(x), self.sin_output(x), self.width_output(x)


def image_angle_to_yaw(u: float, v: float, theta: float, K: np.ndarray, T_cam: np.ndarray, z: float) -> float:
    """사진 (u, v)에서 집게 방향 (cos θ, -sin θ)를 높이 z 평면 위 베이스 방향 각도(도, [0, 180))로."""
    d = np.array([math.cos(theta), -math.sin(theta)])
    xy = []
    for px, py in ((u, v), (u + 10 * d[0], v + 10 * d[1])):      # 두 점 광선 ∩ 평면 z
        ray = T_cam[:3, :3] @ [(px - K[0, 2]) / K[0, 0], (py - K[1, 2]) / K[1, 1], 1.0]
        xy.append(T_cam[:2, 3] + (z - T_cam[2, 3]) / ray[2] * ray[:2])
    vec = xy[1] - xy[0]
    return math.degrees(math.atan2(vec[1], vec[0])) % 180.0


class GRConv:
    def __init__(self, weights: str = WEIGHTS, device=None):
        self.device = torch.device(device or ("cuda:0" if torch.cuda.is_available() else "cpu"))
        self.net = GRConvNet(3)
        self.net.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
        self.net.to(self.device).eval()

    def predict(self, img_bgr: np.ndarray, mask: np.ndarray):
        """→ (u, v, θ, 품질) 원본 사진 좌표. 마스크 안 품질 최고점."""
        v, u = np.nonzero(mask)
        cu, cv_ = (u.min() + u.max()) / 2, (v.min() + v.max()) / 2
        side = int(max(u.max() - u.min(), v.max() - v.min()) * CROP_PAD)
        x0, y0 = int(cu - side / 2), int(cv_ - side / 2)
        h, w = mask.shape
        canvas = np.full((side, side, 3), 255, np.uint8)            # Cornell처럼 흰 바탕
        mcan = np.zeros((side, side), bool)
        sx0, sy0, sx1, sy1 = max(0, x0), max(0, y0), min(w, x0 + side), min(h, y0 + side)
        rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        sub_m = mask[sy0:sy1, sx0:sx1]
        canvas[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0][sub_m] = rgb[sy0:sy1, sx0:sx1][sub_m]
        mcan[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = sub_m
        x = cv2.resize(canvas, (SIZE, SIZE), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
        x -= x.mean()
        with torch.no_grad():
            q, c, s, _ = self.net(torch.from_numpy(x.transpose(2, 0, 1)[None].copy()).to(self.device))
        q = cv2.GaussianBlur(q.cpu().numpy().squeeze(), (0, 0), 2.0)
        ang = (torch.atan2(s, c) / 2.0).cpu().numpy().squeeze()
        ang = cv2.GaussianBlur(ang, (0, 0), 2.0)
        m300 = cv2.resize(mcan.astype(np.uint8), (SIZE, SIZE), interpolation=cv2.INTER_NEAREST) > 0
        m300 = cv2.erode(m300.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0     # 가장자리 말고 안쪽
        if not m300.any():
            m300 = cv2.resize(mcan.astype(np.uint8), (SIZE, SIZE), interpolation=cv2.INTER_NEAREST) > 0
        qm = np.where(m300, q, -np.inf)
        r, cc = np.unravel_index(int(np.argmax(qm)), qm.shape)
        scale = side / SIZE
        return x0 + cc * scale, y0 + r * scale, float(ang[r, cc]), float(q[r, cc])

    def generator(self, img_bgr, dets, K, T_cam):
        """grasp_plan.plan(candidates=...)에 넣을 생성기: 물건마다 GR-ConvNet 후보 1개."""
        def gen(det, cls, xy, table_z, spec, conf):
            u, v, theta, quality = self.predict(img_bgr, dets[det].mask)
            z = table_z + gp.SHAPES[cls].radius
            ray = T_cam[:3, :3] @ [(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], 1.0]
            ctr = T_cam[:2, 3] + (z - T_cam[2, 3]) / ray[2] * ray[:2]
            yaw = image_angle_to_yaw(u, v, theta, K, T_cam, z)
            t = math.radians(yaw)
            closing = np.array([math.cos(t), math.sin(t)])
            w = gp.width_at(xy, ctr, closing, np.array([closing[1], -closing[0]]), spec.finger_width)
            if not np.isfinite(w):
                return []
            return [gp.Grasp(det, cls, np.array([ctr[0], ctr[1], z]), yaw, w + 2 * spec.margin,
                             conf=conf, source="B")]
        return gen

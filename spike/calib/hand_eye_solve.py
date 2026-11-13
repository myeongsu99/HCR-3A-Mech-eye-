"""hand_eye_collect.py가 저장한 samples.json으로 플랜지 → 카메라 변환을 계산한다.

결과 X는 플랜지 좌표로 본 카메라 자세다: T_base_cam = T_base_flange · X.
검증: 자세마다 계산한 보정판의 베이스 위치가 얼마나 흩어지는지(mm, deg). 작을수록 좋다.
자세 하나씩 빼고 다시 풀어(leave-one-out) 특정 자세가 결과를 망치는지도 본다.

실행: .\.venv\Scripts\python.exe spike/calib/hand_eye_solve.py <handeye_폴더 또는 samples.json>
결과: 같은 폴더의 hand_eye_result.json
"""
import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import handeye_math as hm  # noqa: E402


def load(path):
    if os.path.isdir(path):
        path = os.path.join(path, "samples.json")
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    samples, names = [], []
    for s in data["samples"]:
        T_cb = np.eye(4)
        T_cb[:3, :3], _ = cv2.Rodrigues(np.array(s["rvec"], np.float64))
        T_cb[:3, 3] = s["tvec"]
        samples.append((hm.pose_to_T(s["position"], s["orientation"]), T_cb))
        names.append(s["name"])
    return path, names, samples


def leave_one_out(samples, method):
    """자세 하나를 뺄 때 흩어짐이 얼마나 줄어드는지. 크게 줄면 그 자세가 의심스럽다."""
    out = []
    for k in range(len(samples)):
        rest = samples[:k] + samples[k + 1:]
        try:
            m = hm.solve(rest)["methods"][method]
            out.append(m["spread_mm"])
        except ValueError:
            out.append(float("nan"))
    return out


def report(names, samples):
    result = hm.solve(samples)
    best = result["best"]
    print(f"자세 {len(samples)}개")
    for name, m in result["methods"].items():
        pos, ori = hm.T_to_pose(m["X"])
        mark = " ← 사용" if name == best else ""
        print(f"  {name:8s} 위치 {np.round(pos, 1).tolist()} mm, 회전 {np.round(ori, 2).tolist()} deg, "
              f"흩어짐 {m['spread_mm']:.2f} mm / {m['spread_deg']:.2f}°{mark}")
    X = result["methods"][best]["X"]
    boards = hm.board_in_base(samples, X)
    center = np.mean([B[:3, 3] for B in boards], axis=0)
    print("\n자세별 보정판 위치 차이(평균에서, mm)와 하나 뺐을 때 흩어짐:")
    loo = leave_one_out(samples, best) if len(samples) > 4 else [float("nan")] * len(samples)
    for name, B, l in zip(names, boards, loo):
        print(f"  {name}: {np.linalg.norm(B[:3, 3] - center):6.2f}   (빼면 {l:.2f})")
    return result


def main():
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    path, names, samples = load(sys.argv[1])
    result = report(names, samples)
    best = result["best"]
    m = result["methods"][best]
    pos, ori = hm.T_to_pose(m["X"])
    out = {"method": best, "flange_to_camera": {"position": pos, "orientation": ori, "matrix": m["X"].tolist()},
           "spread_mm": m["spread_mm"], "spread_deg": m["spread_deg"], "samples": len(samples),
           "note": "T_base_cam = T_base_flange * X. 회전은 R = Rz*Ry*Rx (deg), 위치 mm"}
    out_path = os.path.join(os.path.dirname(path), "hand_eye_result.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print("\n저장:", out_path)


if __name__ == "__main__":
    main()

"""hand_eye_collect.py가 저장한 samples.json으로 로봇 손목 → 카메라 변환을 계산한다.

카메라는 6축 하우징(플랜지 위)에 달려 6축을 돌려도 같이 돌지 않는다(2026-11-17 확인).
그래서 손 좌표 = 플랜지 자세에서 6축 각도만큼 되돌린 좌표: T_hand = T_base_flange · Rz(−sign·q6).
- 장착 방식: flange(카메라가 플랜지와 같이 돔), wrist+/wrist−(6축 하우징, 6축 부호 ±).
  수집 때 장착 확인 결과(mount_check)가 있으면 그것을 쓰고, 없으면 흩어짐이 가장 작은 방식을 쓴다.
- 결과 X: T_base_cam = T_hand · X.
- 검증: 자세마다 계산한 보정판의 베이스 위치가 얼마나 흩어지는지(mm, deg). 작을수록 좋다.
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

FORMULAS = {
    "flange": "T_base_cam = T_base_flange * X",
    "wrist+": "T_base_cam = T_base_flange * Rz(-q6) * X",
    "wrist-": "T_base_cam = T_base_flange * Rz(+q6) * X",
}


def recorded_mount(mount_check):
    """수집 때 장착 확인 결과 → MOUNTS 이름. 알 수 없으면 None."""
    if not mount_check:
        return None
    if mount_check.get("mount") == "flange":
        return "flange"
    if mount_check.get("mount") == "wrist" and mount_check.get("sign") in (1, -1):
        return "wrist+" if mount_check["sign"] == 1 else "wrist-"
    return None


def load(path):
    if os.path.isdir(path):
        path = os.path.join(path, "samples.json")
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    records, names = [], []
    for s in data["samples"]:
        T_cb = np.eye(4)
        T_cb[:3, :3], _ = cv2.Rodrigues(np.array(s["rvec"], np.float64))
        T_cb[:3, 3] = s["tvec"]
        records.append((hm.pose_to_T(s["position"], s["orientation"]), float(s["joint"][5]), T_cb))
        names.append(s["name"])
    return path, names, records, data.get("mount_check")


def leave_one_out(samples, method):
    """자세 하나를 뺄 때 흩어짐이 얼마나 줄어드는지. 크게 줄면 그 자세가 의심스럽다."""
    out = []
    for k in range(len(samples)):
        rest = samples[:k] + samples[k + 1:]
        try:
            out.append(hm.solve(rest)["methods"][method]["spread_mm"])
        except (ValueError, KeyError):
            out.append(float("nan"))
    return out


def report(names, records, mount_check):
    out = hm.solve_mount(records)
    recorded = recorded_mount(mount_check)
    mount = recorded if recorded in out["results"] else out["mount"]
    print(f"자세 {len(records)}개. 장착 확인 기록: {mount_check}")
    print("장착 방식별 흩어짐:")
    for name, r in out["results"].items():
        m = r["methods"][r["best"]]
        mark = " ← 사용" if name == mount else ""
        print(f"  {name:7s} {m['spread_mm']:7.2f} mm / {m['spread_deg']:.2f}°{mark}")
    if recorded is None:
        print("  (장착 확인 기록이 없어 흩어짐이 가장 작은 방식을 씀)")
    elif recorded != out["mount"]:
        print(f"  주의: 기록({recorded})과 흩어짐 최소({out['mount']})가 다릅니다")

    result = out["results"][mount]
    best = result["best"]
    print(f"\n{mount} 방식의 풀이:")
    for name, m in result["methods"].items():
        pos, ori = hm.T_to_pose(m["X"])
        mark = " ← 사용" if name == best else ""
        print(f"  {name:8s} 위치 {np.round(pos, 1).tolist()} mm, 회전 {np.round(ori, 2).tolist()} deg, "
              f"흩어짐 {m['spread_mm']:.2f} mm / {m['spread_deg']:.2f}°{mark}")

    samples = hm.hand_samples(records, mount)
    boards = hm.board_in_base(samples, result["methods"][best]["X"])
    center = np.mean([B[:3, 3] for B in boards], axis=0)
    print("\n자세별 보정판 위치 차이(평균에서, mm)와 하나 뺐을 때 흩어짐:")
    loo = leave_one_out(samples, best) if len(samples) > 4 else [float("nan")] * len(samples)
    for name, B, l in zip(names, boards, loo):
        print(f"  {name}: {np.linalg.norm(B[:3, 3] - center):6.2f}   (빼면 {l:.2f})")
    return mount, result


def main():
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    path, names, records, mount_check = load(sys.argv[1])
    mount, result = report(names, records, mount_check)
    best = result["best"]
    m = result["methods"][best]
    pos, ori = hm.T_to_pose(m["X"])
    out = {"mount": mount, "q6_sign": hm.MOUNTS[mount], "formula": FORMULAS[mount], "method": best,
           "hand_to_camera": {"position": pos, "orientation": ori, "matrix": m["X"].tolist()},
           "spread_mm": m["spread_mm"], "spread_deg": m["spread_deg"], "samples": len(records),
           "note": "q6 = 6축 각도(deg). 회전은 R = Rz*Ry*Rx (deg), 위치 mm"}
    out_path = os.path.join(os.path.dirname(path), "hand_eye_result.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print("\n저장:", out_path)


if __name__ == "__main__":
    main()

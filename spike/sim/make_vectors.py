"""가상 웹페이지(sim_core.js)가 파이썬 실제 코드와 같은 답을 내는지 맞춰 볼 기준값 → vectors.json.
실행: .\.venv\Scripts\python.exe spike/sim/make_vectors.py   그다음  node spike/sim/test_core.js
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path[:0] = [os.path.join(REPO, "spike", "vision"), os.path.join(REPO, "spike", "point"),
                os.path.join(REPO, "spike", "calib")]
import grasp_plan as gp  # noqa: E402
import handeye_math as hm  # noqa: E402
import pick_place as pp  # noqa: E402

HOME = ([231.9, -122.1, 395.1], [180.0, 0.0, -110.65])
HOME_T = hm.pose_to_T(*HOME)


def T_list(T):
    return np.round(T, 6).tolist()


def main():
    X, sign = pp.load_mount()
    out = {"X": X.tolist(), "sign": sign, "home": HOME, "bins": {k: b.point.tolist() for k, b in pp.DEFAULT_BINS.items()}}
    c = pp.PickConfig(tip_offset=(0.0, 0.0))
    out["check_pose"] = {k: T_list(pp.check_pose(b, HOME_T, c)) for k, b in pp.DEFAULT_BINS.items()}
    out["q6"] = [{"pos": p, "ori": o, "q6": pp.estimate_q6(hm.pose_to_T(p, o), HOME_T, pp.HOME_Q6, 1)}
                 for p, o in (([246.7, -149.1, 302.1], [178.2, -0.2, -94.2]), ([331.2, -152.3, 312.0], [-171.9, 0.6, -95.2]),
                              ([150.0, 230.0, 300.0], [180.0, 0.0, -110.65]), ([170.0, -360.0, 300.0], [180.0, 0.0, -30.0]))]
    out["yaw_to_rz"] = [[y, gp.yaw_to_rz(y, -110.65)] for y in (0.0, 30.0, 75.0, 90.0, 120.0, 179.0)]
    seqs = []
    for cls, center, yaw, open_w, air, top, tilt in (("can", [300.0, -60.0, 23.0], 30.0, 75.0, 0.0, 40.0, 0.0),
                                                     ("paper_cup", [380.0, -90.0, 20.0], 90.0, 68.0, 100.0, 40.0, 0.0),
                                                     ("plastic_bottle", [200.0, -80.0, 23.0], 0.0, 75.0, 0.0, 60.0, 0.0),
                                                     ("can", [250.0, -150.0, 23.0], 150.0, 75.0, 0.0, 200.0, 0.0),
                                                     ("can", [326.0, -83.0, 22.9], 95.6, 75.0, 0.0, 50.0, 40.0),
                                                     ("can", [330.0, -40.0, 22.9], 150.0, 75.0, 100.0, 50.0, -35.0),
                                                     ("paper_cup", [300.0, -120.0, 19.9], 5.6, 68.0, 0.0, 50.0, 20.0)):
        g = gp.Grasp(0, cls, np.array(center), yaw, open_w, state="clear", tilt=tilt)
        steps, problems = pp.pick_sequence(g, HOME_T, pp.DEFAULT_BINS, pp.PickConfig(tip_offset=(0.0, 0.0), air=air), top,
                                           (X, sign), pp.HOME_Q6)
        seqs.append({"cls": cls, "center": center, "yaw": yaw, "open_w": open_w, "air": air, "top": top, "tilt": tilt,
                     "problems": problems,
                     "steps": [{"kind": s.kind, "label": s.label, "n": len(s.poses),
                                "first": T_list(s.poses[0]) if s.poses else None,
                                "last": T_list(s.poses[-1]) if s.poses else None,
                                "arg": s.arg if not isinstance(s.arg, np.generic) else float(s.arg)} for s in steps]})
    out["sequences"] = seqs
    spec = gp.GripperSpec()
    out["boxes"] = [{"center": ctr, "yaw": yaw, "open_w": w, "tilt": t,
                     "corners": [np.round(gp.box_corners(b), 6).tolist() for b in
                                 gp.gripper_boxes(gp.Grasp(0, "can", np.array(ctr), yaw, w, tilt=t), spec)]}
                    for ctr, yaw, w, t in (([326.0, -83.0, 22.9], 95.6, 75.0, 0.0), ([326.0, -83.0, 22.9], 95.6, 75.0, 40.0),
                                           ([300.0, -100.0, 19.9], 170.0, 68.0, -30.0))]
    out["tilts"] = list(gp.TILTS)
    with open(os.path.join(HERE, "vectors.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print("vectors.json:", len(seqs), "sequences")


if __name__ == "__main__":
    main()

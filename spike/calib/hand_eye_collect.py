"""핸드-아이 캘리브레이션 데이터 수집: PC가 로봇을 여러 자세로 옮기며 보정판을 찍는다.

순서
  1. 카메라 연결(그룹 123) → 지금 자세에서 보정판을 찍어 깊이를 잰다.
  2. 로봇 연결(RobotSession, 속도 10%) → 지금 플랜지 자세를 시작점으로 자세 16개를 계획하고 표로 보여 준다.
     --dry-run이면 여기서 끝난다(로봇을 움직이지 않음).
  3. 'yes' 입력 → 위로 10mm 이동해 move_linear가 플랜지 기준인지 확인하고 되돌아온다.
  4. 자세마다 80mm/20° 이하로 나눠 이동 → 1초 기다린 뒤 플랜지 자세와 사진 저장.
  5. 시작 자세로 돌아온다. 결과: spike/calib/output/handeye_<시각>/samples.json

정지: 미리보기 창에서 Esc, 또는 터미널에서 Ctrl+C. 비상정지 담당자가 반드시 옆에 있어야 한다.

실행: .\.venv\Scripts\python.exe spike/calib/hand_eye_collect.py [--dry-run]
"""
import argparse
import json
import math
import os
import sys
import time
from datetime import datetime

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "camera"))
sys.path.insert(0, REPO)

import handeye_math as hm  # noqa: E402

ARRIVE_MM = 1.0
ARRIVE_DEG = 0.5
STALL_SEC = 3.0      # 이만큼 목표 쪽으로 다가가지 않으면 정지
MOVE_TIMEOUT = 90.0
SETTLE_SEC = 1.0     # 도착 뒤 흔들림이 가라앉기를 기다림
MIN_CORNERS = 12
STEP_MM = 80.0       # safety 제한 100mm / 30°보다 여유를 둔다
STEP_DEG = 20.0


class Abort(Exception):
    """str()이 중단 사유다. 던지기 전에 이미 정지를 보냈다."""


def _gap(status, position, orientation):
    mm = math.dist(status.position, position)
    deg = max(hm.angle_diff(a, b) for a, b in zip(status.orientation, orientation))
    return mm, deg


class Mover:
    """move_linear 하나를 보내고 도착할 때까지 지켜본다. 이상하면 정지를 보내고 Abort."""

    def __init__(self, session, clock=time.monotonic, sleep=time.sleep, stop_requested=lambda: False):
        self.session = session
        self.clock = clock
        self.sleep = sleep
        self.stop_requested = stop_requested

    def _abort(self, reason):
        self.session.stop()
        raise Abort(reason)

    def move(self, position, orientation):
        position, orientation = [float(v) for v in position], [float(v) for v in orientation]
        self.session.drain_notices()
        self.session.move_linear(position, orientation)
        start = last_progress = self.clock()
        best_mm, best_deg = _gap(self.session.status(), position, orientation)
        progressed = False
        while True:
            if self.stop_requested():
                self._abort("Esc로 정지했습니다")
            self.session.tick()
            notices = self.session.drain_notices()
            if notices:
                self._abort(notices[0])
            view = self.session.view()
            if view.warnings:
                self._abort(view.warnings[0])
            status = self.session.status()
            now = self.clock()
            mm, deg = _gap(status, position, orientation)
            if mm <= ARRIVE_MM and deg <= ARRIVE_DEG and not status.moving:
                return status
            if mm < best_mm - 0.3 or deg < best_deg - 0.1:
                best_mm, best_deg = min(mm, best_mm), min(deg, best_deg)
                last_progress, progressed = now, True
            if now - last_progress > STALL_SEC:
                self._abort("목표에 도착하지 않고 멈췄습니다" if progressed else
                            "명령을 보냈지만 팔이 움직이지 않습니다. 직접교시 모드가 켜져 있으면 끄세요.")
            if now - start > MOVE_TIMEOUT:
                self._abort("이동 시간이 너무 깁니다")
            self.sleep(0.05)


def frame_check_error(before, after, dz):
    delta = np.subtract(after, before)
    if np.linalg.norm(delta - [0, 0, dz]) > 2.0:
        return (f"위로 {dz:g}mm 명령에 실제 이동 {np.round(delta, 1).tolist()}mm. "
                "move_linear 기준이 플랜지가 아닌 것 같습니다")
    return None


# ---------------- 카메라 ----------------

class BoardCamera:
    def __init__(self):
        from mecheye.area_scan_3d_camera import Camera, CameraIntrinsics
        from camera_group import use_group
        from check_charuco import load_board
        self.board, self.spec = load_board()
        self.detector = cv2.aruco.CharucoDetector(self.board)
        infos = Camera.discover_cameras()
        if not infos:
            raise SystemExit("카메라를 찾지 못했습니다")
        self.cam = Camera()
        self._ok(self.cam.connect(infos[0]), "카메라 연결")
        use_group(self.cam)
        intr = CameraIntrinsics()
        self._ok(self.cam.get_camera_intrinsics(intr), "내부 파라미터")
        m, d = intr.texture.camera_matrix, intr.texture.camera_distortion
        self.K = np.array([[m.fx, 0, m.cx], [0, m.fy, m.cy], [0, 0, 1]], np.float64)
        self.dist = np.array([d.k1, d.k2, d.p1, d.p2, d.k3], np.float64)

    @staticmethod
    def _ok(err, what):
        if not err.is_ok():
            raise SystemExit(f"{what} 실패: {err.error_description}")

    def capture(self):
        from mecheye.area_scan_3d_camera import ColorTypeOf2DCamera_Color, Frame2D
        frame = Frame2D()
        self._ok(self.cam.capture_2d(frame), "2D 촬영")
        img = (frame.get_color_image() if frame.color_type() == ColorTypeOf2DCamera_Color
               else frame.get_gray_scale_image()).data().copy()
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR) if img.ndim == 2 else img

    def detect(self, img):
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        cc, ci, _, _ = self.detector.detectBoard(gray)
        n = 0 if ci is None else len(ci)
        if n < 6:
            return {"corners": n}
        cc, ci = cc.reshape(-1, 1, 2).astype(np.float32), ci.reshape(-1, 1)
        obj, imgp = self.board.matchImagePoints(cc, ci)
        _, rvec, tvec = cv2.solvePnP(obj, imgp, self.K, self.dist)
        proj, _ = cv2.projectPoints(obj, rvec, tvec, self.K, self.dist)
        rms = float(np.sqrt(np.mean(np.sum((proj.reshape(-1, 2) - imgp.reshape(-1, 2)) ** 2, axis=1))))
        return {"corners": n, "rvec": rvec.ravel().tolist(), "tvec": tvec.ravel().tolist(), "rms": rms,
                "cc": cc, "ci": ci}

    def board_center_depth(self, det):
        R, _ = cv2.Rodrigues(np.array(det["rvec"]))
        center = [self.spec["cols"] * self.spec["square_mm"] / 2, self.spec["rows"] * self.spec["square_mm"] / 2, 0]
        return float((R @ center + np.array(det["tvec"]))[2])

    def close(self):
        self.cam.disconnect()


def show(img, det, text):
    out = img.copy()
    if det.get("corners", 0) >= 6:
        cv2.aruco.drawDetectedCornersCharuco(out, det["cc"], det["ci"], (0, 0, 255))
    out = cv2.resize(out, None, fx=0.6, fy=0.6)
    cv2.putText(out, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(out, "Esc = stop", (10, out.shape[0] - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
    cv2.imshow("hand-eye", out)
    cv2.waitKey(1)


# ---------------- 로봇 ----------------

def connect_robot(host, speed):
    import teach.remote_path  # noqa: F401
    from session import RobotSession
    session = RobotSession(log_dir=os.path.join(REPO, "spike", "robot", "logs"))
    session.connect(host, 20001)
    deadline = time.monotonic() + 15
    while time.monotonic() < deadline:
        session.tick()
        for line in session.drain_notices():
            print("로봇:", line)
        view = session.view()
        if session.status() is not None and view.can_move:
            break
        time.sleep(0.1)
    else:
        warnings = session.view().warnings
        session.shutdown()
        raise SystemExit(f"로봇이 이동 가능한 상태가 아닙니다: {warnings}")
    if speed != 0.10:
        session.set_speed(speed)
        time.sleep(1.0)
        for line in session.drain_notices():
            print("로봇:", line)
    return session


def esc_pressed():
    return (cv2.waitKey(1) & 0xFF) == 27


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="192.168.10.100")
    ap.add_argument("--speed", type=float, default=0.10)
    ap.add_argument("--cam-offset", type=float, default=60.0,
                    help="플랜지 면에서 카메라 광학 중심까지 대략 거리(mm). 회전 중심 깊이에만 쓴다")
    ap.add_argument("--z-drop", type=float, default=150.0,
                    help="시작 높이보다 이만큼 아래로는 가지 않는다(mm). 기울이면 플랜지는 내려가지만 보정판까지 거리는 유지된다(최악 약 360mm)")
    ap.add_argument("--dry-run", action="store_true", help="계획만 보여 주고 로봇은 움직이지 않는다")
    args = ap.parse_args()

    cam = BoardCamera()
    img = cam.capture()
    det = cam.detect(img)
    if det["corners"] < MIN_CORNERS:
        cam.close()
        raise SystemExit(f"시작 자세에서 보정판 코너가 {det['corners']}개뿐입니다(최소 {MIN_CORNERS}). 보정판이 화면 가운데 오게 하세요.")
    board_z = cam.board_center_depth(det)
    depth = board_z + args.cam_offset
    print(f"시작 사진: 코너 {det['corners']}, 보정판 중심 깊이 {board_z:.0f}mm → 회전 중심 플랜지 Z {depth:.0f}mm")

    session = connect_robot(args.host, args.speed)
    try:
        run(args, cam, session, img, det, depth)
    except (Abort, KeyboardInterrupt) as exc:
        session.stop()
        print("\n중단:", exc if str(exc) else "Ctrl+C")
    finally:
        session.shutdown()
        session.close()
        cam.close()
        cv2.destroyAllWindows()


def run(args, cam, session, img, det, depth):
    import safety
    status = session.status()
    start_T = hm.pose_to_T(status.position, status.orientation)
    views = hm.default_views()
    targets = [hm.view_pose(start_T, depth, v) for v in views]
    z_floor = start_T[2, 3] - args.z_drop
    problems = dict(hm.check_targets(targets, z_floor, safety.MAX_REACH))

    print(f"\n시작 플랜지 {np.round(status.position, 1).tolist()} {np.round(status.orientation, 1).tolist()}, "
          f"높이 하한 {z_floor:.0f}mm, 속도 {args.speed * 100:.0f}%")
    print(" no  방향  기울기  회전   다가감 |  플랜지 x      y      z  | 나눔  비고")
    prev, plan = start_T, []
    for i, (v, T) in enumerate(zip(views, targets)):
        if i in problems:
            print(f" {i + 1:2d} {v.direction:5.0f} {v.tilt:6.0f} {v.spin:6.0f} {v.dz:7.0f} |  건너뜀: {problems[i]}")
            continue
        steps = hm.interpolate(prev, T, depth, STEP_MM, STEP_DEG)
        x, y, z = T[:3, 3]
        print(f" {i + 1:2d} {v.direction:5.0f} {v.tilt:6.0f} {v.spin:6.0f} {v.dz:7.0f} | {x:7.1f} {y:7.1f} {z:7.1f} | {len(steps):3d}")
        plan.append((i, v, steps))
        prev = T
    back = hm.interpolate(prev, start_T, depth, STEP_MM, STEP_DEG)
    print(f" 시작 자세로 복귀: {len(back)}번 나눔")
    if args.dry_run:
        print("\n--dry-run: 로봇을 움직이지 않고 끝냅니다.")
        return

    answer = input("\n비상정지 담당자가 준비됐고 주변이 비어 있으면 yes 입력: ").strip().lower()
    if answer != "yes":
        print("시작하지 않았습니다.")
        return

    out_dir = os.path.join(HERE, "output", "handeye_" + datetime.now().strftime("%Y%m%d_%H%M%S"))
    os.makedirs(out_dir)
    mover = Mover(session, stop_requested=esc_pressed)

    # 좌표 기준 확인: 베이스 Z로 위로 10mm
    pos0, ori0 = list(status.position), list(status.orientation)
    up = [pos0[0], pos0[1], pos0[2] + 10.0]
    after = mover.move(up, ori0)
    err = frame_check_error(pos0, after.position, 10.0)
    if err:
        raise Abort(err)
    print("좌표 기준 확인: move_linear는 플랜지 기준 (위로 10mm 일치)")
    mover.move(pos0, ori0)

    samples = []

    def record(name, view):
        time.sleep(SETTLE_SEC)
        s = session.status()
        image = cam.capture()
        d = cam.detect(image)
        ok = d["corners"] >= MIN_CORNERS and d.get("rms", 99) < 1.0
        show(image, d, f"{name}: corners {d['corners']} {'saved' if ok else 'skipped'}")
        cv2.imwrite(os.path.join(out_dir, f"{name}.png"), image)
        print(f"  {name}: 코너 {d['corners']}, 재투영 {d.get('rms', float('nan')):.2f}px → {'저장' if ok else '건너뜀'}")
        if ok:
            samples.append({"name": name, "view": view, "position": list(s.position),
                            "orientation": list(s.orientation), "joint": list(s.joint),
                            "corners": d["corners"], "rms": d["rms"], "rvec": d["rvec"], "tvec": d["tvec"],
                            "image": f"{name}.png"})
        save(out_dir, cam, start_T, depth, samples)

    show(img, det, "start")
    record("v00", None)
    for i, v, steps in plan:
        print(f"자세 {i + 1}/{len(views)}")
        for T in steps:
            mover.move(*hm.T_to_pose(T))
        record(f"v{i + 1:02d}", v.__dict__)
    print("시작 자세로 돌아갑니다")
    for T in back:
        mover.move(*hm.T_to_pose(T))
    print(f"\n완료: 자세 {len(samples)}개 저장 → {os.path.join(out_dir, 'samples.json')}")
    print(f"계산: .\\.venv\\Scripts\\python.exe spike/calib/hand_eye_solve.py \"{out_dir}\"")


def save(out_dir, cam, start_T, depth, samples):
    pos, ori = hm.T_to_pose(start_T)
    data = {"board": cam.spec, "K": cam.K.tolist(), "dist": cam.dist.tolist(),
            "start": {"position": pos, "orientation": ori}, "pivot_depth": depth,
            "euler": "R = Rz*Ry*Rx (deg), position = flange (mm)", "samples": samples}
    with open(os.path.join(out_dir, "samples.json"), "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()

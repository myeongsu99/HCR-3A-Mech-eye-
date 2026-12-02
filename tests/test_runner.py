"""반복 사이클 상태 기계: 시작·일시정지·계속·긴급정지·연결 끊김. 시뮬레이터 로봇과 가짜 사이클 부품을 쓴다."""
import threading
import time
import unittest
from types import SimpleNamespace

import numpy as np

from trashsort.core import cell as pp
from trashsort.core import geometry as hm
from trashsort.core import kin
from trashsort.core import runner as rn
from trashsort.drivers.hcr3a import HCR3A_MODEL
from trashsort.drivers.sim import SimRobot

HOME_POS = [231.9, -122.1, 395.1]
HOME_ORI = [180.0, 0.0, -110.65]


class sim:                                       # 시제품 시험 본문의 이름 그대로
    HOME_POS = HOME_POS
    HOME_ORI = HOME_ORI

    @staticmethod
    def FakeSession(joint=None, move_time=0.4):
        return SimRobot(HCR3A_MODEL, joint=joint, move_time=move_time)


ORI = sim.HOME_ORI
HOME_T = hm.pose_to_T(sim.HOME_POS, ORI)


def pose(x, y, z):
    return hm.pose_to_T([x, y, z], ORI)


def wait_for(cond, timeout=10.0):
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout:
        if cond():
            return True
        time.sleep(0.02)
    return False


class FakeCell:
    """shots: 차례로 돌려줄 Shot(마지막 것을 계속). plans: 물건 종류 → (단계, 문제)."""

    def __init__(self, shots, plans, air=100.0):
        self.shots, self.plans = list(shots), plans
        self.c = SimpleNamespace(air=air)
        self.bins = {"can": SimpleNamespace(point=np.array([240.0, -360.0, 135.0]))}
        self.home = (sim.HOME_POS, ORI)
        self.home_T = HOME_T
        self.gripper = SimpleNamespace(open=lambda w: None, close=lambda f: None)
        self.shoot_count = 0
        self.look_count = 0
        self.session = None

    def at_home(self):
        return np.linalg.norm(np.array(self.session.state().position) - sim.HOME_POS) <= 2.0

    def shoot(self):
        self.shoot_count += 1
        return self.shots[0] if len(self.shots) == 1 else self.shots.pop(0)

    def look(self, mark=None):
        self.look_count += 1
        self.last_mark = mark
        return self.shots[0] if len(self.shots) == 1 else self.shots.pop(0)

    def plan(self, g, top):
        p = self.plans[g.cls]
        return p(g) if callable(p) else p                 # 종류별 함수면 잡기마다 다른 계획

    def look_in_bin(self, cls):
        return {"verdict": "missing", "vis": np.zeros((4, 4, 3), np.uint8)}


def grasp(cls, x=300.0, y=-80.0):
    return SimpleNamespace(cls=cls, center=np.array([x, y, 20.0]), state="clear", tilt=0.0, score=1.0)


def shot(objs):
    return pp.Shot(view=np.zeros((4, 4, 3), np.uint8), grasps=[grasp(c, x, y) for c, x, y in objs], top=40.0,
                   objects=[(c, np.array([x, y])) for c, x, y in objs])


def move(*pts):
    return pp.Step("move", [pose(*p) for p in pts], label="이동")


CYCLE = [move((260, -110, 380), (290, -100, 370)), pp.Step("open", [], 80.0, "벌리기"),
         move((260, -110, 380), tuple(sim.HOME_POS))]


def make(shots, plans, joint=None, move_time=0.05, air=100.0):
    s = sim.FakeSession(joint=joint, move_time=move_time)
    cell = FakeCell(shots, plans, air)
    cell.session = s
    r = rn.Runner(lambda log: cell, s, wait_sec=0.05)
    return r, s, cell


class RunnerTests(unittest.TestCase):
    def tearDown(self):
        if hasattr(self, "r"):
            self.r.estop()
            self.r.join(5.0)

    def test_start_requires_home(self):
        self.r, s, _ = make([shot([])], {})
        s.place([300.0, -100.0, 380.0])
        ok, msg = self.r.start()
        self.assertFalse(ok)
        self.assertIn("홈으로 먼저", msg)
        self.assertEqual(self.r.snapshot()["state"], "준비")

    def test_runs_cycle_and_waits_for_removal(self):
        self.r, s, cell = make([shot([("can", 300, -80)])], {"can": (CYCLE, [])})
        self.assertTrue(self.r.start()[0])
        self.assertTrue(wait_for(lambda: "치워" in self.r.snapshot()["reason"]))
        self.assertEqual(self.r.snapshot()["state"], "대기")
        self.assertGreaterEqual(len(s.moves), 4)
        n = len(s.moves)
        cell.shots = [shot([])]                                     # 사람이 치움
        self.assertTrue(wait_for(lambda: "집을 물건 없음" in self.r.snapshot()["reason"]))
        self.assertEqual(len(s.moves), n)                          # 치운 뒤 새 사이클 없음(물건 없음)

    def test_lamp_gripper_confirmation_is_logged(self):
        from trashsort.drivers.gripper import IoGripper
        from trashsort.drivers.sim import SimPlcIo
        self.r, s, cell = make([shot([("can", 300, -80)])], {"can": (CYCLE, [])})
        cell.gripper = IoGripper(SimPlcIo(delay=0.0), timeout=1.0)
        self.assertTrue(self.r.start()[0])
        self.assertTrue(wait_for(lambda: "치워" in self.r.snapshot()["reason"]))
        self.assertTrue(any(line.endswith(" 그리퍼 열림 확인") for line in self.r.snapshot()["log"]), self.r.snapshot()["log"])

    def test_lamp_gripper_failure_pauses_with_reason_and_resume_retries(self):
        from trashsort.drivers.gripper import IoGripper
        from trashsort.drivers.sim import SimPlcIo
        self.r, s, cell = make([shot([("can", 300, -80)])], {"can": (CYCLE, [])})
        io = SimPlcIo(delay=0.0)
        io.set_do = lambda n, on: None                       # PLC가 응답하지 않음
        cell.gripper = IoGripper(io, timeout=0.1)
        self.assertTrue(self.r.start()[0])
        self.assertTrue(wait_for(lambda: self.r.snapshot()["state"] == "일시정지"))
        self.assertIn("그리퍼 열림 확인 실패", self.r.snapshot()["reason"])
        err = [line for line in self.r.snapshot()["log"] if "확인 실패" in line]
        self.assertTrue(err and all(" 오류: 그리퍼 열림 확인 실패" in line and "Error" not in line for line in err), err)
        del io.set_do                                         # 배선을 고침
        self.assertTrue(self.r.resume()[0])
        self.assertTrue(wait_for(lambda: "치워" in self.r.snapshot()["reason"]))
        self.assertTrue(any(line.endswith(" 그리퍼 열림 확인") for line in self.r.snapshot()["log"]), self.r.snapshot()["log"])

    def test_pause_stops_and_resume_continues_from_next_target(self):
        pts = [(250, -115, 390), (270, -110, 385), (290, -105, 380), (310, -100, 375), (330, -95, 370)]
        self.r, s, _ = make([shot([("can", 300, -80)])], {"can": ([move(*pts)], [])}, move_time=0.3)
        s.on_move = lambda n, p: n == 3 and threading.Thread(target=self.r.pause).start()
        self.r.start()
        self.assertTrue(wait_for(lambda: self.r.snapshot()["state"] == "일시정지"))
        self.assertIn("사람", self.r.snapshot()["reason"])
        sent = len(s.moves)
        self.assertEqual(sent, 3)
        s.on_move = None
        self.assertTrue(self.r.resume()[0])
        self.assertTrue(wait_for(lambda: self.r.snapshot()["state"] == "대기"))
        after = [tuple(np.round(p, 1)) for p in s.moves[sent:]]
        self.assertNotIn((250.0, -115.0, 390.0), after)
        self.assertNotIn((270.0, -110.0, 385.0), after)
        self.assertIn((330.0, -95.0, 370.0), after)
        self.assertEqual(after[0], (290.0, -105.0, 380.0))         # 못 간 3번째 목표부터

    def test_resume_after_pause_on_way_home_refuses_mid_air(self):
        """홈으로 가는 도중(못 잡아 돌아갈 때도 같음) 일시정지 → [계속]: 이어 갈 사이클이 없으니 공중에서 사진 찍고
        다음 사이클로 가면 안 된다. 홈으로 먼저 옮기라고 거절."""
        self.r, s, cell = make([shot([("can", 300, -80)])], {"can": (CYCLE, [])}, move_time=0.2)
        s.place([380.0, -40.0, 380.0])                             # 홈에서 약 170mm → 직선 3걸음
        s.on_move = lambda n, p: n == 1 and threading.Thread(target=self.r.pause).start()
        self.assertTrue(self.r.go_home()[0])
        self.assertTrue(wait_for(lambda: self.r.snapshot()["state"] == "일시정지"))
        self.assertTrue(wait_for(lambda: not self.r._worker.is_alive(), 5.0))
        s.on_move = None
        ok, msg = self.r.resume()
        self.assertFalse(ok)
        self.assertIn("홈으로", msg)
        time.sleep(0.3)
        self.assertEqual(cell.shoot_count, 0)
        self.assertTrue(self.r.go_home()[0])                       # 홈으로는 그대로 됨
        self.assertTrue(wait_for(lambda: self.r.snapshot()["reason"] == "홈 도착"))

    def test_estop_from_other_thread_blocks_moves(self):
        pts = [(250, -115, 390), (270, -110, 385), (290, -105, 380)]
        self.r, s, _ = make([shot([("can", 300, -80)])], {"can": ([move(*pts)], [])}, move_time=0.5)
        s.on_move = lambda n, p: n == 1 and threading.Thread(target=self.r.estop).start()
        self.r.start()
        self.assertTrue(wait_for(lambda: self.r.snapshot()["state"] == "긴급정지"))
        self.assertGreaterEqual(s.stop_calls, 1)
        n = len(s.moves)
        time.sleep(0.5)
        self.assertEqual(len(s.moves), n)
        for cmd in (self.r.start, self.r.resume, self.r.go_home):
            self.assertFalse(cmd()[0])
        self.assertTrue(self.r.reset()[0])
        self.assertEqual(self.r.snapshot()["state"], "일시정지")
        self.assertEqual(len(s.moves), n)

    def test_rejection_pauses_with_reason(self):
        self.r, s, _ = make([shot([("can", 300, -80)])], {"can": (CYCLE, [])})
        s.fail_next("move_linear 거부: The motion with given parameters is not runnable, there might be singular points")
        self.r.start()
        self.assertTrue(wait_for(lambda: self.r.snapshot()["state"] == "일시정지"))
        self.assertIn("거부", self.r.snapshot()["reason"])

    def test_link_loss_pauses_and_never_auto_resumes(self):
        pts = [(250, -115, 390), (270, -110, 385), (290, -105, 380)]
        self.r, s, _ = make([shot([("can", 300, -80)])], {"can": ([move(*pts)], [])}, move_time=0.3)
        s.on_move = lambda n, p: n == 1 and s.set_warning("정지되지 않았을 수 있음, 펜던트 비상정지 사용")
        self.r.start()
        self.assertTrue(wait_for(lambda: self.r.snapshot()["state"] == "일시정지"))
        self.assertIn("펜던트", self.r.snapshot()["reason"])
        s.on_move = None
        s.set_warning(None)
        n = len(s.moves)
        time.sleep(1.0)
        self.assertEqual(len(s.moves), n)
        self.assertEqual(self.r.snapshot()["state"], "일시정지")

    def test_unreachable_plan_skips_object(self):
        bad = ([move((152.2, -326.5, 447.3))], ["확인 자세로: 12번째 자세 (152, -326, 447): 닿지 않음"])
        self.r, s, _ = make([shot([("can", 300, -80), ("paper_cup", 340, -60)])], {"can": bad, "paper_cup": (CYCLE, [])})
        self.r.start()
        self.assertTrue(wait_for(lambda: "치워" in self.r.snapshot()["reason"]))
        snap = self.r.snapshot()
        self.assertEqual(snap["target"]["cls"], "paper_cup")
        self.assertTrue(any("닿지 않음" in line for line in snap["log"]))

    def test_pause_during_slow_shot_stays_paused(self):
        """첫 촬영(모델 불러오기 약 20초) 중 일시정지해도, 촬영이 끝난 스레드가 상태를 '실행'으로 덮어쓰지 않는다."""
        self.r, s, cell = make([shot([("can", 300, -80)])], {"can": (CYCLE, [])})
        slow = cell.shoot
        cell.shoot = lambda: (time.sleep(0.6), slow())[1]
        self.r.start()
        time.sleep(0.2)
        self.assertTrue(self.r.pause("화면 연결 끊김")[0])
        time.sleep(1.0)
        snap = self.r.snapshot()
        self.assertEqual(snap["state"], "일시정지")
        self.assertEqual(snap["reason"], "화면 연결 끊김")
        self.assertEqual(len(s.moves), 0)
        self.assertTrue(self.r.resume()[0])

    def test_resume_while_analysis_finishes_says_to_wait(self):
        """분석 중 일시정지 → 바로 [계속]: 분석이 끝나야 한다고 알려 주고, 끝난 뒤에는 계속된다."""
        self.r, s, cell = make([shot([("can", 300, -80)])], {"can": (CYCLE, [])})
        slow = cell.shoot
        cell.shoot = lambda: (time.sleep(3.0), slow())[1]
        self.r.start()
        time.sleep(0.2)
        self.assertTrue(self.r.pause("사람이 정지")[0])
        ok, msg = self.r.resume()
        self.assertFalse(ok)
        self.assertIn("분석", msg)
        self.assertIn("다시 누르세요", msg)
        self.assertTrue(wait_for(lambda: not self.r._worker.is_alive(), 5.0))
        self.assertTrue(self.r.resume()[0])

    def test_estop_flag_is_set_before_stop_is_sent(self):
        """긴급정지: 정지 명령이 나가는 순간 이미 잠금 상태 → 그 뒤 사이클 쪽 이동은 막힘."""
        self.r, s, _ = make([shot([])], {})
        seen = []
        real_stop = s.stop
        s.stop = lambda: (seen.append(self.r.snapshot()["latched"]), real_stop())
        self.r.estop()
        self.assertEqual(seen, [True])

    def test_guarded_session_refuses_moves_after_estop(self):
        """확인을 지난 직후 긴급정지가 눌린 경우: 이동은 잠금 안에서 깃발을 다시 보고 보내지 않는다."""
        self.r, s, _ = make([shot([])], {})
        self.r.estop()
        g = self.r.guarded
        with self.assertRaises(rn._Stopped):
            g.move_linear([250.0, -115.0, 390.0], ORI)
        with self.assertRaises(rn._Stopped):
            g.move_joint(HCR3A_MODEL.home_joint)
        self.assertEqual(s.moves, [])
        self.assertIs(self.r.mover.robot, g)                     # 사이클 이동은 이 통로로만

    def test_snapshot_says_virtual_or_real(self):
        """화면에 가상(--sim)/실물을 크게 보여 주기 위해 snapshot에 source가 있어야 한다. 기본은 실물."""
        s = sim.FakeSession(move_time=0.05)
        cell = FakeCell([shot([])], {})
        cell.session = s
        self.assertEqual(rn.Runner(lambda log: cell, s).snapshot()["source"], "실물")
        self.assertEqual(rn.Runner(lambda log: cell, s, source="가상").snapshot()["source"], "가상")

    def test_removal_wait_uses_quick_look(self):
        """치웠는지 확인은 가벼운 촬영(look)으로 — 전체 촬영(shoot)은 잡기 계획까지 해서 더 오래 걸림."""
        self.r, s, cell = make([shot([("can", 300, -80)])], {"can": (CYCLE, [])})
        self.r.start()
        self.assertTrue(wait_for(lambda: "치워" in self.r.snapshot()["reason"]))
        self.assertTrue(wait_for(lambda: cell.look_count >= 2))
        self.assertEqual(cell.shoot_count, 1)

    def test_snapshot_has_camera_frame(self):
        """카메라는 6축 하우징에 달려 있다: 화면 카메라 = 플랜지 · Rz(−sign·q6) · X(손눈 보정)."""
        X = hm.pose_to_T([24.0, -93.0, -102.7], [-0.4, -5.7, -0.4])
        s = sim.FakeSession(move_time=0.05)
        cell = FakeCell([shot([])], {})
        cell.session = s
        snap = rn.Runner(lambda log: cell, s, mount=(X, 1)).snapshot()
        q = snap["joint"]
        want = hm.wrist_T(kin.link_frames(HCR3A_MODEL, q)[6], q[5], 1) @ X
        np.testing.assert_allclose(np.array(snap["camera"]).reshape(4, 4), want, atol=1e-6)
        self.assertIsNone(rn.Runner(lambda log: cell, s).snapshot()["camera"])     # 손눈 보정 없음 → 안 그림

    def test_reason_says_analysing_during_shot(self):
        """시작 뒤 사진 분석 동안 이유 칸에 분석 중이라고 보인다."""
        self.r, s, cell = make([shot([("can", 300, -80)])], {"can": (CYCLE, [])})
        slow = cell.shoot
        cell.shoot = lambda: (time.sleep(0.5), slow())[1]
        self.r.start()
        self.assertTrue(wait_for(lambda: "분석" in self.r.snapshot()["reason"], 0.4))

    def test_virtual_counts_moved_object_as_removed(self):
        """가상(--sim)은 같은 사진만 돌려줘 물건이 안 치워진다 → 옮긴 물건은 치운 것으로 치고 다음 물건으로."""
        s = sim.FakeSession(move_time=0.02)
        cell = FakeCell([shot([("can", 300, -80), ("paper_cup", 340, -60)])],
                        {"can": (CYCLE, []), "paper_cup": (CYCLE, [])})
        cell.session = s
        self.r = rn.Runner(lambda log: cell, s, wait_sec=0.05, source="가상")
        self.r.start()
        self.assertTrue(wait_for(lambda: "집을 물건 없음" in self.r.snapshot()["reason"]))
        log = " | ".join(self.r.snapshot()["log"])
        self.assertIn("캔 집어서", log)
        self.assertIn("종이컵 집어서", log)
        self.assertIn("가상", log)

    def test_run_home_uses_site_home_joint(self):
        """팔을 세운 자세에서 홈으로: 관절 이동 목표는 현장 설정의 홈 관절(cell.home_joint)."""
        q_site = list(HCR3A_MODEL.home_joint)
        q_site[5] += 5.0
        self.r, s, cell_ = make([shot([])], {}, joint=[0.0, -90.0, 90.0, -90.0, -90.0, 0.0])
        cell_.home_joint = q_site
        targets = []
        orig = s.move_joint
        s.move_joint = lambda q: (targets.append(list(q)), orig(q))[1]
        ok, _ = self.r.go_home()
        self.assertTrue(ok)
        self.assertTrue(wait_for(lambda: self.r.snapshot()["state"] == "준비", 30.0), self.r.snapshot()["reason"])
        self.assertTrue(targets, "관절 이동이 없었음")
        np.testing.assert_allclose(targets[-1], q_site, atol=1e-6)

    def test_disconnected_robot_refuses_start(self):
        robot = SimpleNamespace(state=lambda: None, model=HCR3A_MODEL, stop=lambda: None, events=lambda: [])
        cell = FakeCell([shot([])], {})
        cell.session = robot
        r = rn.Runner(lambda log: cell, robot, wait_sec=0.05)
        self.assertEqual(r.snapshot()["state"], "연결 안 됨")
        self.assertFalse(r.snapshot()["connected"])
        self.assertFalse(r.start()[0])

    def test_snapshot_has_workspace_and_meshes(self):
        s = sim.FakeSession(move_time=0.05)
        cell = FakeCell([shot([])], {})
        cell.session = s
        ws = {"table": {"x0": -25, "x1": 725, "y0": 120, "y1": -700, "z": -13}}
        snap = rn.Runner(lambda log: cell, s, workspace=ws).snapshot()
        self.assertEqual(snap["workspace"], ws)
        self.assertEqual(snap["meshes"], {"robot": "hcr3a", "camera": "nano-gl"})

    def test_snapshot_has_frames_and_position(self):
        self.r, s, _ = make([shot([])], {})
        snap = self.r.snapshot()
        self.assertEqual(len(snap["frames"]), 7)
        F = np.array(snap["frames"][-1]).reshape(4, 4)
        self.assertLess(np.linalg.norm(F[:3, 3] - snap["position"]), 1.0)
        self.assertLess(snap["home_mm"], 1.0)
        self.assertEqual(snap["mode"], "공중 연습")


if __name__ == "__main__":
    unittest.main()


# ---------------- 가상 그리퍼 운전 ----------------
from trashsort.core import grasp_plan as _gp       # noqa: E402
from trashsort.core import virtual_grip as _vg     # noqa: E402

VC = pp.PickConfig(air=0.0, tip_offset=(0.0, 0.0))


VRZ = sim.HOME_ORI[2]                             # 홈 rz: 닫는 방향이 이 각도, 캔 긴 축은 그 직각


def _can_scene(points=None):
    a = np.radians(VRZ + 90.0)
    T = np.eye(4)
    T[:2, :2] = [[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]
    T[:3, 3] = [300.0, -80.0, 32.5]
    pts = np.zeros((0, 3)) if points is None else np.asarray(points, float)
    return _vg.Scene([_vg.VObject("can", T, 120.0, 32.5, 32.5)], pts, np.full(len(pts), -1), np.zeros((len(pts), 3), np.uint8), 0.0)


def _virtual_cycle():
    down = pp.tool_T([300.0, -80.0, 27.5], VRZ, VRZ, 0.0, VC)
    pre = down.copy()
    pre[2, 3] += 80.0
    over = pp.tool_T([240.0, -360.0, 135.0], VRZ, VRZ, 0.0, VC)
    return [pp.Step("move", [pre], label="접근"), pp.Step("open", [], 75.0, "벌리기"),
            pp.Step("move", [down], label="하강"), pp.Step("close", [], "strong", "닫기"),
            pp.Step("move", [pre, over], label="통 위로"), pp.Step("open", [], 100.0, "놓기"),
            pp.Step("move", [over, HOME_T], label="홈으로")]


class VirtualRunnerTests(unittest.TestCase):
    def tearDown(self):
        if hasattr(self, "r"):
            self.r.estop()
            self.r.join(5.0)

    def make(self, points=None, source="가상"):
        from trashsort.drivers.gripper import FakeGripper
        s = sim.FakeSession(move_time=0.02)
        sh = shot([("can", 300, -80)])
        sh.scene = _can_scene(points)
        cell = FakeCell([sh], {"can": (_virtual_cycle(), [])})
        cell.session = s
        cell.c = VC
        cell.virtual = True
        cell.skip_xy = []
        cell.gripper = _vg.VirtualGripper(FakeGripper(0.0), s, _gp.GripperSpec(), VC, cell.bins)
        self.r = rn.Runner(lambda log: cell, s, wait_sec=0.05, source=source)
        return self.r, s, cell

    def logs(self):
        return "\n".join(self.r.snapshot()["log"])

    def test_virtual_logs_grasp_result_each_cycle(self):
        r, s, cell = self.make()
        self.assertTrue(r.start()[0])
        self.assertTrue(wait_for(lambda: "가상: 캔 → can 통" in self.logs()), self.logs())
        self.assertIn("가상 잡기 성공", self.logs())

    def test_virtual_failure_does_not_pause(self):
        r, s, cell = self.make()
        cell.shots[0].scene = _vg.Scene([], np.zeros((0, 3)), np.zeros(0, int), np.zeros((0, 3), np.uint8), 0.0)
        self.assertTrue(r.start()[0])
        self.assertTrue(wait_for(lambda: "가상 잡기 실패: 손가락 사이에 물건 없음" in self.logs()), self.logs())
        time.sleep(0.3)
        self.assertNotEqual(r.snapshot()["state"], "일시정지")

    def test_clearance_problem_skips_object(self):
        g = np.linspace(-20, 20, 9)
        tall = [[300 + a, -80 + b, 200.0] for a in g for b in g]
        r, s, cell = self.make(points=tall)
        self.assertTrue(r.start()[0])
        self.assertTrue(wait_for(lambda: "건너뜀 — 실물 여유 부족" in self.logs()), self.logs())
        self.assertEqual(len(s.moves), 0)

    def test_real_virtual_asks_to_remove_by_hand(self):
        r, s, cell = self.make(source="실물")
        self.assertTrue(r.start()[0])
        self.assertTrue(wait_for(lambda: r.snapshot()["reason"] == "가상 잡기 끝 — 홈 사진에 빨간 원으로 표시한 실물 캔을 집는 통에서 빼 주세요"),
                        r.snapshot()["reason"])

    def test_snapshot_has_vg_and_mode(self):
        r, s, cell = self.make()
        snap = r.snapshot()
        self.assertEqual(snap["mode"], "가상 그리퍼")
        self.assertIn("vg", snap)
        self.assertEqual(snap["vg"]["tries"], 0)

    def test_cloud_bytes_round_trip(self):
        import struct
        pts = [[300.0, -80.0, float(z)] for z in range(10)]
        r, s, cell = self.make(points=[[600.0, 0.0, 0.0]] + pts)
        self.assertIsNone(r.cloud())
        self.assertTrue(r.start()[0])
        self.assertTrue(wait_for(lambda: r.snapshot().get("cloud")))
        data = r.cloud()
        n = struct.unpack("<I", data[:4])[0]
        self.assertEqual(n, 11)
        self.assertEqual(len(data), 4 + 15 * n)


# ---------------- 잡기 재시도·미룬 물건 ----------------
def _vcycle_at(x, y):
    down = pp.tool_T([x, y, 27.5], VRZ, VRZ, 0.0, VC)
    pre = down.copy()
    pre[2, 3] += 80.0
    over = pp.tool_T([240.0, -360.0, 135.0], VRZ, VRZ, 0.0, VC)
    return [pp.Step("move", [pre], label="접근"), pp.Step("open", [], 75.0, "벌리기"),
            pp.Step("move", [down], label="하강"), pp.Step("close", [], "strong", "닫기"),
            pp.Step("move", [pre, over], label="통 위로"), pp.Step("open", [], 100.0, "놓기"),
            pp.Step("move", [over, HOME_T], label="홈으로")]


def _cans_scene(xys, points=None):
    a = np.radians(VRZ + 90.0)
    objs = []
    for x, y in xys:
        T = np.eye(4)
        T[:2, :2] = [[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]
        T[:3, 3] = [x, y, 32.5]
        objs.append(_vg.VObject("can", T, 120.0, 32.5, 32.5))
    pts = np.zeros((0, 3)) if points is None else np.asarray(points, float)
    return _vg.Scene(objs, pts, np.full(len(pts), -1), np.zeros((len(pts), 3), np.uint8), 0.0)


def _cand(x, y, yaw=VRZ, axis_off=0.0, alts=(), score=1.0):
    return SimpleNamespace(cls="can", center=np.array([x, y, 32.5]), state="clear", tilt=0.0, score=score, yaw=yaw,
                           axis_off=axis_off, alts=list(alts))


class RetryRunnerTests(unittest.TestCase):
    def tearDown(self):
        if hasattr(self, "r"):
            self.r.estop()
            self.r.join(5.0)

    def make(self, grasps, cans, points=None, move_time=0.02):
        from trashsort.drivers.gripper import FakeGripper
        s = sim.FakeSession(move_time=move_time)
        sh = pp.Shot(view=np.zeros((4, 4, 3), np.uint8), grasps=grasps, top=40.0,
                     objects=[("can", np.array(xy)) for xy in cans])
        sh.scene = _cans_scene(cans, points)
        cell = FakeCell([sh], {"can": lambda g: (_vcycle_at(g.center[0], g.center[1]), [])})
        cell.session, cell.c, cell.virtual, cell.skip_xy = s, VC, True, []
        cell.gripper = _vg.VirtualGripper(FakeGripper(0.0), s, _gp.GripperSpec(), VC, cell.bins)
        self.cell = cell
        self.r = rn.Runner(lambda log: cell, s, wait_sec=0.05, source="가상")
        return self.r, s, cell

    def logs(self):
        return chr(10).join(self.r.snapshot()["log"])

    def test_failed_grasp_retries_with_alternative_and_succeeds(self):
        r, s, cell = self.make([_cand(300, -40, alts=[_cand(300, -80, yaw=VRZ + 15)])], [(300, -80)])
        self.assertTrue(r.start()[0])
        self.assertTrue(wait_for(lambda: "가상: 캔 → can 통" in self.logs()), self.logs())
        self.assertIn("가상 잡기 실패: 손가락 사이에 물건 없음", self.logs())
        self.assertIn("→ 2번째 시도(각도 +15°)", self.logs())

    def test_three_failures_defer_object_and_go_home(self):
        bad = [_cand(300, -40, alts=[_cand(300, -120, yaw=VRZ + 15), _cand(300, -35, yaw=VRZ - 15)])]
        r, s, cell = self.make(bad, [(300, -80)])
        self.assertTrue(r.start()[0])
        self.assertTrue(wait_for(lambda: "캔: 3번 못 잡음 — 다른 물건 먼저, 나중에 다시" in self.logs()), self.logs())
        self.assertTrue(wait_for(lambda: "홈 도착" in self.logs()), self.logs())
        self.assertNotIn("가상: 캔 →", self.logs())
        self.assertNotIn("치운 것으로", self.logs())

    def test_deferred_object_comes_after_others(self):
        a = _cand(300, -80 + 40, score=2.0)                     # 캔 A: 빗나감, 차선 없음 → 미룸
        b = _cand(330, -170, score=1.0)                          # 캔 B: 정확
        r, s, cell = self.make([a, b], [(300, -80), (330, -170)])
        self.assertTrue(r.start()[0])
        self.assertTrue(wait_for(lambda: self.logs().count("가상 잡기 실패") >= 2, 20), self.logs())
        text = self.logs()
        i_defer = text.index("번 못 잡음 — 다른 물건 먼저")
        i_b = text.index("가상: 캔 → can 통")
        self.assertLess(i_defer, i_b)
        self.assertGreater(text.rindex("가상 잡기 실패"), i_b)   # B 다음에 A를 다시 시도

    def test_second_round_failure_waits_with_reason(self):
        r, s, cell = self.make([_cand(300, -40)], [(300, -80)])
        self.assertTrue(r.start()[0])
        self.assertTrue(wait_for(lambda: r.snapshot()["reason"] ==
                                 "집을 물건 없음 — 못 잡은 물건 1개(손으로 고쳐 놓으면 다시 시도)", 20), self.logs())
        self.assertIn("캔: 두 번째에도 못 잡음 — 손으로 고쳐 놓으면 다시 시도", self.logs())

    def test_no_alternatives_gives_up_at_once(self):
        r, s, cell = self.make([_cand(300, -40)], [(300, -80)])
        self.assertTrue(r.start()[0])
        self.assertTrue(wait_for(lambda: "캔: 1번 못 잡음 — 다른 물건 먼저" in self.logs()), self.logs())
        self.assertNotIn("번째 시도", self.logs().split("1번 못 잡음")[0])

    def test_retry_skips_candidate_that_fails_checks(self):
        g = np.linspace(-20, 20, 9)
        tall = [[420 + a, -160 + b, 220.0] for a in g for b in g]
        alts = [_cand(420, -160, yaw=VRZ + 15), _cand(300, -80, yaw=VRZ - 15)]
        r, s, cell = self.make([_cand(300, -40, alts=alts)], [(300, -80)], points=tall)
        self.assertTrue(r.start()[0])
        self.assertTrue(wait_for(lambda: "가상: 캔 → can 통" in self.logs()), self.logs())
        self.assertIn("차선 건너뜀 — 실물 여유 부족", self.logs())
        self.assertEqual(cell.gripper.tries, 2)

    def test_pause_during_retry_resumes_new_steps(self):
        r, s, cell = self.make([_cand(300, -40, alts=[_cand(300, -80, yaw=VRZ + 15)])], [(300, -80)], move_time=0.4)
        self.assertTrue(r.start()[0])
        self.assertTrue(wait_for(lambda: "→ 2번째 시도" in self.logs()), self.logs())
        self.assertTrue(r.pause()[0])
        self.assertTrue(wait_for(lambda: r.snapshot()["state"] == "일시정지"))
        self.assertTrue(wait_for(lambda: r.resume()[0], 5.0))
        self.assertTrue(wait_for(lambda: "가상: 캔 → can 통" in self.logs()), self.logs())

    def test_deferred_forgotten_when_gone(self):
        r, s, cell = self.make([_cand(300, -40)], [(300, -80)])
        r._deferred = [{"cls": "can", "xy": [300.0, -80.0], "rounds": 1}]
        r._prune_deferred([("can", np.array([302.0, -79.0]))])
        self.assertEqual(len(r._deferred), 1)
        r._prune_deferred([("paper_cup", np.array([300.0, -80.0]))])
        self.assertEqual(r._deferred, [])


# ---------------- 가상 건드려 잡기 ----------------
from trashsort.core import nudge as _nudge          # noqa: E402

_A = np.radians(VRZ + 90.0)                          # 집는 통을 캔 긴 축에 맞춰 돌림: 벽이 캔과 나란함
NSB = {"x": 300.0, "y": -80.0, "deg": VRZ + 90.0, "w": 200.0, "l": 200.0, "h": 60.0}
_EY = np.array([-np.sin(_A), np.cos(_A)])
WALL_XY = np.array([300.0, -80.0]) - _EY * (100.0 - 33.5)     # −ey 벽에 1mm 틈으로 붙은 캔


class NudgeRunnerTests(unittest.TestCase):
    def tearDown(self):
        if hasattr(self, "r"):
            self.r.estop()
            self.r.join(5.0)

    def make(self, pick_at=None, source="가상"):
        from trashsort.drivers.gripper import FakeGripper
        s = sim.FakeSession(move_time=0.02)
        sh = pp.Shot(view=np.zeros((4, 4, 3), np.uint8), grasps=[], top=40.0, objects=[("can", WALL_XY.copy())])
        walls = _gp.wall_points(NSB, 0.0)
        sh.scene = _cans_scene([tuple(WALL_XY)], walls)
        cell = FakeCell([sh], {})
        cell.session, cell.c, cell.virtual, cell.skip_xy = s, VC, True, []
        cell.source_bin, cell.spec = NSB, _gp.GripperSpec()
        cell.gripper = _vg.VirtualGripper(FakeGripper(0.0), s, _gp.GripperSpec(), VC, cell.bins)
        at = pick_at or (lambda nd: nd.grasp.center[:2])
        cell.plan_nudge = lambda nd, top: (pp.nudge_sequence(nd, HOME_T, VC, top, _vcycle_at(*at(nd))), [])
        self.cell = cell
        self.r = rn.Runner(lambda log: cell, s, wait_sec=0.05, source=source)
        return self.r, s, cell

    def logs(self):
        return chr(10).join(self.r.snapshot()["log"])

    def test_wall_can_nudged_then_grasped(self):
        r, s, cell = self.make()
        self.assertTrue(r.start()[0])
        self.assertTrue(wait_for(lambda: "가상: 캔 → can 통" in self.logs()), self.logs())
        text = self.logs()
        self.assertIn("캔: 벽에 붙어 못 잡음 → 건드려서 40mm 떼어 놓고 잡기", text)
        self.assertIn("가상: 캔을 벽에서 40mm 떼어 놓음", text)
        self.assertLess(text.index("떼어 놓음"), text.index("가상 잡기 성공"))
        self.assertEqual(cell.gripper.tries, 1)                    # 건드리기 닫기는 잡기 시도가 아님
        self.assertTrue(wait_for(lambda: len(r._gone) >= 2), r._gone)   # 원래 자리와 옮긴 자리 모두 치운 것으로

    def test_failed_nudge_grasp_not_repeated(self):
        r, s, cell = self.make(pick_at=lambda nd: nd.grasp.center[:2] + 40.0 * nd.direction)   # 빗나가는 잡기
        self.assertTrue(r.start()[0])
        self.assertTrue(wait_for(lambda: "캔: 1번 못 잡음" in self.logs(), 20), self.logs())
        time.sleep(1.0)
        self.assertEqual(self.logs().count("떼어 놓음"), 1, self.logs())
        self.assertNotEqual(r.snapshot()["state"], "일시정지")


class WedgeRunnerTests(unittest.TestCase):
    """끼워 잡기 후보: 가상 판정도 옆 물건을 밀며 들어가는 것을 허용(벽은 그대로 실패)."""
    tearDown, make, logs = RetryRunnerTests.tearDown, RetryRunnerTests.make, RetryRunnerTests.logs

    def wedge_scene(self, state):
        a = np.radians(VRZ)
        side = np.array([np.cos(a), np.sin(a)]) * (75.0 / 2 + 3.0)          # +닫는 방향 손가락 자리
        g = np.linspace(-5, 5, 20)
        al = np.array([-np.sin(a), np.cos(a)])
        pts = [[300 + side[0] + al[0] * d, -80 + side[1] + al[1] * d, 47.5] for d in g]
        cand = _cand(300, -80)
        cand.state = state
        r, s, cell = self.make([cand], [(300, -80), (300 + 2.5 * side[0], -80 + 2.5 * side[1])], points=pts)
        cell.shots[0].scene.owner[:] = 1                                     # 점 = 옆 캔
        return r

    def test_wedge_grasp_pushes_neighbour_and_succeeds(self):
        r = self.wedge_scene("wedge")
        self.assertTrue(r.start()[0])
        self.assertTrue(wait_for(lambda: "가상 잡기 성공 — 캔을 밀며 끼워 잡음" in self.logs()), self.logs())

    def test_clear_grasp_touching_neighbour_still_fails(self):
        r = self.wedge_scene("clear")
        self.assertTrue(r.start()[0])
        self.assertTrue(wait_for(lambda: "가상 잡기 실패: 손가락이 캔에 닿음" in self.logs()), self.logs())


class PlcSnapshotTests(unittest.TestCase):
    """운영 화면 PLC 램프: 로봇 DO(열기·닫기 명령) = PLC 입력, 로봇 DI(램프) = PLC 출력을 상태에 싣는다."""
    def make(self, gripper):
        s = sim.FakeSession(move_time=0.05)
        cell = FakeCell([shot([])], {})
        cell.session, cell.gripper = s, gripper
        return rn.Runner(lambda log: cell, s)

    def test_lamp_gripper_signals_in_snapshot(self):
        from trashsort.drivers.gripper import IoGripper
        from trashsort.drivers.sim import SimPlcIo
        g = IoGripper(SimPlcIo(delay=0.0), open_do=0, close_do=1, open_di=0, close_di=1, timeout=0.5)
        r = self.make(g)
        g.close("strong")
        self.assertEqual(r.snapshot()["plc"], {"open_cmd": False, "close_cmd": True, "open_lamp": False,
                                               "close_lamp": True, "pins": {"open_do": 0, "close_do": 1,
                                                                            "open_di": 0, "close_di": 1}})
        g.open(80.0)
        p = r.snapshot()["plc"]
        self.assertEqual((p["open_cmd"], p["close_cmd"], p["open_lamp"], p["close_lamp"]), (True, False, True, False))

    def test_virtual_gripper_reads_inner_lamps(self):
        from trashsort.drivers.gripper import IoGripper
        from trashsort.drivers.sim import SimPlcIo
        inner = IoGripper(SimPlcIo(delay=0.0), timeout=0.5)
        s = sim.FakeSession(move_time=0.05)
        vg = _vg.VirtualGripper(inner, s, _gp.GripperSpec(), VC, {})
        r = self.make(vg)
        vg.open(80.0)
        self.assertTrue(r.snapshot()["plc"]["open_lamp"])

    def test_no_lamps_no_plc(self):
        self.assertIsNone(self.make(SimpleNamespace(open=lambda w: None, close=lambda f: None)).snapshot()["plc"])


class RemovalPollTests(unittest.TestCase):
    """치웠는지 확인(빼 주세요 대기)은 REMOVAL_POLL_SEC마다 — 빈 통 다시 찍기 간격(wait_sec)보다 자주(빼면 바로 다음)."""
    def test_removal_seen_without_waiting_full_interval(self):
        from unittest import mock
        s = sim.FakeSession(move_time=0.05)
        cell = FakeCell([shot([("can", 300, -80)]), shot([])], {"can": (CYCLE, [])})
        cell.session = s
        r = rn.Runner(lambda log: cell, s, wait_sec=30.0)
        self.addCleanup(lambda: (r.estop(), r.join(5.0)))
        with mock.patch.object(rn, "REMOVAL_POLL_SEC", 0.05):
            self.assertTrue(r.start()[0])
            self.assertTrue(wait_for(lambda: any("치움 확인" in l for l in r.snapshot()["log"]), 5.0),
                            r.snapshot()["log"])



class RemovalMarkTests(unittest.TestCase):
    def test_removal_wait_marks_object_and_says_so(self):
        """"빼 주세요" 대기: 홈 사진에 뺄 물건(잡은 점)을 표시하고, 이유 칸에 그렇게 알린다."""
        r, s, cell = make([shot([("can", 300, -80)])], {"can": (CYCLE, [])})
        self.addCleanup(lambda: (r.estop(), r.join(5.0)))
        r.start()
        self.assertTrue(wait_for(lambda: cell.look_count >= 1))
        np.testing.assert_allclose(cell.last_mark, [300.0, -80.0, 20.0])
        self.assertIn("빨간 원", r.snapshot()["reason"])

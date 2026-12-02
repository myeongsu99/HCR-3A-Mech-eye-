"""가상 그리퍼: 장면(가상 물건·점구름)과 잡기 판정, 놓기. 카메라·로봇 없이 합성 장면으로 시험한다."""
import unittest

import numpy as np

from trashsort.core import cell
from trashsort.core import grasp_plan as gp
from trashsort.core import virtual_grip as vg

SPEC = gp.GripperSpec()
C = cell.PickConfig(air=0.0, tip_offset=(0.0, 0.0))
TABLE = 0.0


def obj_T(x, y, z, deg=0.0):
    a = np.radians(deg)
    T = np.eye(4)
    T[:3, :3] = [[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]]
    T[:3, 3] = [x, y, z]
    return T


def scene_can(points=None, owner=None):
    """캔 하나: 가운데 (300, −80, 32.5), 긴 축 = 베이스 x, 길이 120, 반지름 32.5."""
    can = vg.VObject("can", obj_T(300, -80, 32.5), 120.0, 32.5, 32.5)
    pts = np.zeros((0, 3)) if points is None else np.asarray(points, float)
    own = np.zeros(len(pts), int) - 1 if owner is None else np.asarray(owner, int)
    return vg.Scene([can], pts, own, np.zeros((len(pts), 3), np.uint8), TABLE)


def T_at(x, y, tip_z, rz=90.0):
    """손가락 끝 가운데 (x, y, tip_z), 닫는 방향 = 베이스 y(rz 90), 수직."""
    return cell.tool_T([x, y, tip_z], rz, rz, 0.0, C)


def judge_at(x, y, tip_z=27.5, open_w=75.0, scene=None, allow_push=False):
    return vg.judge_grasp(T_at(x, y, tip_z), open_w, scene or scene_can(), SPEC, C, allow_push=allow_push)


class JudgeTests(unittest.TestCase):
    def test_closing_axis_is_base_y(self):
        T = T_at(300, -80, 27.5)
        self.assertAlmostEqual(abs(T[1, 0]), 1.0, places=6)

    def test_success_when_centered_and_low_enough(self):
        j = judge_at(300, -80)
        self.assertTrue(j.ok, j.reason)
        self.assertEqual(j.target, 0)
        self.assertEqual(j.reason, "성공")

    def test_no_object_between_fingers(self):
        self.assertEqual(judge_at(300, -40).reason, "손가락 사이에 물건 없음")

    def test_opening_too_small(self):
        self.assertTrue(judge_at(300, -80, open_w=66.0).reason.startswith("벌림 부족"))

    def test_offset_hits_object(self):
        self.assertTrue(judge_at(300, -72).reason.startswith("손가락이 물건에 걸림"))

    def test_grasping_the_end(self):
        self.assertEqual(judge_at(355, -80).reason, "물건 끝을 잡음")

    def test_not_low_enough(self):
        self.assertTrue(judge_at(300, -80, tip_z=32.5).reason.startswith("잡는 높이 부족"))

    def _points_in_finger(self, owner):
        # 닫는 방향 +y 쪽 손가락(가운데 y = −80 + 75/2 + 3 = −39.5), 손가락 끝 위 20mm 높이
        pts = [[300 + dx, -39.5, 47.5] for dx in np.linspace(-5, 5, 20)]
        if owner >= 0:
            scene = scene_can(pts, [owner] * 20)
            scene.objects.append(vg.VObject("paper_cup", obj_T(300, -10, 30), 76.0, 25.0, 36.5))
            return scene
        return scene_can(pts, [-1] * 20)

    def test_finger_hits_neighbour(self):
        self.assertEqual(judge_at(300, -80, scene=self._points_in_finger(1)).reason, "손가락이 종이컵에 닿음")

    def test_wedge_grasp_may_push_loose_neighbour(self):
        """끼워 잡기(잡기 계획이 옆 물건을 밀며 들어간다고 판단): 손가락이 굴러다니는 옆 물건에 닿는 것은 성공."""
        j = judge_at(300, -80, scene=self._points_in_finger(1), allow_push=True)
        self.assertTrue(j.ok, j.reason)
        self.assertEqual(j.reason, "성공 — 종이컵을 밀며 끼워 잡음")

    def test_wedge_grasp_still_fails_on_wall(self):
        self.assertEqual(judge_at(300, -80, scene=self._points_in_finger(-1), allow_push=True).reason,
                         "손가락이 통 벽에 닿음")

    def test_finger_hits_bin_wall(self):
        self.assertEqual(judge_at(300, -80, scene=self._points_in_finger(-1)).reason, "손가락이 통 벽에 닿음")

    def test_body_hits_bin_wall(self):
        # 몸통 상자: 손가락 끝 위 45–130mm, 닫는 방향 폭 ±(75/2+6), 긴 축 방향 ±25 — 손가락 사이 위쪽에 점 20개
        pts = [[300 + dx, -80 + 20.0, 27.5 + 70] for dx in np.linspace(-10, 10, 20)]
        self.assertEqual(judge_at(300, -80, scene=scene_can(pts, [-1] * 20)).reason, "그리퍼 몸통이 통 벽에 닿음")

    def test_tilted_grasp_at_centre_line_succeeds(self):
        # 기울여 잡기: 손가락이 물건 긴 축 둘레로 30° 기울어 가운데 선에서 닫힘(잡기 계획: 끝은 잡는 선에서 멈춤)
        T = cell.tool_T([300, -80, 32.5], 90.0, 90.0, 30.0, C)
        j = vg.judge_grasp(T, 75.0, scene_can(), SPEC, C)
        self.assertTrue(j.ok, j.reason)

    def test_tilted_grasp_too_high_fails(self):
        T = cell.tool_T([300, -80, 32.5 + 15], 90.0, 90.0, 30.0, C)
        self.assertTrue(vg.judge_grasp(T, 75.0, scene_can(), SPEC, C).reason.startswith("잡는 높이 부족"))

    def test_thin_wall_top_counts(self):
        # 벽 두께 2.4mm 윗면이 손가락 상자에 걸치면 점이 몇 개뿐(점구름을 솎은 뒤) — 그래도 닿음
        pts = [[300 + dx, -39.5, 47.5] for dx in np.linspace(-6, 6, 8)]
        self.assertEqual(judge_at(300, -80, scene=scene_can(pts, [-1] * 8)).reason, "손가락이 통 벽에 닿음")

    def test_own_points_do_not_count(self):
        self.assertTrue(judge_at(300, -80, scene=self._points_in_finger(0)).ok)

    def test_fingertip_below_table(self):
        self.assertEqual(judge_at(300, -80, tip_z=1.0).reason, "손가락이 작업대에 닿음")


def synthetic_view(cls="can", length=120.0, deg=20.0, depth_ok=True, lift=0.0, radius=None):
    """위에서 수직으로 보는 카메라(높이 500) + 긴 직사각형 마스크 하나."""
    K = np.array([[600.0, 0, 320], [0, 600.0, 240], [0, 0, 1]])
    T_cam = np.eye(4)
    T_cam[:3, :3] = [[1, 0, 0], [0, -1, 0], [0, 0, -1]]     # 카메라 z = 베이스 −z
    T_cam[:3, 3] = [300, -80, 500]
    h, w = 480, 640
    r = radius or gp.SHAPES[cls].radius
    v, u = np.mgrid[0:h, 0:w]
    zc = 500 - r - lift                                      # 물건 가운데 높이까지 거리(lift: 다른 물건 위에 쌓인 높이)
    x = (u - 320) * zc / 600.0
    y = -(v - 240) * zc / 600.0
    a = np.radians(deg)
    s = x * np.cos(a) + y * np.sin(a)
    t = -x * np.sin(a) + y * np.cos(a)
    mask = (np.abs(s) <= length / 2) & (np.abs(t) <= r)
    depth = np.full((h, w), 500.0)
    depth[mask] = 500 - 2 * r - lift
    P = np.zeros((h, w, 3))
    P[..., 0] = 300 + (u - 320) * depth / 600.0
    P[..., 1] = -80 - (v - 240) * depth / 600.0
    P[..., 2] = 500 - depth
    valid = np.ones((h, w), bool) if depth_ok else np.zeros((h, w), bool)
    img = np.zeros((h, w, 3), np.uint8)
    table = (np.array([0.0, 0.0, 1.0]), 0.0)
    return [gp.Detection(cls, 0.9, mask)], P, valid, img, K, T_cam, table


class SceneTests(unittest.TestCase):
    def test_build_objects_from_mask(self):
        sc = vg.build_scene(*synthetic_view())
        self.assertEqual(len(sc.objects), 1)
        o = sc.objects[0]
        self.assertEqual(o.cls, "can")
        self.assertAlmostEqual(o.length, 120.0, delta=10.0)
        ang = np.degrees(np.arctan2(o.T[1, 0], o.T[0, 0])) % 180
        self.assertAlmostEqual(ang, 20.0, delta=5.0)
        self.assertAlmostEqual(o.T[2, 3], 32.5, delta=1.0)
        self.assertGreater(len(sc.points), 0)
        self.assertTrue((sc.owner == 0).any())

    def test_radius_measured_from_mask(self):
        """가는 캔(지름 53): 가상 물건 굵기도 사진에서 잰 값(잡기 계획과 같은 폭으로 판정)."""
        o = vg.build_scene(*synthetic_view(radius=26.5)).objects[0]
        self.assertAlmostEqual(o.r, 26.5, delta=1.5)
        self.assertEqual(o.r, o.r2)

    def test_radius_clamped_to_class_range(self):
        o = vg.build_scene(*synthetic_view(radius=45.0)).objects[0]       # 마스크가 번져 굵게 보여도
        self.assertLessEqual(o.r, vg.R_RANGE["can"][1])

    def test_stacked_object_sits_at_measured_height(self):
        """다른 물건 위에 누운 캔: 가상 물건도 뎁스로 본 높이에(바닥에 두면 아래 물건과 겹쳐 '닿음'이 남)."""
        o = vg.build_scene(*synthetic_view(lift=60.0)).objects[0]
        self.assertAlmostEqual(o.T[2, 3], 60.0 + 32.5, delta=1.0)

    def test_source_bin_walls_added_as_wall_points(self):
        """뎁스에 없는 벽 바깥쪽에서도 가상 손가락이 '통 벽에 닿음'이 되게 벽 점(owner −1)을 넣는다."""
        args = synthetic_view()
        walls = gp.wall_points({"x": 300.0, "y": -80.0, "deg": 0.0, "w": 200.0, "l": 200.0, "h": 60.0}, 0.0)
        plain, walled = vg.build_scene(*args), vg.build_scene(*args, walls=walls)
        self.assertEqual(len(walled.points) - len(plain.points), len(walls))
        self.assertTrue(np.all(walled.owner[-len(walls):] == -1))

    def test_build_objects_skips_mask_without_depth(self):
        sc = vg.build_scene(*synthetic_view(depth_ok=False))
        self.assertEqual(sc.objects, [])

    def test_skip_xy_drops_removed_object(self):
        sc = vg.build_scene(*synthetic_view(), skip_xy=[[300.0, -80.0]])
        self.assertEqual(sc.objects, [])
        self.assertFalse(np.any(sc.points[:, 2] > 5.0))     # 치운 물건의 점도 점구름에서 뺀다(가상 모드: 사진은 그대로)

    def test_keep_objects_stay(self):
        kept = vg.VObject("can", obj_T(0, 0, 0), 120.0, 32.5, 32.5, state="bin:can")
        sc = vg.build_scene(*synthetic_view(), keep=[kept])
        self.assertIn(kept, sc.objects)
        self.assertEqual(len(sc.objects), 2)


class ReleaseTests(unittest.TestCase):
    BINS = {"can": cell.Bin(np.array([240.0, -360.0, 135.0]), -110.65)}

    def test_release_inside_bin_lands_on_floor(self):
        o = vg.VObject("can", obj_T(240, -360, 120), 120.0, 32.5, 32.5, state="held")
        out = vg.release(o, self.BINS, C, TABLE)
        self.assertEqual(out.state, "bin:can")
        self.assertAlmostEqual(out.T[2, 3], C.bin_floor + 32.5)

    def test_release_outside_bin_lands_on_table(self):
        o = vg.VObject("can", obj_T(500, 0, 120), 120.0, 32.5, 32.5, state="held")
        out = vg.release(o, self.BINS, C, TABLE)
        self.assertEqual(out.state, "table")
        self.assertAlmostEqual(out.T[2, 3], TABLE + 32.5)


if __name__ == "__main__":
    unittest.main()


class StubRobot:
    """state()가 정해 둔 플랜지 자세를 돌려준다."""
    def __init__(self, T):
        self.T = T

    def state(self):
        from types import SimpleNamespace
        from trashsort.core import geometry as hm
        pos, ori = hm.T_to_pose(self.T)
        return SimpleNamespace(position=pos, orientation=ori, joint=[0.0] * 6)


class TestPush:
    @staticmethod
    def scene():
        return JudgeTests()._points_in_finger(1)


class VirtualGripperTests(unittest.TestCase):
    BINS = {"can": cell.Bin(np.array([240.0, -360.0, 135.0]), -110.65)}

    def make(self, inner=None):
        from trashsort.drivers.gripper import FakeGripper
        self.robot = StubRobot(T_at(300, -80, 27.5))
        g = vg.VirtualGripper(inner or FakeGripper(0.0), self.robot, SPEC, C, self.BINS)
        g.set_scene(scene_can())
        return g

    def test_close_delegates_then_judges(self):
        from trashsort.drivers.gripper import IoGripper
        from trashsort.drivers.sim import SimPlcIo
        io = SimPlcIo(delay=0.0)
        g = self.make(IoGripper(io, timeout=0.5))
        g.open(75.0)
        self.assertTrue(g.close("strong"))
        self.assertEqual(io.do()[:2], [0, 1])
        self.assertTrue(g.last.ok, g.last.reason)
        self.assertEqual((g.tries, g.ok, g.held), (1, 1, 0))
        self.assertEqual(g.state(), "닫힘")

    def test_inner_failure_skips_judgement(self):
        from trashsort.drivers.gripper import GripperError, IoGripper
        from trashsort.drivers.sim import SimPlcIo
        io = SimPlcIo(delay=0.0)
        io.set_do = lambda n, on: None                     # PLC 응답 없음
        g = self.make(IoGripper(io, timeout=0.05))
        with self.assertRaises(GripperError):
            g.close("strong")
        self.assertEqual(g.tries, 0)
        self.assertIsNone(g.last)

    def test_close_empty_for_nudge_does_not_judge_or_count(self):
        """건드리기: 손가락을 닫기만(램프는 보냄) — 잡기 판정·시도 횟수 없음, 화면 폭 0."""
        from trashsort.drivers.gripper import IoGripper
        from trashsort.drivers.sim import SimPlcIo
        io = SimPlcIo(delay=0.0)
        g = self.make(IoGripper(io, timeout=0.5))
        g.close_empty("strong")
        self.assertEqual(io.do()[:2], [0, 1])
        self.assertEqual((g.tries, g.held, g.width), (0, None, 0.0))
        self.assertIsNone(g.last)

    def test_close_uses_allow_push(self):
        g = self.make()
        g.scene = TestPush.scene()
        g.allow_push = True
        g.open(75.0)
        g.close("strong")
        self.assertTrue(g.last.ok, g.last.reason)

    def test_shift_moves_table_object(self):
        g = self.make()
        before = g.scene.objects[0].T.copy()
        g.shift(0, 0.0, 40.0)
        np.testing.assert_allclose(g.scene.objects[0].T[:3, 3], before[:3, 3] + [0.0, 40.0, 0.0])
        np.testing.assert_allclose(g.scene.objects[0].T[:3, :3], before[:3, :3])

    def test_held_object_follows_flange(self):
        g = self.make()
        g.open(75.0)
        g.close("strong")
        self.robot.T = T_at(350, -80, 127.5)                # 50mm 옆, 100mm 위로
        o = g.snapshot()["objects"][0]
        self.assertEqual(o["state"], "held")
        T = np.array(o["T"]).reshape(4, 4)
        np.testing.assert_allclose(T[:3, 3], [350, -80, 132.5], atol=1e-6)

    def test_open_over_bin_places_object(self):
        g = self.make()
        g.open(75.0)
        g.close("strong")
        self.robot.T = T_at(240, -360, 140.0)
        g.open(100.0)
        self.assertIsNone(g.held)
        self.assertEqual(g.scene.objects[0].state, "bin:can")
        self.assertEqual(g.placed, ("can", "bin:can"))

    def test_open_without_held_object_is_quiet(self):
        g = self.make()
        g.open(75.0)
        self.assertIsNone(g.held)
        self.assertIsNone(g.placed)
        self.assertEqual(g.scene.objects[0].state, "table")

    def test_close_twice_counts_twice_but_holds_once(self):
        g = self.make()
        g.open(75.0)
        g.close("strong")
        g.close("strong")
        self.assertEqual(g.tries, 2)
        self.assertEqual(g.held, 0)
        self.assertEqual(sum(o.state == "held" for o in g.scene.objects), 1)

    def test_failed_grasp_leaves_object_on_table(self):
        g = self.make()
        self.robot.T = T_at(300, -40, 27.5)
        g.open(75.0)
        g.close("strong")
        self.assertFalse(g.last.ok)
        self.assertIsNone(g.held)
        self.assertEqual(g.scene.objects[0].state, "table")
        self.assertEqual((g.tries, g.ok), (1, 0))

    def test_snapshot_consistent_after_every_state_write(self):
        """화면 스트림은 다른 스레드에서 snapshot을 부른다: 잡기·놓기 중 어느 속성 쓰기 직후에 불려도 예외가 없어야 한다
        (예외로 스트림이 끊기면 감시가 로봇을 멈춤). 속성을 쓸 때마다 snapshot을 불러 그 순간을 그대로 만든다."""
        from trashsort.drivers.gripper import FakeGripper
        errors = []

        class Probe(vg.VirtualGripper):
            def __setattr__(self, name, value):
                object.__setattr__(self, name, value)
                if getattr(self, "_ready", False):
                    try:
                        self.snapshot()
                    except Exception as exc:          # noqa: BLE001
                        errors.append(f"{name}: {exc!r}")

        self.robot = StubRobot(T_at(300, -80, 27.5))
        g = Probe(FakeGripper(0.0), self.robot, SPEC, C, self.BINS)
        g.set_scene(scene_can())
        g._ready = True
        g.open(75.0)
        g.close("strong")
        self.robot.T = T_at(240, -360, 140.0)
        g.open(100.0)
        self.assertEqual(errors, [])

    def test_snapshot_shape(self):
        g = self.make()
        g.open(75.0)
        g.close("strong")
        s = g.snapshot()
        self.assertEqual(set(s), {"width", "flange_T", "tip", "objects", "mark", "tries", "ok"})
        self.assertEqual(len(s["flange_T"]), 16)
        self.assertTrue(s["mark"]["ok"])
        self.assertEqual(s["mark"]["n"], 1)

"""로봇 I/O 그리퍼(IoGripper): DO로 명령하고 PLC가 돌려주는 DI로 열림·닫힘을 확인한다."""
import time
import unittest

from trashsort.drivers.gripper import GripperError, IoGripper
from trashsort.drivers.sim import SimPlcIo


class StuckIo:
    """PLC가 응답하지 않는 경우: DO는 받지만 DI는 그대로."""

    def __init__(self, di=None):
        self.calls = []
        self._di = list(di or [0] * 16)

    def set_do(self, n, on):
        self.calls.append((n, on))

    def di(self):
        return list(self._di)


class IoGripperTest(unittest.TestCase):
    def test_open_sets_open_output_and_confirms_open_lamp(self):
        io = SimPlcIo(delay=0.02)
        g = IoGripper(io, timeout=1.0)
        g.open(80)
        self.assertEqual(io.do()[:2], [1, 0])
        self.assertEqual(g.state(), "열림")

    def test_close_sets_close_output_and_confirms_closed_lamp(self):
        io = SimPlcIo(delay=0.02)
        g = IoGripper(io, timeout=1.0)
        g.open(80)
        self.assertTrue(g.close("strong"))
        self.assertEqual(io.do()[:2], [0, 1])
        self.assertEqual(g.state(), "닫힘")

    def test_other_output_is_turned_off_first(self):
        io = StuckIo(di=[1, 0])
        g = IoGripper(io, timeout=0.05)
        g.open(80)
        self.assertEqual(io.calls, [(1, False), (0, True)])

    def test_no_lamp_change_raises_with_wiring_hint(self):
        g = IoGripper(StuckIo(), timeout=0.1)
        t = time.monotonic()
        with self.assertRaises(GripperError) as cm:
            g.open(80)
        self.assertLess(time.monotonic() - t, 1.0)
        self.assertIn("DI0", str(cm.exception))
        self.assertIn("PLC", str(cm.exception))

    def test_configured_numbers_are_used(self):
        io = SimPlcIo(open_do=4, close_do=5, open_di=2, close_di=3, delay=0.0)
        g = IoGripper(io, open_do=4, close_do=5, open_di=2, close_di=3, timeout=1.0)
        g.close("gentle")
        self.assertEqual(io.do()[4:6], [0, 1])
        self.assertEqual(io.di()[2:4], [0, 1])

    def test_unknown_force_rejected(self):
        with self.assertRaises(ValueError):
            IoGripper(SimPlcIo(), timeout=0.1).close("hard")

    def test_state_names(self):
        self.assertEqual(IoGripper(StuckIo([0, 0])).state(), "모름")
        self.assertEqual(IoGripper(StuckIo([1, 1])).state(), "이상(둘 다 켜짐)")

    def test_lamp_gripper_never_counts_as_real(self):
        self.assertFalse(IoGripper(SimPlcIo()).real)       # 램프 확인뿐: 잡는 높이까지 내려가지 않음

    def test_same_numbers_rejected(self):
        with self.assertRaises(ValueError):
            IoGripper(SimPlcIo(), open_do=0, close_do=0)
        with self.assertRaises(ValueError):
            IoGripper(SimPlcIo(), open_di=1, close_di=1)


class SimPlcIoTest(unittest.TestCase):
    def test_both_outputs_on_keeps_last_state(self):
        io = SimPlcIo(delay=0.0)
        io.set_do(0, True)
        self.assertEqual(io.di()[:2], [1, 0])
        io.set_do(1, True)
        self.assertEqual(io.di()[:2], [1, 0])
        io.set_do(0, False)
        self.assertEqual(io.di()[:2], [0, 1])

    def test_lamps_follow_after_delay(self):
        io = SimPlcIo(delay=0.1)
        io.set_do(0, True)
        self.assertEqual(io.di()[:2], [0, 0])
        time.sleep(0.15)
        self.assertEqual(io.di()[:2], [1, 0])


class RegistryTest(unittest.TestCase):
    def cfg(self, gripper):
        import tempfile
        from trashsort import config
        folder = tempfile.mkdtemp()
        return config.SiteConfig(folder=folder, site="t", robot={"driver": "hcr3a", "host": "10.0.0.5"},
                                 camera={}, gripper=gripper, model="", home=None, bins={}, workspace={})

    def test_sim_robot_starts_at_site_home_joint(self):
        """장비 없이(--sim): 시뮬레이터 로봇은 현장 홈 관절에서 시작(현장마다 홈이 다름). 없으면 모델 기본 홈."""
        from trashsort.drivers import registry
        from trashsort.drivers.hcr3a import HCR3A_MODEL
        cfg = self.cfg({"driver": "fake"})
        q = [10.0, -60.0, -60.0, -150.0, 90.0, 30.0]
        cfg.home_joint = q
        self.assertEqual(list(registry.make_robot(cfg, True).state().joint), q)
        cfg.home_joint = None
        self.assertEqual(list(registry.make_robot(cfg, True).state().joint), list(HCR3A_MODEL.home_joint))

    def test_robot_io_in_sim_uses_simulated_plc(self):
        from trashsort.drivers import registry
        g = registry.make_gripper(self.cfg({"driver": "robot_io", "open_do": 2, "close_do": 3,
                                            "open_di": 4, "close_di": 5, "timeout": 1.5}), sim=True)
        self.assertIsInstance(g, IoGripper)
        self.assertIsInstance(g.io, SimPlcIo)
        self.assertEqual((g.open_do, g.close_do, g.open_di, g.close_di, g.timeout), (2, 3, 4, 5, 1.5))
        g.open(80)
        self.assertEqual(g.state(), "열림")

    def test_robot_io_real_connects_to_robot_host(self):
        from unittest import mock
        from trashsort.drivers import hcr3a_io, registry
        cfg = self.cfg({"driver": "robot_io"})
        with mock.patch.object(hcr3a_io.HCR3AIo, "connect", return_value="io") as conn:
            g = registry.make_gripper(cfg, sim=False)
        self.assertEqual(conn.call_args.args[0], "10.0.0.5")
        self.assertEqual(conn.call_args.kwargs["log_dir"], cfg.path("logs"))
        self.assertEqual((g.io, g.open_do, g.close_do, g.open_di, g.close_di), ("io", 0, 1, 0, 1))

    def test_fake_stays_fake(self):
        from trashsort.drivers import registry
        from trashsort.drivers.gripper import FakeGripper
        self.assertIsInstance(registry.make_gripper(self.cfg({"driver": "fake"}), sim=True), FakeGripper)

    def test_bad_numbers_are_config_errors(self):
        from trashsort.config import ConfigError
        from trashsort.drivers import registry
        for bad in ({"open_do": 16}, {"close_di": -1}, {"open_do": "a"}, {"open_do": 1}, {"timeout": 0}):
            with self.assertRaises(ConfigError, msg=bad):
                registry.make_gripper(self.cfg({"driver": "robot_io", **bad}), sim=True)

    def test_site_json_accepts_robot_io_only(self):
        from trashsort import config
        self.assertIn("robot_io", config.DRIVERS["gripper"])
        self.assertNotIn("plc", config.DRIVERS["gripper"])


class VirtualSettingTests(unittest.TestCase):
    def test_virtual_needs_robot_io_on_real(self):
        from trashsort.drivers import registry
        self.assertIn("로봇 I/O", registry.virtual_problem({"driver": "fake", "virtual": True}, sim=False))

    def test_virtual_with_robot_io_on_real_is_fine(self):
        from trashsort.drivers import registry
        self.assertIsNone(registry.virtual_problem({"driver": "robot_io", "virtual": True}, sim=False))

    def test_virtual_fake_allowed_in_sim(self):
        from trashsort.drivers import registry
        self.assertIsNone(registry.virtual_problem({"driver": "fake", "virtual": True}, sim=True))

    def test_virtual_must_be_bool(self):
        from trashsort.drivers import registry
        self.assertIn("true 또는 false", registry.virtual_problem({"driver": "robot_io", "virtual": "yes"}, sim=True))

    def test_no_virtual_is_fine(self):
        from trashsort.drivers import registry
        self.assertIsNone(registry.virtual_problem({"driver": "fake"}, sim=False))


if __name__ == "__main__":
    unittest.main()

"""현장 설정 파일(site.json) 읽기·쓰기·검사."""
import json
import os
import tempfile
import unittest

from trashsort import config

HOME = {"position": [231.9, -122.1, 395.1], "orientation": [180.0, 0.0, -110.65]}


def write_site(folder, **over):
    data = {
        "site": "test",
        "robot": {"driver": "hcr3a", "host": "192.168.10.100", "speed": 0.2, "sdk_path": "sdk"},
        "camera": {"driver": "mecheye", "mount": "wrist+", "hand_eye": "hand_eye.json", "user_set": "123"},
        "gripper": {"driver": "fake"},
        "model": "best.pt",
        "home": HOME,
        "bins": {"can": {"point": [240.0, -360.0, 135.0], "rz": -110.65}},
        "workspace": {"table": {"x0": -25, "x1": 725, "y0": 120, "y1": -700, "z": -13}},
    }
    for k, v in over.items():
        if v is None:
            data.pop(k)
        else:
            data[k] = v
    with open(os.path.join(folder, "site.json"), "w", encoding="utf-8") as f:
        json.dump(data, f)
    for name in ("hand_eye.json", "best.pt"):
        open(os.path.join(folder, name), "w").close()
    return data


class ConfigTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.folder = os.path.realpath(self.tmp.name)
        self.cwd = os.getcwd()

    def tearDown(self):
        os.chdir(self.cwd)
        self.tmp.cleanup()

    def test_partial_reads_incomplete_site(self):
        with open(os.path.join(self.folder, "site.json"), "w", encoding="utf-8") as f:
            json.dump({"site": "new", "robot": {"driver": "hcr3a"}}, f)
        cfg = config.load_site(self.folder, partial=True)
        self.assertEqual(cfg.site, "new")
        self.assertEqual(cfg.robot["driver"], "hcr3a")
        self.assertEqual(cfg.bins, {})
        self.assertIsNone(cfg.home)

    def test_partial_empty_values_not_shared(self):
        with open(os.path.join(self.folder, "site.json"), "w", encoding="utf-8") as f:
            json.dump({"site": "new"}, f)
        a = config.load_site(self.folder, partial=True)
        a.bins["can"] = {"point": [1, 2, 3], "rz": 0}
        a.workspace["bin_h"] = 100
        b = config.load_site(self.folder, partial=True)
        self.assertEqual(b.bins, {})
        self.assertEqual(b.workspace, {})

    def test_save_keeps_absolute_model_on_other_drive(self):
        """다른 드라이브의 모델: 상대 경로를 만들 수 없으면 절대 경로로 저장(Windows relpath ValueError)."""
        from unittest import mock
        write_site(self.folder)
        cfg = config.load_site(self.folder)
        real = os.path.relpath

        def relpath(p, start=None):
            if os.path.normcase(p) == os.path.normcase(cfg.model):
                raise ValueError("path is on mount 'D:', start on mount 'C:'")
            return real(p, start)
        with mock.patch.object(config.os.path, "relpath", relpath):
            config.save_site(cfg)
        with open(os.path.join(self.folder, "site.json"), encoding="utf-8") as f:
            self.assertEqual(json.load(f)["model"], cfg.model.replace("\\", "/"))

    def test_partial_false_still_requires_keys(self):
        with open(os.path.join(self.folder, "site.json"), "w", encoding="utf-8") as f:
            json.dump({"site": "new", "robot": {"driver": "hcr3a"}}, f)
        with self.assertRaises(config.ConfigError) as cm:
            config.load_site(self.folder)
        self.assertIn("camera", str(cm.exception))

    def test_home_joint_round_trip(self):
        write_site(self.folder)
        self.assertIsNone(config.load_site(self.folder).home_joint)
        write_site(self.folder, home=dict(HOME, joint=[1, 2, 3, 4, 5, 6]))
        cfg = config.load_site(self.folder)
        self.assertEqual(cfg.home_joint, [1, 2, 3, 4, 5, 6])
        config.save_site(cfg)
        self.assertEqual(config.load_site(self.folder).home_joint, [1, 2, 3, 4, 5, 6])

    def test_loads_demo_shape(self):
        write_site(self.folder)
        cfg = config.load_site(self.folder)
        self.assertEqual(cfg.robot["driver"], "hcr3a")
        self.assertEqual(cfg.home[0], [231.9, -122.1, 395.1])
        self.assertEqual(cfg.home[1], [180.0, 0.0, -110.65])
        self.assertEqual(cfg.bins["can"]["point"], [240.0, -360.0, 135.0])

    def test_accepts_site_json_path(self):
        write_site(self.folder)
        self.assertEqual(config.load_site(os.path.join(self.folder, "site.json")).site, "test")

    def test_relative_paths_resolve_from_site_folder(self):
        write_site(self.folder)
        os.chdir(os.path.dirname(self.folder))
        cfg = config.load_site(self.folder)
        self.assertEqual(cfg.model, os.path.join(self.folder, "best.pt"))
        self.assertEqual(cfg.path(cfg.camera["hand_eye"]), os.path.join(self.folder, "hand_eye.json"))

    def test_missing_file_names_key(self):
        write_site(self.folder)
        os.remove(os.path.join(self.folder, "best.pt"))
        with self.assertRaises(config.ConfigError) as e:
            config.load_site(self.folder)
        self.assertIn("model", str(e.exception))
        self.assertTrue(config.load_site(self.folder, check_files=False).model.endswith("best.pt"))

    def test_missing_key(self):
        write_site(self.folder, home=None)
        with self.assertRaises(config.ConfigError) as e:
            config.load_site(self.folder)
        self.assertIn("home", str(e.exception))

    def test_unknown_driver(self):
        write_site(self.folder, robot={"driver": "ur5", "host": "x", "speed": 0.2})
        with self.assertRaises(config.ConfigError) as e:
            config.load_site(self.folder)
        self.assertIn("ur5", str(e.exception))
        self.assertIn("hcr3a", str(e.exception))

    def test_save_round_trip(self):
        write_site(self.folder)
        cfg = config.load_site(self.folder)
        cfg.home = ([1.0, 2.0, 3.0], [180.0, 0.0, 0.0])
        config.save_site(cfg)
        with open(os.path.join(self.folder, "site.json"), encoding="utf-8") as f:
            raw = json.load(f)
        self.assertEqual(raw["model"], "best.pt")                    # 상대 경로로 저장
        again = config.load_site(self.folder)
        self.assertEqual(again.home, ([1.0, 2.0, 3.0], [180.0, 0.0, 0.0]))
        self.assertEqual(again.model, cfg.model)


if __name__ == "__main__":
    unittest.main()

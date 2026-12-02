"""가상 그리퍼 운전을 장비 없이 끝까지: 데모 현장(virtual true) --sim으로 두 사이클 — 잡아서 맞는 통에 넣는다."""
import json
import os
import shutil
import tempfile
import time
import unittest

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DEMO = os.path.join(REPO, "sites", "demo")
REPLAY = os.path.join(DEMO, "replay")


def _model_path():
    from trashsort import config
    return config.load_site(DEMO, check_files=False).model


@unittest.skipUnless(os.path.isfile(_model_path()), "인식 모델 없음")
class VirtualE2ETests(unittest.TestCase):
    def test_two_cycles_grasp_and_place_in_sim(self):
        from trashsort.app import server
        tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, tmp, True)
        with open(os.path.join(DEMO, "site.json"), encoding="utf-8") as f:
            raw = json.load(f)
        raw["gripper"] = {"driver": "robot_io", "open_do": 0, "close_do": 1, "open_di": 0, "close_di": 1, "virtual": True}
        raw["camera"]["hand_eye"] = os.path.join(DEMO, raw["camera"]["hand_eye"])
        raw["model"] = os.path.join(DEMO, raw["model"])
        raw["workspace"].pop("source_bin", None)   # 재생 사진은 예전 얕은 집는 통에서 찍음(지금 설정한 통과 자리·크기 다름) → 통 벽·통 밖 거르기 없이
        with open(os.path.join(tmp, "site.json"), "w", encoding="utf-8") as f:
            json.dump(raw, f)
        rn, closers = server.build(server.parse_args(["--site", tmp, "--sim", REPLAY]))
        try:
            self.assertTrue(rn.start()[0])
            t0 = time.monotonic()
            while sum("치운 것으로" in l for l in rn.snapshot()["log"]) < 2 and time.monotonic() - t0 < 240:
                self.assertNotIn(rn.snapshot()["state"], ("일시정지", "긴급정지"), rn.snapshot()["log"][-5:])
                time.sleep(0.2)
            rn.pause("시험 끝")
            log = rn.snapshot()["log"]
            text = "\n".join(log)
            self.assertGreaterEqual(sum("치운 것으로" in l for l in log), 2, text)
            self.assertGreaterEqual(sum(l.endswith(" 그리퍼 열림 확인") for l in log), 4, text)   # 사이클마다 벌리기·놓기
            self.assertGreaterEqual(sum(l.endswith(" 그리퍼 닫힘 확인") for l in log), 2, text)
            self.assertGreaterEqual(text.count("가상 잡기 성공"), 1, text)
            vg = rn.snapshot()["vg"]
            placed = [o for o in vg["objects"] if o["state"].startswith("bin:")]
            self.assertTrue(placed, vg["objects"])
            for o in placed:
                self.assertEqual(o["state"], "bin:" + o["cls"])
            self.assertEqual(vg["tries"], 2)
        finally:
            rn.estop()
            rn.join(120)                                 # 분석 중이면 끝날 때까지(남은 스레드가 다음 시험과 겹치지 않게)
            self.assertFalse(rn._worker is not None and rn._worker.is_alive(), "사이클 스레드가 끝나지 않음")
            for c in closers:
                c.close()


if __name__ == "__main__":
    unittest.main()

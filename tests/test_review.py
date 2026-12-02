"""배치 검토: 데모 배치 합격, 먼 통·사진 밖 집는 통·카메라 거리·닿지 않는 홈은 불합격."""
import unittest

from trashsort.plan import layout, review


def items(r):
    return {i["key"]: i for i in r["items"]}


class ReviewTests(unittest.TestCase):
    def test_demo_passes(self):
        r = review.review(layout.demo())
        self.assertTrue(r["passed"], [i["text"] for i in r["items"] if not i["ok"]])
        self.assertEqual(len(r["items"]), 6)
        self.assertEqual(len(r["outline"]), 4)
        self.assertEqual(set(r["routes"]), {"can", "paper_cup", "plastic_bottle"})

    def test_far_bottle_bin_fails(self):
        l = layout.demo()
        l.bins["plastic_bottle"] = (900.0, 0.0)
        it = items(review.review(l))
        self.assertFalse(it["bin:plastic_bottle"]["ok"])
        self.assertTrue(it["bin:can"]["ok"])

    def test_source_outside_photo_fails(self):
        l = layout.demo()
        l.source_bin["x"] += 400.0
        self.assertFalse(items(review.review(l))["photo"]["ok"])

    def test_camera_distance_limits(self):
        l = layout.demo()
        l.home["z"] = 700.0
        self.assertFalse(items(review.review(l))["camera"]["ok"])

    def test_unreachable_home(self):
        l = layout.demo()
        l.home.update(x=1000.0, y=0.0, z=400.0)
        r = review.review(l)
        it = items(r)
        self.assertFalse(it["home"]["ok"])
        self.assertFalse(r["passed"])
        self.assertTrue(all(not v["ok"] and "홈" in v["text"] for k, v in it.items() if k != "home"))


if __name__ == "__main__":
    unittest.main()

import os
import tempfile
import tkinter as tk
import unittest

import teach.remote_path  # noqa: F401
from teach.teach_panel import TeachPanel
from teach.teach_program import Point
from teach.tests.test_teach_player import WIDE, make_view, st


class FakeSession:
    """창과 재생기가 세션에 무엇을 요청했는지 기록한다."""

    def __init__(self):
        self.calls = []
        self.current_view = make_view()
        self.current_status = st([0] * 6)
        self.notices = []
        self.busy = False

    def __getattr__(self, name):
        def record(*args):
            self.calls.append((name, args))
        return record

    def names(self):
        return [name for name, _ in self.calls]

    def move_joint(self, target):
        self.calls.append(("move_joint", (list(target),)))
        self.busy = True

    def idle(self):
        return not self.busy

    def tick(self):
        pass

    def view(self):
        return self.current_view

    def status(self):
        return self.current_status

    def drain_notices(self):
        notices, self.notices = self.notices, []
        return notices

    shutdown_result = True

    def shutdown(self, timeout=2.0):
        self.calls.append(("shutdown", (timeout,)))
        return self.shutdown_result


class TeachPanelTests(unittest.TestCase):
    def setUp(self):
        try:
            self.root = tk.Tk()
        except tk.TclError as exc:
            self.skipTest(f"창을 만들 수 없는 환경: {exc}")
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.path = os.path.join(self.dir.name, "prog.json")
        self.now = 100.0
        self.answer = True
        self.confirms = []
        self.session = FakeSession()
        self.panel = TeachPanel(self.root, self.session, joint_ranges=lambda: WIDE,
                                confirm=self._confirm, ask_open=lambda **_: self.path,
                                ask_save=lambda **_: self.path, clock=lambda: self.now)
        self.addCleanup(self._destroy)

    def _destroy(self):
        try:
            self.panel.destroy()
        except (tk.TclError, AttributeError):
            pass

    def _confirm(self, title, text):
        self.confirms.append((title, text))
        return self.answer

    def feed_still(self, joint=(0,) * 6, count=12):
        for _ in range(count):
            self.now += 0.2
            self.session.current_status = st(joint)
            self.panel.refresh()

    def test_save_point_adds_row_when_still(self):
        self.feed_still((1, 2, 3, 4, 5, 6))
        self.panel.save_point()
        self.assertEqual([p.name for p in self.panel.program.points], ["P1"])
        self.assertEqual(self.panel.list_box.size(), 1)

    def test_save_point_rejected_logs_reason(self):
        self.feed_still(count=1)
        self.panel.save_point()
        self.assertEqual(self.panel.program.points, [])
        self.feed_still(count=3)
        self.session.current_status = st([0.3, 0, 0, 0, 0, 0])   # newer than history, arm moved
        self.panel.save_point()
        self.assertEqual(self.panel.program.points, [])
        self.assertIn("움직이고", self.panel.log_lines[-1])

    def test_file_roundtrip_through_dialogs(self):
        for name in ("P1", "P2"):
            self.panel.program.add(Point(name, [0.0] * 6, [0.0] * 6, "t"))
        self.panel.save_file()
        self.panel.new_program()
        self.assertEqual(self.panel.program.points, [])
        self.panel.open_file()
        self.assertEqual([p.name for p in self.panel.program.points], ["P1", "P2"])
        self.assertEqual(self.panel.list_box.size(), 2)

    def test_play_all_asks_confirm_then_sends(self):
        self.panel.program.add(Point("P1", [5.0, 0, 0, 0, 0, 0], [0.0] * 6, "t"))
        self.feed_still()
        self.panel.play_all()
        self.panel.refresh()
        self.assertEqual(self.confirms[-1][0], "재생 시작")
        self.assertIn("move_joint", self.session.names())

    def test_play_cancelled_sends_nothing(self):
        self.answer = False
        self.panel.program.add(Point("P1", [5.0, 0, 0, 0, 0, 0], [0.0] * 6, "t"))
        self.feed_still()
        self.panel.play_all()
        self.panel.refresh()
        self.assertNotIn("move_joint", self.session.names())

    def test_edit_buttons_disabled_while_running(self):
        self.panel.program.add(Point("P1", [5.0, 0, 0, 0, 0, 0], [0.0] * 6, "t"))
        self.feed_still()
        self.panel.play_all()
        self.panel.refresh()
        for button in (self.panel.delete_button, self.panel.save_file_button,
                       self.panel.open_file_button, self.panel.save_point_button):
            self.assertEqual(str(button.cget("state")), "disabled")
        self.assertEqual(str(self.panel.stop_button.cget("state")), "normal")

    def start_run(self, joint=5.0):
        self.panel.program.add(Point("P1", [joint, 0, 0, 0, 0, 0], [0.0] * 6, "t"))
        self.feed_still()
        self.panel.play_all()
        self.panel.refresh()

    def test_close_during_run_stops_replay(self):
        self.start_run()
        self.panel.program_dirty = False
        self.session.shutdown_result = False
        self.answer = False
        self.session.busy = False
        self.panel.on_close()
        self.assertEqual(self.panel.player.state, "aborted")
        sent = self.session.names().count("move_joint")
        self.now += 1.0
        self.panel.refresh()
        self.assertEqual(self.session.names().count("move_joint"), sent)

    def test_done_logged_once(self):
        self.start_run()
        self.session.busy = False
        self.session.current_status = st([5.0, 0, 0, 0, 0, 0])
        for _ in range(10):
            self.now += 0.1
            self.panel.refresh()
        self.assertEqual(self.panel.player.state, "done")
        self.assertEqual(self.panel.log_lines.count("재생 완료"), 1)

    def test_open_file_asks_when_unsaved(self):
        self.feed_still()
        self.panel.save_point()
        self.answer = False
        self.panel.open_file()
        self.assertEqual(len(self.panel.program.points), 1)
        self.assertEqual(self.confirms[-1][0], "저장 안 된 점")

    def test_close_asks_when_unsaved(self):
        self.feed_still()
        self.panel.save_point()
        self.answer = False
        self.panel.on_close()
        self.assertNotIn("shutdown", self.session.names())

    def test_escape_key_stops(self):
        self.root.update()
        self.panel.host_entry.focus_force()
        self.root.update()
        self.panel.host_entry.event_generate("<Escape>")
        self.root.update()
        self.assertEqual(self.session.names().count("stop"), 1)

    def test_external_address_needs_confirm(self):
        self.answer = False
        self.panel.connect()
        self.assertNotIn("connect", self.session.names())
        self.answer = True
        self.panel.connect()
        self.assertIn(("connect", ("192.168.10.100", 20001)), self.session.calls)


if __name__ == "__main__":
    unittest.main()

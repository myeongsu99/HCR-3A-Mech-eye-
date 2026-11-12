"""HCR-3A 점 저장·재생 창. 실행: python -m teach.teach_panel

연결·이동·정지·안전 검사는 hcr3a_remote의 RobotSession이 한다. 이 창은 안전 장치가 아니다.
"""
import os
import time
import tkinter as tk
from datetime import datetime
from tkinter import filedialog, messagebox, ttk

import teach.remote_path  # noqa: F401
from panel_state import SAFETY_NOTICE, STOP_WARNING
from session import RobotSession, is_loopback
from teach.teach_motion import CaptureRejected, JointHistory, capture_point
from teach.teach_player import TeachPlayer
from teach.teach_program import Program, ProgramError, load_program, save_program

REFRESH_MS = 100
HERE = os.path.dirname(os.path.abspath(__file__))
PROGRAM_DIR = os.path.join(os.path.dirname(HERE), "programs")
_FILE_TYPES = [("점 목록", "*.json")]


def _format(values) -> str:
    return " ".join(f"{v:.2f}" for v in values)


class TeachPanel:
    def __init__(self, root, session, joint_ranges, confirm=messagebox.askokcancel,
                 ask_open=filedialog.askopenfilename, ask_save=filedialog.asksaveasfilename,
                 clock=time.monotonic):
        self.root = root
        self.session = session
        self.confirm = confirm
        self.ask_open = ask_open
        self.ask_save = ask_save
        self.clock = clock
        self.program = Program()
        self.history = JointHistory()
        self.player = TeachPlayer(session, joint_ranges, self.history, clock=clock)
        self.log_lines = []
        self.program_dirty = False
        self._shown_reason = None
        self._logged_done = True
        self._after_id = None

        root.title("HCR-3A 점 저장·재생")
        root.protocol("WM_DELETE_WINDOW", self.on_close)
        root.bind("<Escape>", lambda _event: self.stop())
        root.columnconfigure(0, weight=1)
        self._build_top()
        self._build_status()
        self._build_points()
        self._build_controls()
        self._build_log()
        self._after_id = root.after(REFRESH_MS, self._refresh_loop)

    # ---------- 화면 구성 ----------

    def _build_top(self):
        frame = ttk.Frame(self.root, padding=8)
        frame.grid(row=0, column=0, sticky="ew")
        frame.columnconfigure(6, weight=1)
        ttk.Label(frame, text="주소").grid(row=0, column=0)
        self.host_entry = ttk.Entry(frame, width=16)
        self.host_entry.insert(0, "192.168.10.100")
        self.host_entry.grid(row=0, column=1, padx=4)
        ttk.Label(frame, text="포트").grid(row=0, column=2)
        self.port_entry = ttk.Entry(frame, width=7)
        self.port_entry.insert(0, "20001")
        self.port_entry.grid(row=0, column=3, padx=4)
        self.connect_button = ttk.Button(frame, text="연결", command=self.connect)
        self.connect_button.grid(row=0, column=4, padx=2)
        self.disconnect_button = ttk.Button(frame, text="해제", command=self.session.disconnect)
        self.disconnect_button.grid(row=0, column=5, padx=2)
        self.stop_button = tk.Button(frame, text="정지 (Esc)", command=self.stop, bg="#c62828",
                                     fg="white", activebackground="#8e0000", activeforeground="white",
                                     font=("", 14, "bold"), padx=24, pady=6)
        self.stop_button.grid(row=0, column=7, rowspan=2, padx=(8, 0))
        ttk.Label(frame, text=SAFETY_NOTICE).grid(row=1, column=0, columnspan=7, sticky="w", pady=(6, 0))
        self.warning_label = tk.Label(frame, text="", fg="#c62828", font=("", 11, "bold"),
                                      justify="left", anchor="w")
        self.warning_label.grid(row=2, column=0, columnspan=8, sticky="ew")

    def _build_status(self):
        frame = ttk.LabelFrame(self.root, text="상태", padding=8)
        frame.grid(row=1, column=0, sticky="ew", padx=8)
        self.state_label = ttk.Label(frame, text="서보 - / 로봇 - / 속도 -")
        self.state_label.grid(row=0, column=0, sticky="w")
        self.joint_label = ttk.Label(frame, text="관절: -")
        self.joint_label.grid(row=1, column=0, sticky="w")

    def _build_points(self):
        frame = ttk.LabelFrame(self.root, text="점 목록", padding=8)
        frame.grid(row=2, column=0, sticky="nsew", padx=8, pady=4)
        frame.columnconfigure(0, weight=1)
        self.root.rowconfigure(2, weight=1)
        self.list_box = tk.Listbox(frame, height=10, font=("Consolas", 10), exportselection=False)
        self.list_box.grid(row=0, column=0, rowspan=6, sticky="nsew")
        self.save_point_button = ttk.Button(frame, text="점 저장", command=self.save_point)
        self.delete_button = ttk.Button(frame, text="삭제", command=self.delete_point)
        self.up_button = ttk.Button(frame, text="위로", command=lambda: self.move_point(-1))
        self.down_button = ttk.Button(frame, text="아래로", command=lambda: self.move_point(1))
        self.name_entry = ttk.Entry(frame, width=12)
        self.rename_button = ttk.Button(frame, text="이름 바꾸기",
                                        command=lambda: self.rename_point(self.name_entry.get()))
        for row, widget in enumerate((self.save_point_button, self.delete_button, self.up_button,
                                      self.down_button, self.name_entry, self.rename_button)):
            widget.grid(row=row, column=1, sticky="ew", padx=(8, 0), pady=1)

    def _build_controls(self):
        frame = ttk.Frame(self.root, padding=8)
        frame.grid(row=3, column=0, sticky="ew")
        self.new_button = ttk.Button(frame, text="새 목록", command=self.new_program)
        self.save_file_button = ttk.Button(frame, text="파일 저장", command=self.save_file)
        self.open_file_button = ttk.Button(frame, text="파일 불러오기", command=self.open_file)
        ttk.Label(frame, text="속도 %").grid(row=0, column=3, padx=(12, 2))
        self.speed_choice = ttk.Combobox(frame, values=("10", "15", "20", "25"), width=4, state="readonly")
        self.speed_choice.set("10")
        self.speed_button = ttk.Button(frame, text="적용",
                                       command=lambda: self.session.set_speed(int(self.speed_choice.get()) / 100))
        self.play_step_button = ttk.Button(frame, text="한 점씩 재생", command=self.play_step)
        self.play_all_button = ttk.Button(frame, text="전체 재생", command=self.play_all)
        for column, widget in ((0, self.new_button), (1, self.save_file_button), (2, self.open_file_button),
                               (4, self.speed_choice), (5, self.speed_button),
                               (6, self.play_step_button), (7, self.play_all_button)):
            widget.grid(row=0, column=column, padx=2)
        self.edit_buttons = [self.save_point_button, self.delete_button, self.up_button, self.down_button,
                             self.rename_button, self.new_button, self.save_file_button,
                             self.open_file_button, self.speed_button, self.connect_button,
                             self.disconnect_button]

    def _build_log(self):
        frame = ttk.LabelFrame(self.root, text="기록", padding=8)
        frame.grid(row=4, column=0, sticky="ew", padx=8, pady=(0, 8))
        frame.columnconfigure(0, weight=1)
        self.log_text = tk.Text(frame, height=6, width=90)
        self.log_text.grid(row=0, column=0, sticky="ew")

    def _log(self, text):
        self.log_lines.append(text)
        self.log_text.insert("end", f"{time.strftime('%H:%M:%S')} {text}\n")
        self.log_text.see("end")

    # ---------- 목록 ----------

    def _selected(self):
        selection = self.list_box.curselection()
        return selection[0] if selection else None

    def _show_points(self, select=None):
        self.list_box.delete(0, "end")
        for i, p in enumerate(self.program.points, 1):
            self.list_box.insert("end", f"{i:2d}. {p.name:<8} J: {_format(p.joint)}")
        if select is not None and 0 <= select < len(self.program.points):
            self.list_box.selection_set(select)
            self.list_box.see(select)

    def _unsaved_ok(self, action: str) -> bool:
        if not (self.program_dirty and self.program.points):
            return True
        return self.confirm("저장 안 된 점", f"저장하지 않은 점은 사라집니다. {action}?")

    def save_point(self):
        status, now = self.session.status(), self.clock()
        self.history.add(status, now)  # 캡처할 상태도 정지 판정에 들어가게
        try:
            point = capture_point(status, self.history, now, self.program.next_name(),
                                  datetime.now().isoformat(timespec="seconds"))
        except CaptureRejected as exc:
            self._log(f"점 저장 안 됨: {exc}")
            return
        self.program.add(point)
        self.program_dirty = True
        self._show_points(len(self.program.points) - 1)
        self._log(f"{point.name} 저장: {_format(point.joint)}")

    def delete_point(self):
        index = self._selected()
        if index is not None:
            self.program.remove(index)
            self.program_dirty = True
            self._show_points(min(index, len(self.program.points) - 1))

    def move_point(self, delta: int):
        index = self._selected()
        if index is not None:
            self.program_dirty = True
            self._show_points(self.program.move(index, delta))

    def rename_point(self, name: str):
        index = self._selected()
        if index is None:
            self._log("이름을 바꿀 점을 고르세요")
            return
        try:
            self.program.rename(index, name)
        except ProgramError as exc:
            self._log(str(exc))
            return
        self.program_dirty = True
        self._show_points(index)

    def new_program(self):
        if not self._unsaved_ok("새 목록을 만들까요"):
            return
        self.program = Program()
        self.program_dirty = False
        self.player.next_index = 0
        self._show_points()

    def save_file(self):
        os.makedirs(PROGRAM_DIR, exist_ok=True)
        path = self.ask_save(initialdir=PROGRAM_DIR, defaultextension=".json", filetypes=_FILE_TYPES)
        if not path:
            return
        try:
            save_program(self.program, path)
        except (OSError, ValueError) as exc:
            self._log(f"저장 실패: {exc}")
            return
        self.program_dirty = False
        self._log(f"저장: {path}")

    def open_file(self):
        if not self._unsaved_ok("다른 파일을 불러올까요"):
            return
        path = self.ask_open(initialdir=PROGRAM_DIR, filetypes=_FILE_TYPES)
        if not path:
            return
        try:
            self.program = load_program(path)
        except ProgramError as exc:
            self._log(f"불러오기 실패: {exc}")
            return
        self.player.next_index = 0
        self.program_dirty = False
        self._show_points()
        self._log(f"불러옴: {path} ({len(self.program.points)}개)")

    # ---------- 연결, 정지, 재생 ----------

    def connect(self):
        host = self.host_entry.get().strip()
        try:
            port = int(self.port_entry.get())
            if not 1 <= port <= 65535:
                raise ValueError
        except ValueError:
            self._log("포트는 1~65535 사이의 숫자여야 합니다")
            return
        if not host:
            self._log("주소를 입력하세요")
            return
        if not is_loopback(host) and not self.confirm(
                "외부 주소 접속", f"실물 로봇이나 다른 기기에 접속합니다: {host}:{port}\n계속할까요?"):
            return
        self.session.connect(host, port)

    def stop(self):
        self.player.stop()
        self._log("정지 전송")

    def play_all(self):
        self._play(0, single=False)

    def play_step(self):
        index = self.player.next_index
        if index >= len(self.program.points):
            index = 0
        self._play(index, single=True)

    def _play(self, index: int, single: bool):
        reason = self.player.check_start(self.program, index)
        if reason:
            self._log(f"재생 안 됨: {reason}")
            return
        current, target, segments = self.player.plan(self.program, index)
        deltas = [b - a for a, b in zip(current, target)]
        name = self.program.points[index].name
        mode = "한 점" if single else f"{len(self.program.points) - index}개 점 전체"
        text = (f"{name}부터 {mode} 재생\n현재: {_format(current)}\n목표: {_format(target)}\n"
                f"이동량: {_format(deltas)}\n{segments}번에 나눠 이동합니다. 경로를 확인했나요?")
        if not self.confirm("재생 시작", text):
            return
        for line in self.player.start(self.program, index, single):
            self._log(line)
        if self.player.state == "running":
            self._logged_done = False
            self._log(f"재생 시작: {name}")

    # ---------- 닫기, 갱신 ----------

    def on_close(self):
        if not self._unsaved_ok("창을 닫을까요"):
            return
        self.player.stop()  # 정지 확인 창이 떠 있는 동안 재생이 이어지지 않게
        if self.session.shutdown():
            self.destroy()
            return
        if self.confirm("정지 확인 실패", f"{STOP_WARNING}\n그래도 닫을까요?"):
            self.session.close()
            self.destroy()

    def destroy(self):
        if self._after_id is not None:
            self.root.after_cancel(self._after_id)
            self._after_id = None
        self.root.destroy()

    def _refresh_loop(self):
        self.refresh()
        self._after_id = self.root.after(REFRESH_MS, self._refresh_loop)

    def refresh(self):
        self.session.tick()
        for line in self.player.tick():
            self._log(line)
        view = self.session.view()
        running = self.player.state == "running"
        if self.player.reason != self._shown_reason:
            self._shown_reason = self.player.reason
            if self.player.reason:
                self._log(f"재생 중단: {self.player.reason}")
        if self.player.state == "done" and not self._logged_done:
            self._logged_done = True
            self._log("재생 완료")

        connected = view.can_disconnect
        for button in self.edit_buttons:
            self._set_enabled(button, not running)
        self._set_enabled(self.connect_button, view.can_connect and not running)
        self._set_enabled(self.disconnect_button, connected and not running)
        self._set_enabled(self.save_point_button, connected and not running)
        self._set_enabled(self.speed_button, connected and not running)
        for button in (self.play_step_button, self.play_all_button):
            self._set_enabled(button, connected and view.can_move and not running)
        warnings = list(view.warnings)
        if self.player.state == "aborted" and self.player.reason:
            warnings.append(f"재생 중단: {self.player.reason}")
        self.warning_label.configure(text="\n".join(warnings))
        self._show_status(self.session.status())

    @staticmethod
    def _set_enabled(button, enabled):
        button.configure(state="normal" if enabled else "disabled")

    def _show_status(self, status):
        if status is None:
            self.state_label.configure(text="서보 - / 로봇 - / 속도 -")
            self.joint_label.configure(text="관절: -")
            return
        speed = "-" if status.speed is None else f"{status.speed * 100:.0f}%"
        servo = "켜짐" if status.servo_on else "꺼짐"
        self.state_label.configure(text=f"서보 {servo} / 로봇 {status.robot_state} / 속도 {speed}")
        self.joint_label.configure(text=f"관절: {_format(status.joint)}")


def main():
    session = RobotSession(log_dir=os.path.join(HERE, "logs"))
    root = tk.Tk()
    # RobotSession은 관절 범위를 공개하지 않아 내부 속성을 읽는다(hcr3a_remote는 고치지 않는다).
    TeachPanel(root, session, joint_ranges=lambda: list(session._joint_ranges))
    root.mainloop()


if __name__ == "__main__":
    main()

"""Real-robot procedure step 2: set speed to 10% and confirm the robot does not move.

Uses RobotSession from hcr3a_remote unchanged: version -> robot_spec -> event_on -> monitoring_on
-> robot_speed 0.10. Then watches the monitoring stream for a few seconds. No motion commands.
Servo is not touched (it was already on from the pendant).

Usage: python spike/robot/step2_speed.py [--host 192.168.10.100] [--watch 3]
"""
import argparse
import os
import sys
import time

REMOTE = r"C:\Users\135\Documents\GitHub\method.system_programming-hcr3a\hcr3a_remote"
sys.path.insert(0, REMOTE)

from session import RobotSession  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="192.168.10.100")
    ap.add_argument("--port", type=int, default=20001)
    ap.add_argument("--watch", type=float, default=3.0)
    args = ap.parse_args()

    s = RobotSession(log_dir=os.path.join(HERE, "logs"))
    s.connect(args.host, args.port)
    deadline = time.monotonic() + 15
    while not s.idle() and time.monotonic() < deadline:
        time.sleep(0.05)
    time.sleep(0.5)  # let the first monitoring messages arrive
    for n in s.drain_notices():
        print("notice:", n)

    first = s.status()
    if first is None:
        print("no monitoring status received - stop")
        s.close()
        return
    samples, t_end = [], time.monotonic() + args.watch
    while time.monotonic() < t_end:
        st = s.status()
        if st is not None:
            samples.append(st)
        time.sleep(0.2)
    last = s.status() or samples[-1]
    view = s.view()

    drift = max(abs(a - b) for st in samples for a, b in zip(st.joint, first.joint))
    print("===== STEP 2 =====")
    print(f"speed reported : {last.speed!r}  (expected 0.1 = 10%)")
    print(f"servo_on       : {last.servo_on}   robot_state: {last.robot_state}")
    print(f"emergency      : {last.emergency}   collision: {last.collision}")
    print(f"joint drift over {args.watch:.0f} s: {drift:.4f} deg  ({len(samples)} samples)")
    print("joint deg      :", [round(x, 2) for x in last.joint])
    print("panel warnings :", view.warnings or "none")
    for n in s.drain_notices():
        print("notice:", n)
    s.close()  # robot is idle, so no stop is needed before closing
    print("closed")


if __name__ == "__main__":
    main()

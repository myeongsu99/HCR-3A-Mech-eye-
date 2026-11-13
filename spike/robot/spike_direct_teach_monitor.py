"""SPIKE (throwaway): can the PC read joint angles continuously while the arm is moved by hand
(pendant direct teaching)? Sends only version / event_on / monitoring_on / monitoring_off.
No speed, servo or motion commands.

Usage: python spike/robot/spike_direct_teach_monitor.py [--seconds 45] [--interval 50]
"""
import argparse
import json
import os
import sys
import time

import cv2
import numpy as np

REMOTE = r"C:\Users\135\Documents\GitHub\method.system_programming-hcr3a\hcr3a_remote"
sys.path.insert(0, REMOTE)

from client import CommLog, GatewayClient  # noqa: E402
from protocol import parse_mon  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="192.168.10.100")
    ap.add_argument("--seconds", type=float, default=45)
    ap.add_argument("--interval", type=int, default=50, help="requested monitoring interval in ms")
    args = ap.parse_args()

    stamp = time.strftime("%Y%m%d_%H%M%S")
    log = CommLog(os.path.join(HERE, "logs", f"spike_teach_{stamp}.jsonl"))
    rows, events = [], []

    def on_message(m):
        t = time.monotonic()
        if m.type == "MON":
            st = parse_mon(m)
            if st is not None:
                rows.append((t, st.joint, st.servo_on, st.robot_state, st.speed))
        elif m.type == "EVENT":
            events.append((t, m.data.get("data")))

    c = GatewayClient(on_message, lambda why: print("DISCONNECTED:", why), log=log, ack_timeout=3.0)
    c.connect(args.host, 20001)
    ack = c.request("version")
    print("version ok:", ack.ok)
    c.request("event_on")
    ack = c.request("monitoring_on", {"interval": args.interval, "target": ["status", "motion"]})
    print(f"monitoring_on interval={args.interval}ms ok={ack.ok} msg={ack.message!r}")
    if not ack.ok:
        ack = c.request("monitoring_on", {"interval": 200, "target": ["status", "motion"]})
        print("fallback 200ms ok:", ack.ok)
    t0 = time.monotonic()
    print(f"recording {args.seconds:.0f} s ... (move the arm by hand in direct teaching)")
    while time.monotonic() - t0 < args.seconds:
        time.sleep(1)
        print(f"  {time.monotonic() - t0:4.0f}s  samples={len(rows)}", flush=True)
    try:
        c.request("monitoring_off")
    finally:
        c.close()
        log.close()

    if len(rows) < 2:
        print("too few samples:", len(rows))
        return
    t = np.array([r[0] for r in rows]) - t0
    j = np.array([r[1] for r in rows])
    gaps = np.diff(t)
    print("\n===== RESULT =====")
    print(f"samples {len(rows)} over {t[-1] - t[0]:.1f} s -> {len(rows) / (t[-1] - t[0]):.1f} Hz")
    print(f"gap median {np.median(gaps) * 1000:.0f} ms, max {gaps.max() * 1000:.0f} ms, gaps>500ms: {int(np.sum(gaps > 0.5))}")
    print("joint range moved (deg):", np.round(j.max(0) - j.min(0), 2).tolist())
    states = []
    for r in rows:
        key = (r[2], r[3], r[4])
        if not states or states[-1][1] != key:
            states.append((r[0] - t0, key))
    print("state changes (t, (servo_on, robot_state, speed)):")
    for s in states:
        print(f"  {s[0]:6.1f}s  {s[1]}")
    print(f"events: {len(events)}")
    for te, d in events[:20]:
        print(f"  {te - t0:6.1f}s  {json.dumps(d, ensure_ascii=False)[:200]}")

    # plot joints vs time
    W, H, pad = 1200, 600, 50
    img = np.full((H, W, 3), 255, np.uint8)
    lo, hi = j.min(), j.max()
    span = max(hi - lo, 1.0)
    colors = [(0, 0, 220), (0, 160, 0), (220, 0, 0), (0, 160, 220), (200, 0, 200), (100, 100, 100)]
    for k in range(6):
        pts = np.stack([pad + (t - t[0]) / max(t[-1] - t[0], 1e-6) * (W - 2 * pad),
                        H - pad - (j[:, k] - lo) / span * (H - 2 * pad)], 1).astype(np.int32)
        cv2.polylines(img, [pts], False, colors[k], 2)
        cv2.putText(img, f"J{k + 1}", (W - pad + 5, int(pts[-1][1])), cv2.FONT_HERSHEY_SIMPLEX, 0.6, colors[k], 2)
    for g_t in t[1:][gaps > 0.5]:
        x = int(pad + (g_t - t[0]) / max(t[-1] - t[0], 1e-6) * (W - 2 * pad))
        cv2.line(img, (x, pad), (x, H - pad), (0, 0, 0), 1)
    cv2.putText(img, f"joints vs time ({len(rows)} samples, {t[-1] - t[0]:.0f} s, {lo:.0f}..{hi:.0f} deg)",
                (pad, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
    out = os.path.join(HERE, "logs", f"spike_teach_{stamp}.png")
    cv2.imwrite(out, img)
    print("plot:", out)


if __name__ == "__main__":
    main()

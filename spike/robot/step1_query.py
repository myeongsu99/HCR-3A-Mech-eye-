"""Real-robot procedure step 1: connect and query only. The robot does not move.

Sends only read requests: version, robot_spec, status. No speed, servo, event or monitoring
commands. Uses the GatewayClient from the earlier hcr3a_remote project unchanged.

Usage: python spike/robot/step1_query.py [--host 192.168.10.100] [--port 20001]
"""
import argparse
import json
import os
import sys
import time

REMOTE = r"C:\Users\135\Documents\GitHub\method.system_programming-hcr3a\hcr3a_remote"
sys.path.insert(0, REMOTE)

from client import AckTimeout, CommLog, GatewayClient, NotConnected  # noqa: E402
from protocol import model_name, parse_status  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))


def show(title, ack):
    print(f"\n[{title}] ok={ack.ok} message={ack.message!r}")
    print(json.dumps(ack.detail, ensure_ascii=False, indent=2)[:3000])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="192.168.10.100")
    ap.add_argument("--port", type=int, default=20001)
    args = ap.parse_args()

    log_path = os.path.join(HERE, "logs", time.strftime("step1_%Y%m%d_%H%M%S.jsonl"))
    log = CommLog(log_path)
    other = []
    client = GatewayClient(lambda m: other.append(m), lambda why: print("DISCONNECTED:", why),
                           log=log, ack_timeout=3.0)
    client.connect(args.host, args.port)
    print(f"connected to {args.host}:{args.port}")
    try:
        version = client.request("version")
        show("version", version)
        if not version.ok:
            if version.message == "ERROR_AUTHENTICATION":
                print("\nSTOP: authentication code required (procedure step 1-2). Not bypassing.")
            return
        spec = client.request("robot_spec")
        name = model_name(spec.detail) if spec.ok else None
        print(f"\n[robot_spec] ok={spec.ok} model={name!r}")
        print(json.dumps(spec.detail, ensure_ascii=False, indent=2)[:3000])
        status = client.request("status")
        show("status", status)
        parsed = parse_status(status.detail) if status.ok else None
        print("\n===== SUMMARY =====")
        print(f"model: {name}  ({'OK' if name == 'HCR3' else 'MISMATCH - stop'})")
        if parsed is None:
            print("status: could not parse (format differs from RodiSim - stop)")
        else:
            print(f"servo_on={parsed.servo_on}  robot_state={parsed.robot_state}")
            print("joint deg   :", [round(x, 2) for x in parsed.joint])
            print("position mm :", [round(x, 2) for x in parsed.position])
            print("orient. deg :", [round(x, 2) for x in parsed.orientation])
    except (AckTimeout, NotConnected) as exc:
        print("FAILED:", exc)
    finally:
        client.close()
        log.close()
        if other:
            print(f"\n(other messages received: {len(other)}, types {sorted({m.type for m in other})})")
        print("log:", log_path)


if __name__ == "__main__":
    main()

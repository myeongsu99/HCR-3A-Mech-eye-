"""이전 프로젝트 hcr3a_remote의 검증된 모듈(session, safety, protocol, panel_state)을 불러올 수 있게 한다.

그 폴더의 파일은 고치지 않는다. import하면 ensure()가 실행된다.
"""
import os
import sys

REMOTE_DIR = r"C:\Users\135\Documents\GitHub\method.system_programming-hcr3a\hcr3a_remote"


def ensure() -> None:
    if not os.path.isdir(REMOTE_DIR):
        raise SystemExit(f"hcr3a_remote 폴더를 찾을 수 없습니다: {REMOTE_DIR}")
    if REMOTE_DIR not in sys.path:
        sys.path.insert(0, REMOTE_DIR)


ensure()

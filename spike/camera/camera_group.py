"""카메라에 연결한 직후 파라미터 그룹을 123으로 맞춘다.

카메라를 다시 연결하면 그룹이 calib으로 돌아가 있는 일이 반복됐고(2026-11-12, 11-13),
API에는 '기본 그룹' 설정이 없다. 그래서 모든 스크립트가 연결 직후 이 함수를 부른다.
사용자 지시(2026-11-13): 묻지 말고 123으로 바꾸고 시작할 것.
"""
GROUP = "123"


def use_group(camera, name: str = GROUP) -> None:
    manager = camera.user_set_manager()
    before = camera.current_user_set().get_name()[1]
    if before != name:
        err = manager.select_user_set(name)
        if not err.is_ok():
            raise RuntimeError(f"파라미터 그룹 {name} 선택 실패: {err.error_description}")
        print(f"parameter group: {before} -> {name}")
    else:
        print(f"parameter group: {name}")

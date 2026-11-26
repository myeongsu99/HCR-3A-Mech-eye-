"""Mech-Eye NANO-GL CAD(STEP) → camera.stl(카메라 광학 좌표계 기준, mm). 한 번만 돌리면 된다.

실행: .\\.venv\\Scripts\\python.exe spike/gui/tools/camera_to_mesh.py "C:\\Users\\135\\Downloads\\Mech-Eye NANO-GL_3D model_Right-angle connector_V2608.stp" spike/gui/static/meshes
필요: gmsh(pip). 원본 STEP은 저장소에 넣지 않는다.

- 넣는 것: 카메라 몸통(CAMERA2)과 ㄱ자 커넥터 선(CABLE1·2). 빼는 것: 제조사 브래킷(실물은 직접 출력한 브래킷), 시야 부피(FOV_*).
- 카메라 좌표계: FOV_2D_CAMERA 사각뿔(꼭짓점 = 렌즈 중심)의 밑면 중심 쪽 = z(보는 방향), y = CAD 아래(-z, 브래킷 쪽), x = y × z.
  원점 = 그 축이 앞유리 면(FOV_3D_300-450의 가까운 면에서 300mm 뒤 = 제조사 시야 거리의 기준면)과 만나는 점.
  11-26 확인: 보는 축이 몸통 정면보다 투사기 쪽으로 7° 기울어 있고, 손눈 보정 X의 Ry −5.7°와 부호가 같다(위아래를 뒤집으면 +7°).
  원점을 렌즈 중심에 두면 앞유리가 플랜지 면 뒤 82mm에 그려지지만 실측은 약 105mm, 보정 원점은 102.7mm → 앞유리 면이 맞다.
화면은 이 메시를 플랜지 · Rz(−sign·q6) · X 에 그린다(runner snapshot "camera").
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from step_to_mesh import MAX_BYTES, write_stl  # noqa: E402

KEEP = ("CAMERA2", "CABLE1", "CABLE2")
FOV = "FOV_2D_CAMERA"
FOV_3D = "FOV_3D_300-450"
FOV_3D_NEAR_MM = 300.0


def optical_frame(pts: np.ndarray, ref_y=None) -> np.ndarray:
    """FOV_2D_CAMERA 꼭짓점 5개(CAD mm) → 카메라 좌표계(4×4, CAD 기준). ref_y: 원점을 보는 축 위 CAD y = ref_y 면으로."""
    ys = pts[:, 1]
    apex_i = int(np.argmax(np.abs(ys - np.median(ys))))     # 나머지 4개(밑면)와 y가 크게 다른 점
    apex = pts[apex_i]
    base = np.delete(pts, apex_i, axis=0).mean(axis=0)
    z = (base - apex) / np.linalg.norm(base - apex)
    y = np.array([0.0, 0.0, -1.0])
    y = y - z * (y @ z)
    y /= np.linalg.norm(y)
    T = np.eye(4)
    T[:3, :3] = np.column_stack([np.cross(y, z), y, z])
    T[:3, 3] = apex if ref_y is None else apex + z * (ref_y - apex[1]) / z[1]
    return T


def read(stp: str, size: float):
    """→ (삼각형 (N,3,3) CAD 좌표, FOV_2D_CAMERA 꼭짓점, 앞유리 기준면 CAD y)."""
    import gmsh
    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    gmsh.option.setNumber("Geometry.OCCImportLabels", 1)
    gmsh.model.occ.importShapes(stp)
    gmsh.model.occ.synchronize()
    fov, ref_y, keep, drop = None, None, [], []
    for d, tag in gmsh.model.getEntities(3):
        parts = gmsh.model.getEntityName(d, tag).split("/")
        if FOV in parts:
            pts = gmsh.model.getBoundary([(d, tag)], recursive=True, oriented=False)
            fov = np.unique(np.round([gmsh.model.getValue(0, abs(p[1]), []) for p in pts], 4), axis=0)
        if FOV_3D in parts:                              # 보는 방향이 CAD −y → 가까운 면 = y가 가장 큰 면
            ymax = gmsh.model.getBoundingBox(d, tag)[4]
            ref_y = ymax + FOV_3D_NEAR_MM
        if any(k in parts for k in KEEP):
            keep.append(tag)
        else:
            drop.append((d, tag))
    gmsh.model.occ.remove(drop, recursive=True)          # 브래킷·시야 부피는 메시를 만들지 않음(느림)
    gmsh.model.occ.synchronize()
    gmsh.option.setNumber("Mesh.MeshSizeMin", size * 0.5)
    gmsh.option.setNumber("Mesh.MeshSizeMax", size)
    gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 6)
    gmsh.model.mesh.generate(2)
    tris = []
    for tag in keep:
        for _, s in gmsh.model.getBoundary([(3, tag)], oriented=False):
            etypes, _, enodes = gmsh.model.mesh.getElements(2, abs(s))
            for et, nodes in zip(etypes, enodes):
                if et != 2:
                    continue
                for tri in np.asarray(nodes, dtype=np.int64).reshape(-1, 3):
                    tris.append([gmsh.model.mesh.getNode(int(n))[0] for n in tri])
    gmsh.finalize()
    if fov is None or len(fov) != 5 or ref_y is None:
        raise SystemExit(f"{FOV} 사각뿔 또는 {FOV_3D}를 찾지 못함")
    return np.array(tris), fov, ref_y


def cluster(tris: np.ndarray, cell: float) -> np.ndarray:
    """격자 cell(mm) 안의 점을 하나로 합쳐 삼각형 수를 줄인다(찌그러진·겹친 삼각형은 버림)."""
    v = tris.reshape(-1, 3)
    keys, inv = np.unique(np.floor(v / cell).astype(np.int64), axis=0, return_inverse=True)
    inv = inv.reshape(-1)
    centers = np.zeros((len(keys), 3))
    np.add.at(centers, inv, v)
    centers /= np.bincount(inv, minlength=len(keys))[:, None]
    f = inv.reshape(-1, 3)
    f = f[(f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 0] != f[:, 2])]
    _, first = np.unique(np.sort(f, axis=1), axis=0, return_index=True)
    return centers[f[np.sort(first)]]


def main():
    stp, out = sys.argv[1], sys.argv[2]
    size = 5.0
    print(f"메시 {size:.0f}mm로 만드는 중(몇 분)…", flush=True)
    tris, fov, ref_y = read(stp, size)
    print(f"삼각형 {len(tris)}개", flush=True)
    cell = 0.5
    while 84 + 50 * len(tris) > MAX_BYTES:            # 작은 홈·모서리가 많아 메시 크기를 키워도 안 줄어듦 → 점을 합침
        cell *= 1.25
        tris = cluster(tris, cell)
        print(f"  점 합치기 {cell:.2f}mm → 삼각형 {len(tris)}개", flush=True)
    T = optical_frame(fov, ref_y)
    Tinv = np.linalg.inv(T)
    pts = (Tinv[:3, :3] @ tris.reshape(-1, 3).T).T + Tinv[:3, 3]
    write_stl(os.path.join(out, "camera.stl"), pts.reshape(-1, 3, 3))
    tilt = np.degrees(np.arccos(-T[1, 2]))
    print(f"카메라 원점(CAD, 앞유리 면 y {ref_y:.2f}) {np.round(T[:3, 3], 2).tolist()}, 몸통 정면 대비 보는 축 {tilt:.1f}°, "
          f"메시 {size:.1f}mm, 점 합치기 {cell:.2f}mm, 삼각형 {len(tris)}개")
    meta_path = os.path.join(out, "meta.json")
    meta = json.load(open(meta_path, encoding="utf-8")) if os.path.exists(meta_path) else {}
    meta["camera"] = {"source": os.path.basename(stp), "parts": list(KEEP), "mesh_size_mm": size, "merge_mm": round(cell, 2),
                      "origin_cad_mm": [round(v, 3) for v in T[:3, 3]], "origin": "보는 축 ∩ 앞유리 면", "axis_tilt_deg": round(float(tilt), 2)}
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()

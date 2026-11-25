"""HCR-3A CAD(STEP 조립품) → 링크별 STL(그 링크 좌표계 기준, mm). 한 번만 돌리면 된다.

실행: .\\.venv\\Scripts\\python.exe spike/gui/tools/step_to_mesh.py "C:\\Users\\135\\Desktop\\통신\\Body HCR3A R00 3D.stp" spike/gui/static/meshes
필요: gmsh(pip). 원본 STEP은 저장소에 넣지 않는다.

1. STEP의 하위 조립품 배치(NEXT_ASSEMBLY_USAGE_OCCURRENCE → ITEM_DEFINED_TRANSFORMATION)에서 J1…J6 회전축을 읽는다.
2. CAD 자세(팔이 +y로 곧게 섬)가 DH의 어떤 관절 값(q_cad)인지와 CAD → 베이스 회전을 축 직선이 겹치도록 맞춘다.
3. gmsh로 표면 메시를 만들어 조립품마다 붙는 링크 좌표계로 옮겨 STL로 저장한다.
"""
import json
import math
import os
import re
import struct
import sys
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import kin  # noqa: E402

JOINT_ASM = ["HCR3A_J1_ASSY_R1", "HCR3A_J2_ASSY_R1", "HCR3A_J3_ASSY_R1",
             "HCR3A_J4_ASSY_R1", "HCR3A_J5_ASSY_R1", "HCR3A_J6_ASSY_R1"]
# 조립품 → 함께 움직이는 링크(11-25 크기 확인: 위팔 관은 J2·J3에 반씩, 아래팔 관은 ARM)
LINK_OF = {"HCR3A_BASE_ASSY_R1": 0, "HCR3A_J1_ASSY_R1": 1, "HCR3A_J2_ASSY_R1": 2, "HCR3A_J3_ASSY_R1": 2,
           "HCR3A_ARM_ASSY_R1": 3, "HCR3A_J4_ASSY_R1": 3, "HCR3A_J5_ASSY_R1": 4, "HCR3A_J6_ASSY_R1": 5,
           "HCR3A_TOOL_IO_ASSY_R1": 6}
R_CAD = np.array([[1.0, 0, 0], [0, 0, -1.0], [0, 1.0, 0]])     # CAD y(위) → 베이스 z
MAX_BYTES = 1_000_000


def _nums(s):
    return [float(x) for x in re.findall(r"[-+]?\d+\.?\d*(?:E[-+]?\d+)?", s)]


def read_placements(path):
    """맨 위 조립품의 하위 조립품 이름 → (원점, z축) CAD 좌표."""
    data = open(path, encoding="utf-8", errors="replace").read().split("DATA;", 1)[1]
    ent = {int(m.group(1)): " ".join(m.group(2).split())
           for m in re.finditer(r"#(\d+)\s*=\s*(.*?);\s*(?=#\d+\s*=|ENDSEC)", data, re.S)}
    refs = lambda s: [int(x) for x in re.findall(r"#(\d+)", s)]  # noqa: E731

    def vec(i):
        return np.array(_nums(ent[i].split(",", 1)[1]))

    def placement(i):
        r = refs(ent[i])
        p = vec(r[0])
        z = vec(r[1]) if len(r) > 1 else np.array([0, 0, 1.0])
        x = vec(r[2]) if len(r) > 2 else np.array([1.0, 0, 0])
        x = x - z * (x @ z)
        x /= np.linalg.norm(x)
        T = np.eye(4)
        T[:3, :3] = np.column_stack([x, np.cross(z, x), z])
        T[:3, 3] = p
        return T

    name = {}
    for i, s in ent.items():
        if s.startswith("PRODUCT_DEFINITION("):
            prod = ent[refs(ent[refs(s)[0]])[0]]
            name[i] = re.findall(r"'([^']*)'", prod)[0]
    nauo = {i: refs(s)[:2] for i, s in ent.items() if s.startswith("NEXT_ASSEMBLY_USAGE_OCCURRENCE(")}
    out = {}
    for i, s in ent.items():
        if not s.startswith("CONTEXT_DEPENDENT_SHAPE_REPRESENTATION("):
            continue
        rel, pds = refs(s)[:2]
        n = refs(ent[pds])[-1]
        if n not in nauo:
            continue
        parent, child = nauo[n]
        if not name.get(parent, "").startswith("BODY_"):
            continue
        idt = [k for k in refs(ent[rel]) if ent.get(k, "").startswith("ITEM_DEFINED_TRANSFORMATION")][0]
        a1, a2 = refs(ent[idt])[:2]
        T = placement(a2) @ np.linalg.inv(placement(a1))
        out[name[child].removesuffix("_ASM")] = (T[:3, 3], T[:3, 2])
    return out


def base_R(psi):
    c, s = math.cos(psi), math.sin(psi)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]]) @ R_CAD


def _residual(x, axes):
    psi, q = x[0], [0.0, x[1], x[2], x[3], x[4], 0.0]
    R = base_R(psi)
    F = kin.link_frames(q)
    out = []
    for i, (p, u) in enumerate(axes):
        o, v = F[i][:3, 3], F[i][:3, 2]
        pb, ub = R @ p, R @ u
        d = pb - o
        out += list(d - v * (d @ v))                 # 축 직선 사이 수직 거리
        out += list(np.cross(ub, v) * 100.0)         # 방향(부호 무관)
    return np.array(out)


def fit(axes):
    """→ (psi, q_cad, 최대 축 거리 mm). q1·q6은 축 위치에 영향이 없어 0으로 둔다."""
    best = None
    for psi0 in (0.0, math.pi / 2, math.pi, -math.pi / 2):
        for q20, q40 in ((-90, -90), (-90, 90), (90, -90), (90, 90)):
            x = np.radians([0, q20, 0, q40, 0]) * [0, 1, 1, 1, 1] + [psi0, 0, 0, 0, 0]
            x[1:] = np.degrees(x[1:])
            for _ in range(60):
                r = _residual(x, axes)
                J = np.empty((len(r), 5))
                for k in range(5):
                    xp = x.copy()
                    xp[k] += 1e-5
                    J[:, k] = (_residual(xp, axes) - r) / 1e-5
                dx = np.linalg.lstsq(J, -r, rcond=None)[0]
                x = x + np.clip(dx, -10, 10)
                if np.linalg.norm(dx) < 1e-9:
                    break
            cost = float(_residual(x, axes) @ _residual(x, axes))
            if best is None or cost < best[0]:
                best = (cost, x.copy())
    x = best[1]
    r = _residual(x, axes).reshape(-1, 6)[:, :3]
    return x[0], [0.0, x[1], x[2], x[3], x[4], 0.0], float(np.linalg.norm(r, axis=1).max())


def write_stl(path, tris):
    with open(path, "wb") as f:
        f.write(b"HCR-3A link mesh".ljust(80, b" "))
        f.write(struct.pack("<I", len(tris)))
        for t in tris:
            n = np.cross(t[1] - t[0], t[2] - t[0])
            n = n / (np.linalg.norm(n) or 1.0)
            f.write(struct.pack("<12fH", *n, *t[0], *t[1], *t[2], 0))


def mesh_links(stp, size):
    """gmsh 표면 메시 → 링크 번호 → 삼각형 (N, 3, 3) CAD 좌표."""
    import gmsh
    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    gmsh.option.setNumber("Geometry.OCCImportLabels", 1)
    gmsh.model.occ.importShapes(stp)
    gmsh.model.occ.synchronize()
    gmsh.option.setNumber("Mesh.MeshSizeMin", size * 0.5)
    gmsh.option.setNumber("Mesh.MeshSizeMax", size)
    gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 12)
    gmsh.model.mesh.generate(2)
    tris = defaultdict(list)
    for d, tag in gmsh.model.getEntities(3):
        parts = gmsh.model.getEntityName(d, tag).split("/")
        key = parts[2] if len(parts) > 2 and parts[1].startswith("BODY") else None
        link = LINK_OF.get(key, 0)                   # 이름 없는 COMPOUND = 베이스 바닥판·케이블
        for _, s in gmsh.model.getBoundary([(d, tag)], oriented=False):
            etypes, _, enodes = gmsh.model.mesh.getElements(2, abs(s))
            for et, nodes in zip(etypes, enodes):
                if et != 2:                          # 3절점 삼각형
                    continue
                for tri in np.asarray(nodes, dtype=np.int64).reshape(-1, 3):
                    tris[link].append([gmsh.model.mesh.getNode(int(n))[0] for n in tri])
    gmsh.finalize()
    return {k: np.array(v) for k, v in tris.items()}


def main():
    stp, out = sys.argv[1], sys.argv[2]
    os.makedirs(out, exist_ok=True)
    pl = read_placements(stp)
    axes = [pl[n] for n in JOINT_ASM]
    psi, q_cad, res = fit(axes)
    print(f"CAD 자세 q = {np.round(q_cad, 2).tolist()}, 베이스 회전 {math.degrees(psi):.2f}°, 축 거리 최대 {res:.3f}mm")
    R = base_R(psi)
    F = kin.link_frames(q_cad)
    size = 6.0
    while True:
        links = mesh_links(stp, size)
        biggest = max(84 + 50 * len(t) for t in links.values())
        print(f"메시 크기 {size:.0f}mm: 가장 큰 링크 {biggest / 1e6:.2f}MB")
        if biggest <= MAX_BYTES:
            break
        size *= 1.5
    for i in range(7):
        t = links.get(i, np.zeros((0, 3, 3)))
        Finv = np.linalg.inv(F[i])
        pts = (R @ t.reshape(-1, 3).T).T                 # CAD → 베이스
        pts = (Finv[:3, :3] @ pts.T).T + Finv[:3, 3]     # 베이스 → 링크 좌표계
        write_stl(os.path.join(out, f"link{i}.stl"), pts.reshape(-1, 3, 3))
        print(f"link{i}.stl: 삼각형 {len(t)}개")
    meta = {"q_cad": [round(v, 4) for v in q_cad], "psi_deg": round(math.degrees(psi), 4), "residual_mm": round(res, 4),
            "mesh_size_mm": size, "parts": {f"link{i}": sorted(k for k, v in LINK_OF.items() if v == i) for i in range(7)},
            "source": os.path.basename(stp)}
    with open(os.path.join(out, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()

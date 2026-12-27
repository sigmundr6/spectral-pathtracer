"""Verify the standalone C++ modular binocular assembler against Python references.

Usage:
    python tests/assembly.py PATH_TO_OPTICS_ASSEMBLE_EXE
"""
from collections import defaultdict
import math
from pathlib import Path
import re
import subprocess
import sys
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import abbe_koenig as ak
import binocular as b
import binocular_scene as bs
import porro as pr

ALL_COMPONENTS = ("objective", "prism", "flattener", "eyepiece", "housing")
PRISM_SURFACES = {"window", "silvered", "roof", "leg"}
EXPECTED_EYE_TOL = 1e-6
POS_TOL = 1e-5
NORM_TOL = 1e-6
INDEX_TOL = 1e-6


def parse_optics(path):
    """Parse a CS184_OPTICS file into structured dicts and validate basic invariants."""
    indices = {}
    metals = {}
    diffuses = {}
    surfaces = {}
    caps = []
    tris = []
    used = set()

    for line_no, raw in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        toks = line.split()
        cmd = toks[0]
        where = f"{path}:{line_no}"
        if cmd == "index":
            assert len(toks) == 42, f"{where}: expected 42 tokens, got {len(toks)}"
            name = toks[1]
            assert name not in used, f"{where}: duplicate name {name}"
            vals = np.array([float(x) for x in toks[2:]], dtype=float)
            assert np.isfinite(vals).all() and (vals >= 1.0).all() and (vals <= 5.0).all(), where
            indices[name] = vals
            used.add(name)
        elif cmd == "metal":
            assert len(toks) == 82, f"{where}: expected 82 tokens, got {len(toks)}"
            name = toks[1]
            assert name not in used, f"{where}: duplicate name {name}"
            n = np.array([float(x) for x in toks[2:42]], dtype=float)
            k = np.array([float(x) for x in toks[42:82]], dtype=float)
            assert np.isfinite(n).all() and (n > 0.0).all() and (n <= 20.0).all(), where
            assert np.isfinite(k).all() and (k >= 0.0).all() and (k <= 20.0).all(), where
            metals[name] = (n, k)
            used.add(name)
        elif cmd == "diffuse":
            assert len(toks) == 3, f"{where}: expected 3 tokens"
            name = toks[1]
            assert name not in used, f"{where}: duplicate name {name}"
            r = float(toks[2])
            assert math.isfinite(r) and 0.0 <= r <= 1.0, where
            diffuses[name] = r
            used.add(name)
        elif cmd == "surface":
            assert len(toks) >= 4 and (len(toks) - 4) % 2 == 0, f"{where}: bad surface token count"
            name, front, back = toks[1], toks[2], toks[3]
            assert name not in used, f"{where}: duplicate name {name}"
            assert front in indices, f"{where}: unknown front {front}"
            assert back in indices or back in metals, f"{where}: unknown back {back}"
            layers = []
            for i in range(4, len(toks), 2):
                assert back not in metals, f"{where}: layers disallowed on metal back"
                lm = toks[i]
                nm = float(toks[i + 1])
                assert lm in indices, f"{where}: unknown layer {lm}"
                assert math.isfinite(nm) and 0.0 <= nm <= 1000.0, where
                layers.append((lm, nm))
            assert len(layers) <= 8, f"{where}: too many coating layers"
            surfaces[name] = (front, back, layers)
            used.add(name)
        elif cmd == "cap":
            assert len(toks) == 10, f"{where}: expected 10 tokens"
            surf = toks[1]
            assert surf in surfaces, f"{where}: unknown surface {surf}"
            vals = [float(x) for x in toks[2:]]
            assert all(math.isfinite(v) for v in vals), where
            center = np.array(vals[0:3], dtype=float)
            radius = vals[3]
            axis = np.array(vals[4:7], dtype=float)
            half = vals[7]
            assert radius > 0.0 and 0.0 < half < radius, where
            axis_norm = np.linalg.norm(axis)
            assert axis_norm > 0.0, where
            caps.append((surf, center, radius, axis / axis_norm, half))
        elif cmd == "tri":
            assert len(toks) == 11, f"{where}: expected 11 tokens"
            surf = toks[1]
            assert surf in surfaces or surf in diffuses, f"{where}: unknown surface {surf}"
            v = np.array([float(x) for x in toks[2:]], dtype=float).reshape(3, 3)
            assert np.isfinite(v).all(), where
            n = np.cross(v[1] - v[0], v[2] - v[0])
            nlen = np.linalg.norm(n)
            assert nlen > 0.0, f"{where}: degenerate triangle"
            n = n / nlen
            tris.append((surf, v, n, float(np.dot(n, v[0]))))
        else:
            raise AssertionError(f"{where}: unexpected statement {cmd}")

    return dict(
        indices=indices,
        metals=metals,
        diffuses=diffuses,
        surfaces=surfaces,
        caps=caps,
        tris=tris,
    )


def parse_obj(path):
    """Parse an OBJ file and validate vertex/normal/face indices and non-degeneracy."""
    vertices = []
    normals = []
    objects = defaultdict(list)
    current = None
    for line_no, raw in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        toks = line.split()
        cmd = toks[0]
        if cmd == "v":
            assert len(toks) == 4, f"{path}:{line_no}: bad v"
            xyz = [float(x) for x in toks[1:]]
            assert all(math.isfinite(x) for x in xyz), f"{path}:{line_no}: non-finite v"
            vertices.append(xyz)
        elif cmd == "vn":
            assert len(toks) == 4, f"{path}:{line_no}: bad vn"
            n = [float(x) for x in toks[1:]]
            assert all(math.isfinite(x) for x in n), f"{path}:{line_no}: non-finite vn"
            assert abs(math.sqrt(sum(x * x for x in n)) - 1.0) < 1e-4, f"{path}:{line_no}: non-unit vn"
            normals.append(n)
        elif cmd == "o":
            assert len(toks) == 2, f"{path}:{line_no}: bad o"
            current = toks[1]
            objects.setdefault(current, [])
        elif cmd == "g":
            assert len(toks) == 2, f"{path}:{line_no}: bad g"
        elif cmd == "f":
            assert current is not None, f"{path}:{line_no}: face before object"
            assert len(toks) == 4, f"{path}:{line_no}: expected triangle face"
            idx_pairs = []
            for tok in toks[1:]:
                m = re.fullmatch(r"(\d+)//(\d+)", tok)
                assert m, f"{path}:{line_no}: bad face token {tok}"
                vi, ni = int(m.group(1)), int(m.group(2))
                assert 1 <= vi <= len(vertices), f"{path}:{line_no}: v index out of range"
                assert 1 <= ni <= len(normals), f"{path}:{line_no}: vn index out of range"
                idx_pairs.append((vi - 1, ni - 1))
            assert len({p[0] for p in idx_pairs}) == 3, f"{path}:{line_no}: repeated face vertex"
            objects[current].append(idx_pairs)
        else:
            raise AssertionError(f"{path}:{line_no}: unexpected OBJ token {cmd}")
    return np.array(vertices, dtype=float) if vertices else np.zeros((0, 3)), objects


def run_cli(exe, args, expect_ok=True):
    proc = subprocess.run(
        [str(exe)] + list(args),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    if expect_ok:
        assert proc.returncode == 0, f"CLI failed ({proc.returncode}): {args}\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    else:
        assert proc.returncode != 0, f"CLI unexpectedly succeeded: {args}\nSTDOUT:\n{proc.stdout}"
    return proc


def parse_eye(stdout):
    m = re.search(r"eye:\s*\(([^,]+),\s*([^,]+),\s*([^)]+)\)\s*mm", stdout)
    assert m, f"Missing eye coordinate line in stdout:\n{stdout}"
    return np.array([float(m.group(i)) for i in (1, 2, 3)], dtype=float)


def tri_key(tri):
    surf, v, _, _ = tri
    c = v.mean(axis=0)
    return (surf, tuple(np.round(c, 5)))


def assert_tris_match(got_tris, want_tris, label):
    assert len(got_tris) == len(want_tris), f"{label}: tri count mismatch {len(got_tris)} vs {len(want_tris)}"
    # Group by surface, then match each triangle in greedy nearest-centroid order.
    got_by_s = defaultdict(list)
    want_by_s = defaultdict(list)
    for t in got_tris:
        got_by_s[t[0]].append(t)
    for t in want_tris:
        want_by_s[t[0]].append(t)
    assert set(got_by_s.keys()) == set(want_by_s.keys()), (
        f"{label}: surface keys mismatch {set(got_by_s.keys())} vs {set(want_by_s.keys())}"
    )
    for surf in sorted(got_by_s.keys()):
        g_list = sorted(got_by_s[surf], key=lambda t: tuple(np.round(t[1].mean(axis=0), 4)))
        w_list = sorted(want_by_s[surf], key=lambda t: tuple(np.round(t[1].mean(axis=0), 4)))
        assert len(g_list) == len(w_list), f"{label}/{surf}: count mismatch {len(g_list)} vs {len(w_list)}"
        centers = np.array([t[1].mean(axis=0) for t in g_list])
        for wt in w_list:
            wc = wt[1].mean(axis=0)
            distances = np.linalg.norm(centers - wc, axis=1)
            best_i = int(distances.argmin())
            best_d = distances[best_i]
            assert best_d < POS_TOL, f"{label}/{surf}: unmatched tri centroid error {best_d}"
            gt = g_list[best_i]
            centers[best_i] = np.inf
            # Match cyclic/permuted vertex positions and verify oriented normal + plane offset.
            assert np.linalg.norm(gt[2] - wt[2]) < NORM_TOL, (
                f"{label}/{surf}: normal mismatch got {gt[2]} want {wt[2]}"
            )
            assert abs(gt[3] - wt[3]) < POS_TOL, (
                f"{label}/{surf}: plane offset mismatch got {gt[3]} want {wt[3]}"
            )
            # Check vertex set equivalence up to tolerance.
            gw = sorted(gt[1].tolist())
            ww = sorted(wt[1].tolist())
            # Match vertices greedily (handles same-x ties cleanly).
            vused = [False] * 3
            for wv in wt[1]:
                dists = [float(np.linalg.norm(gt[1][j] - wv)) if not vused[j] else 1e9 for j in range(3)]
                mj = int(np.argmin(dists))
                assert dists[mj] < POS_TOL, f"{label}/{surf}: vertex mismatch {dists[mj]}"
                vused[mj] = True


def assert_caps_equal(got_caps, want_caps, label):
    assert len(got_caps) == len(want_caps), f"{label}: cap count {len(got_caps)} vs {len(want_caps)}"
    g_map = {c[0]: c for c in got_caps}
    w_map = {c[0]: c for c in want_caps}
    assert set(g_map.keys()) == set(w_map.keys()), f"{label}: cap names {g_map.keys()} vs {w_map.keys()}"
    for name in sorted(w_map.keys()):
        _, gc, gr, ga, gh = g_map[name]
        _, wc, wr, wa, wh = w_map[name]
        assert np.linalg.norm(gc - wc) < POS_TOL, f"{label}/{name}: center {gc} vs {wc}"
        assert abs(gr - wr) < POS_TOL, f"{label}/{name}: radius {gr} vs {wr}"
        assert np.linalg.norm(ga - wa) < NORM_TOL, f"{label}/{name}: axis {ga} vs {wa}"
        assert abs(gh - wh) < POS_TOL, f"{label}/{name}: half {gh} vs {wh}"


def assert_surfaces_equal(got_surf, want_surf, label):
    assert set(got_surf.keys()) == set(want_surf.keys()), (
        f"{label}: surfaces {set(got_surf.keys())} vs {set(want_surf.keys())}"
    )
    for name, (wf, wb, wl) in want_surf.items():
        gf, gb, gl = got_surf[name]
        assert gf == wf and gb == wb, f"{label}/{name}: media ({gf}, {gb}) vs ({wf}, {wb})"
        assert len(gl) == len(wl), f"{label}/{name}: layer count {len(gl)} vs {len(wl)}"
        for (gm, gn), (wm, wn) in zip(gl, wl):
            assert gm == wm and abs(gn - wn) < POS_TOL, f"{label}/{name}: layer ({gm}, {gn}) vs ({wm}, {wn})"


def has_ring_at_z_radius(tris, expected_z_renderer, expected_radius, expected_xy_shift=(0.0, 0.0), tol=1e-4):
    """Return True if a planar ring of black triangles exists at renderer z with inner radius matching."""
    sx, sy = expected_xy_shift
    count = 0
    for surf, v, n, _ in tris:
        if surf != "black":
            continue
        if abs(n[2]) < 0.999:
            continue
        if not np.all(np.abs(v[:, 2] - expected_z_renderer) < tol):
            continue
        r = np.hypot(v[:, 0] - sx, v[:, 1] - sy)
        if np.any(np.abs(r - expected_radius) < tol):
            count += 1
    return count >= 48


def has_tube_radius(tris, expected_radius, expected_xy_shift=(0.0, 0.0), tol=1e-4):
    sx, sy = expected_xy_shift
    count = 0
    for surf, v, n, _ in tris:
        if surf != "black":
            continue
        if abs(n[2]) > 1e-3:
            continue
        r = np.hypot(v[:, 0] - sx, v[:, 1] - sy)
        if np.all(np.abs(r - expected_radius) < tol):
            count += 1
    return count >= 48


def has_plane_at_z(tris, expected_z_renderer, tol=1e-4):
    for surf, v, n, _ in tris:
        if surf == "black" and abs(n[2]) > 0.999 and np.all(np.abs(v[:, 2] - expected_z_renderer) < tol):
            return True
    return False


def test_complete_against_reference(exe, tmp, design):
    ref_path = tmp / f"ref_{design}.optics"
    got_path = tmp / f"got_{design}.optics"
    obj_path = tmp / f"got_{design}.obj"
    if design == "roof":
        bs.write(ref_path, eyepiece=b.FLAT)
        expected_eye = bs.eye(b.FLAT.eye)
        shift = np.zeros(3)
    elif design == "abbe_koenig":
        p = ak.AbbeKoenig()
        ak.write(ref_path, prism=p, eyepiece=b.FLAT)
        expected_eye = ak.eye(p, b.FLAT.eye)
        shift = p.shift
    else:
        p = pr.Porro()
        pr.write(ref_path, prism=p, eyepiece=b.FLAT)
        expected_eye = pr.eye(p, b.FLAT.eye)
        shift = p.shift

    proc = run_cli(exe, ["--design", design, "--out", str(got_path), "--obj", str(obj_path)])
    got_eye = parse_eye(proc.stdout)
    assert np.linalg.norm(got_eye - expected_eye) < EXPECTED_EYE_TOL, (
        f"{design}: eye {got_eye} vs {expected_eye}"
    )

    ref = parse_optics(ref_path)
    got = parse_optics(got_path)

    # Materials
    assert set(got["indices"].keys()) == set(ref["indices"].keys())
    for name in ref["indices"]:
        assert np.max(np.abs(got["indices"][name] - ref["indices"][name])) < INDEX_TOL, name
    assert set(got["metals"].keys()) == set(ref["metals"].keys())
    for name in ref["metals"]:
        assert np.max(np.abs(got["metals"][name][0] - ref["metals"][name][0])) < INDEX_TOL, name
        assert np.max(np.abs(got["metals"][name][1] - ref["metals"][name][1])) < INDEX_TOL, name
    assert set(got["diffuses"].keys()) == set(ref["diffuses"].keys())
    for name in ref["diffuses"]:
        assert abs(got["diffuses"][name] - ref["diffuses"][name]) < INDEX_TOL, name

    # Surfaces (including coating order and thicknesses)
    assert_surfaces_equal(got["surfaces"], ref["surfaces"], design)

    # Caps (centers, radii, axes, apertures)
    assert_caps_equal(got["caps"], ref["caps"], design)

    # All triangles (prism planes, offsets, oriented normals, flanks, grooves, rims, housing)
    assert_tris_match(got["tris"], ref["tris"], design)

    # Verify OBJ was generated and does not alter .optics
    got_no_obj = tmp / f"got_{design}_no_obj.optics"
    run_cli(exe, ["--design", design, "--out", str(got_no_obj)])
    assert got_path.read_bytes() == got_no_obj.read_bytes(), f"{design}: --obj changed .optics bytes"

    verts, objs = parse_obj(obj_path)
    assert len(verts) > 0, f"{design}: empty OBJ"
    if design == "roof":
        expected_prisms = {"pechan_prism", "schmidt_prism"}
    elif design == "abbe_koenig":
        expected_prisms = {"abbe_koenig_prism"}
    else:
        expected_prisms = {"porro_prism_1", "porro_prism_2"}
    assert expected_prisms.issubset(objs.keys()), f"{design}: missing prism objects in {objs.keys()}"
    assert any(k.startswith("objective_") for k in objs), f"{design}: missing objective OBJ objects"
    assert any(k.startswith("flattener_") for k in objs), f"{design}: missing flattener OBJ objects"
    assert any(k.startswith("eyepiece_") for k in objs), f"{design}: missing eyepiece OBJ objects"
    assert any(k.startswith("housing_") for k in objs), f"{design}: missing housing OBJ objects"
    for name, faces in objs.items():
        assert len(faces) > 0, f"{design}: OBJ object {name} has no faces"

    # Also check housing-less reference parity
    ref_noh = tmp / f"ref_{design}_noh.optics"
    got_noh = tmp / f"got_{design}_noh.optics"
    if design == "roof":
        bs.write(ref_noh, housing=False, eyepiece=b.FLAT)
    elif design == "abbe_koenig":
        ak.write(ref_noh, housing=False, prism=ak.AbbeKoenig(), eyepiece=b.FLAT)
    else:
        pr.write(ref_noh, housing=False, prism=pr.Porro(), eyepiece=b.FLAT)
    run_cli(exe, ["--design", design, "--without", "housing", "--out", str(got_noh)])
    ref_n = parse_optics(ref_noh)
    got_n = parse_optics(got_noh)
    assert_surfaces_equal(got_n["surfaces"], ref_n["surfaces"], f"{design}-no-housing")
    assert_caps_equal(got_n["caps"], ref_n["caps"], f"{design}-no-housing")
    assert_tris_match(got_n["tris"], ref_n["tris"], f"{design}-no-housing")

    print(f"PASS complete parity ({design}): {len(got['caps'])} caps, {len(got['tris'])} tris, {len(objs)} OBJ groups")
    return got, shift, obj_path.read_bytes(), got_path.read_bytes()


def test_component_removals(exe, tmp, design, full_data, shift, full_obj_bytes, full_optics_bytes):
    turn = bs.TURN
    eyepiece_shift_xy = (shift[0] * turn[0], shift[1] * turn[1])
    stop_z_r = (b.FLAT.stop[0] + shift[2]) * turn[2]
    ap_z_r = -0.5 * turn[2]
    flat_before_r0 = b.FLAT.before[0][1]
    flat_before_edge0 = b.FLAT.before[0][0] + flat_before_r0 - math.copysign(
        math.sqrt(flat_before_r0**2 - b.FLAT.half_before**2), flat_before_r0
    )
    flat_front_z_r = (flat_before_edge0 + shift[2]) * turn[2]
    flat_rim_r = b.FLAT.half_before * 0.998
    obj_rim_r = b.HALF_OBJECTIVE * 0.998
    eye_rim_r = b.FLAT.half * 0.998

    # 1. Remove flattener alone
    nf_path = tmp / f"{design}_no_flattener.optics"
    nf_obj = tmp / f"{design}_no_flattener.obj"
    run_cli(exe, ["--design", design, "--without", "flattener", "--out", str(nf_path), "--obj", str(nf_obj)])
    nf = parse_optics(nf_path)
    want_caps = [c for c in full_data["caps"] if not c[0].startswith("flattener")]
    assert_caps_equal(nf["caps"], want_caps, f"{design}-no-flattener")
    assert not any(c[0].startswith("flattener") for c in nf["caps"])
    assert not has_tube_radius(nf["tris"], flat_rim_r, eyepiece_shift_xy), f"{design}: flattener rim remained"
    assert not has_ring_at_z_radius(nf["tris"], flat_front_z_r, b.FLAT.half_before * 0.996, eyepiece_shift_xy), (
        f"{design}: flattener front ring remained"
    )
    assert has_ring_at_z_radius(nf["tris"], stop_z_r, b.FLAT.stop[1], eyepiece_shift_xy), (
        f"{design}: independent field stop lost when removing flattener"
    )
    # Prism triangles unchanged
    assert_tris_match(
        [t for t in nf["tris"] if t[0] in PRISM_SURFACES],
        [t for t in full_data["tris"] if t[0] in PRISM_SURFACES],
        f"{design}-no-flattener-prisms",
    )
    _, nf_objs = parse_obj(nf_obj)
    assert not any(k.startswith("flattener_") for k in nf_objs)
    assert "housing_field_stop" in nf_objs
    print(f"PASS {design}: --without flattener removes caps/rim/ring, keeps field stop and all other optics")

    # 2. Remove objective alone
    no_path = tmp / f"{design}_no_objective.optics"
    run_cli(exe, ["--design", design, "--without", "objective", "--out", str(no_path)])
    no = parse_optics(no_path)
    assert_caps_equal(no["caps"], [c for c in full_data["caps"] if not c[0].startswith("objective")], f"{design}-no-obj")
    assert not has_tube_radius(no["tris"], obj_rim_r), f"{design}: objective rim remained"
    assert has_ring_at_z_radius(no["tris"], ap_z_r, b.APERTURE), f"{design}: aperture stop lost"
    print(f"PASS {design}: --without objective removes caps/rim/rings, keeps aperture stop")

    # 3. Remove prism alone
    np_path = tmp / f"{design}_no_prism.optics"
    np_obj = tmp / f"{design}_no_prism.obj"
    run_cli(exe, ["--design", design, "--without", "prism", "--out", str(np_path), "--obj", str(np_obj)])
    npp = parse_optics(np_path)
    assert_caps_equal(npp["caps"], full_data["caps"], f"{design}-no-prism-caps")
    assert not any(t[0] in PRISM_SURFACES for t in npp["tris"]), f"{design}: prism surfaces remained"
    if design == "roof":
        rp = b.Prism(**b.PRISM)
        assert not has_plane_at_z(npp["tris"], (rp.z0 - 0.01) * turn[2])
        assert not has_plane_at_z(npp["tris"], (rp.end + 0.01) * turn[2])
    elif design == "abbe_koenig":
        ap = ak.AbbeKoenig()
        assert not has_plane_at_z(npp["tris"], (ap.z0 - 0.01) * turn[2])
        assert not has_plane_at_z(npp["tris"], (ap.end + 0.01) * turn[2])
    else:
        pp = pr.Porro()
        assert not has_plane_at_z(npp["tris"], (pp.z0 - pp.gap / 2) * turn[2])
    _, np_objs = parse_obj(np_obj)
    assert "housing_prism_mount" not in np_objs
    assert not any("prism" in k for k in np_objs)
    print(f"PASS {design}: --without prism removes prisms/mounts, preserves Porro shift on remaining optics")

    # 4. Remove eyepiece alone
    ne_path = tmp / f"{design}_no_eyepiece.optics"
    run_cli(exe, ["--design", design, "--without", "eyepiece", "--out", str(ne_path)])
    ne = parse_optics(ne_path)
    assert_caps_equal(ne["caps"], [c for c in full_data["caps"] if not c[0].startswith("eyepiece")], f"{design}-no-eye")
    assert not has_tube_radius(ne["tris"], eye_rim_r, eyepiece_shift_xy), f"{design}: eyepiece rim remained"
    assert has_ring_at_z_radius(ne["tris"], stop_z_r, b.FLAT.stop[1], eyepiece_shift_xy), f"{design}: field stop lost"
    print(f"PASS {design}: --without eyepiece removes caps/rim/rings, keeps field stop")

    # 5. Combinations & order independence
    c1 = tmp / f"{design}_combo1.optics"
    c2 = tmp / f"{design}_combo2.optics"
    run_cli(exe, ["--design", design, "--without", "flattener,prism", "--out", str(c1)])
    run_cli(exe, ["--design", design, "--without", "prism", "--without", "flattener", "--out", str(c2)])
    assert c1.read_bytes() == c2.read_bytes(), f"{design}: --without order not deterministic"
    c1_data = parse_optics(c1)
    assert_caps_equal(
        c1_data["caps"],
        [c for c in full_data["caps"] if not c[0].startswith("flattener")],
        f"{design}-combo",
    )
    assert not any(t[0] in PRISM_SURFACES for t in c1_data["tris"])

    # Disable all components -> valid empty geometry file
    empty_path = tmp / f"{design}_empty.optics"
    run_cli(exe, ["--design", design, "--without", ",".join(ALL_COMPONENTS), "--out", str(empty_path)])
    empty = parse_optics(empty_path)
    assert len(empty["caps"]) == 0 and len(empty["tris"]) == 0

    # 6. Deterministic restoration
    restored_path = tmp / f"{design}_restored.optics"
    restored_obj = tmp / f"{design}_restored.obj"
    run_cli(exe, ["--design", design, "--out", str(restored_path), "--obj", str(restored_obj)])
    assert restored_path.read_bytes() == full_optics_bytes, f"{design}: restored .optics differs"
    assert restored_obj.read_bytes() == full_obj_bytes, f"{design}: restored .obj differs"
    print(f"PASS {design}: combinations, empty build, and byte-identical restoration")


def test_invalid_cli(exe, tmp):
    valid_out = tmp / "valid.optics"
    bad_cases = [
        [],
        ["--design", "roof"],
        ["--out", str(valid_out)],
        ["--design", "unknown", "--out", str(valid_out)],
        ["--design", "roof", "--out", str(valid_out), "--without", "unknown"],
        ["--design", "roof", "--out", str(valid_out), "--without", ""],
        ["--design", "roof", "--out", str(valid_out), "--without", "flattener,"],
        ["--design", "roof", "--out", str(valid_out), "--bogus"],
        ["--design", "roof", "--out"],
        ["--design", "roof", "--design", "porro", "--out", str(valid_out)],
        ["--design", "roof", "--out", str(tmp / "nonexistent_dir" / "out.optics")],
        ["--design", "roof", "--out", str(valid_out), "--obj", str(tmp / "nonexistent_dir" / "out.obj")],
        ["--design", "roof", "--out", str(valid_out), "extra_arg"],
    ]
    for args in bad_cases:
        proc = run_cli(exe, args, expect_ok=False)
        assert proc.stderr.strip(), f"Expected error message on stderr for {args}"
    help_proc = run_cli(exe, ["--help"], expect_ok=True)
    assert "roof" in help_proc.stdout and "porro" in help_proc.stdout and "flattener" in help_proc.stdout
    print(f"PASS invalid CLI: {len(bad_cases)} error cases rejected and --help verified")


def test_ray_vertices(exe, tmp, design):
    """Compare every interface hit to the independent sequential prescription."""
    class Probe(b.Rays):
        def turn(self, *args, **kwargs):
            self.hits.append(self.o.copy())
            super().turn(*args, **kwargs)

    sidecar = tmp / f"{design}.rays"
    run_cli(exe, ["--design", design, "--out", str(tmp / "trace.optics"),
                  "--rays", str(sidecar)], expect_ok=True)
    paths = defaultdict(list)
    for line in sidecar.read_text().splitlines():
        fields = line.split()
        if fields and fields[0] == "point":
            paths[int(fields[1])].append([float(x) for x in fields[3:6]])
    assert len(paths) == 4
    xyz = np.array(list(paths.values()))
    probe = Probe(xyz[:, 0] * bs.TURN, np.tile([0., 0., 1.], (len(paths), 1)), .555)
    probe.hits = []
    prism = (pr.Porro() if design == "porro"
             else ak.AbbeKoenig() if design == "abbe_koenig"
             else b.Prism(**b.PRISM))
    b.barrel(probe, prism=prism, eyepiece=b.FLAT, polar=False)
    assert probe.ok.all()
    reference = np.stack(probe.hits, axis=1)
    if design == "porro":
        # Porro.trace recenters rays after the objective and eight prism hits.
        reference[:, len(b.OBJECTIVE) + 8:] += prism.shift
    elif design == "abbe_koenig":
        # AbbeKoenig.trace recenters rays after the objective and six prism hits.
        reference[:, len(b.OBJECTIVE) + 6:] += prism.shift
    np.testing.assert_allclose(xyz[:, 1:-1], reference * bs.TURN, atol=1e-7, rtol=0)
    print(f"PASS {design}: all {reference.shape[0] * reference.shape[1]} ray hits match")


def main():
    if len(sys.argv) != 2:
        print(f"Usage: python {sys.argv[0]} PATH_TO_OPTICS_ASSEMBLE_EXE", file=sys.stderr)
        sys.exit(2)
    exe = Path(sys.argv[1]).resolve()
    assert exe.exists(), f"Executable not found: {exe}"

    with tempfile.TemporaryDirectory(prefix="assembly_test_") as td:
        tmp = Path(td)
        for design in ("roof", "porro", "abbe_koenig"):
            full_data, shift, obj_bytes, opt_bytes = test_complete_against_reference(exe, tmp, design)
            test_ray_vertices(exe, tmp, design)
            test_component_removals(exe, tmp, design, full_data, shift, obj_bytes, opt_bytes)
        test_invalid_cli(exe, tmp)
    print("ALL ASSEMBLY TESTS PASSED")


if __name__ == "__main__":
    main()

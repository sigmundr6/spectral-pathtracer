"""Verify soap film simulation on arbitrary closed thin-film triangle meshes.

Run from checkout root:
    python tests/surface.py EXE
"""
import math
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

exe = Path(sys.argv[1]).resolve()
repo_root = Path(__file__).resolve().parents[1]

RHO_LIQ = 1000.0


def parse_tag(stdout, tag):
    out = []
    marker = tag + " "
    for line in stdout.splitlines():
        if marker in line:
            rec = {}
            for tok in line.split(marker, 1)[1].split():
                if "=" not in tok:
                    continue
                k, v = tok.split("=", 1)
                if "," in v:
                    rec[k] = tuple(float(x) for x in v.split(","))
                else:
                    try:
                        rec[k] = float(v)
                    except ValueError:
                        rec[k] = v
            out.append(rec)
    return out


def base_env():
    return {k: v for k, v in os.environ.items() if not k.startswith("CS184_")}


def make_icosphere(subdiv=3):
    phi = 0.5 * (1.0 + math.sqrt(5.0))
    verts = [
        (-1, phi, 0), (1, phi, 0), (-1, -phi, 0), (1, -phi, 0),
        (0, -1, phi), (0, 1, phi), (0, -1, -phi), (0, 1, -phi),
        (phi, 0, -1), (phi, 0, 1), (-phi, 0, -1), (-phi, 0, 1),
    ]

    def norm3(v):
        l = math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])
        return (v[0] / l, v[1] / l, v[2] / l)

    verts = [norm3(v) for v in verts]
    faces = [
        (0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11),
        (1, 5, 9), (5, 11, 4), (11, 10, 2), (10, 7, 6), (7, 1, 8),
        (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9),
        (4, 9, 5), (2, 4, 11), (6, 2, 10), (8, 6, 7), (9, 8, 1),
    ]
    # Ensure outward winding
    fixed = []
    for a, b, c in faces:
        pa, pb, pc = verts[a], verts[b], verts[c]
        ux, uy, uz = pb[0] - pa[0], pb[1] - pa[1], pb[2] - pa[2]
        vx, vy, vz = pc[0] - pa[0], pc[1] - pa[1], pc[2] - pa[2]
        nx, ny, nz = uy * vz - uz * vy, uz * vx - ux * vz, ux * vy - uy * vx
        cx, cy, cz = pa[0] + pb[0] + pc[0], pa[1] + pb[1] + pc[1], pa[2] + pb[2] + pc[2]
        if nx * cx + ny * cy + nz * cz < 0.0:
            b, c = c, b
        fixed.append((a, b, c))
    faces = fixed

    for _ in range(subdiv):
        mid_cache = {}

        def get_mid(i, j):
            k = (i, j) if i < j else (j, i)
            if k in mid_cache:
                return mid_cache[k]
            vi, vj = verts[i], verts[j]
            verts.append(norm3((vi[0] + vj[0], vi[1] + vj[1], vi[2] + vj[2])))
            idx = len(verts) - 1
            mid_cache[k] = idx
            return idx

        nxt = []
        for a, b, c in faces:
            ab = get_mid(a, b)
            bc = get_mid(b, c)
            ca = get_mid(c, a)
            nxt.extend([(a, ab, ca), (ab, b, bc), (ca, bc, c), (ab, bc, ca)])
        faces = nxt
    return verts, faces


def make_torus(major_r=0.6, minor_r=0.25, n_maj=48, n_min=24):
    verts = []
    for i in range(n_maj):
        u = 2.0 * math.pi * i / n_maj
        cu, su = math.cos(u), math.sin(u)
        for j in range(n_min):
            v = 2.0 * math.pi * j / n_min
            cv, sv = math.cos(v), math.sin(v)
            rr = major_r + minor_r * cv
            # Torus axis along Y so hole is visible and height is 2 * minor_r
            verts.append((rr * cu, minor_r * sv, rr * su))
    faces = []
    for i in range(n_maj):
        inext = (i + 1) % n_maj
        for j in range(n_min):
            jnext = (j + 1) % n_min
            v00 = i * n_min + j
            v10 = inext * n_min + j
            v11 = inext * n_min + jnext
            v01 = i * n_min + jnext
            faces.append((v00, v11, v10))
            faces.append((v00, v01, v11))
    return verts, faces


def write_dae(path, meshes):
    """Write a minimal COLLADA file with thin-film triangle mesh(es), camera, and area light.

    meshes: list of (name, verts, faces)
    """
    geoms_xml = []
    nodes_xml = []
    for name, verts, faces in meshes:
        pos_str = " ".join(f"{x:.9g} {y:.9g} {z:.9g}" for x, y, z in verts)
        idx_str = " ".join(f"{a} {b} {c}" for a, b, c in faces)
        geoms_xml.append(f"""    <geometry id="{name}-mesh" name="{name}">
      <mesh>
        <source id="{name}-pos">
          <float_array id="{name}-pos-array" count="{len(verts) * 3}">{pos_str}</float_array>
          <technique_common>
            <accessor source="#{name}-pos-array" count="{len(verts)}" stride="3">
              <param name="X" type="float"/>
              <param name="Y" type="float"/>
              <param name="Z" type="float"/>
            </accessor>
          </technique_common>
        </source>
        <vertices id="{name}-verts">
          <input semantic="POSITION" source="#{name}-pos"/>
        </vertices>
        <triangles material="Film-material" count="{len(faces)}">
          <input semantic="VERTEX" source="#{name}-verts" offset="0"/>
          <p>{idx_str}</p>
        </triangles>
      </mesh>
    </geometry>""")
        nodes_xml.append(f"""      <node id="{name}" name="{name}" type="NODE">
        <matrix sid="transform">1 0 0 0 0 1 0 0 0 0 1 0 0 0 0 1</matrix>
        <instance_geometry url="#{name}-mesh">
          <bind_material>
            <technique_common>
              <instance_material symbol="Film-material" target="#Film-material"/>
            </technique_common>
          </bind_material>
        </instance_geometry>
      </node>""")

    # Add a simple white diffuse backdrop quad behind the object (at Z = -3)
    bg_xml = """    <geometry id="backdrop-mesh" name="backdrop">
      <mesh>
        <source id="backdrop-pos">
          <float_array id="backdrop-pos-array" count="12">-4 -4 -3 4 -4 -3 4 4 -3 -4 4 -3</float_array>
          <technique_common>
            <accessor source="#backdrop-pos-array" count="4" stride="3">
              <param name="X" type="float"/>
              <param name="Y" type="float"/>
              <param name="Z" type="float"/>
            </accessor>
          </technique_common>
        </source>
        <vertices id="backdrop-verts">
          <input semantic="POSITION" source="#backdrop-pos"/>
        </vertices>
        <triangles material="Wall-material" count="2">
          <input semantic="VERTEX" source="#backdrop-verts" offset="0"/>
          <p>0 1 2 0 2 3</p>
        </triangles>
      </mesh>
    </geometry>"""
    geoms_xml.append(bg_xml)
    nodes_xml.append("""      <node id="backdrop" name="backdrop" type="NODE">
        <matrix sid="transform">1 0 0 0 0 1 0 0 0 0 1 0 0 0 0 1</matrix>
        <instance_geometry url="#backdrop-mesh">
          <bind_material>
            <technique_common>
              <instance_material symbol="Wall-material" target="#Wall-material"/>
            </technique_common>
          </bind_material>
        </instance_geometry>
      </node>""")

    xml = f"""<?xml version="1.0" encoding="utf-8"?>
<COLLADA xmlns="http://www.collada.org/2005/11/COLLADASchema" version="1.4.1">
  <asset>
    <unit name="meter" meter="1"/>
    <up_axis>Y_UP</up_axis>
  </asset>
  <library_cameras>
    <camera id="Camera-camera" name="Camera">
      <optics>
        <technique_common>
          <perspective>
            <xfov sid="xfov">49.13434</xfov>
            <aspect_ratio>1.0</aspect_ratio>
            <znear sid="znear">0.1</znear>
            <zfar sid="zfar">100</zfar>
          </perspective>
        </technique_common>
      </optics>
    </camera>
  </library_cameras>
  <library_lights>
    <light id="Area-light" name="Light">
      <technique_common>
        <point>
          <color sid="color">10 10 10</color>
        </point>
      </technique_common>
      <extra>
        <technique profile="CGL">
          <area>
            <color sid="color">10 10 10</color>
          </area>
        </technique>
      </extra>
    </light>
  </library_lights>
  <library_effects>
    <effect id="Film-effect">
      <profile_COMMON>
        <technique sid="common">
          <phong>
            <diffuse><color sid="diffuse">0.5 0.5 0.5 1</color></diffuse>
          </phong>
        </technique>
      </profile_COMMON>
      <extra>
        <technique profile="CGL">
          <thinfilm>
            <ior>1.33</ior>
            <thickness_nm>550</thickness_nm>
          </thinfilm>
        </technique>
      </extra>
    </effect>
    <effect id="Wall-effect">
      <profile_COMMON>
        <technique sid="common">
          <phong>
            <diffuse><color sid="diffuse">0.6 0.6 0.6 1</color></diffuse>
          </phong>
        </technique>
      </profile_COMMON>
    </effect>
  </library_effects>
  <library_materials>
    <material id="Film-material" name="Film"><instance_effect url="#Film-effect"/></material>
    <material id="Wall-material" name="Wall"><instance_effect url="#Wall-effect"/></material>
  </library_materials>
  <library_geometries>
{chr(10).join(geoms_xml)}
  </library_geometries>
  <library_visual_scenes>
    <visual_scene id="Scene" name="Scene">
      <node id="Camera" name="Camera" type="NODE">
        <matrix sid="transform">1 0 0 0 0 1 0 0 0 0 1 3 0 0 0 1</matrix>
        <instance_camera url="#Camera-camera"/>
      </node>
      <node id="Area" name="Area" type="NODE">
        <matrix sid="transform">1 0 0 0 0 1 0 2 0 0 1 2 0 0 0 1</matrix>
        <instance_light url="#Area-light"/>
      </node>
{chr(10).join(nodes_xml)}
    </visual_scene>
  </library_visual_scenes>
  <scene><instance_visual_scene url="#Scene"/></scene>
</COLLADA>
"""
    Path(path).write_text(xml, encoding="utf-8")


def run_raw(scene, env_overrides, res=(32, 32), spp=40, save_img=False, extra_args=None):
    env = base_env()
    env.update(CS184_RENDERER="spectral", CS184_FILM_MODEL="fluid")
    for k, v in env_overrides.items():
        if v is None:
            env.pop(k, None)
        else:
            env[k] = str(v)
    with tempfile.TemporaryDirectory() as tmp:
        out_png = Path(tmp) / "out.png"
        cmd = [
            str(exe),
            "-s", str(spp),
            "-a", str(spp), "0",
            "-r", str(res[0]), str(res[1]),
            "-m", "6",
            "-l", "1",
            "-f", out_png.as_posix(),
        ]
        if extra_args:
            cmd.extend(extra_args)
        cmd.append(str(scene))
        p = subprocess.run(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        img = None
        if save_img and p.returncode == 0 and out_png.exists():
            img = np.asarray(Image.open(out_png).convert("RGB"), dtype=np.float32)
    return p, img


def run_ok(name, scene, save_img=False, res=(32, 32), spp=40, **env_overrides):
    p, img = run_raw(scene, env_overrides, res=res, spp=spp, save_img=save_img)
    combined = p.stdout + "\n" + p.stderr
    assert p.returncode == 0 and "ms tracing" in combined, f"{name} failed:\n{combined}"
    return p.stdout, img


def expect_fail(name, scene, expected_substr, **env_overrides):
    p, _ = run_raw(scene, env_overrides, res=(32, 32), spp=40)
    combined = p.stdout + "\n" + p.stderr
    assert p.returncode != 0, f"Expected failure for {name}, but command succeeded:\n{combined}"
    assert expected_substr in combined, f"Expected {expected_substr!r} in error for {name}, got:\n{combined}"
    print(f"rejected_ok {name}: exit={p.returncode}", flush=True)


def main():
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        ico_v, ico_f = make_icosphere(subdiv=4)  # 5120 faces
        ico_rev_f = [(a, c, b) for a, b, c in ico_f]
        tor_maj, tor_min = 0.6, 0.25
        tor_v, tor_f = make_torus(major_r=tor_maj, minor_r=tor_min, n_maj=48, n_min=24)  # 2304 faces
        ico_open_f = ico_f[:-1]
        ico_v2 = [(x + 3.0, y, z) for x, y, z in ico_v]

        ico_dae = tmp / "ico.dae"
        ico_rev_dae = tmp / "ico_rev.dae"
        tor_dae = tmp / "torus.dae"
        open_dae = tmp / "open.dae"
        two_dae = tmp / "two.dae"
        write_dae(ico_dae, [("ico", ico_v, ico_f)])
        write_dae(ico_rev_dae, [("ico", ico_v, ico_rev_f)])
        write_dae(tor_dae, [("torus", tor_v, tor_f)])
        write_dae(open_dae, [("open", ico_v, ico_open_f)])
        write_dae(two_dae, [("ico1", ico_v, ico_f), ("ico2", ico_v2, ico_f)])

        # 1. Switch unset: thin-film triangle scene with fluid still gives the old error.
        expect_fail("unset_fluid_tris", ico_dae, "Fluid film requires spherical thin-film primitives")

        # 2. settled, VARIATION=0, diffusion=0, evap=0: >= 2000 steps, centroid < 0.1% height, min/max < 1%.
        out_set, _ = run_ok(
            "settled_balance", ico_dae,
            CS184_FILM_SURFACE="1",
            CS184_FILM_SURFACE_HEIGHT_MM="30",
            CS184_FILM_SURFACE_START="settled",
            CS184_FILM_VARIATION="0",
            CS184_FILM_DIFFUSION="0",
            CS184_FILM_EVAP_NM_S="0",
            CS184_FILM_ELASTICITY="0.00007",
            CS184_FILM_SECONDS="60",
        )
        sf_set = parse_tag(out_set, "[SurfaceFilm]")[0]
        assert sf_set["steps"] >= 2000, f"expected >= 2000 steps, got {sf_set['steps']}"
        cy_rel = abs(sf_set["mean_y_after"] - sf_set["mean_y_before"]) / 30.0
        assert cy_rel < 0.001, f"settled centroid moved {cy_rel * 100:.4f}% >= 0.1%"
        # Compare min/max against initial settled profile (run SECONDS=0)
        out_set0, _ = run_ok(
            "settled_t0", ico_dae,
            CS184_FILM_SURFACE="1",
            CS184_FILM_SURFACE_HEIGHT_MM="30",
            CS184_FILM_SURFACE_START="settled",
            CS184_FILM_VARIATION="0",
            CS184_FILM_DIFFUSION="0",
            CS184_FILM_EVAP_NM_S="0",
            CS184_FILM_ELASTICITY="0.00007",
            CS184_FILM_SECONDS="0",
        )
        sf_set0 = parse_tag(out_set0, "[SurfaceFilm]")[0]
        min_rel = abs(sf_set["min_nm"] - sf_set0["min_nm"]) / sf_set0["min_nm"]
        max_rel = abs(sf_set["max_nm"] - sf_set0["max_nm"]) / sf_set0["max_nm"]
        assert min_rel < 0.01 and max_rel < 0.01, f"settled min/max changed: {min_rel:.4f}, {max_rel:.4f}"
        # 4. Liquid and surfactant errors < 1e-6 with evap=0.
        assert abs(sf_set["liquid_error"]) < 1e-6, f"liquid_error={sf_set['liquid_error']}"
        assert abs(sf_set["soap_error"]) < 1e-6, f"soap_error={sf_set['soap_error']}"
        print(f"settled_ok steps={int(sf_set['steps'])} cy_rel={cy_rel:.3e} min_rel={min_rel:.3e} max_rel={max_rel:.3e}", flush=True)

        # 3. even, gravity on -> centroid falls; gravity 0 & VARIATION 0 -> nothing changes.
        out_ev_g, img_ev_g = run_ok(
            "even_grav", ico_dae, save_img=True,
            CS184_FILM_SURFACE="1",
            CS184_FILM_SURFACE_HEIGHT_MM="30",
            CS184_FILM_SURFACE_START="even",
            CS184_FILM_VARIATION="0.2",
            CS184_FILM_GRAVITY="9.81",
            CS184_FILM_EVAP_NM_S="0",
            CS184_FILM_SECONDS="5",
        )
        sf_ev_g = parse_tag(out_ev_g, "[SurfaceFilm]")[0]
        assert sf_ev_g["mean_y_after"] < sf_ev_g["mean_y_before"], f"centroid did not fall: {sf_ev_g}"
        assert abs(sf_ev_g["liquid_error"]) < 1e-6 and abs(sf_ev_g["soap_error"]) < 1e-6
        print(f"even_grav_ok dy={sf_ev_g['mean_y_after'] - sf_ev_g['mean_y_before']:.6f}mm", flush=True)

        out_ev_0, _ = run_ok(
            "even_grav0", ico_dae,
            CS184_FILM_SURFACE="1",
            CS184_FILM_SURFACE_HEIGHT_MM="30",
            CS184_FILM_SURFACE_START="even",
            CS184_FILM_VARIATION="0",
            CS184_FILM_GRAVITY="0",
            CS184_FILM_DIFFUSION="0",
            CS184_FILM_EVAP_NM_S="0",
            CS184_FILM_SECONDS="5",
        )
        sf_ev_0 = parse_tag(out_ev_0, "[SurfaceFilm]")[0]
        assert sf_ev_0["mean_y_after"] == sf_ev_0["mean_y_before"], f"grav0 moved centroid: {sf_ev_0}"
        assert abs(sf_ev_0["min_nm"] - sf_ev_0["max_nm"]) < 1e-6, f"grav0 changed thickness: {sf_ev_0}"
        assert abs(sf_ev_0["liquid_error"]) < 1e-6 and abs(sf_ev_0["soap_error"]) < 1e-6
        print("even_grav0_ok", flush=True)

        # 5. Reversed input winding gives the same results.
        out_rev, img_rev = run_ok(
            "even_grav_rev", ico_rev_dae, save_img=True,
            CS184_FILM_SURFACE="1",
            CS184_FILM_SURFACE_HEIGHT_MM="30",
            CS184_FILM_SURFACE_START="even",
            CS184_FILM_VARIATION="0.2",
            CS184_FILM_GRAVITY="9.81",
            CS184_FILM_EVAP_NM_S="0",
            CS184_FILM_SECONDS="5",
        )
        sf_rev = parse_tag(out_rev, "[SurfaceFilm]")[0]
        for key in ("steps", "min_nm", "max_nm", "mean_nm", "mean_y_before", "mean_y_after"):
            assert abs(sf_rev[key] - sf_ev_g[key]) < 1e-5, f"winding diff on {key}: {sf_rev[key]} vs {sf_ev_g[key]}"
        # Check PNG equality (allow tiny float diff from face ordering in BVH)
        rev_diff = float(np.max(np.abs(img_rev - img_ev_g)))
        assert rev_diff <= 1.0, f"reversed winding PNG max diff={rev_diff}"
        print(f"winding_ok max_diff={rev_diff}", flush=True)

        # 6a. Icosphere rupture: 1 loop, swept area within 5% of Taylor-Culick cap.
        h_m = 550e-9
        sigma = 0.03
        u_tc = math.sqrt(2.0 * sigma / (RHO_LIQ * h_m))
        r_sph = 0.015  # HEIGHT_MM=30 -> diameter 30 mm -> radius 15 mm
        for t_ms in (1.0, 1.5, 2.0):
            out_ir, _ = run_ok(
                f"ico_rupt_{t_ms}", ico_dae,
                CS184_FILM_SURFACE="1",
                CS184_FILM_SURFACE_HEIGHT_MM="30",
                CS184_FILM_SURFACE_START="even",
                CS184_FILM_VARIATION="0",
                CS184_FILM_GRAVITY="0",
                CS184_FILM_EVAP_NM_S="0",
                CS184_FILM_SECONDS="0",
                CS184_FILM_RUPTURE="1",
                CS184_FILM_RUPTURE_MS=str(t_ms),
                CS184_FILM_RUPTURE_X="0",
                CS184_FILM_RUPTURE_Y="0",
                CS184_FILM_RUPTURE_Z="1",
            )
            rr = parse_tag(out_ir, "[Rupture]")[0]
            assert int(rr["boundary_loops"]) == 1 and int(rr["loops"]) == 1, f"ico loops={rr['boundary_loops']}"
            assert abs(rr["liquid_err"]) < 1e-6 and abs(rr["soap_err"]) < 1e-6
            theta = u_tc * (t_ms * 1e-3) / r_sph
            a_cap = 2.0 * math.pi * r_sph * r_sph * (1.0 - math.cos(theta))
            rel_err = abs(rr["removed_area_m2"] - a_cap) / a_cap
            assert rel_err < 0.05, f"ico t={t_ms}ms area err={rel_err * 100:.2f}% >= 5%"
            print(f"ico_rupt_ok t={t_ms}ms area_err={rel_err * 100:.2f}%", flush=True)

        # 6b. Torus rupture: at least one time with >= 2 loops, conserved to 1e-6.
        found_multi = False
        tor_height_mm = 30.0
        tor_r_scale = (tor_height_mm * 1e-3) / (2.0 * tor_min)  # metres per scene unit
        for t_ms in (1.5, 2.5, 3.5, 4.5, 5.5):
            p_tr, _ = run_raw(
                tor_dae,
                dict(
                    CS184_FILM_SURFACE="1",
                    CS184_FILM_SURFACE_HEIGHT_MM=str(tor_height_mm),
                    CS184_FILM_SURFACE_START="even",
                    CS184_FILM_VARIATION="0",
                    CS184_FILM_GRAVITY="0",
                    CS184_FILM_EVAP_NM_S="0",
                    CS184_FILM_SECONDS="0",
                    CS184_FILM_RUPTURE="1",
                    CS184_FILM_RUPTURE_MS=str(t_ms),
                    CS184_FILM_RUPTURE_X="1",
                    CS184_FILM_RUPTURE_Y="0",
                    CS184_FILM_RUPTURE_Z="0",
                ),
            )
            if p_tr.returncode != 0:
                continue
            rr = parse_tag(p_tr.stdout, "[Rupture]")[0]
            assert abs(rr["liquid_err"]) < 1e-6 and abs(rr["soap_err"]) < 1e-6
            if int(rr["boundary_loops"]) >= 2:
                found_multi = True
                multi_t = t_ms
                print(f"torus_multi_ok t={t_ms}ms loops={int(rr['boundary_loops'])}", flush=True)
                break
        assert found_multi, "Torus rupture never produced >= 2 boundary loops"

        # 7. Droplets on torus conserve liquid, and all sites lie on a rim/torus surface.
        out_td, _ = run_ok(
            "torus_droplets", tor_dae,
            CS184_FILM_SURFACE="1",
            CS184_FILM_SURFACE_HEIGHT_MM=str(tor_height_mm),
            CS184_FILM_SURFACE_START="even",
            CS184_FILM_VARIATION="0",
            CS184_FILM_GRAVITY="0",
            CS184_FILM_EVAP_NM_S="0",
            CS184_FILM_SECONDS="0",
            CS184_FILM_RUPTURE="1",
            CS184_FILM_RUPTURE_MS=str(multi_t),
            CS184_FILM_RUPTURE_X="1",
            CS184_FILM_RUPTURE_Y="0",
            CS184_FILM_RUPTURE_Z="0",
            CS184_FILM_DROPLETS="1",
            CS184_FILM_DROP_FRACTION="0.12",
            CS184_FILM_DROP_SEED="7",
            CS184_FILM_DROP_LOG="1",
        )
        dr = parse_tag(out_td, "[Droplets]")[0]
        drops = parse_tag(out_td, "[Drop]")
        assert dr["particleCount"] if "particleCount" in dr else dr["particles"] > 0
        assert len(drops) == int(dr["particles"])
        assert abs(dr["liquid_err"]) < 1e-6 and abs(dr["soap_err"]) < 1e-6
        max_surf_dist = 0.0
        for d in drops:
            sx, sy, sz = (c / tor_r_scale for c in d["x0"])
            rho = math.sqrt(sx * sx + sz * sz)
            dist = abs(math.sqrt((rho - tor_maj) ** 2 + sy * sy) - tor_min) * tor_r_scale
            max_surf_dist = max(max_surf_dist, dist)
        assert max_surf_dist < 0.001, f"droplet site too far from torus surface: {max_surf_dist} m"
        print(f"torus_droplets_ok particles={len(drops)} max_surf_dist_mm={max_surf_dist * 1e3:.4f}", flush=True)

        # 8. State file: save, reload (identical PNG), and mismatch error.
        state_path = tmp / "ico.state"
        out_s1, img_s1 = run_ok(
            "state_save", ico_dae, save_img=True,
            CS184_FILM_SURFACE="1",
            CS184_FILM_SURFACE_HEIGHT_MM="30",
            CS184_FILM_SURFACE_START="even",
            CS184_FILM_VARIATION="0.2",
            CS184_FILM_EVAP_NM_S="0",
            CS184_FILM_SECONDS="2",
            CS184_FILM_SURFACE_STATE=str(state_path),
        )
        assert "[SurfaceState] saved" in out_s1
        out_s2, img_s2 = run_ok(
            "state_load", ico_dae, save_img=True,
            CS184_FILM_SURFACE="1",
            CS184_FILM_SURFACE_HEIGHT_MM="30",
            CS184_FILM_SURFACE_START="even",
            CS184_FILM_VARIATION="0.2",
            CS184_FILM_EVAP_NM_S="0",
            CS184_FILM_SECONDS="2",
            CS184_FILM_SURFACE_STATE=str(state_path),
        )
        assert "[SurfaceState] loaded" in out_s2
        assert float(np.max(np.abs(img_s1 - img_s2))) == 0.0, "state reload PNG differed"
        expect_fail(
            "state_mismatch", ico_dae, "delete",
            CS184_FILM_SURFACE="1",
            CS184_FILM_SURFACE_HEIGHT_MM="30",
            CS184_FILM_SURFACE_START="even",
            CS184_FILM_VARIATION="0.2",
            CS184_FILM_EVAP_NM_S="0",
            CS184_FILM_SECONDS="3",
            CS184_FILM_SURFACE_STATE=str(state_path),
        )
        print("state_ok", flush=True)

        # 9. Invalid settings and forbidden combinations.
        expect_fail("bad_switch", ico_dae, "CS184_FILM_SURFACE", CS184_FILM_SURFACE="maybe")
        expect_fail("bad_height_low", ico_dae, "CS184_FILM_SURFACE_HEIGHT_MM",
                    CS184_FILM_SURFACE="1", CS184_FILM_SURFACE_HEIGHT_MM="1")
        expect_fail("bad_height_high", ico_dae, "CS184_FILM_SURFACE_HEIGHT_MM",
                    CS184_FILM_SURFACE="1", CS184_FILM_SURFACE_HEIGHT_MM="600")
        expect_fail("bad_start", ico_dae, "CS184_FILM_SURFACE_START",
                    CS184_FILM_SURFACE="1", CS184_FILM_SURFACE_START="magic")
        expect_fail("with_perlin", ico_dae, "CS184_FILM_SURFACE",
                    CS184_FILM_MODEL="perlin", CS184_FILM_SURFACE="1")
        expect_fail("with_constant", ico_dae, "CS184_FILM_SURFACE",
                    CS184_FILM_MODEL="constant", CS184_FILM_SURFACE="1")
        expect_fail("with_inertial", ico_dae, "CS184_FILM_SURFACE",
                    CS184_FILM_MODEL="inertial", CS184_FILM_SURFACE="1")
        for var in ("CS184_FILM_SHAPE", "CS184_FILM_DEFORM", "CS184_FILM_RECOIL",
                    "CS184_FILM_AIR", "CS184_FILM_VENT", "CS184_FILM_DROP_DRAG"):
            expect_fail(f"with_{var}", ico_dae, var, CS184_FILM_SURFACE="1", **{var: "1"})
        expect_fail("with_refine", ico_dae, "CS184_FILM_RUPTURE_REFINE",
                    CS184_FILM_SURFACE="1", CS184_FILM_RUPTURE="1", CS184_FILM_RUPTURE_REFINE="1")
        expect_fail("droplets_no_rupture", ico_dae, "CS184_FILM_DROPLETS",
                    CS184_FILM_SURFACE="1", CS184_FILM_DROPLETS="1")
        expect_fail("sphere_scene", repo_root / "tests/comparison/bubble.dae", "sphere",
                    CS184_FILM_SURFACE="1")
        expect_fail("settled_zero_E", ico_dae, "ELASTICITY",
                    CS184_FILM_SURFACE="1", CS184_FILM_SURFACE_START="settled", CS184_FILM_ELASTICITY="0")

        # 10. Open mesh and two components rejected.
        expect_fail("open_mesh", open_dae, "open", CS184_FILM_SURFACE="1")
        expect_fail("two_components", two_dae, "connected component", CS184_FILM_SURFACE="1")

        # Lucy run: HEIGHT_MM=45, SECONDS=2, ELASTICITY=0.00007, rupture 2 ms with droplets.
        lucy_dae = tmp / "lucy_thinfilm.dae"
        subprocess.run(
            [sys.executable, str(repo_root / "tests/comparison/lucy_scene.py"), str(lucy_dae)],
            check=True,
        )
        out_lucy, _ = run_ok(
            "lucy_rupture_2ms", lucy_dae, res=(32, 32), spp=40,
            CS184_FILM_SURFACE="1",
            CS184_FILM_SURFACE_HEIGHT_MM="45",
            CS184_FILM_SECONDS="2",
            CS184_FILM_ELASTICITY="0.00007",
            CS184_FILM_RUPTURE="1",
            CS184_FILM_RUPTURE_MS="2",
            CS184_FILM_DROPLETS="1",
        )
        sf_lucy = parse_tag(out_lucy, "[SurfaceFilm]")[0]
        rr_lucy = parse_tag(out_lucy, "[Rupture]")[0]
        dr_lucy = parse_tag(out_lucy, "[Droplets]")[0]
        assert abs(sf_lucy["liquid_error"]) < 0.001 and abs(sf_lucy["soap_error"]) < 0.001
        assert abs(rr_lucy["liquid_err"]) < 1e-6 and abs(rr_lucy["soap_err"]) < 1e-6
        assert abs(dr_lucy["liquid_err"]) < 1e-6 and abs(dr_lucy["soap_err"]) < 1e-6
        print(
            f"lucy_ok verts={int(sf_lucy['verts'])} faces={int(sf_lucy['faces'])} "
            f"steps={int(sf_lucy['steps'])} solve_ms={sf_lucy['ms']:.1f} "
            f"loops={int(rr_lucy['loops'])} droplets={int(dr_lucy['particles'])} "
            f"capped={int(sf_lucy['capped_edges'])} max_arrival_ms={rr_lucy['max_arrival_ms']:.3f}",
            flush=True,
        )

    print("Passed all surface film checks")


if __name__ == "__main__":
    main()

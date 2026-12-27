"""Pure-Python bridge between the Blender add-on and optics_assemble.

This module intentionally has no ``bpy`` or third-party dependencies so it can
be tested directly with standard Python.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import os
from pathlib import Path
import re
import subprocess
import tempfile
from typing import Mapping, Sequence

PRESCRIPTION_VERSION = 1
RAYS_VERSION = 1
DESIGNS = ("roof", "porro", "abbe_koenig")
COMPONENTS = ("objective", "prism", "flattener", "eyepiece", "housing")
LENS_GROUPS = ("objective", "flattener", "eyepiece")
RAY_EVENTS = ("start", "refract", "reflect", "tir", "black", "escape", "limit", "invalid")
RAY_TERMINATIONS = ("escape", "black", "limit", "invalid")
DEFAULT_TIMEOUT_SECONDS = 60.0
MM_TO_METERS = 0.001

PAIR_MIN_IPD_MM = 60.0
PAIR_MAX_IPD_MM = 75.0
PAIR_DEFAULT_IPD_MM = 64.0
PAIR_MAX_TILT_ARCMIN = 10.0
PAIR_MAX_OBJECTIVE_OFFSET_MM = 0.15
LARGE_PORRO_SCALE = 1.6

_NUMBER_RE = re.compile(r"^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?$")
_INDEX_RE = re.compile(r"^(?:0|[1-9]\d{0,8})$")
_FACE_TOKEN_RE = re.compile(r"^(\d+)(?:/(\d*)(?:/(\d+))?)?$")
_EYE_RE = re.compile(r"^eye:\s*\(([^,]+),\s*([^,]+),\s*([^)]+)\)\s*mm$", re.MULTILINE)
_LEFT_EYE_RE = re.compile(r"^left_eye:\s*\(([^,]+),\s*([^,]+),\s*([^)]+)\)\s*mm$", re.MULTILINE)
_RIGHT_EYE_RE = re.compile(r"^right_eye:\s*\(([^,]+),\s*([^,]+),\s*([^)]+)\)\s*mm$", re.MULTILINE)
_LEFT_OBJ_RE = re.compile(r"^left_objective:\s*\(([^,]+),\s*([^,]+),\s*([^)]+)\)\s*mm$", re.MULTILINE)
_RIGHT_OBJ_RE = re.compile(r"^right_objective:\s*\(([^,]+),\s*([^,]+),\s*([^)]+)\)\s*mm$", re.MULTILINE)
_SCALE_RE = re.compile(r"^scale:\s*(\S+)$", re.MULTILINE)
_IPD_RE = re.compile(r"^ipd_mm:\s*(\S+)$", re.MULTILINE)
_MODE_RE = re.compile(r"^mode:\s*(\S+)$", re.MULTILINE)
_COLL_STATUS_RE = re.compile(r"^collimation_status:\s*(\S+)$", re.MULTILINE)
_COLL_REASON_RE = re.compile(r"^collimation_reason:\s*(.+)$", re.MULTILINE)
_COLL_VALID_RE = re.compile(r"^collimation_valid:\s*left=(\d+)/(\d+)\s+right=(\d+)/(\d+)$", re.MULTILINE)
_COLL_INPUT_RE = re.compile(r"^collimation_input_arcmin:\s*yaw=(\S+)\s+pitch=(\S+)$", re.MULTILINE)
_COLL_INIT_RE = re.compile(r"^collimation_initial_arcmin:\s*h=(\S+)\s+v=(\S+)$", re.MULTILINE)
_COLL_FINAL_RE = re.compile(r"^collimation_final_arcmin:\s*h=(\S+)\s+v=(\S+)$", re.MULTILINE)
_COLL_CORR_RE = re.compile(r"^collimation_correction_arcmin:\s*yaw=(\S+)\s+pitch=(\S+)$", re.MULTILINE)
_COLL_APPLIED_RE = re.compile(r"^collimation_applied_arcmin:\s*yaw=(\S+)\s+pitch=(\S+)$", re.MULTILINE)
_COLL_ITERS_RE = re.compile(r"^collimation_iterations:\s*(\d+)$", re.MULTILINE)
_LEAN_STATUS_RE = re.compile(r"^image_lean_status:\s*(\S+)$", re.MULTILINE)
_LEAN_INIT_RE = re.compile(
    r"^image_lean_initial_arcmin:\s*left=(\S+)\s+right=(\S+)\s+difference=(\S+)$",
    re.MULTILINE,
)
_LEAN_FINAL_RE = re.compile(
    r"^image_lean_final_arcmin:\s*left=(\S+)\s+right=(\S+)\s+difference=(\S+)$",
    re.MULTILINE,
)
_COUNTS_RE = re.compile(r"caps:\s*(\d+)\s+tris:\s*(\d+)")
_OBJ_EYE_COMMENT_RE = re.compile(r"^#\s*Eye position \(mm\):\s*(\S+)\s+(\S+)\s+(\S+)$")
_OBJ_DESIGN_COMMENT_RE = re.compile(r"^#\s*Design:\s*(\S+)$")


class BridgeError(RuntimeError):
    """Raised on validation, subprocess, prescription, or OBJ errors."""


@dataclass
class SurfaceEntry:
    group: str
    index: int
    z: str
    radius: str
    glass: str
    is_air_boundary: bool


@dataclass
class Prescription:
    version: int
    design: str
    glasses: tuple[str, ...]
    semi_apertures: dict[str, str]
    surfaces: list[SurfaceEntry]

    def group_surfaces(self, group: str) -> list[SurfaceEntry]:
        return [s for s in self.surfaces if s.group == group]


@dataclass
class ObjPart:
    name: str
    vertices: list[tuple[float, float, float]]
    normals: list[tuple[float, float, float]]
    faces: list[tuple[int, int, int]]
    face_normals: list[tuple[int, int, int]]


@dataclass
class ObjMesh:
    parts: list[ObjPart]
    design: str | None = None
    eye_mm: tuple[float, float, float] | None = None

    def part_map(self) -> dict[str, ObjPart]:
        return {p.name: p for p in self.parts}


@dataclass
class RayPoint:
    seq: int
    x: float
    y: float
    z: float
    event: str
    part: str
    surface: str


@dataclass
class RayPath:
    index: int
    start_position: tuple[float, float, float]
    start_direction: tuple[float, float, float]
    points: list[RayPoint]
    termination: str
    refraction_count: int
    reflection_count: int


@dataclass
class RayBundle:
    version: int
    design: str
    wavelength_nm: float
    frame: str
    rays: list[RayPath]


@dataclass
class PairOptions:
    pair_enabled: bool = False
    ipd_mm: float = PAIR_DEFAULT_IPD_MM
    large_porro: bool = False
    large_roof: bool = False
    reverse_porro: bool = False
    yaw_arcmin: float = 0.0
    pitch_arcmin: float = 0.0
    auto_collimate: bool = False
    hinge: bool = False
    right_yaw_arcmin: float = 0.0
    right_pitch_arcmin: float = 0.0
    left_prism: tuple[float, float, float] = (0.0, 0.0, 0.0)
    right_prism: tuple[float, float, float] = (0.0, 0.0, 0.0)
    left_objective: tuple[float, float] = (0.0, 0.0)
    right_objective: tuple[float, float] = (0.0, 0.0)


@dataclass
class HingeReport:
    radius: float
    angle: float
    before: tuple = ()
    after: tuple = ()
    left: tuple = ()
    right: tuple = ()
    samples: tuple = ()


def parse_hinge_report(output: str, status: str) -> HingeReport:
    """Read the native aggregate and sampled residuals without rounding them."""
    rows = {}
    for line in output.splitlines():
        if line.startswith("hinge_"):
            name, _, values = line.partition(":")
            rows.setdefault(name, []).append(values.strip())

    def fields(line, keys):
        items = dict(word.split("=", 1) for word in line.split())
        nums = tuple(float(items[key]) for key in keys.split())
        if not all(map(math.isfinite, nums)):
            raise ValueError("non-finite value")
        return nums

    try:
        report = HingeReport(float(rows["hinge_radius_mm"][0]), float(rows["hinge_angle_deg"][0]))
        if not (report.radius >= PAIR_MAX_IPD_MM / 2 and math.isfinite(report.radius)
                and 0 <= report.angle < 90):
            raise ValueError("invalid pivot geometry")
        if status == "unavailable":
            return report
        report.left = fields(rows["hinge_left_correction_arcmin"][0], "yaw pitch")
        report.right = fields(rows["hinge_right_correction_arcmin"][0], "yaw pitch")
        report.before = fields(rows["hinge_before_arcmin"][0], "left right pair")
        report.after = fields(rows["hinge_after_arcmin"][0], "left right pair")
        report.samples = tuple(fields(v, "ipd left right pair") for v in rows["hinge_sample"])
        ipds = [r[0] for r in report.samples]
        if ipds != sorted(set(ipds)) or not set(range(60, 76)).issubset(ipds):
            raise ValueError("incomplete IPD sweep")
        if any(v < 0 for row in report.samples for v in row[1:]):
            raise ValueError("negative residual magnitude")
        return report
    except (KeyError, ValueError, IndexError) as exc:
        raise BridgeError(f"Incomplete or invalid hinge report ({exc})") from exc


@dataclass
class CollimationInfo:
    status: str
    reason: str = ""
    left_valid: int = 0
    left_expected: int = 4
    right_valid: int = 0
    right_expected: int = 4
    input_yaw_arcmin: float = 0.0
    input_pitch_arcmin: float = 0.0
    initial_h_arcmin: float | None = None
    initial_v_arcmin: float | None = None
    final_h_arcmin: float | None = None
    final_v_arcmin: float | None = None
    correction_yaw_arcmin: float | None = None
    correction_pitch_arcmin: float | None = None
    applied_yaw_arcmin: float = 0.0
    applied_pitch_arcmin: float = 0.0
    iterations: int | None = None
    hinge: HingeReport | None = None
    lean_status: str = ""
    lean_before: tuple[float, float, float] | None = None
    lean_after: tuple[float, float, float] | None = None


@dataclass
class BuildResult:
    summary: str
    stdout: str
    design: str
    disabled: list[str]
    caps: int | None
    tris: int | None
    eye_mm: tuple[float, float, float] | None
    obj: ObjMesh | None = None
    rays: RayBundle | None = None
    mode: str = "single"
    scale: float = 1.0
    ipd_mm: float | None = None
    left_eye_mm: tuple[float, float, float] | None = None
    right_eye_mm: tuple[float, float, float] | None = None
    left_objective_mm: tuple[float, float, float] | None = None
    right_objective_mm: tuple[float, float, float] | None = None
    collimation: CollimationInfo | None = None


def validate_number_text(
    text: str,
    label: str,
    *,
    require_positive: bool = False,
    require_nonzero: bool = False,
) -> tuple[str, float]:
    """Strictly validate an ASCII finite floating-point string.

    Returns the normalized (outer-whitespace-stripped) string unchanged in
    precision alongside its parsed Python float.
    """
    if not isinstance(text, str):
        raise BridgeError(f"{label} must be a string")
    stripped = text.strip()
    if not stripped or not _NUMBER_RE.fullmatch(stripped):
        raise BridgeError(f"{label} is not a valid finite decimal number: {text!r}")
    try:
        value = float(stripped)
    except ValueError as exc:
        raise BridgeError(f"{label} could not be parsed as a number: {text!r}") from exc
    if not math.isfinite(value):
        raise BridgeError(f"{label} must be finite: {text!r}")
    if require_positive and not (value > 0.0):
        raise BridgeError(f"{label} must be positive: {stripped}")
    if require_nonzero and value == 0.0:
        raise BridgeError(f"{label} must be non-zero: {stripped}")
    return stripped, value


def parse_prescription(text: str, expected_design: str | None = None) -> Prescription:
    """Strictly parse a versioned text prescription preserving numeric strings."""
    if not isinstance(text, str):
        raise BridgeError("Prescription text must be a string")
    if expected_design is not None and expected_design not in DESIGNS:
        raise BridgeError(f"Unknown design {expected_design!r} (expected one of {DESIGNS})")

    version: int | None = None
    design: str | None = None
    glasses: tuple[str, ...] | None = None
    glass_set: set[str] = set()
    semi_apertures: dict[str, str] = {}
    surfaces: list[SurfaceEntry] = []
    started_surfaces = False
    group_cursor = 0
    seen_in_group: dict[str, int] = {g: 0 for g in LENS_GROUPS}

    for line_no, raw in enumerate(text.splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        toks = line.split()
        cmd = toks[0]
        where = f"Invalid prescription at line {line_no}"

        if version is None:
            if cmd != "optics_prescription" or len(toks) != 2:
                raise BridgeError(
                    f"{where}: expected header 'optics_prescription {PRESCRIPTION_VERSION}'"
                )
            if toks[1] != str(PRESCRIPTION_VERSION):
                raise BridgeError(
                    f"{where}: unsupported prescription version {toks[1]!r} "
                    f"(expected '{PRESCRIPTION_VERSION}')"
                )
            version = PRESCRIPTION_VERSION
            continue

        if cmd == "optics_prescription":
            raise BridgeError(f"{where}: duplicate optics_prescription header")

        if cmd == "design":
            if started_surfaces:
                raise BridgeError(f"{where}: 'design' must appear before 'surface' entries")
            if design is not None:
                raise BridgeError(f"{where}: duplicate 'design' directive")
            if len(toks) != 2 or toks[1] not in DESIGNS:
                raise BridgeError(f"{where}: expected 'design <roof|porro|abbe_koenig>'")
            if expected_design is not None and toks[1] != expected_design:
                raise BridgeError(
                    f"{where}: prescription design {toks[1]!r} does not match {expected_design!r}"
                )
            design = toks[1]

        elif cmd == "glasses":
            if started_surfaces:
                raise BridgeError(f"{where}: 'glasses' must appear before 'surface' entries")
            if glasses is not None:
                raise BridgeError(f"{where}: duplicate 'glasses' directive")
            if len(toks) < 2:
                raise BridgeError(f"{where}: 'glasses' must list at least one glass")
            seen_g: set[str] = set()
            parsed_g: list[str] = []
            for g in toks[1:]:
                if g == "air":
                    raise BridgeError(f"{where}: 'air' must not appear in 'glasses'")
                if g in seen_g:
                    raise BridgeError(f"{where}: duplicate glass {g!r} in 'glasses'")
                seen_g.add(g)
                parsed_g.append(g)
            glasses = tuple(parsed_g)
            glass_set = seen_g

        elif cmd == "semi_aperture":
            if started_surfaces:
                raise BridgeError(f"{where}: 'semi_aperture' must appear before 'surface' entries")
            if len(toks) != 3:
                raise BridgeError(
                    f"{where}: expected 'semi_aperture <objective|flattener|eyepiece> <value>'"
                )
            grp = toks[1]
            if grp not in LENS_GROUPS:
                raise BridgeError(f"{where}: unknown lens group {grp!r}")
            if grp in semi_apertures:
                raise BridgeError(f"{where}: duplicate 'semi_aperture' for {grp!r}")
            val_text, _ = validate_number_text(
                toks[2], f"{where}: semi_aperture {grp}", require_positive=True
            )
            semi_apertures[grp] = val_text

        elif cmd == "surface":
            started_surfaces = True
            if len(toks) != 6:
                raise BridgeError(
                    f"{where}: expected 'surface <group> <index> <z> <radius> <glass>'"
                )
            if glasses is None:
                raise BridgeError(f"{where}: 'glasses' must appear before 'surface' entries")
            grp = toks[1]
            if grp not in LENS_GROUPS:
                raise BridgeError(f"{where}: unknown lens group {grp!r}")
            grp_pos = LENS_GROUPS.index(grp)
            if grp_pos < group_cursor:
                raise BridgeError(
                    f"{where}: lens group {grp!r} appeared out of fixed order {LENS_GROUPS}"
                )
            if grp_pos > group_cursor:
                if seen_in_group[LENS_GROUPS[group_cursor]] == 0:
                    raise BridgeError(
                        f"{where}: missing surfaces for group {LENS_GROUPS[group_cursor]!r}"
                    )
                if grp_pos != group_cursor + 1:
                    raise BridgeError(
                        f"{where}: lens group {grp!r} skipped {LENS_GROUPS[group_cursor + 1]!r}"
                    )
                group_cursor = grp_pos
            idx_tok = toks[2]
            if not _INDEX_RE.fullmatch(idx_tok):
                raise BridgeError(f"{where}: invalid surface index {idx_tok!r}")
            idx = int(idx_tok)
            expected_idx = seen_in_group[grp]
            if idx != expected_idx:
                raise BridgeError(
                    f"{where}: expected index {expected_idx} for {grp}, got {idx}"
                )
            z_text, _ = validate_number_text(toks[3], f"{where}: {grp}[{idx}].z")
            r_text, _ = validate_number_text(
                toks[4], f"{where}: {grp}[{idx}].radius", require_nonzero=True
            )
            glass = toks[5]
            is_air = glass == "air"
            if not is_air and glass not in glass_set:
                raise BridgeError(
                    f"{where}: unknown or disallowed glass {glass!r} on {grp}[{idx}]"
                )
            surfaces.append(
                SurfaceEntry(
                    group=grp,
                    index=idx,
                    z=z_text,
                    radius=r_text,
                    glass=glass,
                    is_air_boundary=is_air,
                )
            )
            seen_in_group[grp] += 1

        else:
            raise BridgeError(f"{where}: unknown directive {cmd!r}")

    if version is None:
        raise BridgeError(
            f"Invalid prescription: missing 'optics_prescription {PRESCRIPTION_VERSION}' header"
        )
    if design is None:
        raise BridgeError("Invalid prescription: missing 'design' directive")
    if glasses is None:
        raise BridgeError("Invalid prescription: missing 'glasses' directive")
    for grp in LENS_GROUPS:
        if grp not in semi_apertures:
            raise BridgeError(f"Invalid prescription: missing 'semi_aperture {grp}'")
        if seen_in_group[grp] == 0:
            raise BridgeError(f"Invalid prescription: missing surfaces for group {grp!r}")

    return Prescription(
        version=version,
        design=design,
        glasses=glasses,
        semi_apertures=semi_apertures,
        surfaces=surfaces,
    )


def serialize_prescription(prescription: Prescription) -> str:
    """Validate and serialize a Prescription back to the versioned text format."""
    if prescription.version != PRESCRIPTION_VERSION:
        raise BridgeError(
            f"Unsupported prescription version {prescription.version!r} "
            f"(expected {PRESCRIPTION_VERSION})"
        )
    if prescription.design not in DESIGNS:
        raise BridgeError(f"Unknown design {prescription.design!r} (expected one of {DESIGNS})")
    if not prescription.glasses:
        raise BridgeError("Prescription glass list must not be empty")
    glass_set: set[str] = set()
    for g in prescription.glasses:
        if not g or g == "air":
            raise BridgeError(f"Invalid lens glass entry {g!r}")
        if g in glass_set:
            raise BridgeError(f"Duplicate lens glass entry {g!r}")
        glass_set.add(g)

    lines = [
        f"optics_prescription {PRESCRIPTION_VERSION}",
        f"design {prescription.design}",
        "glasses " + " ".join(prescription.glasses),
    ]

    for grp in LENS_GROUPS:
        if grp not in prescription.semi_apertures:
            raise BridgeError(f"Missing semi_aperture for group {grp!r}")
        val_text, _ = validate_number_text(
            prescription.semi_apertures[grp],
            f"{grp} semi-aperture",
            require_positive=True,
        )
        lines.append(f"semi_aperture {grp} {val_text}")

    # Validate surface ordering and emit in fixed group order.
    expected_cursor = 0
    seen_counts = {g: 0 for g in LENS_GROUPS}
    for surf in prescription.surfaces:
        if surf.group not in LENS_GROUPS:
            raise BridgeError(f"Unknown lens group {surf.group!r}")
        gpos = LENS_GROUPS.index(surf.group)
        if gpos < expected_cursor:
            raise BridgeError(f"Surface group {surf.group!r} is out of fixed order")
        if gpos > expected_cursor:
            if seen_counts[LENS_GROUPS[expected_cursor]] == 0:
                raise BridgeError(f"Group {LENS_GROUPS[expected_cursor]!r} has no surfaces")
            if gpos != expected_cursor + 1:
                raise BridgeError(f"Group {LENS_GROUPS[expected_cursor + 1]!r} has no surfaces")
            expected_cursor = gpos
        expected_idx = seen_counts[surf.group]
        if surf.index != expected_idx:
            raise BridgeError(
                f"Expected index {expected_idx} for {surf.group}, got {surf.index}"
            )
        z_text, _ = validate_number_text(surf.z, f"{surf.group}[{surf.index}].z")
        r_text, _ = validate_number_text(
            surf.radius, f"{surf.group}[{surf.index}].radius", require_nonzero=True
        )
        if surf.is_air_boundary:
            if surf.glass != "air":
                raise BridgeError(
                    f"{surf.group}[{surf.index}] is a fixed air boundary and must keep 'air'"
                )
        else:
            if surf.glass == "air":
                raise BridgeError(
                    f"{surf.group}[{surf.index}] is a glass surface and cannot use 'air'"
                )
            if surf.glass not in glass_set:
                raise BridgeError(
                    f"{surf.group}[{surf.index}] uses unknown glass {surf.glass!r}"
                )
        lines.append(f"surface {surf.group} {surf.index} {z_text} {r_text} {surf.glass}")
        seen_counts[surf.group] += 1

    for grp in LENS_GROUPS:
        if seen_counts[grp] == 0:
            raise BridgeError(f"Group {grp!r} has no surfaces")

    return "\n".join(lines) + "\n"


def disabled_components(enabled: Mapping[str, bool]) -> list[str]:
    """Return disabled component names in deterministic CLI order."""
    unknown = set(enabled.keys()) - set(COMPONENTS)
    if unknown:
        raise BridgeError(f"Unknown component(s): {', '.join(sorted(unknown))}")
    return [name for name in COMPONENTS if not enabled.get(name, True)]


def validate_executable(executable: str | Path) -> Path:
    """Validate that an explicit, trusted absolute executable path exists."""
    raw = str(executable).strip() if executable is not None else ""
    if not raw:
        raise BridgeError(
            "optics_assemble executable is not configured. "
            "Set it in Edit > Preferences > Add-ons > Binocular Optics."
        )
    path = Path(raw).expanduser()
    if not path.is_absolute():
        raise BridgeError(
            "optics_assemble executable must be an absolute path in Add-on Preferences "
            f"(got {raw!r})."
        )
    if not path.exists():
        raise BridgeError(f"optics_assemble executable not found: {path}")
    if not path.is_file():
        raise BridgeError(f"optics_assemble executable path is not a file: {path}")
    return path


def run_cli(
    executable: str | Path,
    args: Sequence[str],
    *,
    timeout: float = DEFAULT_TIMEOUT_SECONDS,
) -> subprocess.CompletedProcess[str]:
    """Invoke optics_assemble with an argument array, no shell, and a timeout."""
    exe_path = validate_executable(executable)
    cmd = [str(exe_path), *args]
    try:
        proc = subprocess.run(
            cmd,
            shell=False,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise BridgeError(
            f"optics_assemble timed out after {timeout:.1f}s"
        ) from exc
    except OSError as exc:
        raise BridgeError(f"Failed to execute optics_assemble ({exe_path}): {exc}") from exc

    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout or "").strip()
        if not detail:
            detail = f"exit code {proc.returncode}"
        raise BridgeError(f"optics_assemble failed ({proc.returncode}): {detail}")
    return proc


def pair_cli_args(design: str, pair_options: PairOptions | None) -> list[str]:
    """Validate and translate PairOptions into optics_assemble CLI flags.

    ``large_porro`` is intentionally ignored when ``design != 'porro'`` so users
    can switch freely between Roof and Porro in the UI without losing the flag.
    """
    if pair_options is None or not pair_options.pair_enabled:
        return []
    if design not in DESIGNS:
        raise BridgeError(f"Unknown design {design!r} (expected one of {DESIGNS})")
    ipd = float(pair_options.ipd_mm)
    yaw = float(pair_options.yaw_arcmin)
    pitch = float(pair_options.pitch_arcmin)
    if not math.isfinite(ipd) or not (PAIR_MIN_IPD_MM <= ipd <= PAIR_MAX_IPD_MM):
        raise BridgeError(
            f"IPD must be a finite value between {PAIR_MIN_IPD_MM:g} and {PAIR_MAX_IPD_MM:g} mm "
            f"(got {pair_options.ipd_mm!r})"
        )
    if not math.isfinite(yaw) or abs(yaw) > PAIR_MAX_TILT_ARCMIN:
        raise BridgeError(
            f"Left yaw must be finite within +/-{PAIR_MAX_TILT_ARCMIN:g} arcmin "
            f"(got {pair_options.yaw_arcmin!r})"
        )
    if not math.isfinite(pitch) or abs(pitch) > PAIR_MAX_TILT_ARCMIN:
        raise BridgeError(
            f"Left pitch must be finite within +/-{PAIR_MAX_TILT_ARCMIN:g} arcmin "
            f"(got {pair_options.pitch_arcmin!r})"
        )
    args = [
        "--pair",
        "--ipd",
        f"{ipd:.12g}",
        "--yaw-arcmin",
        f"{yaw:.12g}",
        "--pitch-arcmin",
        f"{pitch:.12g}",
    ]
    if design == "porro" and pair_options.large_porro:
        args.append("--large-porro")
    if design in ("roof", "abbe_koenig") and pair_options.large_roof:
        args.append("--large")
    if design == "porro" and pair_options.reverse_porro:
        args.append("--reverse")
    if pair_options.hinge:
        args.append("--hinge")
        for name, value in (("yaw", pair_options.right_yaw_arcmin),
                            ("pitch", pair_options.right_pitch_arcmin)):
            if not math.isfinite(value) or abs(value) > PAIR_MAX_TILT_ARCMIN:
                raise BridgeError(f"Invalid right {name} (expected -10 to +10 arcmin)")
            args.extend([f"--right-{name}-arcmin", f"{value:.12g}"])
    if pair_options.auto_collimate:
        args.append("--collimate")
    for side, prism in (("left", pair_options.left_prism), ("right", pair_options.right_prism)):
        if len(prism) != 3:
            raise BridgeError(f"{side} prism error must have 3 values (clock, yaw, pitch)")
        vals = tuple(float(v) for v in prism)
        if not all(math.isfinite(v) and abs(v) <= PAIR_MAX_TILT_ARCMIN for v in vals):
            raise BridgeError(
                f"{side} prism angles must be finite within +/-{PAIR_MAX_TILT_ARCMIN:g} arcmin "
                f"(got {prism!r})"
            )
        if any(v != 0.0 for v in vals):
            args.extend([f"--{side}-prism-arcmin", ",".join(f"{v:.12g}" for v in vals)])
    for side, obj in (("left", pair_options.left_objective), ("right", pair_options.right_objective)):
        if len(obj) != 2:
            raise BridgeError(f"{side} objective error must have 2 values (x, y)")
        x, y = float(obj[0]), float(obj[1])
        if not (math.isfinite(x) and math.isfinite(y)) or math.hypot(x, y) > PAIR_MAX_OBJECTIVE_OFFSET_MM:
            raise BridgeError(
                f"{side} objective offset must be finite with hypot(x, y) <= "
                f"{PAIR_MAX_OBJECTIVE_OFFSET_MM:g} mm (got {obj!r})"
            )
        if x != 0.0 or y != 0.0:
            args.extend([f"--{side}-objective-mm", f"{x:.12g},{y:.12g}"])
    args.append("--lean")
    return args


def _parse_vec3_match(m: re.Match[str] | None) -> tuple[float, float, float] | None:
    if m is None:
        return None
    try:
        return (float(m.group(1)), float(m.group(2)), float(m.group(3)))
    except ValueError:
        return None


def _parse_pair_metadata(stdout: str) -> dict:
    m_mode = _MODE_RE.search(stdout)
    mode = m_mode.group(1) if m_mode else "single"
    m_scale = _SCALE_RE.search(stdout)
    scale = 1.0
    if m_scale:
        try:
            scale = float(m_scale.group(1))
        except ValueError:
            scale = 1.0
    m_ipd = _IPD_RE.search(stdout)
    ipd_mm: float | None = None
    if m_ipd:
        try:
            ipd_mm = float(m_ipd.group(1))
        except ValueError:
            ipd_mm = None

    left_eye_mm = _parse_vec3_match(_LEFT_EYE_RE.search(stdout))
    right_eye_mm = _parse_vec3_match(_RIGHT_EYE_RE.search(stdout))
    if left_eye_mm is not None and left_eye_mm[0] < 0.0:
        raise BridgeError(
            "This optics_assemble is older than the add-on and has left and right swapped. "
            "Use the executable supplied with this version."
        )
    left_objective_mm = _parse_vec3_match(_LEFT_OBJ_RE.search(stdout))
    right_objective_mm = _parse_vec3_match(_RIGHT_OBJ_RE.search(stdout))

    collimation: CollimationInfo | None = None
    m_status = _COLL_STATUS_RE.search(stdout)
    if m_status:
        info = CollimationInfo(status=m_status.group(1))
        m_reason = _COLL_REASON_RE.search(stdout)
        if m_reason:
            info.reason = m_reason.group(1).strip()
        m_valid = _COLL_VALID_RE.search(stdout)
        if m_valid:
            info.left_valid = int(m_valid.group(1))
            info.left_expected = int(m_valid.group(2))
            info.right_valid = int(m_valid.group(3))
            info.right_expected = int(m_valid.group(4))
        m_in = _COLL_INPUT_RE.search(stdout)
        if m_in:
            info.input_yaw_arcmin = float(m_in.group(1))
            info.input_pitch_arcmin = float(m_in.group(2))
        m_init = _COLL_INIT_RE.search(stdout)
        if m_init:
            info.initial_h_arcmin = float(m_init.group(1))
            info.initial_v_arcmin = float(m_init.group(2))
        m_final = _COLL_FINAL_RE.search(stdout)
        if m_final:
            info.final_h_arcmin = float(m_final.group(1))
            info.final_v_arcmin = float(m_final.group(2))
        m_corr = _COLL_CORR_RE.search(stdout)
        if m_corr:
            info.correction_yaw_arcmin = float(m_corr.group(1))
            info.correction_pitch_arcmin = float(m_corr.group(2))
        m_app = _COLL_APPLIED_RE.search(stdout)
        if m_app:
            info.applied_yaw_arcmin = float(m_app.group(1))
            info.applied_pitch_arcmin = float(m_app.group(2))
        m_iters = _COLL_ITERS_RE.search(stdout)
        if m_iters:
            info.iterations = int(m_iters.group(1))
        if "hinge_radius_mm:" in stdout:
            info.hinge = parse_hinge_report(stdout, info.status)
        m_lean_status = _LEAN_STATUS_RE.search(stdout)
        if m_lean_status:
            lean_status = m_lean_status.group(1)
            if lean_status not in ("measured", "unavailable"):
                raise BridgeError(f"Invalid image_lean_status: {lean_status!r}")
            info.lean_status = lean_status
            if lean_status == "measured":
                m_li = _LEAN_INIT_RE.search(stdout)
                m_lf = _LEAN_FINAL_RE.search(stdout)
                if m_li is None or m_lf is None:
                    raise BridgeError("Incomplete image lean report")
                try:
                    lean_before = tuple(float(m_li.group(i)) for i in (1, 2, 3))
                    lean_after = tuple(float(m_lf.group(i)) for i in (1, 2, 3))
                except ValueError as exc:
                    raise BridgeError(f"Invalid numeric value in image lean report: {exc}") from exc
                if not (all(math.isfinite(v) for v in lean_before)
                        and all(math.isfinite(v) for v in lean_after)):
                    raise BridgeError("Non-finite value in image lean report")
                info.lean_before = lean_before
                info.lean_after = lean_after
        collimation = info

    return {
        "mode": mode,
        "scale": scale,
        "ipd_mm": ipd_mm,
        "left_eye_mm": left_eye_mm,
        "right_eye_mm": right_eye_mm,
        "left_objective_mm": left_objective_mm,
        "right_objective_mm": right_objective_mm,
        "collimation": collimation,
    }


def _parse_stdout_metadata(stdout: str) -> tuple[int | None, int | None, tuple[float, float, float] | None]:
    caps: int | None = None
    tris: int | None = None
    eye_mm: tuple[float, float, float] | None = None
    m_counts = _COUNTS_RE.search(stdout)
    if m_counts:
        caps = int(m_counts.group(1))
        tris = int(m_counts.group(2))
    eye_mm = _parse_vec3_match(_EYE_RE.search(stdout))
    return caps, tris, eye_mm


def fetch_defaults(
    executable: str | Path,
    design: str,
    *,
    timeout: float = DEFAULT_TIMEOUT_SECONDS,
) -> Prescription:
    """Query default prescription values and allowed glasses from optics_assemble."""
    if design not in DESIGNS:
        raise BridgeError(f"Unknown design {design!r} (expected one of {DESIGNS})")
    proc = run_cli(executable, ["--design", design, "--defaults"], timeout=timeout)
    return parse_prescription(proc.stdout, expected_design=design)


def parse_obj_text(text: str, *, source: str = "<obj>") -> ObjMesh:
    """Parse grouped triangle OBJ text into per-part local meshes."""
    if not isinstance(text, str):
        raise BridgeError("OBJ content must be a string")

    global_verts: list[tuple[float, float, float]] = []
    global_norms: list[tuple[float, float, float]] = []
    design: str | None = None
    eye_mm: tuple[float, float, float] | None = None

    part_order: list[str] = []
    part_builders: dict[str, dict] = {}
    current_name: str | None = None

    def ensure_part(name: str) -> dict:
        if name not in part_builders:
            part_order.append(name)
            part_builders[name] = {
                "verts": [],
                "norms": [],
                "v_map": {},
                "n_map": {},
                "faces": [],
                "face_normals": [],
            }
        return part_builders[name]

    for line_no, raw in enumerate(text.splitlines(), 1):
        line = raw.strip()
        if not line:
            continue
        if line.startswith("#"):
            m_d = _OBJ_DESIGN_COMMENT_RE.match(line)
            if m_d and m_d.group(1) in DESIGNS:
                design = m_d.group(1)
            m_e = _OBJ_EYE_COMMENT_RE.match(line)
            if m_e:
                try:
                    eye_mm = (float(m_e.group(1)), float(m_e.group(2)), float(m_e.group(3)))
                except ValueError:
                    pass
            continue

        toks = line.split()
        cmd = toks[0]
        where = f"{source}:{line_no}"

        if cmd == "v":
            if len(toks) != 4:
                raise BridgeError(f"{where}: expected 3 coordinates for 'v'")
            try:
                xyz = (float(toks[1]), float(toks[2]), float(toks[3]))
            except ValueError as exc:
                raise BridgeError(f"{where}: invalid vertex coordinate") from exc
            if not all(math.isfinite(c) for c in xyz):
                raise BridgeError(f"{where}: non-finite vertex coordinate")
            global_verts.append(xyz)

        elif cmd == "vn":
            if len(toks) != 4:
                raise BridgeError(f"{where}: expected 3 components for 'vn'")
            try:
                n = (float(toks[1]), float(toks[2]), float(toks[3]))
            except ValueError as exc:
                raise BridgeError(f"{where}: invalid normal component") from exc
            if not all(math.isfinite(c) for c in n):
                raise BridgeError(f"{where}: non-finite normal component")
            length = math.sqrt(n[0] * n[0] + n[1] * n[1] + n[2] * n[2])
            if not (length > 0.0) or not math.isfinite(length):
                raise BridgeError(f"{where}: zero or invalid normal vector")
            global_norms.append((n[0] / length, n[1] / length, n[2] / length))

        elif cmd == "o":
            if len(toks) != 2:
                raise BridgeError(f"{where}: expected single object name for 'o'")
            current_name = toks[1]
            ensure_part(current_name)

        elif cmd == "g":
            if len(toks) != 2:
                raise BridgeError(f"{where}: expected single group name for 'g'")
            if current_name is None:
                current_name = toks[1]
                ensure_part(current_name)

        elif cmd == "f":
            if current_name is None:
                raise BridgeError(f"{where}: face encountered before any 'o' or 'g' group")
            if len(toks) != 4:
                raise BridgeError(f"{where}: expected triangle face with 3 vertices")
            builder = ensure_part(current_name)
            v_map: dict[int, int] = builder["v_map"]
            n_map: dict[int, int] = builder["n_map"]
            verts: list[tuple[float, float, float]] = builder["verts"]
            norms: list[tuple[float, float, float]] = builder["norms"]

            local_vi: list[int] = []
            local_ni: list[int] = []
            raw_vi_set: set[int] = set()
            for tok in toks[1:]:
                m = _FACE_TOKEN_RE.fullmatch(tok)
                if not m:
                    raise BridgeError(f"{where}: malformed face token {tok!r}")
                vi = int(m.group(1))
                if not (1 <= vi <= len(global_verts)):
                    raise BridgeError(f"{where}: vertex index {vi} out of range")
                if vi in raw_vi_set:
                    raise BridgeError(f"{where}: repeated vertex index {vi} in face")
                raw_vi_set.add(vi)

                if vi not in v_map:
                    v_map[vi] = len(verts)
                    verts.append(global_verts[vi - 1])
                local_vi.append(v_map[vi])

                ni_str = m.group(3)
                if ni_str is not None:
                    ni = int(ni_str)
                    if not (1 <= ni <= len(global_norms)):
                        raise BridgeError(f"{where}: normal index {ni} out of range")
                    if ni not in n_map:
                        n_map[ni] = len(norms)
                        norms.append(global_norms[ni - 1])
                    local_ni.append(n_map[ni])
                else:
                    local_ni.append(-1)

            builder["faces"].append((local_vi[0], local_vi[1], local_vi[2]))
            builder["face_normals"].append((local_ni[0], local_ni[1], local_ni[2]))

        else:
            raise BridgeError(f"{where}: unexpected OBJ directive {cmd!r}")

    parts = [
        ObjPart(
            name=name,
            vertices=part_builders[name]["verts"],
            normals=part_builders[name]["norms"],
            faces=part_builders[name]["faces"],
            face_normals=part_builders[name]["face_normals"],
        )
        for name in part_order
    ]
    return ObjMesh(parts=parts, design=design, eye_mm=eye_mm)


def parse_obj(path: str | Path) -> ObjMesh:
    """Read and parse a grouped OBJ file from disk."""
    p = Path(path)
    try:
        text = p.read_text(encoding="utf-8")
    except OSError as exc:
        raise BridgeError(f"Cannot read OBJ file {p}: {exc}") from exc
    return parse_obj_text(text, source=str(p))


def _parse_ray_int(tok: str, where: str, label: str) -> int:
    if not _INDEX_RE.fullmatch(tok):
        raise BridgeError(f"{where}: invalid {label} {tok!r}")
    return int(tok)


def parse_rays_text(
    text: str,
    *,
    expected_design: str | None = None,
    source: str = "<rays>",
) -> RayBundle:
    """Strictly parse a versioned optics_rays sidecar file."""
    if not isinstance(text, str):
        raise BridgeError("Ray sidecar content must be a string")
    if expected_design is not None and expected_design not in DESIGNS:
        raise BridgeError(f"Unknown design {expected_design!r} (expected one of {DESIGNS})")

    version: int | None = None
    design: str | None = None
    wavelength_nm: float | None = None
    frame: str | None = None
    ray_count: int | None = None
    rays: list[RayPath] = []
    active: dict | None = None

    for line_no, raw in enumerate(text.splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        toks = line.split()
        cmd = toks[0]
        where = f"{source}:{line_no}"

        if version is None:
            if cmd != "optics_rays" or len(toks) != 2:
                raise BridgeError(f"{where}: expected header 'optics_rays {RAYS_VERSION}'")
            if toks[1] != str(RAYS_VERSION):
                raise BridgeError(
                    f"{where}: unsupported rays version {toks[1]!r} (expected '{RAYS_VERSION}')"
                )
            version = RAYS_VERSION
            continue

        if cmd == "optics_rays":
            raise BridgeError(f"{where}: duplicate optics_rays header")

        if cmd == "design":
            if ray_count is not None or active is not None:
                raise BridgeError(f"{where}: 'design' must appear before ray entries")
            if design is not None:
                raise BridgeError(f"{where}: duplicate 'design' directive")
            if len(toks) != 2 or toks[1] not in DESIGNS:
                raise BridgeError(f"{where}: expected 'design <roof|porro|abbe_koenig>'")
            if expected_design is not None and toks[1] != expected_design:
                raise BridgeError(
                    f"{where}: ray design {toks[1]!r} does not match {expected_design!r}"
                )
            design = toks[1]

        elif cmd == "wavelength_nm":
            if ray_count is not None or active is not None:
                raise BridgeError(f"{where}: 'wavelength_nm' must appear before ray entries")
            if wavelength_nm is not None:
                raise BridgeError(f"{where}: duplicate 'wavelength_nm' directive")
            if len(toks) != 2:
                raise BridgeError(f"{where}: expected 'wavelength_nm <value>'")
            _, wavelength_nm = validate_number_text(
                toks[1], f"{where}: wavelength_nm", require_positive=True
            )

        elif cmd == "frame":
            if ray_count is not None or active is not None:
                raise BridgeError(f"{where}: 'frame' must appear before ray entries")
            if frame is not None:
                raise BridgeError(f"{where}: duplicate 'frame' directive")
            if len(toks) != 2 or toks[1] != "renderer_mm":
                raise BridgeError(f"{where}: expected 'frame renderer_mm'")
            frame = toks[1]

        elif cmd == "ray_count":
            if active is not None or rays:
                raise BridgeError(f"{where}: 'ray_count' must appear before ray entries")
            if ray_count is not None:
                raise BridgeError(f"{where}: duplicate 'ray_count' directive")
            if len(toks) != 2:
                raise BridgeError(f"{where}: expected 'ray_count <count>'")
            ray_count = _parse_ray_int(toks[1], where, "ray_count")

        elif cmd == "ray":
            if ray_count is None:
                raise BridgeError(f"{where}: 'ray' encountered before 'ray_count'")
            if active is not None:
                raise BridgeError(f"{where}: previous ray {active['index']} not closed with 'end'")
            if len(toks) != 8:
                raise BridgeError(f"{where}: expected 'ray <idx> <x> <y> <z> <dx> <dy> <dz>'")
            idx = _parse_ray_int(toks[1], where, "ray index")
            if idx != len(rays):
                raise BridgeError(f"{where}: expected ray index {len(rays)}, got {idx}")
            _, sx = validate_number_text(toks[2], f"{where}: ray x")
            _, sy = validate_number_text(toks[3], f"{where}: ray y")
            _, sz = validate_number_text(toks[4], f"{where}: ray z")
            _, dx = validate_number_text(toks[5], f"{where}: ray dx")
            _, dy = validate_number_text(toks[6], f"{where}: ray dy")
            _, dz = validate_number_text(toks[7], f"{where}: ray dz")
            dlen = math.sqrt(dx * dx + dy * dy + dz * dz)
            if not (dlen > 0.0) or not math.isfinite(dlen):
                raise BridgeError(f"{where}: zero or invalid ray direction")
            active = {
                "index": idx,
                "start_position": (sx, sy, sz),
                "start_direction": (dx, dy, dz),
                "points": [],
            }

        elif cmd == "point":
            if active is None:
                raise BridgeError(f"{where}: 'point' encountered outside a ray block")
            if len(toks) != 9:
                raise BridgeError(
                    f"{where}: expected 'point <ray_idx> <seq> <x> <y> <z> <event> <part> <surface>'"
                )
            idx = _parse_ray_int(toks[1], where, "ray index")
            if idx != active["index"]:
                raise BridgeError(
                    f"{where}: point ray index {idx} does not match active ray {active['index']}"
                )
            seq = _parse_ray_int(toks[2], where, "point sequence")
            expected_seq = len(active["points"])
            if seq != expected_seq:
                raise BridgeError(
                    f"{where}: expected point sequence {expected_seq}, got {seq}"
                )
            _, px = validate_number_text(toks[3], f"{where}: point x")
            _, py = validate_number_text(toks[4], f"{where}: point y")
            _, pz = validate_number_text(toks[5], f"{where}: point z")
            event = toks[6]
            if event not in RAY_EVENTS:
                raise BridgeError(f"{where}: unknown ray event {event!r}")
            if seq == 0 and event != "start":
                raise BridgeError(f"{where}: first point of ray {idx} must have event 'start'")
            if seq > 0 and event == "start":
                raise BridgeError(f"{where}: unexpected 'start' event at seq {seq}")
            active["points"].append(
                RayPoint(
                    seq=seq,
                    x=px,
                    y=py,
                    z=pz,
                    event=event,
                    part=toks[7],
                    surface=toks[8],
                )
            )

        elif cmd == "end":
            if active is None:
                raise BridgeError(f"{where}: 'end' encountered outside a ray block")
            if len(toks) != 5:
                raise BridgeError(f"{where}: expected 'end <ray_idx> <termination> <refr> <refl>'")
            idx = _parse_ray_int(toks[1], where, "ray index")
            if idx != active["index"]:
                raise BridgeError(
                    f"{where}: end ray index {idx} does not match active ray {active['index']}"
                )
            termination = toks[2]
            if termination not in RAY_TERMINATIONS:
                raise BridgeError(f"{where}: unknown ray termination {termination!r}")
            refr_count = _parse_ray_int(toks[3], where, "refraction count")
            refl_count = _parse_ray_int(toks[4], where, "reflection count")
            pts: list[RayPoint] = active["points"]
            if len(pts) < 2:
                raise BridgeError(f"{where}: ray {idx} must contain at least 2 points")
            actual_refr = sum(1 for pt in pts if pt.event == "refract")
            actual_refl = sum(1 for pt in pts if pt.event in ("reflect", "tir"))
            if refr_count != actual_refr:
                raise BridgeError(
                    f"{where}: ray {idx} refraction count {refr_count} != point events {actual_refr}"
                )
            if refl_count != actual_refl:
                raise BridgeError(
                    f"{where}: ray {idx} reflection count {refl_count} != point events {actual_refl}"
                )
            if pts[-1].event != termination:
                raise BridgeError(
                    f"{where}: ray {idx} final event {pts[-1].event!r} does not match termination {termination!r}"
                )
            rays.append(
                RayPath(
                    index=active["index"],
                    start_position=active["start_position"],
                    start_direction=active["start_direction"],
                    points=pts,
                    termination=termination,
                    refraction_count=refr_count,
                    reflection_count=refl_count,
                )
            )
            active = None

        else:
            raise BridgeError(f"{where}: unexpected ray sidecar directive {cmd!r}")

    if version is None:
        raise BridgeError(f"{source}: missing 'optics_rays {RAYS_VERSION}' header")
    if design is None:
        raise BridgeError(f"{source}: missing 'design' directive")
    if wavelength_nm is None:
        raise BridgeError(f"{source}: missing 'wavelength_nm' directive")
    if frame is None:
        raise BridgeError(f"{source}: missing 'frame' directive")
    if ray_count is None:
        raise BridgeError(f"{source}: missing 'ray_count' directive")
    if active is not None:
        raise BridgeError(f"{source}: unclosed ray block {active['index']}")
    if len(rays) != ray_count:
        raise BridgeError(f"{source}: expected {ray_count} rays, found {len(rays)}")

    return RayBundle(
        version=version,
        design=design,
        wavelength_nm=wavelength_nm,
        frame=frame,
        rays=rays,
    )


def parse_rays(path: str | Path, *, expected_design: str | None = None) -> RayBundle:
    """Read and parse a versioned ray sidecar file from disk."""
    p = Path(path)
    try:
        text = p.read_text(encoding="utf-8")
    except OSError as exc:
        raise BridgeError(f"Cannot read rays file {p}: {exc}") from exc
    return parse_rays_text(text, expected_design=expected_design, source=str(p))


def build_preview(
    executable: str | Path,
    prescription: Prescription,
    enabled: Mapping[str, bool],
    *,
    pair_options: PairOptions | None = None,
    timeout: float = DEFAULT_TIMEOUT_SECONDS,
) -> BuildResult:
    """Build the assembly via C++ in a temporary directory and return parsed OBJ and ray paths."""
    rx_text = serialize_prescription(prescription)
    disabled = disabled_components(enabled)
    extra_pair_args = pair_cli_args(prescription.design, pair_options)

    with tempfile.TemporaryDirectory(prefix="binocular_optics_") as tmpdir:
        tmp = Path(tmpdir)
        rx_path = tmp / "prescription.txt"
        optics_path = tmp / "assembly.optics"
        obj_path = tmp / "assembly.obj"
        rays_path = tmp / "assembly.rays"
        rx_path.write_text(rx_text, encoding="utf-8", newline="\n")

        args = [
            "--design",
            prescription.design,
            "--prescription",
            str(rx_path),
            "--out",
            str(optics_path),
            "--obj",
            str(obj_path),
            "--rays",
            str(rays_path),
        ]
        for comp in disabled:
            args.extend(["--without", comp])
        args.extend(extra_pair_args)

        proc = run_cli(executable, args, timeout=timeout)
        obj_mesh = parse_obj(obj_path)
        ray_bundle = parse_rays(rays_path, expected_design=prescription.design)
        caps, tris, eye_mm = _parse_stdout_metadata(proc.stdout)
        pair_meta = _parse_pair_metadata(proc.stdout)
        if eye_mm is None and pair_meta["left_eye_mm"] is not None:
            eye_mm = pair_meta["left_eye_mm"]
        label = f"{prescription.design} pair" if pair_meta["mode"] == "pair" else prescription.design
        summary = (
            f"Built {label}: "
            f"{caps if caps is not None else '?'} caps, "
            f"{tris if tris is not None else '?'} tris, "
            f"{len(obj_mesh.parts)} parts, "
            f"{len(ray_bundle.rays)} rays"
        )
        return BuildResult(
            summary=summary,
            stdout=proc.stdout,
            design=prescription.design,
            disabled=disabled,
            caps=caps,
            tris=tris,
            eye_mm=eye_mm,
            obj=obj_mesh,
            rays=ray_bundle,
            **pair_meta,
        )


def export_optics(
    executable: str | Path,
    prescription: Prescription,
    enabled: Mapping[str, bool],
    output_path: str | Path,
    *,
    pair_options: PairOptions | None = None,
    timeout: float = DEFAULT_TIMEOUT_SECONDS,
) -> BuildResult:
    """Validate and export a .optics file atomically without corrupting existing files."""
    dest = Path(output_path)
    if not str(output_path).strip():
        raise BridgeError("Output .optics path must not be empty")
    if dest.exists() and dest.is_dir():
        raise BridgeError(f"Output path is a directory: {dest}")
    if not dest.parent.exists():
        raise BridgeError(f"Output directory does not exist: {dest.parent}")

    rx_text = serialize_prescription(prescription)
    disabled = disabled_components(enabled)
    extra_pair_args = pair_cli_args(prescription.design, pair_options)

    with tempfile.TemporaryDirectory(prefix="binocular_optics_") as tmpdir:
        rx_path = Path(tmpdir) / "prescription.txt"
        rx_path.write_text(rx_text, encoding="utf-8", newline="\n")

        fd, tmp_name = tempfile.mkstemp(
            prefix=".optics_tmp_", suffix=".optics", dir=str(dest.parent)
        )
        os.close(fd)
        tmp_out = Path(tmp_name)
        try:
            args = [
                "--design",
                prescription.design,
                "--prescription",
                str(rx_path),
                "--out",
                str(tmp_out),
            ]
            for comp in disabled:
                args.extend(["--without", comp])
            args.extend(extra_pair_args)

            proc = run_cli(executable, args, timeout=timeout)
            os.replace(tmp_out, dest)
        except Exception:
            try:
                if tmp_out.exists():
                    tmp_out.unlink()
            except OSError:
                pass
            raise

    caps, tris, eye_mm = _parse_stdout_metadata(proc.stdout)
    pair_meta = _parse_pair_metadata(proc.stdout)
    if eye_mm is None and pair_meta["left_eye_mm"] is not None:
        eye_mm = pair_meta["left_eye_mm"]
    summary = (
        f"Exported {dest.name}: "
        f"{caps if caps is not None else '?'} caps, "
        f"{tris if tris is not None else '?'} tris"
    )
    return BuildResult(
        summary=summary,
        stdout=proc.stdout,
        design=prescription.design,
        disabled=disabled,
        caps=caps,
        tris=tris,
        eye_mm=eye_mm,
        obj=None,
        **pair_meta,
    )

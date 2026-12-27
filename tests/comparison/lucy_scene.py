"""Write a thin-film Lucy COLLADA scene derived from dae/sky/CBlucy.dae.

Usage:
    python tests/comparison/lucy_scene.py OUT.dae [--back "r g b"] [--ceiling "r g b"]
        [--floor "r g b"] [--left "r g b"] [--right "r g b"]
"""
import argparse
import re
from pathlib import Path

WALL_EFFECTS = {
    "back": "backWall-effect",
    "ceiling": "ceiling-effect",
    "floor": "floor-effect",
    "left": "leftWall-effect",
    "right": "rightWall-effect",
}

GLASS_PATTERN = re.compile(
    r"(<effect id=\"Lucy-effect\">.*?<technique profile=\"CGL\">\s*)"
    r"<glass>.*?</glass>",
    re.DOTALL,
)

THINFILM_BLOCK = (
    "<thinfilm>\n"
    "            <ior>1.33</ior>\n"
    "            <thickness_nm>550</thickness_nm>\n"
    "          </thinfilm>"
)


def parse_rgb(text, name):
    parts = text.split()
    if len(parts) != 3:
        raise ValueError(f"--{name} expects 3 floats 'r g b', got {text!r}")
    vals = [float(p) for p in parts]
    for v in vals:
        if not (0.0 <= v <= 1.0):
            raise ValueError(f"--{name} values must be in [0, 1], got {vals}")
    return f"{vals[0]:g} {vals[1]:g} {vals[2]:g} 1"


def replace_wall_diffuse(xml, effect_id, rgba_text):
    pattern = re.compile(
        rf'(<effect id="{re.escape(effect_id)}">.*?<diffuse>\s*<color sid="diffuse">)[^<]*(</color>\s*</diffuse>)',
        re.DOTALL,
    )
    new_xml, count = pattern.subn(rf"\g<1>{rgba_text}\g<2>", xml, count=1)
    if count != 1:
        raise RuntimeError(f"Could not find diffuse color in effect {effect_id!r}")
    return new_xml


def main():
    parser = argparse.ArgumentParser(description="Generate a thin-film Lucy scene from dae/sky/CBlucy.dae")
    parser.add_argument("out", type=Path, help="Output COLLADA path")
    for key in WALL_EFFECTS:
        parser.add_argument(f"--{key}", type=str, default=None, help=f'Override {key} wall diffuse colour as "r g b"')
    args = parser.parse_args()

    src = Path(__file__).resolve().parents[2] / "dae" / "sky" / "CBlucy.dae"
    xml = src.read_text(encoding="utf-8")

    xml, count = GLASS_PATTERN.subn(rf"\g<1>{THINFILM_BLOCK}", xml, count=1)
    if count != 1:
        raise RuntimeError("Could not find Lucy <glass> block in CBlucy.dae")

    for key, effect_id in WALL_EFFECTS.items():
        val = getattr(args, key)
        if val is not None:
            xml = replace_wall_diffuse(xml, effect_id, parse_rgb(val, key))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(xml, encoding="utf-8")


if __name__ == "__main__":
    main()

"""Print a PNG as ASCII so a terminal-only session can inspect a screenshot.

Usage:
    python tools/preview_image.py assets/viewer-screenshot.png --width 100
"""

from __future__ import annotations

import argparse
import sys

from PIL import Image

RAMP = " .:-=+*#%@"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("path")
    parser.add_argument("--width", type=int, default=100)
    parser.add_argument("--aspect", type=float, default=0.5)
    args = parser.parse_args(argv)

    image = Image.open(args.path).convert("L")
    width = max(8, args.width)
    height = max(4, int(round(width * args.aspect * image.height / image.width)))
    small = image.resize((width, height), Image.BILINEAR)
    pixels = list(small.getdata())
    peak = max(pixels) or 1
    lines = []
    for row in range(height):
        line = "".join(
            RAMP[min(len(RAMP) - 1, int(pixels[row * width + col] / peak * (len(RAMP) - 1)))]
            for col in range(width)
        )
        lines.append(line)
    print(f"{args.path}  {image.width}x{image.height}  peak={peak}")
    print("+" + "-" * width + "+")
    for line in lines:
        print("|" + line + "|")
    print("+" + "-" * width + "+")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

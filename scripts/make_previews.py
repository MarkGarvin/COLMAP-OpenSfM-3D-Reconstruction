"""
make_previews.py - light copies of every run's dense point cloud for viewing and screenshots.

Keeps every point property (colours, normals) exactly as in the original - including
OpenSfM's "diffuse_red/green/blue" colours, which some libraries drop. The originals
are never changed; thinned copies (about 1.5 million points each) go to a new folder.

Usage (PowerShell):
    python make_previews.py
    python make_previews.py --points 1000000 --force

Reads:   C:\\Users\\<you>\\Project-Data\\runs\\datasets_*\\
           COLMAP:  dense\\fused.ply
           OpenSfM: undistorted\\depthmaps\\merged.ply
Writes:  C:\\Users\\<you>\\Project-Data\\previews\\<BUILDING>_<OVERLAP>_<TOOL>_dense.ply
Needs:   numpy only
"""
import argparse
import random
import re
import sys
from pathlib import Path

import numpy as np

RUNS = Path.home() / "Project-Data" / "runs"
OUT = Path.home() / "Project-Data" / "previews"
NAME_RE = re.compile(r"^datasets_([a-z]+)_(\d+)[a-z]*_(colmap|opensfm)_\d{8}-\d{6}$")
CLOUDS = {"colmap": "dense/fused.ply", "opensfm": "undistorted/depthmaps/merged.ply"}
PLY_TYPES = {"char": "i1", "int8": "i1", "uchar": "u1", "uint8": "u1", "short": "i2", "int16": "i2",
             "ushort": "u2", "uint16": "u2", "int": "i4", "int32": "i4", "uint": "u4", "uint32": "u4",
             "float": "f4", "float32": "f4", "double": "f8", "float64": "f8"}


def read_header(f):
    lines = []
    while True:
        line = f.readline()
        if not line:
            raise ValueError("PLY header has no end_header")
        text = line.decode("ascii", "replace").rstrip("\r\n")
        lines.append(text)
        if text.strip() == "end_header":
            return lines


def header_info(lines):
    fmt, n_vertex, props, in_vertex, other_elements = None, None, [], False, False
    for l in lines:
        t = l.split()
        if not t:
            continue
        if t[0] == "format":
            fmt = t[1]
        elif t[0] == "element":
            in_vertex = t[1] == "vertex"
            if in_vertex:
                n_vertex = int(t[2])
            elif int(t[2]) > 0:
                other_elements = True
        elif t[0] == "property" and in_vertex:
            if t[1] == "list":
                raise ValueError("list properties on vertices are not supported")
            props.append((t[2], t[1]))
    return fmt, n_vertex, props, other_elements


def new_header(lines, n):
    out = []
    for l in lines:
        t = l.split()
        if len(t) >= 3 and t[0] == "element" and t[1] == "vertex":
            l = f"element vertex {n}"
        out.append(l)
    return ("\n".join(out) + "\n").encode("ascii")


def thin(src, dst, target, seed=0):
    with open(src, "rb") as f:
        lines = read_header(f)
        fmt, n, props, other = header_info(lines)
        if other:
            raise ValueError("file has faces or other elements (not a point cloud)")
        keep_p = min(1.0, target / n) if n else 1.0
        if fmt == "ascii":
            rng = random.Random(seed)
            kept = []
            for i, line in enumerate(f):
                if i >= n:
                    break
                if keep_p >= 1.0 or rng.random() < keep_p:
                    kept.append(line if line.endswith(b"\n") else line + b"\n")
            with open(dst, "wb") as g:
                g.write(new_header(lines, len(kept)))
                g.writelines(kept)
            return n, len(kept)
        endian = "<" if fmt == "binary_little_endian" else ">"
        dtype = np.dtype([(name, endian + PLY_TYPES[typ]) for name, typ in props])
        data = np.fromfile(f, dtype=dtype, count=n)
    if keep_p < 1.0:
        rng = np.random.default_rng(seed)
        data = data[rng.random(len(data)) < keep_p]
    with open(dst, "wb") as g:
        g.write(new_header(lines, len(data)))
        data.tofile(g)
    return n, len(data)


def main():
    ap = argparse.ArgumentParser(description="Make light preview copies of the dense clouds.")
    ap.add_argument("--points", type=int, default=1_500_000, help="target points per preview")
    ap.add_argument("--runs", default=str(RUNS))
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--force", action="store_true", help="remake previews that already exist")
    a = ap.parse_args()

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for ws in sorted(Path(a.runs).iterdir()):
        m = NAME_RE.match(ws.name)
        if not m:
            continue
        building, overlap, tool = m.groups()
        src = ws / CLOUDS[tool]
        if not src.exists():
            print(f"skip {ws.name}: no dense cloud")
            continue
        dst = out / f"{building.upper()}_{overlap}_{tool.upper()}_dense.ply"
        if dst.exists() and not a.force:
            print(f"skip {dst.name} (exists; use --force to remake)")
            continue
        try:
            n, k = thin(src, dst, a.points)
            print(f"{dst.name}: {n:,} -> {k:,} points")
        except Exception as e:  # noqa: BLE001
            print(f"FAILED {ws.name}: {e}")
    print(f"\nPreviews in {out}")


if __name__ == "__main__":
    sys.exit(main())

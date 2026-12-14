"""
fill_missing_metrics.py - write metrics.json for OpenSfM runs that lack it.

The FrontEndMasking version of run_opensfm.py expects opensfm_stats.py to write
metrics.json; the opensfm_stats.py on that branch does not, so those runs end
with "WARNING: metrics.json was not written by opensfm_stats.py". The numbers
are all in the run's summary.txt, so this script reads them from there (same
parser as adapt_existing_runs.py) and writes metrics.json. Runs that already
have metrics.json are left alone unless --force is given.

Usage:
    python evaluation\\fill_missing_metrics.py --runs <runs folder> [--force]
"""
import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from adapt_existing_runs import parse_opensfm  # noqa: E402

IMG_EXT = {".jpg", ".jpeg", ".png"}


def main():
    ap = argparse.ArgumentParser(description="metrics.json from summary.txt for OpenSfM runs.")
    ap.add_argument("--runs", required=True)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()

    done = 0
    for info_path in sorted(Path(a.runs).rglob("run_info.json")):
        ws = info_path.parent
        info = json.loads(info_path.read_text(encoding="utf-8"))
        if info.get("tool") != "opensfm":
            continue
        if (ws / "metrics.json").exists() and not a.force:
            continue
        summary = ws / "summary.txt"
        if not summary.exists():
            print(f"{ws.name}: no summary.txt - skipped")
            continue
        text = summary.read_text(encoding="utf-8", errors="replace")
        m = parse_opensfm(text)
        if m["n_input"] is None:
            mm = re.search(r"^Registration:\s+\d+\s*/\s*(\d+)", text, re.MULTILINE)
            if mm:
                m["n_input"] = int(mm.group(1))
            elif info.get("images"):
                m["n_input"] = len(info["images"])
            elif (ws / "images").is_dir():
                m["n_input"] = sum(1 for p in (ws / "images").iterdir() if p.suffix.lower() in IMG_EXT)
        if m["registered"] is not None and m["n_input"]:
            m["registration_rate"] = m["registered"] / m["n_input"]
        (ws / "metrics.json").write_text(json.dumps(m, indent=2), encoding="utf-8")
        done += 1
        print(f"{ws.name}: {m['registered']}/{m['n_input']} registered, {m['sparse_points']} sparse, "
              f"reproj {m['reprojection_error_px_mean']} px, {m['dense_points']} dense, {m['total_time_s']} s")
    print(f"Wrote metrics.json for {done} run(s)")


if __name__ == "__main__":
    main()

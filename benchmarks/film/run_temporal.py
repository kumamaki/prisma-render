"""Runner for the 24-frame moving sequence temporal stability benchmark."""

import argparse
from pathlib import Path
import json
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
BIN = ROOT / "build" / "bench-temporal"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="Destination path for temporal_report.json",
    )
    parser.add_argument("--frames", type=int, default=24)
    parser.add_argument("--width", type=int, default=160)
    parser.add_argument("--height", type=int, default=120)
    parser.add_argument("--spp", type=int, default=4)
    args = parser.parse_args()

    if not BIN.is_file():
        print(f"error: {BIN} not built (run make build/bench-temporal)", file=sys.stderr)
        return 1

    args.out.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        str(BIN),
        "--out",
        str(args.out),
        "--frames",
        str(args.frames),
        "--width",
        str(args.width),
        "--height",
        str(args.height),
        "--spp",
        str(args.spp),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        print(proc.stderr or proc.stdout, file=sys.stderr)
        return proc.returncode

    report = json.loads(args.out.read_text(encoding="utf-8"))
    t = report["metrics"]["temporal_atrous"]
    u = report["metrics"]["unfiltered"]
    s = report["metrics"]["spatial_only"]
    ng = report["metrics"]["temporal_no_guards"]
    print(
        f"wrote {args.out}: frames={report['frames']} "
        f"flicker(unf={u['temporal_flicker']:.4f}, spa={s['temporal_flicker']:.4f}, tmp={t['temporal_flicker']:.4f}) "
        f"ghost(tmp={t['ghosting_error']:.4f}, no_guards={ng['ghosting_error']:.4f}) "
        f"psnr={t['psnr_db']:.2f}dB"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

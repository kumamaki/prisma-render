"""Print the quality and time table from archived results."""

import json
import sys
from pathlib import Path

path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).with_name("results.json")
rows = json.loads(path.read_text())
shots = list(dict.fromkeys(r["shot"] for r in rows))
print("| Setting | Samples | " + " | ".join(f"{s} (s · dB)" for s in shots) + " |")
print("| :--- | ---: |" + " ---: |" * len(shots))
for name, spp in dict.fromkeys((r["name"], r["spp"]) for r in rows):
    cells = [
        next(
            (f"{r['seconds']:.2f} · {r['psnr_db']:.1f}" for r in rows
             if (r["shot"], r["name"]) == (shot, name)),
            "",
        )
        for shot in shots
    ]
    print(f"| {name} | {spp} | " + " | ".join(cells) + " |")

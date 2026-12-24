"""Exercise a profile-instrumented worker with small, varied Photoreal frames."""

import sys
import tempfile
from pathlib import Path

from common import SHOTS, session, take

with tempfile.TemporaryDirectory() as tmp:
    s = session(sys.argv[1])
    for shot in SHOTS:
        scene, photo = take(shot, tmp)
        s.update(scene)
        for name, extra in dict(plain={}, blue={"blue_noise": True, "detail": True}).items():
            out = str(Path(tmp) / f"{shot}-{name}.ppm")
            s.action({"render": dict(out=out, width=128, spp=8, photo={**photo, **extra})})
    s.worker.stdin.close()
    s.worker.wait(timeout=60)

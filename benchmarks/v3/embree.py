"""Run build/bench-embree on every Espresso shot."""

import sys
import tempfile

from common import SHOTS, session, take

with tempfile.TemporaryDirectory() as tmp:
    for shot in SHOTS:
        scene, _ = take(shot, tmp)
        s = session(sys.argv[1])
        s.update(scene)
        print(shot, s.request("bench " + " ".join(map(str, s.model.camera))).decode(), flush=True)

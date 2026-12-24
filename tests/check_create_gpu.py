"""Optional WebGPU parity for the two additional procedural textures."""

import argparse
import subprocess
from check_photo_gpu import ROOT, SCENE, Session, compare, settings, tokens


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--allow-software", action="store_true")
    args = p.parse_args()
    with subprocess.Popen(
        [ROOT / "build/studio"], stdin=subprocess.PIPE, stdout=subprocess.PIPE
    ) as proc:
        session = Session(proc)
        session.update(SCENE)
        camera = [*session.model.camera, 0, 0, 0, 90, 0.4, 0.5]
        for pattern in ("weave", "peel"):
            opts = dict(
                marble=True,
                ev=0.5,
                f_stop=8,
                focus_mm=350,
                bounces=5,
                sweep=dict(angle=15, start=150, radius=150),
                textures={"matte": dict(pattern=pattern, plane="xy", scale_mm=7)},
            )
            extra = list(settings(opts, session.model.materials))
            packet = session.request(tokens(["photo-gpu", *camera, *extra]))
            compare(session, packet, camera, extra, args.allow_software)


if __name__ == "__main__":
    main()

"""Export an editable Studio GLB with embedded material textures and external lighting."""

import subprocess
import sys

import export
from cli import CommandParser, ERRORS, ROOT, Session, output, save
from model import read, require
from portable import Bake


def main():
    parser = CommandParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("scene")
    parser.add_argument(
        "--photo",
        required=True,
        metavar="SETTINGS.json",
        help="asset paths resolve from the working directory",
    )
    parser.add_argument("--out", required=True, metavar="FILE.glb")
    parser.add_argument("--time", type=float, default=0, help="pose in seconds")
    parser.add_argument(
        "--tile", type=int, default=10, help="atlas pixels per triangle edge (6-64)"
    )
    args = parser.parse_args()
    require(args.out.endswith(".glb"), "choose .glb")
    require(6 <= args.tile <= 64, "expected tile size in [6, 64]")
    binary = ROOT / "build/studio"
    require(binary.is_file(), "run make build/studio first")
    scene = read(args.scene)
    settings = read(args.photo)
    require(isinstance(settings, dict), "expected photo settings object")
    with subprocess.Popen(
        [binary], stdin=subprocess.PIPE, stdout=subprocess.PIPE
    ) as worker:
        session = Session(worker)
        status = session.update(scene, args.time)
        bake = Bake(session, settings, args.tile)
        body = export.glb(session.model, lambda i: session.request(f"mesh {i}"), bake)
        status.update(save(args.out, body), images=len(bake.images), lighting="external")
        output(ok=True, **status)


if __name__ == "__main__":
    try:
        main()
    except ERRORS as error:
        output(ok=False, error=str(error))
        sys.exit(1)

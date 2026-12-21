"""Verification harness for OpenPBR physical transport (Wave 1: physical-transport).

Checks:
1. Standalone header-only C++20 compilation of openpbr.hpp and openpbr_transport.hpp
   under -std=c++20 -O3 -ffp-contract=off -Wall -Wextra -Wpedantic -pthread.
2. Execution and stdout assertions of build/test-openpbr.
"""

from pathlib import Path
import re
import subprocess

ROOT = Path(__file__).resolve().parents[1]
BIN = ROOT / "build" / "test-openpbr"
HEADERS = [
    "prisma/openpbr.hpp",
    "prisma/openpbr_transport.hpp",
]


def check_standalone_headers() -> None:
    flags = [
        "-std=c++20",
        "-O3",
        "-ffp-contract=off",
        "-Wall",
        "-Wextra",
        "-Wpedantic",
        "-Werror",
        "-pthread",
        "-fsyntax-only",
        "-I" + str(ROOT / "include"),
        "-x",
        "c++",
        "-",
    ]
    for header in HEADERS:
        src = f"#include <{header}>\nint main() {{ return 0; }}\n"
        proc = subprocess.run(["c++", *flags], input=src, text=True, capture_output=True)
        if proc.returncode != 0:
            raise AssertionError(
                f"standalone header compile failed for {header}:\n{proc.stderr}"
            )
    print(f"PASS standalone header-only compile ({len(HEADERS)} headers, -Werror)")


def check_runtime_suite() -> None:
    assert BIN.is_file(), "run make build/test-openpbr first"
    proc = subprocess.run([str(BIN)], text=True, capture_output=True)
    if proc.returncode != 0:
        raise AssertionError(
            f"test-openpbr failed (exit {proc.returncode}):\n{proc.stdout}\n{proc.stderr}"
        )
    out = proc.stdout
    for marker in [
        "PASS white furnace",
        "PASS clearcoat layer independence",
        "PASS Helmholtz reciprocity",
        "PASS thin-film Airy interference",
        "PASS nested dielectrics & Beer-Lambert",
        "PASS SSS backlit slab",
        "PASS HDR unclamped",
        "PASS all OpenPBR physical transport checks",
    ]:
        assert marker in out, f"missing marker '{marker}' in output:\n{out}"

    m = re.search(r"global max_err=([0-9.]+)", out)
    assert m, f"could not parse furnace max_err from:\n{out}"
    err = float(m.group(1))
    assert err < 0.02, f"white furnace error {err} >= 0.02"
    print(out.strip())


def main() -> None:
    check_standalone_headers()
    check_runtime_suite()


if __name__ == "__main__":
    main()

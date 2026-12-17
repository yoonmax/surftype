"""Install the local, editable SurfType command with versions from uv.lock."""

from __future__ import annotations

import argparse
import os
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", action="store_true", help="include the optional PyTorch detector")
    args = parser.parse_args()
    export = ["uv", "export", "--locked", "--no-dev", "--no-emit-project", "--no-hashes", "--no-header"]
    install = ["uv", "tool", "install", "--python", "3.12", "--editable", "."]
    if args.train:
        export.extend(["--extra", "train"])
        install.extend(["--with", "torch"])
    with TemporaryDirectory() as temp:
        constraints = Path(temp) / "versions.txt"
        with constraints.open("wb") as output:
            subprocess.run(export, cwd=ROOT, stdout=output, check=True)
        subprocess.run([*install, "--constraints", str(constraints)], cwd=ROOT, check=True)
    bin_dir = subprocess.check_output(["uv", "tool", "dir", "--bin"], cwd=ROOT, text=True).strip()
    command = Path(bin_dir) / "surftype"
    subprocess.run([str(command), "--help"], stdout=subprocess.DEVNULL, check=True)
    print(f"SurfType installed at {command}.")
    if bin_dir not in os.get_exec_path():
        print("Use the full path or add the uv tool directory to your PATH.")


if __name__ == "__main__":
    main()

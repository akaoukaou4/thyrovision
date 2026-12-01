"""Project check command: format, lint, repository content check, tests.

Run with: python scripts/check.py
Works the same in Windows PowerShell and in GitHub Actions.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import PurePosixPath

# Files that must never be tracked in the public repository.
FORBIDDEN_SUFFIXES = {
    ".png",
    ".jpg",
    ".jpeg",
    ".bmp",
    ".tif",
    ".tiff",
    ".dcm",
    ".pt",
    ".pth",
    ".ckpt",
    ".safetensors",
    ".onnx",
    ".h5",
    ".pem",
    ".key",
}
FORBIDDEN_PREFIXES = ("data/", "outputs/")


def run(label: str, command: list[str]) -> bool:
    print(f"\n== {label} ==", flush=True)
    return subprocess.run(command, check=False).returncode == 0


def check_repository_content() -> bool:
    print("\n== repository content ==", flush=True)
    result = subprocess.run(
        ["git", "ls-files"], capture_output=True, text=True, check=True
    )
    bad = []
    for line in result.stdout.splitlines():
        path = PurePosixPath(line)
        name = path.name.lower()
        if (
            line.startswith(FORBIDDEN_PREFIXES)
            or path.suffix.lower() in FORBIDDEN_SUFFIXES
            or name.startswith(".env")
            or ("manifest" in name and path.suffix.lower() == ".csv")
        ):
            bad.append(line)
    for line in bad:
        print(f"forbidden tracked file: {line}")
    if not bad:
        print("ok")
    return not bad


def main() -> int:
    python = sys.executable
    results = [
        run("ruff format", [python, "-m", "ruff", "format", "--check", "."]),
        run("ruff check", [python, "-m", "ruff", "check", "."]),
        check_repository_content(),
        run("pytest", [python, "-m", "pytest"]),
    ]
    if all(results):
        print("\nAll checks passed.")
        return 0
    print("\nSome checks failed.")
    return 1


if __name__ == "__main__":
    sys.exit(main())

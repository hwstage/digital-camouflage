"""Check publishable files for private artifacts, credentials, and large binaries.

Inside a Git repository, inspect tracked and non-ignored files, including files
force-added from ignored directories. In an unpacked release, skip only known
runtime directories. This is a focused release check, not a general secret scanner.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]
RUNTIME = {
    ".git",
    ".venv",
    ".cache",
    "__pycache__",
    ".pytest_cache",
    ".ruff_cache",
    "output",
    "outputs",
    "tmp",
    "dist",
    "build",
    "third_party",
    "private",
}
BINARY = {
    ".pt",
    ".pth",
    ".ckpt",
    ".safetensors",
    ".onnx",
    ".npy",
    ".npz",
    ".zip",
    ".tar",
    ".gz",
    ".jpg",
    ".jpeg",
    ".png",
    ".mp4",
    ".pdf",
}
PATTERNS = {
    "private key": re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----"),
    "API token": re.compile(r"\bsk-(?:proj-)?[A-Za-z0-9_-]{24,}"),
    "GitHub token": re.compile(r"\b(?:gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{30,})"),
    "personal absolute path": re.compile(
        r"(?:[A-Za-z]:[/\\]Users[/\\][^/\\\s]+|/home/[A-Za-z0-9_-]+/)"
    ),
}


def reviewed_figure(path, root):
    """Allow only the exact PNGs reviewed for the public results report."""
    folder = root / "docs/assets/experiment-results"
    if path.parent != folder or path.suffix.lower() != ".png":
        return False
    try:
        manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
        relative = path.relative_to(root).as_posix()
        records = [r for r in manifest["files"] if r["path"] == relative]
        if len(records) != 1:
            return False
        content = path.read_bytes()
        row = records[0]
        return (
            content.startswith(b"\x89PNG\r\n\x1a\n")
            and len(content) == row["bytes"]
            and hashlib.sha256(content).hexdigest() == row["sha256"]
            and row["kind"] in {"texture", "chart", "synthetic_render", "redacted_photo_figure"}
        )
    except (OSError, ValueError, KeyError, TypeError):
        return False


def candidates(root=ROOT):
    if (root / ".git").exists():
        result = subprocess.run(
            ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"],
            cwd=root,
            check=True,
            capture_output=True,
        )
        return sorted({root / p.decode("utf-8") for p in result.stdout.split(b"\0") if p})
    return sorted(
        path
        for path in root.rglob("*")
        if path.is_file()
        and not any(
            part in RUNTIME or part.endswith(".egg-info") for part in path.relative_to(root).parts
        )
    )


def inspect(path, root=ROOT):
    relative = path.relative_to(root)
    errors = []
    if path.is_symlink():
        return ["symlink"]
    approved_image = reviewed_figure(path, root)
    if (
        any(part in RUNTIME for part in relative.parts)
        or (path.suffix.lower() in BINARY and not approved_image)
        or (
            relative.parts[0] in {"data", "weights"}
            and relative.as_posix() not in {"data/README.md", "weights/README.md"}
        )
    ):
        errors.append("private/generated/binary artifact")
    if path.name.startswith(".env") and path.name != ".env.example":
        errors.append("environment file")
    if path.suffix in {".pem", ".key"} or path.name.startswith(("id_rsa", "id_ed25519")):
        errors.append("credential file")
    if path.stat().st_size > 5 * 1024**2:
        return errors + ["file larger than 5 MiB"]
    if approved_image:
        return errors
    try:
        content = path.read_text(encoding="utf-8-sig")
    except UnicodeDecodeError:
        return errors + ["non-text content"]
    for label, pattern in PATTERNS.items():
        if pattern.search(content):
            errors.append(label)
    return errors


def main():
    files = candidates()
    findings = [(path.relative_to(ROOT).as_posix(), inspect(path)) for path in files]
    findings = [(path, issues) for path, issues in findings if issues]
    for path, issues in findings:
        # Never echo a matched credential or private value.
        print(f"{path}: {', '.join(issues)}")
    if findings:
        raise SystemExit(f"Release check failed: {len(findings)} file(s)")
    print(f"Checked {len(files)} publication files; no release-policy findings.")


if __name__ == "__main__":
    main()

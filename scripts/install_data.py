"""Download selected public inputs; verify and prepare them without starting training."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import shutil
import ssl
import subprocess
import sys
import tarfile
import tempfile
import urllib.request
import zipfile

ROOT = Path(__file__).resolve().parents[1]
TCEGA_COMMIT = "87553e84d21a1ce707d2cd89ffb2a8db32753757"
YOLO_COMMIT = "915bbf294bb74c859f0b41f1c23bc395014ea679"
INRIA_SHA = "b99619542bb686958364b4acdc9b3c9ace8ad49fa5ed21ab8830a367a37debf7"
MOBIMA_SHA = "6ad2f34a593092217ad7070b8fb0ae848669c72fdc3a1a71873c3b08b6b9a6ae"


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def check(path, expected=None, size=None):
    if size is not None and path.stat().st_size != size:
        raise ValueError(f"Unexpected size: {path}")
    digest = sha256(path)
    if expected and digest != expected:
        raise ValueError(f"SHA-256 mismatch; file was not installed: {path}")
    return digest


def download(url, target, expected=None, size=None, limit=12 * 1024**3):
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.exists():
        part = target.with_name(target.name + ".part")
        request = urllib.request.Request(
            url, headers={"User-Agent": "digital-camouflage-distribution/0.1"}
        )
        try:
            import certifi

            context = ssl.create_default_context(cafile=certifi.where())
        except ImportError:
            context = ssl.create_default_context()
        print(f"Download: {url} -> {target}", flush=True)
        with (
            urllib.request.urlopen(request, timeout=120, context=context) as response,
            part.open("wb") as stream,
        ):
            total = 0
            while block := response.read(1024 * 1024):
                total += len(block)
                if total > limit:
                    raise ValueError("Download exceeds size limit")
                stream.write(block)
        check(part, expected, size)
        part.replace(target)
    digest = check(target, expected, size)
    target.with_name(target.name + ".source.json").write_text(
        json.dumps(
            {
                "url": url,
                "bytes": target.stat().st_size,
                "sha256": digest,
                "verification": "pinned project reference hash"
                if expected
                else "locally computed hash; no pinned publisher checksum",
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return target


def safe_relative(name):
    path = PurePosixPath(name)
    if (
        not path.parts
        or path.is_absolute()
        or ".." in path.parts
        or "\\" in name
        or ":" in name
        or any(p.endswith((".", " ")) for p in path.parts)
    ):
        raise ValueError(f"Unsafe archive member: {name}")
    return path


def extract_zip(archive, destination, strip_root=False, source_only=False):
    """Validate all entries first; reject links, collisions and changed existing files."""
    with zipfile.ZipFile(archive) as z:
        if len(z.infolist()) > 100000 or sum(i.file_size for i in z.infolist()) > 12 * 1024**3:
            raise ValueError("Archive exceeds extraction limits")
        entries, seen, roots = [], set(), set()
        for item in z.infolist():
            relative = safe_relative(item.orig_filename)
            if (item.external_attr >> 16) & 0o170000 == 0o120000:
                raise ValueError("Archive symlinks not supported")
            roots.add(relative.parts[0])
            if item.is_dir():
                continue
            if strip_root:
                if len(relative.parts) < 2:
                    raise ValueError("Expected one repository root")
                relative = PurePosixPath(*relative.parts[1:])
            key = relative.as_posix().casefold()
            if key in seen:
                raise ValueError("Duplicate archive path")
            seen.add(key)
            if source_only and not (
                relative.suffix.lower() in {".py", ".yaml", ".yml", ".json", ".txt", ".md", ".cfg"}
                or relative.name.startswith(("LICENSE", "COPYING"))
            ):
                continue
            target = destination.joinpath(*relative.parts)
            if not target.resolve().is_relative_to(destination.resolve()):
                raise ValueError("Archive escapes destination")
            entries.append((item, target))
        if strip_root and len(roots) != 1:
            raise ValueError("Expected one repository root")
        # Validate existing files before writing any missing files.
        for item, target in entries:
            if target.exists():
                with z.open(item) as source:
                    if hashlib.file_digest(source, "sha256").hexdigest() != sha256(target):
                        raise FileExistsError(f"Refusing to overwrite changed source: {target}")
        for item, target in entries:
            if not target.exists():
                target.parent.mkdir(parents=True, exist_ok=True)
                with z.open(item) as source, target.open("xb") as out:
                    shutil.copyfileobj(source, out)


def run(*arguments):
    print("Run:", sys.executable, *map(str, arguments), flush=True)
    subprocess.run([sys.executable, *map(str, arguments)], cwd=ROOT, check=True)


def tcega_source():
    archive = download(
        f"https://codeload.github.com/WhoTHU/Adversarial_Texture/zip/{TCEGA_COMMIT}",
        ROOT / f".cache/downloads/tcega-{TCEGA_COMMIT}.zip",
    )
    destination = ROOT / f"third_party/Adversarial_Texture-{TCEGA_COMMIT}"
    extract_zip(archive, destination, strip_root=True, source_only=True)
    pins = json.loads(
        (ROOT / "src/camouflage/_vendor/tcega/upstream_training_sha256.json").read_text()
    )
    for name, digest in pins.items():
        check(destination / name, digest)
    print(f"Verified {len(pins)} TC-EGA source/label pins.", flush=True)


def prepare_inria(archive=None):
    target = (
        Path(archive).resolve()
        if archive
        else download(
            "ftp://ftp.inrialpes.fr/pub/lear/douze/data/INRIAPerson.tar",
            ROOT / "data/raw/INRIAPerson.tar",
            INRIA_SHA,
            1_016_094_720,
        )
    )
    check(target, INRIA_SHA, 1_016_094_720)
    (ROOT / "data/raw").mkdir(parents=True, exist_ok=True)
    arguments = ["scripts/prepare_inria.py", "--archive", target]
    if (ROOT / "data/raw/INRIAPerson").exists():
        arguments.append("--verify-only")
    run(*arguments)
    run("-m", "camouflage", "prepare-inria")


def prepare_opedd():
    if (
        not (ROOT / "data/processed/inria/manifest.json").exists()
        or not (ROOT / "data/processed/environments/mobima_external/manifest.json").exists()
    ):
        raise FileNotFoundError(
            "Run install_data.py inria and install_data.py mobima before opedd."
        )
    folder = ROOT / "data/raw/OPEDD"
    base = "https://www.dfki.uni-kl.de/~neigel/datasets/OPEDD_OFFSED/"
    download(base + "left.zip", folder / "left.zip", size=3_824_336_812)
    download(base + "devkit_opedd.zip", folder / "devkit_opedd.zip", size=530402)
    extract_zip(folder / "left.zip", folder / "left")
    extract_zip(folder / "devkit_opedd.zip", folder / "devkit")
    run("-m", "camouflage.environment_data", "prepare")
    run("-m", "camouflage.environment_data", "verify")


def prepare_mobima(archive=None):
    folder = ROOT / "data/raw/MobimaWoodlands"
    folder.mkdir(parents=True, exist_ok=True)
    if archive:
        incoming = Path(archive).resolve()
        check(incoming, MOBIMA_SHA, 164_971_520)
        target = folder / "dataset.tar"
        if target.exists():
            check(target, MOBIMA_SHA)
        elif incoming != target.resolve():
            shutil.copy2(incoming, target)
    else:
        target = download(
            "https://www.radar-service.eu/radar-backend/archives/kUBTxhSWqrMzBAYm/versions/1/content",
            folder / "dataset.tar",
            MOBIMA_SHA,
            164_971_520,
        )
    with tarfile.open(target) as tf:
        selected = [m for m in tf.getmembers() if m.name.endswith("/MobimaWoodlands.zip")]
        if len(selected) != 1 or not selected[0].isfile() or selected[0].size > 1024**3:
            raise ValueError("Unexpected Mobima bag structure")
        # Extract only the expected nested ZIP to a fixed, generated temporary name.
        with tempfile.TemporaryDirectory(dir=folder) as staging:
            nested = Path(staging) / "MobimaWoodlands.zip"
            with tf.extractfile(selected[0]) as source, nested.open("wb") as out:
                shutil.copyfileobj(source, out)
            extract_zip(nested, folder / "images")
    run("scripts/prepare_mobima_external.py")


def prepare_advtiles():
    archive = download(
        f"https://codeload.github.com/ultralytics/yolov5/zip/{YOLO_COMMIT}",
        ROOT / f".cache/downloads/yolov5-{YOLO_COMMIT}.zip",
    )
    extract_zip(archive, ROOT / "third_party/yolov5_v7", strip_root=True, source_only=True)
    run("scripts/prepare_advtiles_assets.py")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "component", choices=["penn-fudan", "inria", "tcega", "opedd", "mobima", "advtiles"]
    )
    parser.add_argument("--archive", type=Path, help="Existing verified INRIA or Mobima TAR")
    args = parser.parse_args()
    if args.archive and args.component not in {"inria", "mobima"}:
        parser.error("--archive is supported only for inria/mobima")
    if args.component == "penn-fudan":
        run("-m", "camouflage", "prepare")
    elif args.component == "inria":
        prepare_inria(args.archive)
    elif args.component == "tcega":
        tcega_source()
        run("scripts/prepare_tcega.py")
    elif args.component == "opedd":
        prepare_opedd()
    elif args.component == "mobima":
        prepare_mobima(args.archive)
    else:
        prepare_advtiles()


if __name__ == "__main__":
    main()

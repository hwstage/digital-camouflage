"""Download and verify the three pinned official TC-EGA reproduction assets."""

import ssl
from urllib.request import Request, urlopen

import certifi

from camouflage.config import file_sha256, project_root, save_json
from camouflage.tcega import COMMIT, EXPECTED_ASSETS


def main():
    root = project_root() / "weights/tcega"
    root.mkdir(parents=True, exist_ok=True)
    sources = {
        "yolov2.weights": "https://pjreddie.com/media/files/yolov2.weights",
        **{
            name: f"https://raw.githubusercontent.com/WhoTHU/Adversarial_Texture/{COMMIT}/pretrained/{name}"
            for name in ("EGA.pkl", "TCEGA_z.npy")
        },
    }
    files = {}
    for name, url in sources.items():
        path = root / name
        if not path.exists():
            partial = path.with_suffix(path.suffix + ".part")
            request = Request(url, headers={"User-Agent": "camouflage-research/0.1"})
            context = ssl.create_default_context(cafile=certifi.where())
            with (
                urlopen(request, timeout=60, context=context) as response,
                partial.open("wb") as stream,
            ):
                total = 0
                while chunk := response.read(1024 * 1024):
                    total += len(chunk)
                    if total > 300_000_000:
                        raise ValueError("Asset exceeds download size limit")
                    stream.write(chunk)
            if file_sha256(partial) != EXPECTED_ASSETS[name]:
                raise ValueError(f"Downloaded asset hash mismatch: {partial}")
            partial.rename(path)
        actual = file_sha256(path)
        if actual != EXPECTED_ASSETS[name]:
            raise ValueError(f"Existing asset differs; refusing overwrite: {path}")
        files[name] = {"url": url, "bytes": path.stat().st_size, "sha256": actual}
        print(f"Verified {name}: {path.stat().st_size} bytes", flush=True)
    save_json(
        root / "manifest.json",
        {
            "upstream_commit": COMMIT,
            "files": files,
            "hash_note": "Hashes pinned from official downloads on 2026-11-16; not publisher signatures.",
        },
    )


if __name__ == "__main__":
    main()

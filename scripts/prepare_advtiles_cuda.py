"""Install only NVIDIA redistributable build components inside the workspace."""

from pathlib import Path
import hashlib
import json
import shutil
import tarfile
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
BASE = "https://developer.download.nvidia.com/compute/cuda/redist/"
COMPONENTS = {
    "cuda_nvcc/linux-x86_64/cuda_nvcc-linux-x86_64-12.8.93-archive.tar.xz": "9961b3484b6b71314063709a4f9529654f96782ad39e72bf1e00f070db8210d3",
    "cuda_cudart/linux-x86_64/cuda_cudart-linux-x86_64-12.8.90-archive.tar.xz": "8d566b5fe745c46842dc16945cf36686227536decd2302c372be86da37faca68",
    "cuda_cccl/linux-x86_64/cuda_cccl-linux-x86_64-12.8.90-archive.tar.xz": "0740e9e01e4f15e17c5ab8d68bba4f8ec0eb6b84edccba4ac45112d2d2174e4b",
}


def main():
    cache = ROOT / ".cache/advtiles-build"
    toolkit = cache / "cuda-12.8"
    cache.mkdir(parents=True, exist_ok=True)
    for relative, sha in COMPONENTS.items():
        path = cache / Path(relative).name
        if not path.exists():
            with (
                urllib.request.urlopen(BASE + relative, timeout=120) as response,
                path.with_suffix(".part").open("wb") as stream,
            ):
                shutil.copyfileobj(response, stream)
            path.with_suffix(".part").replace(path)
        assert hashlib.sha256(path.read_bytes()).hexdigest() == sha
        with tarfile.open(path) as archive:
            archive.extractall(cache / "unpacked", filter="data")
        directory = cache / "unpacked" / path.name.removesuffix(".tar.xz")
        shutil.copytree(directory, toolkit, dirs_exist_ok=True, symlinks=True)
    (cache / "source.json").write_text(
        json.dumps({"index": BASE + "redistrib_12.8.1.json", "components": COMPONENTS}, indent=2)
    )
    print(json.dumps({"cuda_home": str(toolkit), "nvcc_exists": (toolkit / "bin/nvcc").is_file()}))


if __name__ == "__main__":
    main()

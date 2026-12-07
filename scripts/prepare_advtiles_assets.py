"""Build fixed UV Gaussians from public AdvCaT meshes and download pinned inputs."""

from pathlib import Path
import hashlib
import json
import math
import urllib.request
import shutil
import zipfile

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation
import torch
import trimesh

ROOT = Path(__file__).resolve().parents[1]


def download(url, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        request = urllib.request.Request(url, headers={"User-Agent": "AdvTiles-research/1.0"})
        with (
            urllib.request.urlopen(request, timeout=120) as response,
            path.with_suffix(".part").open("wb") as stream,
        ):
            while block := response.read(1024 * 1024):
                stream.write(block)
        path.with_suffix(".part").replace(path)
    return {
        "url": url,
        "path": str(path.relative_to(ROOT)),
        "bytes": path.stat().st_size,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }


def build_human():
    asset = ROOT / "data/raw/advcat"
    required = [
        asset / "Archive" / folder / (name + suffix)
        for folder, name in [
            ("Man_join", "man"),
            ("tshirt_join", "tshirt"),
            ("trouser_join", "trouser"),
        ]
        for suffix in [".obj", ".mtl", ".png"]
    ]
    if not all(path.exists() for path in required) or not (asset / "camouflage4.pth").exists():
        archive_path = asset / "CVPR2023_camou_data_checkpoints.zip"
        source = download(
            "https://drive.usercontent.google.com/download?id=1Uddyu5pjFymjX66AA4HnEKk3fA7r8UVT&export=download&confirm=t",
            archive_path,
        )
        if source["sha256"] != "151e66fc96fe11ac81a685517495c0952628ab0b7476c6c261cc3b73049979a4":
            raise ValueError("Public AdvCaT archive hash differs from inspected source")
        with zipfile.ZipFile(archive_path) as archive:
            for member in archive.infolist():
                if member.filename.startswith("__MACOSX/"):
                    continue
                relative = None
                marker = "data/Archive/"
                if marker in member.filename and not member.is_dir():
                    relative = Path("Archive") / member.filename.split(marker, 1)[1]
                elif (
                    member.filename.endswith("/camouflage4.pth")
                    or member.filename == "camouflage4.pth"
                ):
                    relative = Path("camouflage4.pth")
                if relative is not None:
                    target = (asset / relative).resolve()
                    if not target.is_relative_to(asset.resolve()):
                        raise ValueError("Archive path escapes asset directory")
                    target.parent.mkdir(parents=True, exist_ok=True)
                    with archive.open(member) as incoming, target.open("wb") as outgoing:
                        shutil.copyfileobj(incoming, outgoing)
        (asset / "source.json").write_text(
            json.dumps(
                {
                    **source,
                    "source_repo": "https://github.com/WhoTHU/Adversarial_camou",
                    "scope": "public research UV assets; no author code copied",
                },
                indent=2,
            )
        )
    rng = np.random.default_rng(42)
    result = {
        key: []
        for key in ["means", "quats", "scales", "opacity", "colors", "uv", "normals", "part"]
    }
    sources = []
    height_scale = 1.75 / 1.624954
    for part, (name, filename, count) in enumerate(
        [
            ("Man_join", "man", 40000),
            ("tshirt_join", "tshirt", 30000),
            ("trouser_join", "trouser", 40000),
        ]
    ):
        path = asset / "Archive" / name / (filename + ".obj")
        mesh = trimesh.load(path, force="mesh", process=False)
        probabilities = mesh.area_faces / mesh.area
        faces = rng.choice(len(mesh.faces), count, p=probabilities)
        bary = rng.random((count, 2))
        root = np.sqrt(bary[:, :1])
        bary = np.concatenate([1 - root, root * (1 - bary[:, 1:]), root * bary[:, 1:]], 1)
        triangles = mesh.vertices[mesh.faces[faces]]
        means = (triangles * bary[..., None]).sum(1) * height_scale
        uv = (mesh.visual.uv[mesh.faces[faces]] * bary[..., None]).sum(1)
        normal = mesh.face_normals[faces].copy()
        # Consistent orthonormal frame: the third axis is the surface normal.
        tangent = triangles[:, 1] - triangles[:, 0]
        tangent /= np.maximum(np.linalg.norm(tangent, axis=1, keepdims=True), 1e-12)
        bitangent = np.cross(normal, tangent)
        frame = np.stack([tangent, bitangent, normal], -1)
        xyzw = Rotation.from_matrix(frame).as_quat()
        quats = xyzw[:, [3, 0, 1, 2]]
        # Surface-density calibrated covariance; not the unpublished author covariance.
        radius = 1.05 * math.sqrt(mesh.area * height_scale**2 / count)
        scales = np.broadcast_to([radius, radius, radius * 0.12], (count, 3)).copy()
        texture = np.asarray(Image.open(path.with_suffix(".png")).convert("RGB")) / 255.0
        tx = np.rint(np.clip(uv[:, 0], 0, 1) * (texture.shape[1] - 1)).astype(int)
        ty = np.rint((1 - np.clip(uv[:, 1], 0, 1)) * (texture.shape[0] - 1)).astype(int)
        values = dict(
            means=means,
            quats=quats,
            scales=scales,
            opacity=np.full(count, 0.98),
            colors=texture[ty, tx],
            uv=uv,
            normals=normal,
            part=np.full(count, part),
        )
        for key, value in values.items():
            result[key].append(value)
        for suffix in (".obj", ".mtl", ".png"):
            source = path.with_suffix(suffix)
            sources.append(
                {
                    "path": str(source.relative_to(ROOT)),
                    "sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
                }
            )
    payload = {
        key: torch.tensor(
            np.concatenate(value), dtype=torch.long if key == "part" else torch.float32
        )
        for key, value in result.items()
    }
    payload["palette"] = torch.load(
        asset / "camouflage4.pth", map_location="cpu", weights_only=True
    ).float()
    output = ROOT / "data/processed/advtiles"
    output.mkdir(parents=True, exist_ok=True)
    torch.save(payload, output / "human_uv_gaussians.pt")
    (output / "human-source.json").write_text(
        json.dumps(
            {
                "source": sources,
                "count": len(payload["means"]),
                "height_m": 1.75,
                "seed": 42,
                "method": "area-weighted mesh sampling with UV and anisotropic tangent covariance",
                "clothing_scale_note": "author scale=0.3 is relative to unavailable Gaussian asset; mesh-derived absolute scales are calibrated independently",
                "sha256": hashlib.sha256(
                    (output / "human_uv_gaussians.pt").read_bytes()
                ).hexdigest(),
            },
            indent=2,
        )
    )
    return output


def main():
    out = build_human()
    sources = []
    for name in ["kiara_1_dawn", "kloppenheim_06_puresky", "moonless_golf"]:
        request = urllib.request.Request(
            "https://api.polyhaven.com/files/" + name,
            headers={"User-Agent": "AdvTiles-research/1.0"},
        )
        with urllib.request.urlopen(request, timeout=120) as response:
            entry = json.load(response)["hdri"]["1k"]["hdr"]
        sources.append(download(entry["url"], ROOT / "data/raw/advtiles-hdr" / (name + ".hdr")))
    sources.append(
        download(
            "https://github.com/ultralytics/yolov5/releases/download/v7.0/yolov5s.pt",
            ROOT / "weights/yolov5s-v7.pt",
        )
    )
    (out / "downloads.json").write_text(json.dumps(sources, indent=2))
    print(json.dumps({"output": str(out), "sources": sources}), flush=True)


if __name__ == "__main__":
    main()

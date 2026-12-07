import hashlib
import importlib.util
import json
from pathlib import Path


def checker():
    path = Path(__file__).resolve().parents[1] / "scripts/check_release.py"
    spec = importlib.util.spec_from_file_location("release_policy", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_private_paths_and_tokens_are_rejected_without_printing_values(tmp_path):
    module = checker()
    path = tmp_path / "example.py"
    path.write_text('token = "' + "sk-" + "x" * 40 + '"', encoding="utf-8")
    assert "API token" in module.inspect(path, tmp_path)
    path.write_text('root = "' + "/home/" + 'alice/project"', encoding="utf-8")
    assert "personal absolute path" in module.inspect(path, tmp_path)


def test_dataset_and_weights_files_are_rejected(tmp_path):
    module = checker()
    path = tmp_path / "weights" / "model.pt"
    path.parent.mkdir()
    path.write_bytes(b"not-a-model")
    assert "private/generated/binary artifact" in module.inspect(path, tmp_path)
    readme = path.parent / "README.md"
    readme.write_text("Download weights separately.", encoding="utf-8")
    assert module.inspect(readme, tmp_path) == []


def test_only_exact_reviewed_report_figures_are_allowed(tmp_path):
    module = checker()
    folder = tmp_path / "docs/assets/experiment-results"
    folder.mkdir(parents=True)
    path = folder / "reviewed.png"
    content = b"\x89PNG\r\n\x1a\nfixture"
    path.write_bytes(content)
    record = {
        "path": path.relative_to(tmp_path).as_posix(),
        "sha256": hashlib.sha256(content).hexdigest(),
        "bytes": len(content),
        "kind": "redacted_photo_figure",
    }
    manifest = folder / "manifest.json"
    manifest.write_text(json.dumps({"files": [record]}), encoding="utf-8")
    assert module.inspect(path, tmp_path) == []
    unlisted = folder / "private.png"
    unlisted.write_bytes(content)
    assert "private/generated/binary artifact" in module.inspect(unlisted, tmp_path)
    path.write_bytes(content + b"changed")
    assert "private/generated/binary artifact" in module.inspect(path, tmp_path)
    manifest.write_text("{}", encoding="utf-8")
    assert "private/generated/binary artifact" in module.inspect(path, tmp_path)


def test_manifest_cannot_allow_images_outside_report_folder(tmp_path):
    module = checker()
    path = tmp_path / "unreviewed.png"
    path.write_bytes(b"\x89PNG\r\n\x1a\nfixture")
    assert "private/generated/binary artifact" in module.inspect(path, tmp_path)

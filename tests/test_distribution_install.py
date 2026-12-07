import importlib.util
import stat
from pathlib import Path
import zipfile

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("install_data", ROOT / "scripts/install_data.py")
installer = importlib.util.module_from_spec(spec)
spec.loader.exec_module(installer)


@pytest.mark.parametrize("name", ["../escape", "/absolute", "C:/drive", "a\\b", "a/trailing."])
def test_archive_traversal_rejected_before_writing(tmp_path, name):
    path = tmp_path / "bad.zip"
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("good.txt", "good")
        item = zipfile.ZipInfo("placeholder")
        item.filename = name
        z.writestr(item, "bad")
    with pytest.raises(ValueError):
        installer.extract_zip(path, tmp_path / "destination")
    assert not (tmp_path / "destination/good.txt").exists()


def test_source_extract_is_idempotent_and_refuses_overwrite(tmp_path):
    path = tmp_path / "source.zip"
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("repo/mod.py", "x = 1\n")
        z.writestr("repo/model.pt", "excluded binary")
        z.writestr("repo/data/train_labels/a.txt", "label")
    dest = tmp_path / "source"
    installer.extract_zip(path, dest, strip_root=True, source_only=True)
    installer.extract_zip(path, dest, strip_root=True, source_only=True)
    assert not (dest / "model.pt").exists()
    assert (dest / "data/train_labels/a.txt").is_file()
    (dest / "mod.py").write_text("user edit")
    with pytest.raises(FileExistsError):
        installer.extract_zip(path, dest, strip_root=True, source_only=True)
    assert (dest / "mod.py").read_text() == "user edit"


def test_symlinks_and_wrong_hash_rejected(tmp_path):
    path = tmp_path / "link.zip"
    item = zipfile.ZipInfo("link")
    item.create_system = 3
    item.external_attr = (stat.S_IFLNK | 0o777) << 16
    with zipfile.ZipFile(path, "w") as z:
        z.writestr(item, "../outside")
    with pytest.raises(ValueError, match="symlink"):
        installer.extract_zip(path, tmp_path / "out")
    with pytest.raises(ValueError, match="SHA-256"):
        installer.check(path, "0" * 64)

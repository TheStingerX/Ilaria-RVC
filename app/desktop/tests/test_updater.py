"""Exercise the actual desktop updater without network access."""
import hashlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "ilaria"))
import ilaria_updater as updater


class UpdateTests(unittest.TestCase):
    def test_disallowed_paths(self):
        for name in ("runtime/python.exe", "datasets/a.py", "models/a.pth", ".env",
                     "desktop/../runtime/a.py", "desktop/dependencies/a.py",
                     "desktop/pages/con.py", "desktop/pages/test.py:other",
                     "desktop/assets/file.exe", "infer/lib/__pycache__/bad.py",
                     "desktop/assets/../../bad.png", "ilaria/tts_vendor/a.py"):
            with self.subTest(name=name), self.assertRaises(updater.UpdaterError):
                updater._release_names({updater.DESKTOP_PATCH_VERSION: "", name: ""})
        with self.assertRaises(updater.UpdaterError):
            updater._release_names({updater.DESKTOP_PATCH_VERSION: "",
                                    "infer/lib/a.py": "", "infer/lib/A.py": ""})

    def test_one_patch_and_rollback(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            version = root / updater.DESKTOP_PATCH_VERSION
            version.parent.mkdir()
            version.write_text('{"version":"3.0.2"}')
            files = {
                "desktop/pages/page_example.py": b"pass",
                "desktop/assets/example-icon.svg": b"<svg/>",
                "desktop/rvc_backend.py": b"pass",
                "infer/modules/vc/example.py": b"pass",
                "ilaria/ilaria_example.py": b"pass",
                updater.DESKTOP_PATCH_VERSION: b'{"version":"3.0.3"}',
            }
            archive = root / "update.zip"
            with zipfile.ZipFile(archive, "w") as package:
                for name, data in files.items():
                    package.writestr(name, data)
            manifest = {
                "version": "3.0.3", "minimum_version": "3.0.2",
                "files": {k: hashlib.sha256(v).hexdigest() for k, v in files.items()},
                "sha256": hashlib.sha256(archive.read_bytes()).hexdigest(),
                "download_url": "https://huggingface.co/TheStinger/Ilaria_RVC/resolve/main/test.zip",
            }
            with patch.object(updater, "_open", side_effect=[
                io.BytesIO(json.dumps(manifest).encode()),
                updater.build_opener().open(archive.as_uri()),
            ]):
                result = updater.check_update(root)
                self.assertTrue(result["available"])
                list(updater.prepare_update(root, result["manifest"]))
            list(updater.apply_pending(root))
            for name, data in files.items():
                self.assertEqual((root / name).read_bytes(), data)
            list(updater.rollback_latest(root))
            self.assertEqual(updater.read_local_version(root), "3.0.2")
            self.assertFalse((root / "desktop/pages/page_example.py").exists())


if __name__ == "__main__":
    unittest.main()

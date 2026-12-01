"""Host configuration tests; no Docker daemon or root permissions required."""

import importlib.util
import os
from pathlib import Path
import stat
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch


spec = importlib.util.spec_from_file_location(
    "prepare_host", Path(__file__).resolve().parents[1] / "scripts/prepare_host.py",
)
host = importlib.util.module_from_spec(spec)
spec.loader.exec_module(host)


class PrepareHostTests(unittest.TestCase):
    def test_sudo_preparation_uses_original_user_and_preserves_env(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            (root / ".env").write_text("WEBRTC_HOSTS=192.168.1.42\nLOCAL_UID=999\n")
            groups = {"video": 44, "render": 109}
            fake_grp = SimpleNamespace(getgrnam=lambda name: SimpleNamespace(gr_gid=groups[name]))
            with (patch.object(host, "ROOT", root),
                  patch.object(host.sys, "platform", "linux"),
                  patch.object(host.sys, "argv", ["prepare_host.py", "--repair"]),
                  patch.dict(host.sys.modules, {"grp": fake_grp}),
                  patch.dict(host.os.environ, {"SUDO_UID": "1001", "SUDO_GID": "1002"}),
                  patch.object(host.os, "getuid", return_value=0, create=True),
                  patch.object(host.os, "getgid", return_value=0, create=True),
                  patch.object(host.os, "chown", create=True) as chown):
                host.main()
            for relative in host.OUTPUTS:
                self.assertTrue((root / relative).is_dir())
            saved = (root / ".env").read_text()
            for line in ("WEBRTC_HOSTS=192.168.1.42", "LOCAL_UID=1001", "LOCAL_GID=1002",
                         "VIDEO_GID=44", "RENDER_GID=109"):
                self.assertIn(line, saved)
            self.assertTrue(all(call.args[1:] == (1001, 1002) for call in chown.call_args_list))

    def test_user_updates_preserve_network_settings_and_are_idempotent(self):
        original = "# custom network\nRESULT_RECEIVER_HOST=192.168.1.42\nexport LOCAL_UID=123\nLOCAL_GID=456\n"
        values = {"LOCAL_UID": 1001, "LOCAL_GID": 1002, "VIDEO_GID": 44, "RENDER_GID": 109}
        updated = host.update_env(original, values)
        self.assertIn("# custom network\nRESULT_RECEIVER_HOST=192.168.1.42\n", updated)
        self.assertIn("LOCAL_UID=1001\nLOCAL_GID=1002\n", updated)
        self.assertNotIn("export LOCAL_UID", updated)
        self.assertEqual(host.update_env(updated, values), updated)

    def test_repair_updates_nested_outputs_and_grants_owner_write_access(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary).resolve()
            nested = directory / "drone"
            nested.mkdir()
            result = nested / "records.jsonl"
            result.write_text("{}\n")
            result.chmod(stat.S_IRUSR)
            with patch.object(host.os, "chown", create=True) as chown:
                host.prepare_directory(directory, 1001, 1002, repair=True)
            self.assertEqual({call.args[0] for call in chown.call_args_list},
                             {directory, nested, result})
            for call in chown.call_args_list:
                self.assertEqual(call.args[1:], (1001, 1002))
                self.assertFalse(call.kwargs["follow_symlinks"])
            self.assertTrue(result.stat().st_mode & stat.S_IWUSR)
            self.assertEqual(result.read_text(), "{}\n")

    def test_existing_foreign_owner_requires_explicit_repair(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary).resolve()
            foreign_uid = directory.stat().st_uid + 1
            with self.assertRaises(PermissionError):
                host.prepare_directory(directory, foreign_uid, 1002, repair=False)

    @unittest.skipUnless(os.name == "posix", "Unprivileged symlinks require a POSIX host")
    def test_repair_does_not_follow_symlinks(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            outputs = root / "outputs"
            outputs.mkdir()
            outside = root / "outside"
            outside.mkdir()
            target = outside / "untouched.txt"
            target.write_text("original")
            (outputs / "linked_dir").symlink_to(outside, target_is_directory=True)
            (outputs / "linked_file").symlink_to(target)
            with patch.object(host.os, "chown") as chown:
                host.prepare_directory(outputs, 1001, 1002, repair=True)
            self.assertEqual([call.args[0] for call in chown.call_args_list], [outputs])
            with self.assertRaises(ValueError):
                host.prepare_directory(outputs / "linked_dir", 1001, 1002, repair=True)


if __name__ == "__main__":
    unittest.main()

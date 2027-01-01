"""Archive/transport checks without a VM, shell, or real SSH command."""
import ast
from contextlib import redirect_stdout
import hashlib
import io
from pathlib import Path
import shlex
import tarfile
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from tools import install_three_pick as install


class ThreePickInstall(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.source = Path(folder.name)
        for name in install.FILES:
            (self.source / name).write_bytes(b"test\r\n")
        (self.source / "other file").write_bytes(b"must not be copied")

    def test_archive_deterministic_exact_members(self):
        data = install.pack(self.source)
        self.assertEqual(data, install.pack(self.source))
        with tarfile.open(fileobj=io.BytesIO(data), mode="r:") as archive:
            self.assertEqual(tuple(archive.getnames()), install.FILES)
            for member in archive:
                self.assertTrue(member.isfile())
                self.assertEqual(archive.extractfile(member).read(), b"test\n")
                self.assertEqual(member.mode, 0o755 if member.name.endswith(".sh") else 0o644)

    def test_reject_changed_or_missing_source(self):
        before = install._snapshot(self.source)
        with patch.object(install, "_snapshot", side_effect=[before, dict(before, **{"build.sh": b"change"})]):
            with self.assertRaisesRegex(ValueError, "changed"):
                install.pack(self.source)
        (self.source / "session.cpp").unlink()
        with self.assertRaisesRegex(ValueError, "session.cpp"):
            install.pack(self.source)

    def test_dry_run_never_discovers_vm_and_transport_is_pinned(self):
        with patch.object(install, "SOURCE", self.source), redirect_stdout(io.StringIO()), \
                patch.object(install, "guest_address", return_value="management") as guest, \
                patch.object(install, "ssh_command", return_value=["pinned", "operator@management"]) as ssh, \
                patch.object(install.subprocess, "run") as run:
            self.assertEqual(install.main(["--dry-run"]), 0)
            guest.assert_not_called()
            ssh.assert_not_called()
            run.assert_not_called()
            run.return_value.returncode = 7
            self.assertEqual(install.main([]), 7)
            guest.assert_called_once_with()
            ssh.assert_called_once_with("management")
            command, = run.call_args.args
            self.assertEqual(command[:-1], ["pinned", "operator@management"])
            self.assertFalse(run.call_args.kwargs.get("shell"))
            payload = run.call_args.kwargs["input"]
            self.assertEqual(payload, install.pack(self.source))
            remote = shlex.split(command[-1])
            self.assertEqual(remote, ["python3", "-I", "-c", install.GUEST_BUILD,
                                      hashlib.sha256(payload).hexdigest()])
            ast.parse(remote[3], feature_version=(3, 8))

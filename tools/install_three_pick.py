"""Build the three-pick fixture and executable on the pinned Ubuntu guest.

Only the build script is run. No launcher, controller probe or live session.
Use --dry-run to check the source archive locally, without VM discovery or SSH.
"""
import argparse
import hashlib
import io
from pathlib import Path
import shlex
import subprocess
import sys
import tarfile

if __package__:
    from .rizon_vm import ROOT, guest_address, ssh_command
else:
    from rizon_vm import ROOT, guest_address, ssh_command


FILES = ("session.cpp", "build.sh", "launch.sh", "fixture.hpp", "test_guest.py", "test_local_cadence.py")
SOURCE = ROOT / "robot" / "three_pick"


def _snapshot(directory):
    contents = {}
    for name in FILES:
        path = directory / name
        if not path.is_file() or path.is_symlink() or path.resolve().parent != directory.resolve():
            raise ValueError(f"Expected a regular source file: {path}")
        data = path.read_bytes().replace(b"\r\n", b"\n")
        if not data.strip() or b"\x00" in data or len(data) > 2 ** 20:
            raise ValueError(f"Invalid source file: {path}")
        contents[name] = data
    return contents


def pack(directory):
    """Deterministic USTAR, with no ambient file names, paths or metadata."""
    snapshot = _snapshot(directory)
    archive = io.BytesIO()
    with tarfile.open(fileobj=archive, mode="w", format=tarfile.USTAR_FORMAT) as tar:
        for name, data in snapshot.items():
            entry = tarfile.TarInfo(name)
            entry.size = len(data)
            entry.mode = 0o755 if name.endswith(".sh") else 0o644
            tar.addfile(entry, io.BytesIO(data))
    if _snapshot(directory) != snapshot:
        raise ValueError("Three-pick sources changed during packaging. Retry with a stable source tree.")
    return archive.getvalue()


# Trusted, fixed command. SSH stdin carries only the tar bytes. No remote shell
# variables, command options or extraction paths come from the archive.
GUEST_BUILD = r"""
import ctypes, fcntl, hashlib, io, os, pwd, shutil, socket, subprocess, sys, tarfile, tempfile, time
from pathlib import Path

def require(ok, reason):
    if not ok:
        raise SystemExit(reason)

require(socket.gethostname() == "holosync-guest" and
        pwd.getpwuid(os.geteuid()).pw_name == "operator", "Unexpected guest or account")
root = Path("/home/operator/holosync_ws")
require(root.is_dir() and root.resolve() == root, "Unexpected guest workspace")
dest = root / "three_pick"
lock = os.open(root / "rizon-session.lock", os.O_CREAT | os.O_WRONLY | os.O_NOFOLLOW, 0o600)
try:
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
except BlockingIOError:
    raise SystemExit("A Rizon session or installation is active")
require(not dest.is_symlink() and (not dest.exists() or dest.is_dir()), "Unexpected install path")
payload = sys.stdin.buffer.read(6 * 1024 * 1024 + 1)
require(hashlib.sha256(payload).hexdigest() == sys.argv[1], "Archive digest mismatch")
names = ("session.cpp", "build.sh", "launch.sh", "fixture.hpp", "test_guest.py", "test_local_cadence.py")
with tarfile.open(fileobj=io.BytesIO(payload), mode="r:") as tar:
    require(tuple(tar.getnames()) == names, "Unexpected archive members")
    require(all(m.isfile() and 0 < m.size <= 2 ** 20 for m in tar), "Bad source entry")
    files = {name: tar.extractfile(name).read() for name in names}

# On Linux a directory exchange puts the previous release at this unique
# backup path in one atomic operation. Never clean this path after exchange.
prefix = "three_pick.backup-" + time.strftime("%Y%m%dT%H%M%SZ-", time.gmtime())
stage = Path(tempfile.mkdtemp(prefix=prefix, dir=root))
try:
    for name, data in files.items():
        (stage / name).write_bytes(data)
        (stage / name).chmod(0o755 if name.endswith(".sh") else 0o644)
    subprocess.run(["/bin/bash", "build.sh"], cwd=stage, check=True, stdin=subprocess.DEVNULL,
                   env=dict(PATH="/usr/bin:/bin", HOME="/home/operator", LC_ALL="C", PYTHONDONTWRITEBYTECODE="1"))
    require(all((stage / n).read_bytes() == b and not (stage / n).is_symlink()
                for n, b in files.items()), "Source changed while building")
    for name in ("pick", "pick_fixture"):
        path = stage / name
        require(path.is_file() and not path.is_symlink() and path.stat().st_size > 0
                and os.access(path, os.X_OK), "Missing executable: " + name)
except BaseException:
    shutil.rmtree(stage)
    raise
if dest.exists():
    libc = ctypes.CDLL(None, use_errno=True)
    # AT_FDCWD, RENAME_EXCHANGE on Ubuntu 20.04.
    if libc.renameat2(-100, os.fsencode(stage), -100, os.fsencode(dest), 2) != 0:
        raise OSError(ctypes.get_errno(), "Atomic exchange failed. Current installation unchanged.")
    print("Previous installation retained:", stage)
else:
    stage.rename(dest)
print("INSTALLED", dest, "sha256=" + sys.argv[1])
"""


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--dry-run", action="store_true", help="Verify package locally without SSH")
    args = parser.parse_args(argv)
    data = pack(SOURCE)
    digest = hashlib.sha256(data).hexdigest()
    print(f"Three-pick source archive: {len(FILES)} files, {len(data)} bytes, sha256={digest}", flush=True)
    if args.dry_run:
        return 0
    command = "python3 -I -c " + shlex.quote(GUEST_BUILD) + " " + digest
    result = subprocess.run([*ssh_command(guest_address()), command], input=data, timeout=420)
    return result.returncode


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, RuntimeError, ValueError, subprocess.TimeoutExpired) as exc:
        sys.exit(f"Three-pick installation failed: {exc}")

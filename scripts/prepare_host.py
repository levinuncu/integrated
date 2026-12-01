"""Prepare Linux bind mounts and host user IDs; --repair fixes old root-owned outputs."""

import argparse
import os
from pathlib import Path
import re
import stat
import sys
import tempfile


ROOT = Path(__file__).resolve().parents[1]
OUTPUTS = (
    "drone/data/imr_records",
    "drone/data/recordings",
    "base_station/data/imr_records",
    "base_station/data/recordings",
)


def update_env(text: str, values: dict[str, int]) -> str:
    """Update only our user/group settings, preserving other configuration."""
    for key, value in values.items():
        pattern = rf"(?m)^(?:export\s+)?{key}\s*=.*$"
        line = f"{key}={value}"
        if re.search(pattern, text):
            text = re.sub(pattern, line, text)
        else:
            text = text.rstrip("\n") + ("\n" if text else "") + line + "\n"
    return text


def prepare_directory(directory: Path, uid: int, gid: int, repair: bool) -> None:
    # Do not change ownership through a symlink into some unrelated directory.
    if directory.resolve() != directory:
        raise ValueError(f"Output path must not contain symlinks: {directory}")
    directory.mkdir(parents=True, exist_ok=True)

    def walk_error(error: OSError) -> None:
        raise error

    for current, directories, files in os.walk(directory, followlinks=False, onerror=walk_error):
        directories[:] = [name for name in directories if not (Path(current) / name).is_symlink()]
        for entry in [Path(current), *(Path(current) / name for name in files)]:
            if entry.is_symlink():
                continue
            if repair:
                os.chown(entry, uid, gid, follow_symlinks=False)
                mode = stat.S_IMODE(entry.stat().st_mode) | stat.S_IRUSR | stat.S_IWUSR
                if entry.is_dir():
                    mode |= stat.S_IXUSR
                entry.chmod(mode)
            elif entry.stat().st_uid != uid or not os.access(entry, os.W_OK):
                raise PermissionError(f"{entry} needs ownership repair; run this script with sudo and --repair")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repair", action="store_true", help="Repair ownership of existing recordings/results")
    parser.add_argument("--uid", type=int, help="Host owner UID (normally detected automatically)")
    parser.add_argument("--gid", type=int, help="Host owner GID (normally detected automatically)")
    args = parser.parse_args()
    if not sys.platform.startswith("linux"):
        parser.error("Run this script on the Raspberry Pi/Linux Docker host")

    import grp

    uid = args.uid if args.uid is not None else int(os.getenv("SUDO_UID", str(os.getuid())))
    gid = args.gid if args.gid is not None else int(os.getenv("SUDO_GID", str(os.getgid())))
    if uid <= 0 or gid < 0:
        parser.error("Use a non-root host UID; with sudo the original user's IDs are detected")

    for relative in OUTPUTS:
        prepare_directory(ROOT / relative, uid, gid, args.repair)

    values = {"LOCAL_UID": uid, "LOCAL_GID": gid}
    for name in ("video", "render"):
        try:
            values[f"{name.upper()}_GID"] = grp.getgrnam(name).gr_gid
        except KeyError:
            print(f"Group {name!r} is absent; the Compose fallback will be used.")

    path = ROOT / ".env"
    if path.is_symlink():
        raise ValueError("Refusing to replace a symlink at .env")
    existing = path.read_text(encoding="utf-8") if path.exists() else ""
    contents = update_env(existing, values)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=ROOT,
                                         prefix=".env.", delete=False) as output:
            temporary = Path(output.name)
            output.write(contents)
        temporary.chmod(0o600)
        if os.getuid() == 0:
            os.chown(temporary, uid, gid)
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    print(f"Prepared output directories and .env for UID {uid}, GID {gid}.")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError) as error:
        raise SystemExit(str(error)) from error

"""Source intake checks for setup.sh and the atlascc front door. Every check fails closed.

  intake.py filter-capable URL          the server advertises protocol v2 fetch filtering
  intake.py no-blobs DIR                the object store holds no file contents (no blob objects)
  intake.py check NAME DIR              DIR is NAME's pinned, allowlisted, unchanged checkout with no extra paths

An allowlist is pins/source-NAME.txt: a header line "# atlascc allowlist NAME URL COMMIT", then one
"/path" line per tracked path the checkout may contain, with \\ escaping glob characters.
"""
import os
import subprocess
import sys
from pathlib import Path

PINS = Path(__file__).resolve().parent.parent / "pins"
EXCLUDED_PATHS = tuple(f":(exclude,icase)*{term}*" for term in ("ham" "mer", "vl" "si", "tstech" "16c", "tstech" "16i"))


class IntakeError(Exception):
    pass


def git(directory, *args, env=None):
    result = subprocess.run(["git", "-C", str(directory), *args], capture_output=True, env=env)
    if result.returncode:
        raise IntakeError(f"git {args[0]} failed in {directory}")
    return result.stdout


def allowlist(name):
    path = PINS / f"source-{name}.txt"
    lines = path.read_text().splitlines()
    header = lines[0].split()
    if header[:3] != ["#", "atlascc", "allowlist"] or header[3] != name or len(header) != 6:
        raise IntakeError(f"malformed allowlist {path}")
    files = set()
    for line in lines[1:]:
        if not line.startswith("/"):
            raise IntakeError(f"malformed allowlist entry in {path}")
        files.add(line[1:].replace("\\", ""))
    return path, header[4], header[5], files


def filter_capable(url):
    env = dict(os.environ, GIT_TRACE_PACKET="1", GIT_TERMINAL_PROMPT="0")
    result = subprocess.run(["git", "-c", "protocol.version=2", "ls-remote", url, "HEAD"], capture_output=True,
                            text=True, env=env)
    if result.returncode:
        raise IntakeError(f"cannot reach {url}")
    for line in result.stderr.splitlines():
        _, _, packet = line.partition("< ")
        if packet.startswith("fetch=") and "filter" in packet[len("fetch="):].split():
            return
    raise IntakeError(f"{url} does not advertise fetch filtering")


def no_blobs(directory):
    types = git(directory, "cat-file", "--batch-all-objects", "--batch-check=%(objecttype)").decode().split()
    if not types:
        raise IntakeError(f"{directory} holds no objects")
    if "blob" in types:
        raise IntakeError(f"{directory} received file contents despite the filter")


def extra_paths(name, directory, files):
    """Entries on disk that are neither allowlisted nor a parent directory of one. A symbolic link counts as extra
    unless it is itself allowlisted. Only allowlisted directories are opened, so nothing below an unexpected entry
    is read. setup.sh keeps generated state out of the checkouts, so nothing is exempt."""
    parents = {str(Path(f).parent) for f in files} | {"."}
    for f in files:
        parent = Path(f).parent
        while str(parent) != ".":
            parents.add(str(parent))
            parent = parent.parent
    extras, pending = [], ["."]
    while pending:
        current = pending.pop()
        with os.scandir(directory / current) as entries:
            for entry in entries:
                relative = os.path.normpath(os.path.join(current, entry.name))
                if current == "." and entry.name == ".git":
                    continue
                if relative in files:
                    continue
                if relative in parents and entry.is_dir(follow_symlinks=False):
                    pending.append(relative)
                    continue
                extras.append(current)
    return extras


def check(name, directory):
    directory = Path(directory)
    path, _, commit, files = allowlist(name)
    if not (directory / ".git").exists():
        raise IntakeError(f"{name} checkout is missing at {directory}")
    if git(directory, "rev-parse", "HEAD").decode().strip() != commit:
        raise IntakeError(f"{name} is not at {commit}")
    if git(directory, "config", "core.sparseCheckout").decode().strip() != "true":
        raise IntakeError(f"{name} is not a sparse checkout")
    if (directory / ".git" / "info" / "sparse-checkout").read_bytes() != path.read_bytes():
        raise IntakeError(f"{name}'s sparse set is not its allowlist")
    if git(directory, "status", "--porcelain", "--untracked-files=no", "--", *EXCLUDED_PATHS).strip():
        raise IntakeError(f"{name} has tracked changes")
    missing = sum(1 for f in files if not os.path.lexists(directory / f))
    if missing:
        raise IntakeError(f"{name} lacks {missing} allowlisted paths")
    extras = extra_paths(name, directory, files)
    if extras:
        raise IntakeError(f"{name} has {len(extras)} paths outside its allowlist, under {sorted(set(extras))[:3]}")


def main(argv):
    try:
        if argv[:1] == ["filter-capable"] and len(argv) == 2:
            filter_capable(argv[1])
        elif argv[:1] == ["no-blobs"] and len(argv) == 2:
            no_blobs(Path(argv[1]))
        elif argv[:1] == ["check"] and len(argv) == 3:
            check(argv[1], argv[2])
        else:
            raise IntakeError("usage: intake.py filter-capable URL | no-blobs DIR | check NAME DIR")
    except (IntakeError, OSError, IndexError, ValueError) as error:
        print(f"atlascc intake: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

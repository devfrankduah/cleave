"""Checks that the JSON files in data/ are the ones data/SHA256SUMS lists.

    python data/checksums.py            compare, and name any file that differs
    python data/checksums.py --write    write the list again after a change

`shasum -a 256 -c SHA256SUMS`, run in data/, reads the same list.
"""

import hashlib
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
LIST = HERE / "SHA256SUMS"


def checksums():
    """One line per file: its sha256, two spaces and its name."""
    return "".join(f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.name}\n"
                   for path in sorted(HERE.glob("*.json")))


def main(args):
    if args == ["--write"]:
        LIST.write_text(checksums(), encoding="ascii", newline="\n")
        return 0
    if args:
        print(__doc__, file=sys.stderr)
        return 2
    # a line on only one side is a changed, missing or unlisted file
    different = set(checksums().splitlines()) ^ set(LIST.read_text(encoding="ascii").splitlines())
    for name in sorted({line.split("  ")[1] for line in different}):
        print(f"{name} isn't the file SHA256SUMS lists")
    if not different:
        print("every JSON file in data/ matches SHA256SUMS")
    return 1 if different else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

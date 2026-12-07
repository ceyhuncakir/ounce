"""Make the README's relative links absolute, for the copy that goes to PyPI.

    python scripts/absolute_links.py OWNER/REPO REF [README.md]

PyPI shows a package's README as it is, away from the repository, so a link
to `docs/img/demo.gif` or to `LICENSE` leads nowhere there. The release
workflow runs this on its own checkout before it builds anything: images then
point at the raw file and other links at the file's page, both at the tag
being released. The README in the repository itself stays relative.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

TARGET = re.compile(r"\]\(([^)\s]+)\)")


def opens_an_image(text: str, close: int) -> bool:
    """Whether the `]` at `close` ends the label of an image (`![...]`)."""
    depth = 0
    for at in range(close, -1, -1):
        if text[at] == "]":
            depth += 1
        elif text[at] == "[":
            depth -= 1
            if depth == 0:
                return at > 0 and text[at - 1] == "!"
    return False


def absolute(text: str, repository: str, ref: str) -> tuple[str, list[str]]:
    """Return the text with every relative link made absolute, and the links changed."""
    changed: list[str] = []

    def one_line(line: str) -> str:
        def replace(match: re.Match) -> str:
            target = match.group(1)
            if re.match(r"[a-zA-Z][a-zA-Z0-9+.-]*:|#|/", target):
                return match.group(0)  # already absolute, or a place on this page
            kind = "raw" if opens_an_image(line, match.start()) else "blob"
            changed.append(target)
            if kind == "raw":
                return f"](https://raw.githubusercontent.com/{repository}/{ref}/{target})"
            return f"](https://github.com/{repository}/blob/{ref}/{target})"

        return TARGET.sub(replace, line)

    out = []
    in_code = False
    for line in text.split("\n"):
        if line.lstrip().startswith("```"):
            in_code = not in_code
        out.append(line if in_code else one_line(line))
    return "\n".join(out), changed


def main() -> None:
    if len(sys.argv) not in (3, 4):
        sys.exit(__doc__)
    repository, ref = sys.argv[1], sys.argv[2]
    path = Path(sys.argv[3] if len(sys.argv) == 4 else "README.md")
    text, changed = absolute(path.read_text(encoding="utf-8"), repository, ref)
    missing = [target for target in changed if not (path.parent / target.split("#")[0]).exists()]
    if missing:
        sys.exit(f"{path} links to files that do not exist: {', '.join(missing)}")
    with open(path, "w", encoding="utf-8", newline="\n") as file:
        file.write(text)
    print(f"{path}: {len(changed)} links now point at {repository} at {ref}")


if __name__ == "__main__":
    main()

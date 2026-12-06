"""The ``ounce`` command, when installed with the Python package.

The command line itself is compiled Rust; this only hands over to it.
"""

from __future__ import annotations

import signal
import sys


def main() -> None:
    from ._ounce import cli_main

    # Python keeps Ctrl-C for itself and only acts on it between bytecodes,
    # which never come while the native code runs. Hand it back to the
    # system so Ctrl-C stops a `--follow` at once.
    try:
        signal.signal(signal.SIGINT, signal.SIG_DFL)
    except (ValueError, OSError):
        pass
    sys.exit(cli_main(["ounce", *sys.argv[1:]]))


if __name__ == "__main__":
    main()

"""Type information for the compiled part of ounce."""

from os import PathLike
from typing import Optional

__version__: str
STORE_DIR: str

class Error(Exception):
    """Raised when a run cannot be created, found or written."""

class Run:
    @staticmethod
    def start(
        *,
        project: Optional[str] = None,
        name: Optional[str] = None,
        dir: Optional[str | PathLike[str]] = None,
        id: Optional[str] = None,
        resume: Optional[str] = None,
        resume_if_exists: bool = False,
        config: Optional[str] = None,
        tags: list[str] = ...,
        notes: Optional[str] = None,
        command: Optional[list[str]] = None,
        env: Optional[str] = None,
        capture_git: bool = True,
        system_interval: float = 10.0,
        flush_interval: float = 0.5,
    ) -> "Run": ...
    @property
    def id(self) -> str: ...
    @property
    def name(self) -> str: ...
    @property
    def project(self) -> str: ...
    @property
    def dir(self) -> str: ...
    @property
    def store(self) -> str: ...
    @property
    def step(self) -> Optional[int]: ...
    @property
    def active(self) -> bool: ...
    def log(self, data: dict, step: Optional[int] = None) -> int: ...
    def event(self, message: str, level: str = "info", data: Optional[str] = None) -> None: ...
    def log_tensor(
        self,
        name: str,
        kind: str,
        data: bytes,
        dtype: str,
        shape: list[int],
        step: Optional[int] = None,
        bins: int = 64,
    ) -> None: ...
    def log_artifact(
        self,
        path: str | PathLike[str],
        name: Optional[str] = None,
        kind: str = "file",
        aliases: list[str] = ...,
        metadata: Optional[str] = None,
        copy: bool = True,
        step: Optional[int] = None,
    ) -> str: ...
    def set_config(self, config: str) -> None: ...
    def set_summary(self, summary: str) -> None: ...
    def set_tags(self, tags: list[str]) -> None: ...
    def set_notes(self, notes: str) -> None: ...
    def flush(self) -> None: ...
    def finish(self, status: str = "finished", error: Optional[str] = None) -> None: ...
    def detach(self) -> None: ...

def tensor_stats(data: bytes, dtype: str, bins: int = 64) -> str: ...
def cli_main(args: list[str]) -> int: ...

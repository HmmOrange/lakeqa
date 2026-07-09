from __future__ import annotations

import sys
from dataclasses import dataclass, field

try:
    from tqdm import tqdm
except ImportError:  # pragma: no cover - fallback for minimal environments.
    tqdm = None


@dataclass
class ProgressBar:
    label: str
    total: int
    enabled: bool = True
    width: int = 28
    _bar: object | None = field(default=None, init=False, repr=False)
    _status: str = field(default="", init=False, repr=False)

    def __post_init__(self) -> None:
        self.current = 0
        if not self.enabled:
            return
        if tqdm is not None:
            self._bar = tqdm(total=self.total, desc=self.label, unit="item", dynamic_ncols=True)
        else:
            self._render()

    def update(self, step: int = 1) -> None:
        self.current = min(self.total, self.current + step)
        if not self.enabled:
            return
        if self._bar is not None:
            self._bar.update(step)
        else:
            self._render()

    def set_status(self, status: str) -> None:
        self._status = status
        if not self.enabled:
            return
        if self._bar is not None:
            self._bar.set_postfix_str(status, refresh=True)
        else:
            self._render()

    def close(self) -> None:
        if not self.enabled:
            return
        self.current = self.total
        if self._bar is not None:
            self._bar.close()
        else:
            self._render()
            print(file=sys.stderr)

    def _render(self) -> None:
        total = max(self.total, 1)
        ratio = self.current / total
        filled = int(self.width * ratio)
        bar = "#" * filled + "-" * (self.width - filled)
        pct = int(ratio * 100)
        suffix = f" | {self._status}" if self._status else ""
        print(
            f"\r{self.label}: [{bar}] {self.current}/{self.total} {pct:3d}%{suffix}",
            end="",
            file=sys.stderr,
            flush=True,
        )

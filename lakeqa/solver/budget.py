from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

from ..contracts import RunConfig


class BudgetExceeded(RuntimeError):
    pass


@dataclass
class BudgetLedger:
    config: RunConfig
    run_calls: int = 0
    question_calls: int = 0
    question_started: float = field(default_factory=time.monotonic)
    usage: list[dict[str, Any]] = field(default_factory=list)

    def start_question(self) -> None:
        self.question_calls = 0
        self.question_started = time.monotonic()

    def before_call(self) -> None:
        if self.run_calls >= self.config.max_run_calls:
            raise BudgetExceeded("Run model-call limit reached")
        if self.question_calls >= self.config.max_question_calls:
            raise BudgetExceeded("Question model-call limit reached")
        if time.monotonic() - self.question_started >= self.config.max_question_seconds:
            raise BudgetExceeded("Question wall-time limit reached")

    def record(self, operation: str, model: str, usage: dict[str, Any] | None = None) -> None:
        self.run_calls += 1
        self.question_calls += 1
        self.usage.append({"operation": operation, "model": model, "usage": usage or {}})


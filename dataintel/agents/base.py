"""Agent base class and shared run context."""
from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field
from typing import Any, Callable

import pandas as pd

from ..config import Settings
from ..facts import FactRegistry
from ..llm import LLM
from ..profiling import DatasetProfile

EventSink = Callable[[dict[str, Any]], None]


@dataclass
class AgentContext:
    ds_id: str
    name: str
    df: pd.DataFrame
    profile: DatasetProfile
    facts: FactRegistry
    query: Callable[[str], pd.DataFrame]
    settings: Settings
    llm: LLM
    cleaning: list[dict[str, Any]] = field(default_factory=list)
    options: dict[str, Any] = field(default_factory=dict)
    results: dict[str, Any] = field(default_factory=dict)
    background: dict[str, asyncio.Task[Any]] = field(default_factory=dict)
    sink: EventSink | None = None
    llm_ok: bool = False

    def emit(self, agent: str, status: str, message: str = "", **data: Any) -> None:
        if self.sink:
            self.sink({"ts": time.time(), "agent": agent, "status": status, "message": message, **data})


class Agent:
    name: str = "agent"
    title: str = "Agent"
    description: str = ""
    depends_on: tuple[str, ...] = ()
    uses_gpu: bool = False
    uses_llm: bool = False

    async def run(self, ctx: AgentContext) -> dict[str, Any]:  # pragma: no cover - interface
        raise NotImplementedError

    @staticmethod
    async def offload(fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
        """Run CPU/GPU-bound work in a thread so independent agents overlap."""
        return await asyncio.to_thread(fn, *args, **kwargs)

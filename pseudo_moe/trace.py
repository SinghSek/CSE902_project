"""Per-query trace: what every stage received and produced, plus timing and tokens.

Written as JSON to Settings.trace_dir so runs can be compared and evaluated later.
"""
from __future__ import annotations

import json
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any


# One query's record: config, per-stage inputs/outputs, LLM usage
@dataclass
class Trace:
    query: str
    config: dict = field(default_factory=dict)
    stages: dict[str, dict] = field(default_factory=dict)
    llm_usage: dict = field(default_factory=dict)
    started: str = field(default_factory=lambda: datetime.now().isoformat(timespec="seconds"))

    # Time a stage and store whatever the block puts in rec
    @contextmanager
    def stage(self, name: str):
        rec: dict[str, Any] = {}
        t0 = time.perf_counter()
        try:
            yield rec
        finally:
            rec["seconds"] = round(time.perf_counter() - t0, 3)
            self.stages[name] = rec

    # Write as results/<name>/trace_<timestamp>.json
    def save(self, out_dir: Path) -> Path:
        out_dir.mkdir(parents=True, exist_ok=True)
        path = out_dir / f"trace_{datetime.now():%Y%m%d_%H%M%S}.json"
        data = {"query": self.query, "started": self.started, "config": self.config,
                "stages": self.stages, "llm_usage": self.llm_usage}
        path.write_text(json.dumps(data, indent=2, ensure_ascii=False, default=str))
        return path

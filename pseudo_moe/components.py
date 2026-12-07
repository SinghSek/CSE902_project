"""The component reference table (Component_table/3gpp_quickref.csv).

Columns: component, category, description. Categories are the "topic column" from
the whiteboard: Network entity, Interface, Protocol, Procedure.
"""
from __future__ import annotations

import csv
import difflib
import re
from dataclasses import dataclass
from pathlib import Path


# One table row
@dataclass(frozen=True)
class Component:
    name: str
    category: str
    description: str

    def as_line(self) -> str:
        return f"{self.name} | {self.category} | {self.description}"


def _norm(s: str) -> str:
    """Case-, space- and dash-insensitive key: 'gNB CU-CP' == 'gnb-cu-cp'."""
    return re.sub(r"[\s\-_/]+", "", s).lower()


# The full table, with name lookup
class ComponentTable:
    def __init__(self, components: list[Component]):
        self.components = components
        # Index by normalised name; first row wins on duplicates
        self._by_norm: dict[str, Component] = {}
        for c in components:
            self._by_norm.setdefault(_norm(c.name), c)

    # Read the CSV, skipping rows without a name
    @classmethod
    def load(cls, path: str | Path) -> "ComponentTable":
        with open(path, newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        return cls([Component(r["component"].strip(), r["category"].strip(), r["description"].strip())
                    for r in rows if r.get("component")])

    def __len__(self) -> int:
        return len(self.components)

    @property
    def categories(self) -> list[str]:
        return sorted({c.category for c in self.components})

    def in_category(self, category: str) -> list[Component]:
        return [c for c in self.components if c.category.lower() == category.lower()]

    def render(self, components: list[Component] | None = None) -> str:
        """Table text for prompts. Order is fixed so the prompt prefix stays cacheable."""
        rows = components if components is not None else self.components
        return "component | category | description\n" + "\n".join(c.as_line() for c in rows)

    def resolve(self, name: str, cutoff: float = 0.85) -> Component | None:
        """Map an LLM-produced name onto a table row (exact, normalised, then fuzzy)."""
        # Exact/normalised match first
        key = _norm(name)
        if key in self._by_norm:
            return self._by_norm[key]
        # Then fuzzy match
        match = difflib.get_close_matches(key, list(self._by_norm), n=1, cutoff=cutoff)
        return self._by_norm[match[0]] if match else None

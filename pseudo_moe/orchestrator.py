"""Stage 1: identify the system components a query involves.

Two modes, matching the two whiteboards:
  single  - one LLM call over the full table (fine-grained board; default).
  two_hop - pick categories ("topic column") first, then components inside them
            (coarse board). The table only has 4 categories, so this mainly
            matters if the table grows; kept as an ablation.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Literal

from pydantic import BaseModel, Field

from .components import Component, ComponentTable
from .llm import LLM

# Confidence levels the LLM may give
Confidence = Literal["high", "medium", "low"]


# --- LLM output schemas ------------------------------------------------------

class ComponentPick(BaseModel):
    component: str = Field(description="Exact name from the table, or a short name if not in the table")
    in_table: bool = Field(description="True if the name is copied from the table")
    reason: str = Field(description="One sentence: why this component is needed to answer the query")
    confidence: Confidence
    description: str = Field(description="Only for components NOT in the table: a one-line description; else empty")


class ComponentSelection(BaseModel):
    components: list[ComponentPick]


class CategorySelection(BaseModel):
    categories: list[str]
    reason: str


# --- Result type -------------------------------------------------------------

# A chosen component, resolved against the table
@dataclass
class IdentifiedComponent:
    name: str
    category: str
    description: str
    reason: str
    confidence: str
    in_table: bool

    def to_dict(self) -> dict:
        return asdict(self)


# Sort key: high confidence first
_RANK = {"high": 0, "medium": 1, "low": 2}

# Prompt for the component pick (table goes in system, so it is cached)
SELECT_SYSTEM = """You are the orchestrator of a 3GPP (5G) question-answering system.
For each question you choose the system components whose specifications must be
consulted to answer it fully. Each chosen component becomes a dedicated expert that
reads spec passages about that component only.

Rules:
- Always include every component the question names or directly asks about. If it
  asks "which interface/protocol/procedure ...", include the one that answers it.
- Choose the smallest set that covers the question; at most {max_components}.
  Include components the question does not name but that a 3GPP engineer would
  know take part (e.g. AUSF and UDM for a question about 5G authentication).
- Copy names exactly from the table below. Only if something essential is
  missing from the table, add it with in_table=false and a one-line description.
- Rank by importance, most important first.

Component table:
{table}"""

# Prompt for the two_hop category pick
CATEGORY_SYSTEM = """You are the orchestrator of a 3GPP (5G) question-answering system.
Components are grouped into these categories:
{categories}

Choose every category that may contain components needed to answer the question.
Copy category names exactly."""


# LLM picks -> table rows, ranked, deduplicated, capped
def _to_identified(picks: list[ComponentPick], table: ComponentTable, max_components: int
                   ) -> list[IdentifiedComponent]:
    out: list[IdentifiedComponent] = []
    seen: set[str] = set()
    picks = sorted(picks, key=lambda p: _RANK.get(p.confidence, 3))  # stable: keeps LLM order within a level
    for p in picks:
        # Resolve to a table row, else keep as out-of-table
        row: Component | None = table.resolve(p.component)
        if row is not None:
            item = IdentifiedComponent(row.name, row.category, row.description, p.reason, p.confidence, True)
        else:
            item = IdentifiedComponent(p.component.strip(), "Out of table",
                                       p.description.strip() or p.reason, p.reason, p.confidence, False)
        # Drop duplicates
        if item.name.lower() in seen:
            continue
        seen.add(item.name.lower())
        out.append(item)
    return out[:max_components]


def identify_components(query: str, table: ComponentTable, llm: LLM, *, max_components: int = 8,
                        mode: Literal["single", "two_hop"] = "single") -> list[IdentifiedComponent]:
    # two_hop: narrow the table to the chosen categories (all rows if none match)
    rows = table.components
    if mode == "two_hop":
        counts = "\n".join(f"- {c} ({len(table.in_category(c))} components)" for c in table.categories)
        cats = llm.structured(system=CATEGORY_SYSTEM.format(categories=counts),
                              user=f"Question: {query}", schema=CategorySelection,
                              stage="orchestrator.categories", max_tokens=2000)
        wanted = {c.lower() for c in cats.categories}
        rows = [c for c in table.components if c.category.lower() in wanted] or table.components
    elif mode != "single":
        raise ValueError(f"unknown mode {mode!r}")

    # Pick components from the (possibly narrowed) table
    system = SELECT_SYSTEM.format(max_components=max_components, table=table.render(rows))
    sel = llm.structured(system=system, user=f"Question: {query}", schema=ComponentSelection,
                         stage="orchestrator.components", max_tokens=4000)
    return _to_identified(sel.components, table, max_components)

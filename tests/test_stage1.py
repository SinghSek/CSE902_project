"""Offline tests: component table + Stage 1 orchestrator with a fake LLM."""
from pseudo_moe.components import ComponentTable
from pseudo_moe.config import Settings
from pseudo_moe.llm import FakeLLM
from pseudo_moe.orchestrator import CategorySelection, ComponentSelection, identify_components

# The real component table
TABLE = ComponentTable.load(Settings().component_table)


def test_table_loads_all_categories():
    assert len(TABLE) == 331
    assert len(TABLE.categories) == 4


def test_resolve_is_case_and_dash_insensitive():
    assert TABLE.resolve("amf").name == "AMF"
    assert TABLE.resolve("gnb cu cp").name == "gNB-CU-CP"
    assert TABLE.resolve("definitely not a 3gpp thing") is None


# One LLM component pick
def _pick(name, conf="high", in_table=True, desc=""):
    return {"component": name, "in_table": in_table, "reason": "r", "confidence": conf, "description": desc}


def test_single_mode_resolves_dedupes_ranks_and_caps():
    # LLM returns a duplicate, an out-of-table name and mixed confidence
    def responder(stage, system, user, schema):
        assert stage == "orchestrator.components"
        assert "AUSF" in system and "Question: auth?" in user
        return ComponentSelection.model_validate({"components": [
            _pick("udm", "medium"), _pick("AUSF"), _pick("Ausf"),          # dup after resolve
            _pick("Quantum Router", "low", in_table=False, desc="made up"),
            _pick("SEAF"),
        ]})

    # Expect: resolved, deduplicated, high confidence first, capped at 3
    out = identify_components("auth?", TABLE, FakeLLM(responder), max_components=3)
    assert [c.name for c in out] == ["AUSF", "SEAF", "UDM"]
    assert all(c.in_table for c in out)


def test_out_of_table_component_is_kept_and_flagged():
    llm = FakeLLM(lambda *a: {"components": [_pick("Quantum Router", in_table=False, desc="made up")]})
    [c] = identify_components("q", TABLE, llm)
    assert not c.in_table and c.category == "Out of table" and c.description == "made up"


def test_two_hop_restricts_table_to_chosen_categories():
    # Pick 'Interface' first; then only interfaces may appear in the table
    def responder(stage, system, user, schema):
        if schema is CategorySelection:
            return {"categories": ["Interface"], "reason": "r"}
        assert "N2 |" in system and "AMF |" not in system   # only interfaces shown
        return {"components": [_pick("N2")]}

    llm = FakeLLM(responder)
    out = identify_components("q", TABLE, llm, mode="two_hop")
    assert [c.name for c in out] == ["N2"]
    assert [p["stage"] for p in llm.prompts] == ["orchestrator.categories", "orchestrator.components"]

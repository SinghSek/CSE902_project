"""Study parameters: required for evaluation, applied to Settings, guarded on resume. Offline."""
import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from pseudo_moe.config import Settings, add_study_args, apply_study_args, parse_release

# run_eval lives in eval/, not a package
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "eval"))

# Every study flag, set
FULL = ["--db", "d", "--components", "c.csv", "--backend", "ollama", "--model", "m", "--think", "off",
        "--num-ctx", "1000", "--effort", "medium", "--mode", "two_hop", "--max-components", "3",
        "--broad-k", "50", "--chunks-per-expert", "4", "--prefilter-k", "8", "--release", "18"]


# Parser with only the study flags
def parser(required):
    ap = argparse.ArgumentParser()
    add_study_args(ap, required=required)
    return ap


def test_required_flags_cannot_be_omitted():
    with pytest.raises(SystemExit):
        parser(True).parse_args(FULL[:-2])          # --release missing


def test_all_flags_reach_settings():
    s = apply_study_args(Settings(), parser(True).parse_args(FULL))
    assert (s.ollama_model, s.ollama_think, s.ollama_num_ctx, s.mode, s.max_components, s.broad_k,
            s.chunks_per_expert, s.release_filter) == ("m", False, 1000, "two_hop", 3, 50, 4, [18])


def test_optional_flags_keep_settings_defaults():
    s = apply_study_args(Settings(), parser(False).parse_args([]))
    d = Settings()
    assert (s.max_components, s.broad_k, s.mode, s.release_filter) == (d.max_components, d.broad_k, d.mode, None)


def test_release_all_means_no_filter():
    assert parse_release("all") == [] and parse_release("17,18") == [17, 18]
    s = Settings(release_filter=[18])
    apply_study_args(s, parser(True).parse_args(FULL[:-1] + ["all"]))
    assert s.release_filter is None


def test_resume_with_other_parameters_is_refused(tmp_path):
    from run_eval import STUDY_KEYS, check_study
    args = parser(True).parse_args(FULL)
    for k, v in {"name": "t", "n_mcq": 2, "n_open": 1, "seed": 902}.items():
        setattr(args, k, v)
    s = apply_study_args(Settings(), args)
    # First run writes study.json; same parameters pass; changed parameters exit
    check_study(tmp_path, s, args)
    assert set(json.loads((tmp_path / "study.json").read_text())) == set(STUDY_KEYS)
    check_study(tmp_path, s, args)                   # same parameters: fine
    args.broad_k = 60
    with pytest.raises(SystemExit):
        check_study(tmp_path, apply_study_args(Settings(), args), args)


def test_prefilter_k_reaches_settings():
    assert apply_study_args(Settings(), parser(True).parse_args(FULL)).prefilter_k == 8


def test_study_recorded_before_prefilter_k_resumes_at_legacy_value(tmp_path):
    from run_eval import STUDY_KEYS, check_study
    args = parser(True).parse_args(FULL[:-4] + ["--prefilter-k", "10", "--release", "18"])
    for k, v in {"name": "t", "n_mcq": 2, "n_open": 1, "seed": 902}.items():
        setattr(args, k, v)
    s = apply_study_args(Settings(), args)
    old = {k: getattr(args, k) for k in STUDY_KEYS if k != "prefilter_k"} | {"release": [18]}
    (tmp_path / "study.json").write_text(json.dumps(old))
    check_study(tmp_path, s, args)                     # 10 = the value before it was a parameter
    args.prefilter_k = 20
    with pytest.raises(SystemExit):
        check_study(tmp_path, apply_study_args(Settings(), args), args)

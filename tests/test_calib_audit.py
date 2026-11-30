"""ENG-635 (QA ENG-636): unit tests for tools/calib_audit.py (MoE EXL3 calibration domain
coverage, affinity-weighted Hessian rank starvation guard, and multi-domain eval readiness)."""

from __future__ import annotations

import json
import os
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from tools import calib_audit as ca  # noqa: E402


def test_prose_heavy_calib_with_small_mae_fails_all_three_gates():
    """Reproduces the exact calibration/eval profile behind ENG-635: low code share, zero
    tool-calling rows, -mae 0.01 with experts below K=1536, and prose-only held-out KL."""
    report = {
        "job_file": {"rows": 350, "tokens": 557079},
        "by_category": {
            "ultrachat": {"rows": 80},
            "oasst_en": {"rows": 15},
            "oasst_other": {"rows": 10},
            "dolly": {"rows": 15},
            "reason_kingnish": {"rows": 60},
            "reason_glaive": {"rows": 40},
            "bundled_turn": {"rows": 80},
            "bundled_raw": {"rows": 30},
            "random": {"rows": 20},
        },
    }
    router_hist = {
        "new|1": {"scaled_min": 1045.8, "under_1536": 2, "never_in_sample": 0},
        "new|2": {"scaled_min": 754.3, "under_1536": 1, "never_in_sample": 0},
    }
    res = ca.audit_calibration(
        report, router_hist, mae_eps=0.01, expert_dim=1536, eval_domains=["prose"],
    )
    assert res["ok"] is False
    codes = {f["code"] for f in res["findings"] if f["severity"] == "error"}
    assert "low_code_share" in codes, res
    assert "low_tool_call_share" in codes, res
    assert "mae_rank_starved" in codes, res
    assert "missing_eval_domains" in codes, res
    assert res["domain_shares"]["code"] < 0.10
    assert res["domain_shares"]["tool_call"] == 0.0
    assert set(res["missing_eval_domains"]) == {"code", "thinking", "tool_call"}


def test_balanced_calib_without_mae_and_full_eval_domains_passes():
    report = {
        "domains": {
            "prose": 120,
            "code": 100,
            "tool_call": 80,
            "thinking": 100,
        },
    }
    router_hist = {
        "layer1": {"scaled_min": 3200.0, "under_1536": 0, "never_in_sample": 0},
        "layer2": {"scaled_min": 2950.0, "under_1536": 0, "never_in_sample": 0},
    }
    res = ca.audit_calibration(
        report, router_hist, mae_eps=None, expert_dim=1536,
        eval_domains=["prose", "code", "thinking", "tool_call"],
    )
    assert res["ok"] is True and res["findings"] == [], res


def test_starved_router_warns_only_without_mae_but_errors_with_small_mae():
    router_hist = {"layer6": {"scaled_min": 980.0, "under_1536": 4, "never_in_sample": 0}}
    no_mae = ca.audit_calibration(None, router_hist, mae_eps=None, expert_dim=1536)
    assert no_mae["ok"] is True
    assert [f["code"] for f in no_mae["findings"]] == ["sparse_router_coverage"]

    small_mae = ca.audit_calibration(None, router_hist, mae_eps=0.01, expert_dim=1536)
    assert small_mae["ok"] is False
    assert [f["code"] for f in small_mae["findings"]] == ["mae_rank_starved"]

    safe_mae = ca.audit_calibration(None, router_hist, mae_eps=0.25, expert_dim=1536)
    assert safe_mae["ok"] is True


def test_cli_exit_codes_for_fail_and_pass():
    with tempfile.TemporaryDirectory(prefix="calib-audit-") as d:
        rep_bad = os.path.join(d, "bad.json")
        rep_ok = os.path.join(d, "ok.json")
        hist = os.path.join(d, "hist.json")
        json.dump({"domains": {"prose": 300, "code": 20, "tool_call": 0, "thinking": 30}}, open(rep_bad, "w"))
        json.dump({"domains": {"prose": 120, "code": 100, "tool_call": 80, "thinking": 100}}, open(rep_ok, "w"))
        json.dump({"l1": {"scaled_min": 900.0, "under_1536": 2, "never_in_sample": 0}}, open(hist, "w"))

        assert ca.main(["--report", rep_bad, "--router-hist", hist, "--mae-eps", "0.01",
                        "--eval-domains", "prose"]) == 1
        assert ca.main(["--report", rep_ok, "--router-hist", hist,
                        "--eval-domains", "prose,code,thinking,tool_call"]) == 0


if __name__ == "__main__":
    from scriptmode import run
    run(globals())

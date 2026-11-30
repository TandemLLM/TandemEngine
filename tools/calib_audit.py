#!/usr/bin/env python3
"""MoE EXL3 calibration mix, per-expert Hessian rank, and multi-domain eval readiness audit.

Checks a conversion's calibration report, per-layer router histogram, and held-out eval domains
before spending GPU hours on a full quantization pass:

  1. Domain coverage: code, tool-calling, and thinking/reasoning rows must each meet minimum
     shares of the calibration corpus so niche MoE experts are not starved.
  2. Affinity-weighted Hessian guard (-mae / --moe_affinity_eps): when per-expert Hessians are
     enabled with a small `eps`, experts receiving fewer routed tokens than their linear input
     dimension `K` become rank-deficient and overfit to in-distribution prose.
  3. Held-out eval coverage: requires multi-domain KL evaluation (prose, code, thinking,
     tool_call) rather than no-think prose alone.

Standard library only.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass

DEFAULT_MIN_SHARES = {
    "code": 0.15,
    "tool_call": 0.10,
    "thinking": 0.20,
}
REQUIRED_EVAL_DOMAINS = ("prose", "code", "thinking", "tool_call")

# Known category keywords -> canonical domain bucket for flexible calibration reports
_DOMAIN_KEYS = {
    "code": ("code", "coding", "prog", "github", "python", "typescript", "javascript"),
    "tool_call": ("tool", "function_call", "agent", "mcp", "opencode"),
    "thinking": ("reason", "think", "cot", "math_think"),
    "prose": ("chat", "conv", "ultrachat", "oasst", "dolly", "wiki", "web", "prose"),
}


@dataclass(frozen=True)
class Finding:
    severity: str   # "error" | "warn"
    code: str
    message: str

    def as_dict(self) -> dict:
        return {"severity": self.severity, "code": self.code, "message": self.message}


def classify_domains(report: dict) -> dict[str, float]:
    """Extract fractional row shares per canonical domain from a calibration report.

    Accepts either an explicit `domain_shares` mapping ({domain: float}), explicit `domains`
    row counts ({domain: int}), or a `by_category` dict ({name: {"rows": int, ...}}) with
    optional `bundled_breakdown` ({domain: int}).
    """
    if isinstance(report.get("domain_shares"), dict):
        return {k: float(v) for k, v in report["domain_shares"].items()}
    total_rows = int(report.get("job_file", {}).get("rows") or report.get("rows") or 0)
    if isinstance(report.get("domains"), dict):
        doms = report["domains"]
        denom = total_rows or sum(int(v) for v in doms.values()) or 1
        return {k: round(int(v) / denom, 4) for k, v in doms.items()}

    by_cat = report.get("by_category") or {}
    if not isinstance(by_cat, dict) or not by_cat:
        return {}
    counts: dict[str, float] = {k: 0.0 for k in _DOMAIN_KEYS}
    cat_total = 0
    for name, info in by_cat.items():
        rows = int(info.get("rows", 0)) if isinstance(info, dict) else int(info or 0)
        cat_total += rows
        low = name.lower()
        matched = False
        for dom, kws in _DOMAIN_KEYS.items():
            if any(kw in low for kw in kws):
                counts[dom] += rows
                matched = True
                break
        if not matched and low == "bundled_turn":
            # Bundled mix is documented as 20/80 code when no explicit breakdown is provided
            bd = report.get("bundled_breakdown")
            if isinstance(bd, dict):
                for dom, val in bd.items():
                    if dom in counts:
                        counts[dom] += float(val)
            else:
                counts["code"] += rows * 0.25
                counts["prose"] += rows * 0.75
    denom = max(total_rows, cat_total, 1)
    return {k: round(v / denom, 4) for k, v in counts.items()}


def audit_calibration(
    report: dict | None = None,
    router_hist: dict | None = None,
    *,
    mae_eps: float | None = None,
    expert_dim: int = 1536,
    eval_domains: list[str] | tuple[str, ...] | None = None,
    min_shares: dict[str, float] | None = None,
    min_safe_eps: float = 0.1,
) -> dict:
    """Audit calibration coverage, MoE affinity Hessian rank, and eval domain coverage."""
    findings: list[Finding] = []
    thresholds = dict(DEFAULT_MIN_SHARES, **(min_shares or {}))
    shares = classify_domains(report) if report is not None else {}

    # 1. Domain coverage checks
    if report is not None:
        for dom, floor in thresholds.items():
            got = float(shares.get(dom, 0.0))
            if got < floor:
                findings.append(Finding(
                    severity="error",
                    code=f"low_{dom}_share",
                    message=(f"Calibration {dom} share is {got:.1%}, below required {floor:.1%}; "
                             f"specialized MoE experts for {dom} will be under-calibrated."),
                ))

    # 2. Affinity-weighted Hessian rank & overfitting check
    starved_layers: list[dict] = []
    if router_hist:
        for layer_key, stats in sorted(router_hist.items()):
            if not isinstance(stats, dict):
                continue
            smin = stats.get("scaled_min")
            under_k = int(stats.get("under_1536", 0) or 0)
            never = int(stats.get("never_in_sample", 0) or 0)
            if (smin is not None and float(smin) < expert_dim) or under_k > 0 or never > 0:
                starved_layers.append({
                    "layer": layer_key,
                    "scaled_min": smin,
                    "under_expert_dim": under_k,
                    "never_in_sample": never,
                })

    if mae_eps is not None and mae_eps > 0:
        if mae_eps < min_safe_eps and starved_layers:
            findings.append(Finding(
                severity="error",
                code="mae_rank_starved",
                message=(f"moe_affinity_eps={mae_eps} (< {min_safe_eps}) with {len(starved_layers)} "
                         f"layer(s) having experts below input dim K={expert_dim} "
                         f"(min={min(x['scaled_min'] for x in starved_layers if x['scaled_min'] is not None):.0f} tokens); "
                         f"per-expert Hessians will be rank-starved and overfit to dominant domains."),
            ))
        elif mae_eps < min_safe_eps:
            findings.append(Finding(
                severity="warn",
                code="mae_low_eps",
                message=(f"moe_affinity_eps={mae_eps} is below {min_safe_eps}; verify router "
                         f"histogram has >= {expert_dim} tokens per expert or disable -mae."),
            ))
    elif starved_layers:
        findings.append(Finding(
            severity="warn",
            code="sparse_router_coverage",
            message=(f"{len(starved_layers)} layer(s) have experts with < {expert_dim} routed "
                     f"calibration tokens; safe only with shared unweighted Hessians (no -mae)."),
        ))

    # 3. Held-out multi-domain KL evaluation coverage
    missing_eval: list[str] = []
    if eval_domains is not None:
        have = {d.strip().lower() for d in eval_domains if d and d.strip()}
        missing_eval = [d for d in REQUIRED_EVAL_DOMAINS if d not in have]
        if missing_eval:
            findings.append(Finding(
                severity="error",
                code="missing_eval_domains",
                message=(f"Held-out KL evaluation is missing required domain(s): "
                         f"{', '.join(missing_eval)} (have: {', '.join(sorted(have)) or 'none'})."),
            ))

    errors = [f for f in findings if f.severity == "error"]
    return {
        "ok": len(errors) == 0,
        "domain_shares": shares,
        "starved_layers": len(starved_layers),
        "missing_eval_domains": missing_eval,
        "findings": [f.as_dict() for f in findings],
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Audit MoE EXL3 calibration mix and Hessian rank")
    ap.add_argument("--report", help="Path to calib-report.json")
    ap.add_argument("--router-hist", help="Path to router-hist-summary.json")
    ap.add_argument("--mae-eps", type=float, default=None, help="Planned --moe_affinity_eps value")
    ap.add_argument("--expert-dim", type=int, default=1536, help="Expert linear input dimension K")
    ap.add_argument("--eval-domains", default=None,
                    help="Comma-separated held-out KL eval domains (e.g. prose,code,thinking,tool_call)")
    args = ap.parse_args(argv)

    rep = json.load(open(args.report, encoding="utf-8")) if args.report else None
    hist = json.load(open(args.router_hist, encoding="utf-8")) if args.router_hist else None
    edoms = args.eval_domains.split(",") if args.eval_domains is not None else None

    res = audit_calibration(rep, hist, mae_eps=args.mae_eps, expert_dim=args.expert_dim,
                            eval_domains=edoms)
    print(json.dumps(res, indent=2))
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())

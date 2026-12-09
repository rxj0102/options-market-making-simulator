"""The multi-seed study switches off exactly one thing per variant and pairs results by seed."""

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import multi_seed_study as ms  # noqa: E402


def test_variants_change_only_their_setting():
    base = ms.variant("Default", 3)
    assert ms.variant("No informed flow", 3).order_flow.informed_probability == 0.0
    assert ms.variant("No toxicity widening", 3).quoting.toxicity_widen_coeff == 0.0
    free = ms.variant("No delta hedging, no delta limit", 3)
    assert free.hedging.max_steps_between_hedges is None
    assert free.risk_limits.max_net_delta_shares > 1e17
    assert free.quoting == base.quoting and free.order_flow == base.order_flow
    assert all(ms.variant(v, 3).seed == 3 for v in ms.VARIANTS)


def test_paired_difference_uses_the_reference_variant():
    rows = []
    for v in ms.VARIANTS:
        for seed in (1, 2, 3):
            pnl = {"Default": 100, "No toxicity widening": 50,
                   "No toxicity widening, no informed flow": 40}.get(v, 100) + seed
            rows.append({"variant": v, "seed": seed, "total_pnl": pnl, "cumulative_spread_capture": pnl,
                         "cumulative_hedging_cost": 0.0, "residual_risk_pnl": 0.0, "fills": 1,
                         "hedges": 0, "breaches": 0, "halted": False, "max_abs_delta": 0.0})
    m = ms.summarise(pd.DataFrame(rows))["variants"]
    assert m["No toxicity widening"]["diff_mean"] == -50
    assert m["No toxicity widening, no informed flow"]["diff_mean"] == -10

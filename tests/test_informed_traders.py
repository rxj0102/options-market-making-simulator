"""Moving implied volatility, informed traders and quoting in volatility points."""

import dataclasses as dc

import numpy as np
import pandas as pd
import pytest

from mm_sim.market_data import build_vol_regime, minutes_to_years, simulate_gbm_path, simulate_implied_vol_path
from mm_sim.order_flow import InformedTraderConfig, Side, informed_side
from mm_sim.quoting_engine import Quote, QuotingConfig
from mm_sim.simulation import MarketMakingSimulation, SimulationConfig

DT = minutes_to_years(1)


def quote(bid: float, ask: float) -> Quote:
    mid = (bid + ask) / 2
    return Quote(theo=mid, mid=mid, bid=bid, ask=ask, half_spread=(ask - bid) / 2, skew=0.0)


def test_informed_trader_acts_only_when_the_quote_is_beaten():
    q = quote(1.0, 1.2)
    assert informed_side(1.25, q) is Side.BUY
    assert informed_side(0.95, q) is Side.SELL
    assert informed_side(1.1, q) is None
    assert informed_side(1.2, q) is None


def test_implied_vol_path_is_flat_when_vol_of_vol_is_zero():
    path = simulate_gbm_path(100, 0, 0.2, 50, DT, seed=1)
    iv = simulate_implied_vol_path(path, np.full(50, 0.2), 0.2, 0.0, -0.7, DT, seed=1)
    assert (iv == 0.2).all() and len(iv) == 51


def test_implied_vol_path_has_the_requested_volatility_and_correlation():
    n = 200_000
    vol = np.full(n, 0.2)
    path = simulate_gbm_path(100, 0, vol, n, DT, seed=3)
    iv = simulate_implied_vol_path(path, vol, 0.2, 0.8, -0.7, DT, seed=3)
    r, v = np.diff(np.log(path)), np.diff(np.log(iv))
    assert v.std() / np.sqrt(DT) == pytest.approx(0.8, rel=0.01)
    assert np.corrcoef(r, v)[0, 1] == pytest.approx(-0.7, abs=0.01)


def test_width_in_vols_replaces_the_adaptive_widening():
    base = SimulationConfig(seed=5)
    cfg = dc.replace(base, quoting=QuotingConfig(width_vols=0.5, min_half_spread=0.01))
    t = MarketMakingSimulation(cfg).run().ticks
    regime = build_vol_regime(cfg.session_minutes, cfg.base_vol)
    assert len(regime) == len(t)
    # An at-the-money 30 day option on a 100 dollar stock has a vega near 0.114 per point.
    assert t["atm_half_spread"].iloc[0] == pytest.approx(0.5 * 0.114, abs=0.002)
    assert (t["atm_half_spread"] >= 0.01).all()


def test_informed_fills_gain_what_the_trader_knew():
    cfg = dc.replace(SimulationConfig(seed=11), implied_vol_of_vol=0.8,
                     quoting=QuotingConfig(width_vols=0.1, min_half_spread=0.01, inventory_skew_coeff=0.0),
                     informed_traders=InformedTraderConfig(share=1.0, knows="vol"))
    r = MarketMakingSimulation(cfg).run()
    f = r.fills
    assert len(f) and f["informed"].all()
    iv = r.ticks["implied_vol"].to_numpy()
    ahead = np.minimum(f["step"] + 30, len(iv) - 1)
    rises = iv[ahead] > iv[f["step"]]
    inside = f["step"] + 30 < len(iv)
    bought = f["customer_side"] == "buy"
    assert (rises[inside] == bought[inside]).all()


def test_zero_share_leaves_the_session_unchanged():
    a = MarketMakingSimulation(SimulationConfig(seed=4)).run()
    b = MarketMakingSimulation(dc.replace(SimulationConfig(seed=4),
                                          informed_traders=InformedTraderConfig(share=0.0, knows="vol"))).run()
    pd.testing.assert_frame_equal(a.ticks, b.ticks)


def test_config_rejects_bad_values():
    with pytest.raises(ValueError):
        InformedTraderConfig(knows="everything")
    with pytest.raises(ValueError):
        InformedTraderConfig(share=1.5)

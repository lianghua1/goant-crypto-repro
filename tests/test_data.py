from pathlib import Path
import numpy as np
import pandas as pd
from goant_crypto.config import Config
from goant_crypto.data import build_features, load_panel
from goant_crypto.genome import Engine, Genome


def _synthetic_config(tmp_path: Path) -> tuple[Config, int, np.ndarray]:
    bars = tmp_path / "bars"
    depth = tmp_path / "depth"
    bars.mkdir(parents=True)
    depth.mkdir()
    base = 1_704_067_200_000  # 2024-01-01 00:00 UTC
    # 50 days gives a 40-day scored interval plus the causal expression prelude.
    n = 50 * 24 * 4
    seq = np.arange(n, dtype=np.float64)
    op = 100.0 + seq * 0.001
    frame = pd.DataFrame({
        "timestamp": base + seq.astype(np.int64) * 900_000,
        "open": op,
        "high": op * 1.001,
        "low": op * 0.999,
        "close": op * 1.0002,
        "volume": np.full(n, 100.0),
        "quote_volume": np.full(n, 10_000.0),
    })
    frame.to_parquet(bars / "BINANCE_BTCUSDT_15m.parquet", index=False)
    cfg = Config(root=tmp_path, bars_dir=bars, bookdepth_dir=depth,
                 output_dir=tmp_path / "out", symbols=("BTC",), include_l2=False,
                 minimum_cross_section=1, development_fraction=0.8)
    return cfg, base, op


def test_taker_long_short_ratio_is_log_centered_at_neutral_one():
    ratios = np.array([0.5, 1.0, 2.0])
    frame = pd.DataFrame({"taker_vol_ratio": ratios})
    values = build_features(frame, include_l2=False, include_perp=True)["taker_imbalance"].to_numpy()
    assert np.allclose(values, [-np.log(2), 0.0, np.log(2)])


def test_pv_feature_builder_does_not_expose_l2_terminals():
    index = pd.RangeIndex(40)
    frame = pd.DataFrame({
        "open": np.linspace(100, 104, 40), "high": np.linspace(101, 105, 40),
        "low": np.linspace(99, 103, 40), "close": np.linspace(100, 104, 40),
        "quote_volume": np.full(40, 1000.0), "bid_total": np.full(40, 10.0),
        "ask_total": np.full(40, 8.0),
    }, index=index)
    pv = build_features(frame, include_l2=False, include_perp=False)
    l2 = build_features(frame, include_l2=True, include_perp=False)
    full = build_features(frame, include_l2=True, include_perp=True)
    assert set(pv) == {"ret_1", "ret_4", "ret_16", "range_pct", "body_pct", "vol_z_16"}
    assert "oi_chg_4" not in pv and "funding_rate" not in pv
    assert "depth_imbalance" not in pv and "depth_log" not in pv
    assert "oi_chg_4" not in l2 and "funding_rate" not in l2
    assert "taker_imbalance" in full and "depth_imbalance" in full
    assert np.isfinite(l2["depth_imbalance"].iloc[0])
    assert np.isfinite(l2["depth_log"].iloc[0])


def test_panel_keeps_causal_warmup_but_scores_only_requested_period(tmp_path):
    cfg, base, op = _synthetic_config(tmp_path)
    panel = load_panel(cfg, last_days=40)
    assert "depth_imbalance" not in panel.features
    assert "depth_log" not in panel.features
    assert panel.manifest["hours"] == int(panel.dev.sum() + panel.oos.sum()
                                                  + panel.manifest["purged_or_unscored_hours"])
    assert panel.manifest["warmup_panel_hours"] > 95
    assert panel.manifest["first_utc"] >= panel.manifest["requested_evaluation_start_utc"]
    assert panel.manifest["engine_first_utc"] < panel.manifest["first_utc"]
    assert not np.any(panel.dev & panel.oos)
    assert panel.dev.sum() >= 300 and panel.oos.sum() >= 100

    first_dev = int(np.flatnonzero(panel.dev)[0])
    # A 96-hour expression is already warm at the first scored observation.
    expr = Genome("mean", (Genome("feature", parameter="ret_1"),), 96)
    signal = Engine(panel.features).run(expr)
    assert np.isfinite(signal[first_dev, 0])

    bar_start_ms = int(panel.timestamps[first_dev] - 900_000)
    source_index = (bar_start_ms - base) // 900_000
    expected = op[source_index + 6] / op[source_index + 2] - 1
    assert np.isclose(panel.returns[first_dev, 0], expected)
    assert panel.manifest["latency_minutes"] == 15
    assert panel.manifest["holding_minutes"] == 60
    assert np.all(panel.timestamps[panel.dev] + 4_500_000 < panel.manifest["oos_start_ms"])


def test_negative_last_days_rejected(tmp_path):
    cfg, _, _ = _synthetic_config(tmp_path)
    try:
        load_panel(cfg, last_days=0)
    except ValueError as exc:
        assert "positive" in str(exc)
    else:
        raise AssertionError("last_days=0 must fail rather than silently use all history")

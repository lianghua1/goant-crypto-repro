from __future__ import annotations
from dataclasses import dataclass, replace
from pathlib import Path
import tomllib

@dataclass(frozen=True)
class Config:
    root: Path
    bars_dir: Path
    bookdepth_dir: Path
    output_dir: Path
    symbols: tuple[str, ...]
    include_l2: bool = True
    include_perp_features: bool = False
    timeframe: str = "15m"
    bar_minutes: int = 15
    rebalance_minutes: int = 60
    forward_horizon_hours: int = 1
    minimum_cross_section: int = 8
    development_fraction: float = 0.8
    budget: int = 500
    seeds: tuple[int, ...] = (101, 102, 103, 104, 105)
    max_depth: int = 5
    niche_radius: float = 0.65
    connector_k: int = 4
    calibration_genomes: int = 500
    calibration_seed: int = 731
    null_genomes: int = 500
    q_null_quantile: float = 0.95
    redundancy_threshold: float = 0.70
    portfolio_notional_usd: float = 10_000.0
    taker_fee_bps_per_side: float = 4.0
    base_half_spread_bps: float = 1.5
    impact_scale_bps: float = 20.0
    minimum_quote_volume_usd: float = 1_000.0
    funding_method: str = "settlement_event"
    funding_interval_hours: int = 8

    @classmethod
    def from_toml(cls, path: str | Path) -> "Config":
        with Path(path).open("rb") as f:
            raw = tomllib.load(f)
        d, s, x, o = (raw[k] for k in ("data", "search", "execution", "output"))
        root = Path(d["root"])
        def under_root(value: str) -> Path:
            p = Path(value)
            return p if p.is_absolute() else root / p
        return cls(
            root=root, bars_dir=under_root(d["bars_dir"]), bookdepth_dir=under_root(d["bookdepth_dir"]),
            output_dir=Path(o["directory"]), symbols=tuple(d["symbols"]),
            include_l2=bool(d.get("include_l2", True)),
            include_perp_features=bool(d.get("include_perp_features", False)),
            timeframe=d.get("timeframe", "15m"),
            bar_minutes=int(d.get("bar_minutes", 15)), rebalance_minutes=int(d.get("rebalance_minutes", 60)),
            forward_horizon_hours=int(d.get("forward_horizon_hours", 1)),
            minimum_cross_section=int(d.get("minimum_cross_section", 8)),
            development_fraction=float(d.get("development_fraction", 0.8)),
            budget=int(s.get("budget", 500)), seeds=tuple(int(v) for v in s.get("seeds", [101,102,103,104,105])),
            max_depth=int(s.get("max_depth", 5)), niche_radius=float(s.get("niche_radius", 0.65)),
            connector_k=int(s.get("connector_k", 4)),
            calibration_genomes=int(s.get("calibration_genomes", 500)),
            calibration_seed=int(s.get("calibration_seed", 731)), null_genomes=int(s.get("null_genomes", 500)),
            q_null_quantile=float(s.get("q_null_quantile", 0.95)),
            redundancy_threshold=float(s.get("redundancy_threshold", 0.70)),
            portfolio_notional_usd=float(x.get("portfolio_notional_usd", 10_000)),
            taker_fee_bps_per_side=float(x.get("taker_fee_bps_per_side", 4)),
            base_half_spread_bps=float(x.get("base_half_spread_bps", 1.5)),
            impact_scale_bps=float(x.get("impact_scale_bps", 20)),
            minimum_quote_volume_usd=float(x.get("minimum_quote_volume_usd", 1_000)),
            funding_method=str(x.get("funding_method", "settlement_event")),
            funding_interval_hours=int(x.get("funding_interval_hours", 8)),
        )

    def with_overrides(self, **values: object) -> "Config":
        return replace(self, **values)

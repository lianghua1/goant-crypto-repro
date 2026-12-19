from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from .config import Config

PV_FEATURES = ("ret_1", "ret_4", "ret_16", "range_pct", "body_pct", "vol_z_16")
PERP_FEATURES = ("oi_chg_4", "oi_chg_16", "funding_rate", "liq_imbalance", "taker_imbalance",
                 "ls_accounts", "ls_positions")
L2_FEATURES = ("depth_imbalance", "depth_log")
FEATURES = PV_FEATURES + PERP_FEATURES + L2_FEATURES

@dataclass
class Panel:
    timestamps: np.ndarray
    symbols: tuple[str, ...]
    features: dict[str, np.ndarray]
    returns: np.ndarray
    quote_volume: np.ndarray
    funding: np.ndarray
    valid: np.ndarray
    dev: np.ndarray
    oos: np.ndarray
    manifest: dict

    def slice(self, mask: np.ndarray) -> "Panel":
        return Panel(self.timestamps[mask], self.symbols,
                     {k:v[mask] for k,v in self.features.items()}, self.returns[mask],
                     self.quote_volume[mask], self.funding[mask], self.valid[mask],
                     self.dev[mask], self.oos[mask], self.manifest)


def build_features(f: pd.DataFrame, include_l2: bool, include_perp: bool=False) -> dict[str, pd.Series]:
    def field(name: str) -> pd.Series:
        return f.get(name, pd.Series(np.nan, index=f.index)).astype(float)
    c, o, v = field("close"), field("open"), field("quote_volume")
    logv = np.log1p(v.clip(lower=0))
    oi = field("open_interest")
    ll, ls = field("liq_long_usd"), field("liq_short_usd")
    bid, ask = field("bid_total"), field("ask_total")
    out = {
        "ret_1": np.log(c / c.shift(1)), "ret_4": np.log(c / c.shift(4)),
        "ret_16": np.log(c / c.shift(16)),
        "range_pct": (field("high") - field("low")) / c,
        "body_pct": (c - o) / o,
        "vol_z_16": (logv-logv.rolling(16,min_periods=16).mean()) / logv.rolling(16,min_periods=16).std(ddof=0).replace(0,np.nan),
    }
    # Derivatives/order-flow terminals are a separate crypto extension, not part
    # of the paper's price-volume-only category.
    if include_perp:
        out.update({
            "oi_chg_4": oi.pct_change(4,fill_method=None),
            "oi_chg_16": oi.pct_change(16,fill_method=None),
            "funding_rate": field("funding_rate").ffill(limit=32),
            # Missing auxiliary observations remain missing, never silently zero.
            "liq_imbalance": (ls-ll)/(ls+ll+1),
            # Binance's taker long/short volume ratio is neutral at 1.0.
            "taker_imbalance": np.log(field("taker_vol_ratio").where(field("taker_vol_ratio")>0)),
            "ls_accounts": np.log(field("global_account_ls_ratio").where(field("global_account_ls_ratio")>0)),
            "ls_positions": np.log(field("top_position_ls_ratio").where(field("top_position_ls_ratio")>0)),
        })
    # PV-only searches must not even have L2 terminals in their grammar.
    if include_l2:
        out["depth_imbalance"] = (bid-ask)/(bid+ask).replace(0,np.nan)
        out["depth_log"] = np.log1p((bid+ask).where((bid+ask)>0))
    return out


def _funding_for_holding_windows(
    times: np.ndarray,
    funding_rate: np.ndarray,
    enter_indices: np.ndarray,
    exit_indices: np.ndarray,
    interval_hours: int,
    next_funding_time: np.ndarray | None = None,
) -> tuple[np.ndarray, dict[str, int | str]]:
    """Replay funding only when a holding window crosses a settlement event.

    ``funding_rate`` in the adapted bars is a quoted rate stream, not an hourly
    carry return.  The event-grid value at the settlement timestamp is therefore
    used once, rather than divided by eight and charged every hour.  When the
    source exposes ``next_funding_time``, its observed event timestamps are used
    in the covered segment; otherwise the configured UTC grid is the fallback.
    """
    if interval_hours <= 0:
        raise ValueError("funding_interval_hours must be positive")
    if len(times) == 0:
        return np.empty(0, dtype=float), {"event_count": 0, "missing_event_count": 0, "schedule": "empty"}

    times = np.asarray(times, dtype=np.int64)
    rates = np.asarray(funding_rate, dtype=float)
    if rates.shape != times.shape:
        raise ValueError("funding_rate must align with the complete time grid")

    interval_ms = int(interval_hours) * 3_600_000
    grid_events = (times % interval_ms) == 0
    event_mask = grid_events.copy()
    schedule = "utc_grid"

    if next_funding_time is not None:
        nft = np.asarray(next_funding_time, dtype=float)
        if nft.shape != times.shape:
            raise ValueError("next_funding_time must align with the complete time grid")
        known = np.isfinite(nft)
        if known.any():
            observed = np.unique(nft[known].astype(np.int64))
            observed = observed[(observed >= times[0]) & (observed <= times[-1])]
            if len(observed):
                positions = np.searchsorted(times, observed)
                in_range = positions < len(times)
                exact = np.zeros(len(positions), dtype=bool)
                exact[in_range] = times[positions[in_range]] == observed[in_range]
                positions = positions[exact]
                event_mask = np.zeros(len(times), dtype=bool)
                event_mask[positions] = True
                # The schedule column is often absent in older files.  Keep the
                # configured grid before its first observed timestamp so the
                # historical segment does not silently lose all funding events.
                if len(positions):
                    known_start = int(times[known][0])
                    event_mask |= grid_events & (times < known_start)
                    schedule = "next_funding_time_then_utc_grid"

    event_rates = np.where(event_mask, rates, 0.0)
    missing_events = event_mask & ~np.isfinite(rates)
    cumulative = np.concatenate(([0.0], np.cumsum(event_rates)))
    missing_cumulative = np.concatenate(([0], np.cumsum(missing_events.astype(np.int64))))
    # Entry at the settlement timestamp is not charged that event.
    left = np.asarray(enter_indices, dtype=np.int64) + 1
    right = np.asarray(exit_indices, dtype=np.int64) + 1
    carry = cumulative[right] - cumulative[left]
    missing = (missing_cumulative[right] - missing_cumulative[left]) > 0
    carry[missing] = np.nan
    return carry, {
        "event_count": int(event_mask.sum()),
        "missing_event_count": int(missing_events.sum()),
        "schedule": schedule,
    }


def load_panel(config: Config, *, last_days: int | None = None) -> Panel:
    if (config.timeframe,config.bar_minutes,config.rebalance_minutes,config.forward_horizon_hours)!=("15m",15,60,1):
        raise ValueError("Supported timing: native 15m bars, hourly decisions and non-overlapping 1h labels.")
    if not 0.5 < config.development_fraction < 0.95:
        raise ValueError("development_fraction must be between .5 and .95")
    raw, sources = {}, []
    for sym in config.symbols:
        path=config.bars_dir/f"BINANCE_{sym}USDT_15m.parquet"
        if not path.is_file(): raise FileNotFoundError(path)
        stat_before=path.stat()
        f=pd.read_parquet(path).drop_duplicates("timestamp",keep="last").sort_values("timestamp")
        required=["timestamp","open","high","low","close","volume","quote_volume"]
        if not set(required).issubset(f): raise ValueError(f"Missing OHLCV columns in {path}")
        f=f.set_index("timestamp"); f.index=f.index.astype(np.int64)
        invalid_bar_timing_rows=0
        if "bar_start" in f and "bar_end" in f:
            valid_timing=((f.bar_end-f.bar_start)==900_000)
            valid_timing &= (f.index.to_numpy()==f.bar_start.to_numpy(dtype=np.int64))
            valid_timing &= (f.index.to_numpy()%900_000==0)
            invalid_bar_timing_rows=int((~valid_timing).sum())
            f=f.loc[valid_timing]
        elif np.any(f.index.to_numpy()%900_000):
            raise ValueError(f"15m timestamps are off the UTC quarter-hour grid in {path}")
        f=f[(f.open>0)&(f.close>0)&(f.high>=f.low)&(f.volume>=0)]
        source={"symbol":sym,"path":str(path),"size":stat_before.st_size,
                "mtime_ns":stat_before.st_mtime_ns,"rows":len(f),
                "invalid_bar_timing_rows_removed":invalid_bar_timing_rows}
        if config.include_l2:
            dp=config.bookdepth_dir/f"{sym}USDT-bookdepth-5m.parquet"
            if not dp.is_file(): raise FileNotFoundError(dp)
            depth_stat=dp.stat()
            d=pd.read_parquet(dp,columns=["timestamp","bid_total","ask_total","n"])
            d=d.drop_duplicates("timestamp",keep="last").set_index("timestamp").sort_index()
            d.loc[(d.n<=0)|((d.bid_total+d.ask_total)<=0),["bid_total","ask_total"]]=np.nan
            # Snapshot t+10m belongs to the same 15m bar and is observed by its close.
            for name in ["bid_total","ask_total"]:
                f[name]=d[name].reindex(f.index+600_000).to_numpy()
            if dp.stat().st_mtime_ns != depth_stat.st_mtime_ns:
                raise RuntimeError(f"Depth input changed during read; retry once sync finishes: {dp}")
            source["depth_path"]=str(dp)
            source["depth_size"]=depth_stat.st_size
            source["depth_rows"]=len(d)
            source["depth_nonmissing"]=int(f.bid_total.notna().sum())
            source["depth_mtime_ns"]=depth_stat.st_mtime_ns
        if path.stat().st_mtime_ns != stat_before.st_mtime_ns:
            raise RuntimeError(f"Input changed during read; retry once sync finishes: {path}")
        raw[sym]=f
        source["first_ms"],source["last_ms"]=int(f.index.min()),int(f.index.max())
        sources.append(source)
    # An explicit complete time grid prevents row-based shifts from skipping missing bars.
    first=min(f.index.min() for f in raw.values())
    last=max(f.index.max() for f in raw.values())
    evaluation_start = None
    if last_days is not None:
        if last_days <= 0:
            raise ValueError("last_days must be a positive integer")
        evaluation_start=last-int(last_days)*86_400_000
        # The expression engine has hourly rolling operators up to 96 samples.
        # Load a causal prelude for 96-hour expression windows, then exclude it from scores.
        first=max(first,evaluation_start-108*3_600_000)
    times=np.arange(int(first),int(last)+1,900_000,dtype=np.int64)
    indices=np.flatnonzero((times%3_600_000)==2_700_000)
    indices=indices[(indices>=32)&(indices+6<len(times))]
    feature_names=tuple(k for k in FEATURES
        if (config.include_l2 or k not in L2_FEATURES)
        and (config.include_perp_features or k not in PERP_FEATURES))
    fields={k:[] for k in feature_names}
    rets,vols,funds,valids=[],[],[],[]
    funding_audits=[]
    for sym in config.symbols:
        f=raw[sym].reindex(times)
        built=build_features(f,config.include_l2,config.include_perp_features)
        for key in feature_names:
            fields[key].append(built[key].to_numpy(dtype=np.float32)[indices])
        op=f.open.to_numpy(float)
        # Feature bar t closes at t+15m. Fill one 15m bar later, at open(t+2),
        # exit at open(t+6). This leaves a full bar for signal/execution latency.
        enter,exit_=op[indices+2],op[indices+6]
        ret=exit_/enter-1
        # A missing intervening price invalidates the whole position interval.
        uninterrupted=np.array([np.isfinite(op[i+2:i+7]).all() for i in indices])
        ret[~uninterrupted]=np.nan
        rets.append(ret)
        vols.append(f.quote_volume.rolling(4,min_periods=4).sum().to_numpy(float)[indices])
        funding_rate = f.get("funding_rate", pd.Series(np.nan, index=f.index)).to_numpy(float)
        if config.funding_method == "settlement_event":
            next_funding = f.get("next_funding_time", pd.Series(np.nan, index=f.index)).to_numpy(float)
            carry, funding_audit = _funding_for_holding_windows(
                times, funding_rate, indices + 2, indices + 6,
                config.funding_interval_hours, next_funding,
            )
        elif config.funding_method == "linear_hourly_proxy":
            # Kept solely for reproducibility of the pre-calibration runs.
            carry = pd.Series(funding_rate, index=times).ffill(limit=32).to_numpy(float)[indices] / 8.0
            funding_audit = {"event_count": 0, "missing_event_count": 0, "schedule": "legacy_linear_proxy"}
        else:
            raise ValueError(f"Unknown funding_method: {config.funding_method}")
        funds.append(carry)
        funding_audits.append({"symbol": sym, **funding_audit})
        valids.append(np.isfinite(ret))
    eval_times=times[indices]+900_000 # information-availability time, UTC hour
    prelude_hours=108
    score_start=(evaluation_start if evaluation_start is not None else int(first)+prelude_hours*3_600_000)
    scoreable=eval_times>=score_start
    scored_times=eval_times[scoreable]
    n=len(scored_times)
    if n<500: raise ValueError(f"Only {n} scored evaluation hours; at least 500 required")
    split_day=(scored_times[int(n*config.development_fraction)]//86_400_000)*86_400_000
    # Purge the last holding window that would reach across the split.
    dev=scoreable & ((eval_times+4_500_000)<split_day)
    oos=scoreable & (eval_times>=split_day)
    if dev.sum()<300 or oos.sum()<100: raise ValueError("Insufficient development/OOS windows")
    category="l2_augmented" if config.include_l2 else "pv"
    if config.include_perp_features:category += "_perp_extension"
    manifest={"symbols":list(config.symbols),"category":category,
        "include_l2":config.include_l2,"include_perp_features":config.include_perp_features,
        "native_bar_minutes":15,"decision_interval_minutes":60,"latency_minutes":15,"holding_minutes":60,
        "expression_warmup_hours":prelude_hours,
        "requested_evaluation_start_utc":str(pd.to_datetime(evaluation_start,unit="ms",utc=True)) if evaluation_start is not None else None,
        "scored_start_utc":str(pd.to_datetime(scored_times[0],unit="ms",utc=True)),
        "hours":n,"engine_panel_hours":len(eval_times),"warmup_panel_hours":int((~scoreable).sum()),
        "development_hours":int(dev.sum()),"oos_hours":int(oos.sum()),
        "purged_or_unscored_hours":int(n-dev.sum()-oos.sum()),
        "engine_first_utc":str(pd.to_datetime(eval_times[0],unit="ms",utc=True)),
        "first_utc":str(pd.to_datetime(scored_times[0],unit="ms",utc=True)),
        "last_utc":str(pd.to_datetime(scored_times[-1],unit="ms",utc=True)),
        "oos_start_utc":str(pd.to_datetime(split_day,unit="ms",utc=True)),"oos_start_ms":int(split_day),
        "source_files":sources,
        "funding_method": config.funding_method,
        "funding_interval_hours": config.funding_interval_hours,
        "funding_replay_audit": funding_audits,
        "spread_method":"explicit assumed spread plus volume-participation impact; NOT observed bid/ask spread",
        "universe_policy":"fixed user-auditable 13-coin research basket; survivorship bias not resolved",
        "data_availability":"bar-close availability assumption; historical publication/revision timestamps unverified",
        "feature_names":list(feature_names),
        "feature_coverage_development":{k:float(np.isfinite(np.stack(v,axis=1)[dev]).mean()) for k,v in fields.items()},
        "label_coverage_development":float(np.isfinite(np.stack(rets,axis=1)[dev]).mean()),
        "label_coverage_by_symbol_development":{
            sym:float(np.isfinite(np.stack(rets,axis=1)[dev,j]).mean()) for j,sym in enumerate(config.symbols)},
        "valid_cross_section_fraction_development":float(
            (np.isfinite(np.stack(rets,axis=1)[dev]).sum(axis=1)>=config.minimum_cross_section).mean())}
    manifest["fingerprint"]=hashlib.sha256(json.dumps(manifest,sort_keys=True).encode()).hexdigest()
    return Panel(eval_times,config.symbols,{k:np.stack(v,axis=1) for k,v in fields.items()},
                 np.stack(rets,axis=1),np.stack(vols,axis=1),np.stack(funds,axis=1),
                 np.stack(valids,axis=1),dev,oos,manifest)


def inventory(config: Config) -> dict:
    counts={tf:len(list(config.bars_dir.glob(f"BINANCE_*_{tf}.parquet"))) for tf in ["5m","15m","1h","4h","1d"]}
    return {"data_root":str(config.root),"bar_file_counts":counts,
            "bookdepth_files":len(list(config.bookdepth_dir.glob("*.parquet"))),
            "basket":[{"symbol":s,"exists":(config.bars_dir/f"BINANCE_{s}USDT_15m.parquet").exists()}
                      for s in config.symbols]}

"""Execution-aware evaluator. Geometry is computed in a label-free call path.

Paper-underspecified choices (HAC lag, multiple-testing deflation, weekly periods,
spread/impact proxy) are explicit in docs/REPRODUCTION.md.
"""
from __future__ import annotations
from dataclasses import dataclass
import math
import numpy as np
from scipy.stats import norm
from .config import Config
from .data import Panel
from .genome import Engine,Genome,cross_rank

DESCRIPTOR_NAMES=("turnover","effective_spread_bps_proxy","operator_depth",
                  "signal_autocorrelation","cross_sectional_skewness","long_short_spread_tilt_bps_proxy")

@dataclass
class Evaluation:
    metrics: dict
    descriptor: np.ndarray
    positions: np.ndarray
    signal: np.ndarray


def portfolio_weights(signal:np.ndarray,minimum_assets:int,executable:np.ndarray|None=None)->np.ndarray:
    source=signal if executable is None else np.where(np.asarray(executable,bool),signal,np.nan)
    ranks=cross_rank(source)
    finite=np.isfinite(ranks)
    count=finite.sum(axis=1,keepdims=True)
    centered=np.where(finite,ranks-(count+1)/2,0.)
    gross=np.abs(centered).sum(axis=1,keepdims=True)
    weights=np.divide(centered,gross,out=np.zeros_like(centered),where=gross>0)
    weights[count[:,0]<minimum_assets]=0.
    return weights


def rank_ic(signal:np.ndarray,labels:np.ndarray,minimum_assets:int)->np.ndarray:
    pair=np.isfinite(signal)&np.isfinite(labels)
    xr=cross_rank(np.where(pair,signal,np.nan))
    yr=cross_rank(np.where(pair,labels,np.nan))
    count=pair.sum(axis=1)
    xm=np.where(pair,xr,0).sum(axis=1)/np.maximum(count,1)
    ym=np.where(pair,yr,0).sum(axis=1)/np.maximum(count,1)
    dx=np.where(pair,xr-xm[:,None],0);dy=np.where(pair,yr-ym[:,None],0)
    denom=np.sqrt(np.sum(dx*dx,axis=1)*np.sum(dy*dy,axis=1))
    return np.divide(np.sum(dx*dy,axis=1),denom,out=np.full(len(count),np.nan),
                     where=(denom>0)&(count>=minimum_assets))


def _hac_se(values:np.ndarray,max_lag:int=4)->float:
    x=values[np.isfinite(values)];n=len(x)
    if n<2:return float("inf")
    dx=x-x.mean();variance=np.dot(dx,dx)/n
    for lag in range(1,min(max_lag,n-1)+1):
        variance+=2*(1-lag/(max_lag+1))*np.dot(dx[lag:],dx[:-lag])/n
    return math.sqrt(max(float(variance),1e-16)/n)


def expected_max_null_z(trials:int)->float:
    n=max(2,int(trials));euler=.5772156649015329
    return float((1-euler)*norm.ppf(1-1/n)+euler*norm.ppf(1-1/(math.e*n)))


def _group_mean(values:np.ndarray,groups:np.ndarray)->np.ndarray:
    good=np.isfinite(values)
    if not good.any():return np.empty(0)
    _,ids=np.unique(groups[good],return_inverse=True)
    return np.bincount(ids,weights=values[good])/np.bincount(ids)


def _daily_stats(ic:np.ndarray,times_ms:np.ndarray)->tuple[np.ndarray,np.ndarray]:
    days=times_ms//86_400_000
    return _group_mean(ic,days),_group_mean(ic,days//7)


def _max_drawdown(net:np.ndarray)->float:
    wealth=np.r_[1.,np.cumprod(1.+net)]
    return float(np.min(wealth/np.maximum.accumulate(wealth)-1.))


def _execution_profile(weights:np.ndarray,quote_volume:np.ndarray,config:Config)->dict:
    """Reads positions and known liquidity only; no labels, return validity or funding PnL."""
    previous=np.vstack([np.zeros((1,weights.shape[1])),weights[:-1]])
    delta=np.abs(weights-previous)
    # Liquidation at the end of each independently scored window is charged too.
    liquidation=np.abs(weights[-1]) if len(weights) else np.zeros(weights.shape[1])
    liquidity=np.maximum(np.where(np.isfinite(quote_volume),quote_volume,0),config.minimum_quote_volume_usd)
    impact=config.impact_scale_bps*np.sqrt(np.minimum(delta*config.portfolio_notional_usd/liquidity,1.))
    half_spread=config.base_half_spread_bps+impact
    taker_costs=(delta*config.taker_fee_bps_per_side/10_000).sum(axis=1)
    spread_costs=(delta*config.base_half_spread_bps/10_000).sum(axis=1)
    impact_costs=(delta*impact/10_000).sum(axis=1)
    costs=taker_costs+spread_costs+impact_costs
    exit_impact=config.impact_scale_bps*np.sqrt(np.minimum(liquidation*config.portfolio_notional_usd/liquidity[-1],1.))
    if len(costs):
        taker_costs[-1]+=float(np.sum(liquidation*config.taker_fee_bps_per_side/10_000))
        spread_costs[-1]+=float(np.sum(liquidation*config.base_half_spread_bps/10_000))
        impact_costs[-1]+=float(np.sum(liquidation*exit_impact/10_000))
        costs[-1]=taker_costs[-1]+spread_costs[-1]+impact_costs[-1]
    executed=delta.sum()+liquidation.sum()
    weighted_spread=(delta*(2*half_spread)).sum()+np.sum(liquidation*2*(config.base_half_spread_bps+exit_impact))
    spread=float(weighted_spread/executed) if executed>0 else 2*config.base_half_spread_bps
    long=np.maximum(weights,0);short=np.maximum(-weights,0)
    long_spread=float(np.sum(long*2*half_spread)/max(long.sum(),1e-12))
    short_spread=float(np.sum(short*2*half_spread)/max(short.sum(),1e-12))
    return {"costs":costs,"taker_costs":taker_costs,"spread_costs":spread_costs,
            "impact_costs":impact_costs,"turnover":float(executed/max(len(weights),1)),
            "spread_bps":spread,"tilt_bps":long_spread-short_spread}


def describe(signal:np.ndarray,depth:int,quote_volume:np.ndarray,config:Config)->tuple[np.ndarray,np.ndarray,dict]:
    """Label-free descriptor boundary. No Panel object or future-return input allowed."""
    liquid=np.isfinite(quote_volume)&(quote_volume>0)
    weights=portfolio_weights(signal,config.minimum_cross_section,executable=liquid)
    profile=_execution_profile(weights,quote_volume,config)
    before,after=signal[:-1].astype(float),signal[1:].astype(float)
    common=np.isfinite(before)&np.isfinite(after);n=common.sum(axis=0)
    xm=np.where(common,before,0).sum(axis=0)/np.maximum(n,1)
    ym=np.where(common,after,0).sum(axis=0)/np.maximum(n,1)
    dx=np.where(common,before-xm,0);dy=np.where(common,after-ym,0)
    denom=np.sqrt(np.sum(dx*dx,axis=0)*np.sum(dy*dy,axis=0))
    ac=np.divide(np.sum(dx*dy,axis=0),denom,out=np.zeros_like(denom),where=(n>3)&(denom>0))
    finite=np.isfinite(signal);count=finite.sum(axis=1)
    mean=np.where(finite,signal,0).sum(axis=1)/np.maximum(count,1)
    centered=np.where(finite,signal-mean[:,None],0).astype(float)
    m2=np.sum(centered**2,axis=1)/np.maximum(count,1)
    m3=np.sum(centered**3,axis=1)/np.maximum(count,1)
    skew=np.divide(m3,m2**1.5,out=np.zeros_like(m3),where=m2>1e-20)
    correction=np.sqrt(count*np.maximum(count-1,0))/np.maximum(count-2,1)
    skew*=correction
    good=(count>=3)&(m2>1e-20)
    descriptor=np.array([profile["turnover"],profile["spread_bps"],depth,float(ac.mean()),
                         float(skew[good].mean()) if good.any() else 0.,profile["tilt_bps"]])
    return descriptor,weights,profile


def evaluate(panel:Panel,genome:Genome,config:Config,*,split:str="development",trials:int|None=None,
             engine:Engine|None=None)->Evaluation:
    if split not in ("development","oos"):raise ValueError(f"Unknown evaluation split: {split}")
    engine=engine or Engine(panel.features)
    mask=panel.dev if split=="development" else panel.oos
    signal=engine.run(genome)[mask].astype(float)
    if not len(signal):raise ValueError("Empty evaluation window")
    # A zero/missing known quote-volume observation is an execution blackout.
    # This mask is causal and does not consult future prices or label validity.
    raw_signal=signal.copy()
    known_liquid=np.isfinite(panel.quote_volume[mask])&(panel.quote_volume[mask]>0)
    masked_signal_observations=int(np.sum(np.isfinite(signal)&~known_liquid))
    signal=np.where(known_liquid,signal,np.nan)
    # Crucially, geometry and positions are fixed before any future label is read.
    raw_weights=portfolio_weights(raw_signal,config.minimum_cross_section)
    descriptor,weights,profile=describe(signal,genome.depth,panel.quote_volume[mask],config)
    labels=panel.returns[mask]
    carry=panel.funding[mask]
    liquid=np.isfinite(panel.quote_volume[mask])&(panel.quote_volume[mask]>0)
    source_available=liquid & np.isfinite(labels) & np.isfinite(carry)
    raw_exposure=np.abs(raw_weights)
    execution_data_coverage=float(np.sum(raw_exposure*source_available)/max(float(raw_exposure.sum()),1e-12))
    ic=rank_ic(signal,labels,config.minimum_cross_section)
    daily,periods=_daily_stats(ic,panel.timestamps[mask])
    p_daily=float(np.mean(daily>0)) if len(daily) else 0.
    p_period=float(np.mean(periods>0)) if len(periods) else 0.
    se=_hac_se(daily)
    raw_t=float(daily.mean()/se) if len(daily)>1 and np.isfinite(se) and se>0 else 0.
    t_dsr=raw_t-expected_max_null_z(trials or config.budget)
    score=float(t_dsr*max(0.,2*(p_daily-.5)))
    rank=float(np.nanmean(ic)) if np.isfinite(ic).any() else 0.
    cut=max(1,int(len(daily)*.8))
    gap=abs(float(daily[:cut].mean()-daily[cut:].mean())) if len(daily)>2 else float("inf")
    gross=np.sum(weights*np.where(np.isfinite(labels),labels,0),axis=1)
    funding_pnl=-np.sum(weights*np.where(np.isfinite(carry),carry,0),axis=1)
    net=gross-profile["costs"]+funding_pnl
    missing_execution=bool(np.any((np.abs(weights)>1e-12)&(~np.isfinite(labels)|~np.isfinite(carry))))
    liquidity_missing=bool(np.any((np.abs(weights)>1e-12)&(~liquid)))
    gross_cumulative=float(np.prod(1.+gross)-1.)
    bankrupt=bool(np.any(net<=-1.))
    net_cumulative=float(np.prod(1.+net)-1.) if not bankrupt else -1.
    retention=net_cumulative/gross_cumulative if gross_cumulative>0 else -1.
    active=float(np.mean(np.sum(np.isfinite(signal),axis=1)>=config.minimum_cross_section))
    metrics={"score":score,"rank_ic":rank,"raw_t":raw_t,"t_dsr":float(t_dsr),
        "positive_daily_fraction":p_daily,"positive_period_ratio":p_period,"stability_gap":gap,
        "daily_ic_days":len(daily),"valid_hourly_points":int(np.isfinite(ic).sum()),
        "active_signal_fraction":active,"signal_coverage":active,"depth":genome.depth,
        "liquidity_masked_signal_observations":masked_signal_observations,
        "gross_cumulative_return":gross_cumulative,"net_cumulative_return":net_cumulative,
        "net_arithmetic_return":float(net.sum()),"gross_to_net_retention":retention,
        "max_drawdown":_max_drawdown(net) if not bankrupt else -1.,"turnover":profile["turnover"],
        "mean_effective_spread_bps_proxy":profile["spread_bps"],
        "transaction_cost_sum":float(profile["costs"].sum()),"funding_pnl_sum":float(funding_pnl.sum()),
        "taker_fee_sum":float(profile["taker_costs"].sum()),
        "spread_cost_sum":float(profile["spread_costs"].sum()),
        "impact_cost_sum":float(profile["impact_costs"].sum()),
        "funding_charge_abs_sum":float(np.sum(np.abs(funding_pnl))),
        "execution_data_coverage":execution_data_coverage,
        "missing_execution_data":missing_execution or liquidity_missing,"hour_count":len(signal)}
    gates=[(abs(rank)>=.01,"rank_ic"),(abs(t_dsr)>=2.,"t_dsr"),
           (p_period>=.52,"positive_period_ratio"),(p_daily>=.60,"positive_daily_fraction"),
           (gap<=.02,"stability_gap"),(profile["spread_bps"]<=25.,"effective_spread_proxy"),
           (net_cumulative>0.,"net_cumulative_return"),(retention>0.,"gross_to_net_retention"),
           (metrics["max_drawdown"]>-.50,"max_drawdown"),(genome.depth<=config.max_depth,"expression_depth"),
           (active>=.80,"signal_coverage"),(not(missing_execution or liquidity_missing),"execution_data_coverage")]
    metrics["rejections"]=[name for ok,name in gates if not ok]
    metrics["accepted"]=not metrics["rejections"]
    return Evaluation(metrics,descriptor,weights,signal.astype(np.float32))


def frozen_descriptor_scaler(descriptors:np.ndarray)->tuple[np.ndarray,np.ndarray]:
    values=np.asarray(descriptors,float)
    center=np.nanmedian(values,axis=0)
    q25,q75=np.nanpercentile(values,[25,75],axis=0)
    scale=(q75-q25)/1.349
    return center,np.where(np.isfinite(scale)&(scale>1e-8),scale,1.)


def scale_descriptor(values:np.ndarray,median:np.ndarray,scale:np.ndarray)->np.ndarray:
    return np.clip((np.asarray(values,float)-median)/scale,-3.,3.)

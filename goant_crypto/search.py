from __future__ import annotations
from dataclasses import asdict
import json
import math
from pathlib import Path
import time
import numpy as np
from .archive import FlatPool,MentalMap
from .config import Config
from .data import Panel
from .evaluator import evaluate,frozen_descriptor_scaler,scale_descriptor
from .genome import Engine,Genome,random_genome
from .workers import ROLES,Router,propose,reward_for_candidate

ARMS=("adaptive","static","static_matched","moving","rechart","moving_adaptive","no_map")
ROLE_SETS={"all":ROLES,"explorer":("Explorer",),"exploiter":("Exploiter",),
           "connector":("Connector",),"explorer_exploiter":("Explorer","Exploiter"),
           "explorer_connector":("Explorer","Connector"),"exploiter_connector":("Exploiter","Connector")}
PROTOCOL_VERSION="crypto-appendix-v5"


class ProtocolViolation(RuntimeError):
    """An experimental arm cannot support its registered comparison."""


def _safe(value):
    if isinstance(value,dict):return {str(k):_safe(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):return [_safe(v) for v in value]
    if isinstance(value,np.ndarray):return _safe(value.tolist())
    if isinstance(value,(np.integer,)):return int(value)
    if isinstance(value,(np.floating,float)):
        return float(value) if math.isfinite(float(value)) else None
    if isinstance(value,np.bool_):return bool(value)
    if isinstance(value,Path):return str(value)
    return value

def _write_json(path:Path,obj:object)->None:
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(_safe(obj),indent=2,ensure_ascii=False,allow_nan=False),encoding="utf-8")


def _effective_yield(records:list[dict],q_floor:float,rho:float)->dict:
    from scipy.stats import spearmanr
    candidates=[r for r in records if r["evaluation"]["score"]>q_floor and r["evaluation"]["accepted"]]
    candidates.sort(key=lambda r:r["evaluation"]["score"],reverse=True)
    profiles=[np.asarray(r["signal"],float).ravel() for r in candidates]
    n=len(profiles);corr=np.eye(n);overlap=np.zeros((n,n),dtype=int)
    for i in range(n):
        for j in range(i):
            pair=np.isfinite(profiles[i]) & np.isfinite(profiles[j])
            count=int(pair.sum());overlap[i,j]=overlap[j,i]=count
            # Unknown redundancy is conservatively treated as redundant.  Rank
            # each pair on its common support, never zero-fill missing signals.
            value=float(spearmanr(profiles[i][pair],profiles[j][pair]).statistic) if count>=3 else float("nan")
            corr[i,j]=corr[j,i]=value if np.isfinite(value) else 1.0
    chosen=[]
    for i in range(n):
        if all(abs(float(corr[i,j]))<rho for j in chosen):chosen.append(i)
    upper=np.abs(corr[np.triu_indices(n,1)]) if n>1 else np.asarray([])
    counts=overlap[np.triu_indices(n,1)] if n>1 else np.asarray([])
    return {"quality_floor":float(q_floor),"redundancy_threshold":float(rho),
        "eligible_count":n,"effective_yield":len(chosen),
        "quality_weighted_yield":float(sum(max(0,candidates[i]["evaluation"]["score"]-q_floor) for i in chosen)),
        "selected_record_ids":[int(candidates[i]["record_id"]) for i in chosen],
        "mean_abs_spearman_among_qualified":float(upper.mean()) if upper.size else None,
        "max_abs_spearman_among_qualified":float(upper.max()) if upper.size else None,
        "correlation_policy":"pairwise complete observations; undefined correlation is conservatively redundant",
        "min_pairwise_observations":int(counts.min()) if counts.size else None}


def calibrate(panel:Panel,config:Config,engine:Engine)->dict:
    # The input run seed never changes the ruler. Fit once per category/window.
    if config.calibration_genomes<=0 or config.null_genomes<=0 or config.budget<=0:
        raise ValueError("calibration_genomes, null_genomes and budget must be positive")
    if not 0.0<config.q_null_quantile<1.0:
        raise ValueError("q_null_quantile must be between 0 and 1")
    rng=np.random.default_rng(config.calibration_seed);features=tuple(panel.features.keys());descs=[];scores=[]
    n=max(config.calibration_genomes,config.null_genomes)
    for i in range(n):
        genome=random_genome(rng,features,config.max_depth)
        ev=evaluate(panel,genome,config,split="development",trials=config.budget,engine=engine)
        if i<config.calibration_genomes and np.isfinite(ev.descriptor).all():descs.append(ev.descriptor)
        if i<config.null_genomes:scores.append(ev.metrics["score"])
        if (i+1)%50==0:print(f"[calibration] {i+1}/{n}",flush=True)
    if not descs:raise RuntimeError("No finite calibration descriptors")
    desc=np.asarray(descs);median,scale=frozen_descriptor_scaler(desc)
    q=float(np.quantile(np.asarray(scores,float),config.q_null_quantile))
    return {"median":median,"scale":scale,"calibration_descriptors":scale_descriptor(desc,median,scale),
        "q_floor":q,"null_scores":scores,"calibration_count":len(desc),
        "calibration_seed":config.calibration_seed,"reported_trial_count":config.budget,
        "evaluator_calls":n,"score_null_count":len(scores),
        "method":"random genomes scored on development split for q* and label-free descriptor scaling"}


def run_arm(panel:Panel,config:Config,*,seed:int,budget:int,arm:str,router_method:str,
            calibration:dict,output_dir:Path,static_capacity:int|None=None,enabled_roles:tuple[str,...]=ROLES)->dict:
    if arm not in ARMS:raise ValueError(f"arm must be one of {ARMS}")
    if budget<=0:raise ValueError("budget must be positive")
    if arm=="static_matched" and static_capacity is None:raise ValueError("static_matched requires paired adaptive final capacity")
    if arm=="static_matched" and int(static_capacity)<=0:raise ProtocolViolation("Capacity-matched static control is undefined for a zero-site adaptive archive")
    output_dir.mkdir(parents=True,exist_ok=True);rng=np.random.default_rng(seed);engine=Engine(panel.features,cache_size=64)
    start=time.time()
    if not enabled_roles or any(r not in ROLES for r in enabled_roles):raise ValueError("Invalid enabled_roles")
    router=Router(router_method,seed,enabled_roles=enabled_roles);actual_router=router_method
    _write_json(output_dir/"run_config.json",asdict(config))
    features=tuple(panel.features.keys())
    # Appendix C's neutral warm-up runs the same worker operators on a flat
    # map-free pool. Its calls are charged to this arm's fixed budget.
    matched_capacity=(arm=="static_matched")
    warmup_count=min(max(1,int(math.ceil(0.20*budget)), int(static_capacity or 0) if matched_capacity else 0),max(0,budget-1)) if arm in ("static","static_matched","moving","rechart") else 0
    warmup=[];warmup_points=[]
    warm_rng=np.random.default_rng(seed+4109)
    warm_router=Router("round_robin",seed+4109,enabled_roles=enabled_roles)
    warm_pool=FlatPool()
    with (output_dir/"warmup_evaluations.jsonl").open("w",encoding="utf-8") as warm_trace:
        for i in range(warmup_count):
            role,decision=warm_router.choose(warm_pool)
            genome=propose(role,warm_rng,features,config.max_depth,warm_pool)
            ev=evaluate(panel,genome,config,split="development",trials=budget,engine=engine)
            z=scale_descriptor(ev.descriptor,calibration["median"],calibration["scale"]) if np.isfinite(ev.descriptor).all() else np.full(6,np.nan)
            if np.isfinite(z).all():warmup_points.append(z)
            if ev.metrics.get("accepted",False):warm_pool.update(z,genome,float(ev.metrics["score"]),i)
            warm_router.observe(role,reward_for_candidate(float(ev.metrics["score"]),bool(ev.metrics.get("accepted",False)),False,False),False,False)
            warmup.append((genome,ev,z,role,decision))
            warm_trace.write(json.dumps(_safe({"evaluation_id":i,"phase":"neutral_map_free_warmup",
                "role":role,"expression":str(genome),"genome":genome.to_dict(),"score":ev.metrics["score"],
                "accepted":bool(ev.metrics.get("accepted",False)),"rejections":ev.metrics.get("rejections",[]),
                "descriptor_raw":ev.descriptor,"descriptor_scaled":z,
                "execution_data_coverage":ev.metrics.get("execution_data_coverage"),
                "liquidity_masked_signal_observations":ev.metrics.get("liquidity_masked_signal_observations")}),allow_nan=False)+"\n")
            warm_trace.flush()
    centers=np.empty((0,6))
    if arm in ("static","static_matched","moving","rechart"):
        cloud=np.asarray(warmup_points,float).reshape((-1,6))
        if arm in ("static","moving","rechart") or static_capacity is None:
            centers=MentalMap.adaptive_birth_sites(cloud,config.niche_radius)
            capacity=len(centers)
            capacity_policy="adaptive_birth_rule_on_charged_map_free_warmup"
        else:
            capacity=max(0,int(static_capacity))
            centers=MentalMap.farthest_sites(cloud,capacity,seed)
            capacity_policy="matched_to_paired_adaptive_final_cardinality"
        if len(centers)!=capacity:
            _write_json(output_dir/"capacity_failure.json",{"requested_capacity":capacity,"available_distinct_descriptors":len(np.unique(cloud,axis=0)) if len(cloud) else 0,"warmup_evaluations":warmup_count,"budget":budget})
            raise ProtocolViolation(f"Static-map capacity mismatch: requested {capacity} sites but charged warm-up has only {len(np.unique(cloud,axis=0)) if len(cloud) else 0} distinct descriptors")
    else:
        capacity_policy=None
    archive=FlatPool() if arm=="no_map" else MentalMap(config.niche_radius,config.connector_k,
        allow_new=arm in ("adaptive","moving_adaptive"),
        moving_centers=arm in ("moving","moving_adaptive"),rechart_enabled=arm=="rechart",initial_centers=centers)
    if arm in ("static","static_matched","moving","rechart") and len(centers)==0:
        raise ProtocolViolation("Non-adaptive map has zero initial sites from charged neutral warm-up")
    if isinstance(archive,MentalMap) and len(centers) and warmup_points:
        archive.quantization_errors.extend(float(np.min(np.linalg.norm(centers-point,axis=1))) for point in warmup_points)
    seen=[];yield_records=[];accepted_records=[];score_history=[];descriptor_history=[]
    def record_candidate(i:int,genome:Genome,ev, z:np.ndarray, role:str, decision:dict, *, warm:bool=False):
        score=float(ev.metrics["score"]);duplicate=genome.key in seen;seen.append(genome.key)
        accepted=bool(ev.metrics.get("accepted",False));born=improved=False;niche_id=None
        pool_item_added=False;niche_born=False
        if not warm and np.isfinite(z).all():descriptor_history.append(z.copy())
        if not warm and archive and isinstance(archive,MentalMap) and np.isfinite(z).all():
            archive.note_candidate(z)
        if not warm and accepted and archive:
            if isinstance(archive,MentalMap):
                niche_id,born,improved=archive.update(z,genome,score,i,count_geometry=False)
            else:
                niche_id,born,improved=archive.update(z,genome,score,i)
            pool_item_added=bool(arm=="no_map" and born)
            niche_born=bool(born and arm!="no_map")
        rec={"record_id":i,"genome":genome.to_dict(),"expression":str(genome),"evaluation":ev.metrics,
             "descriptor_raw":ev.descriptor.tolist(),"descriptor_scaled":z.tolist(),"role":role,
             "phase":"neutral_map_free_warmup" if warm else "search",
             "niche_id":niche_id,"niche_born":niche_born,"pool_item_added":pool_item_added,
             "niche_improved":improved,"duplicate_expression":duplicate,
             "map_generation":archive.geometry_generation if isinstance(archive,MentalMap) else None}
        if accepted:
            accepted_records.append(rec)
            if score>calibration["q_floor"]:yield_records.append({**rec,"signal":ev.signal.copy()})
        score_history.append(score)
        progress=niche_born or pool_item_added
        reward=reward_for_candidate(score,accepted,progress,improved)
        if not warm:router.observe(role,reward,progress,improved)
        out={"evaluation_id":i,"genome_id":genome.key,"expression":str(genome),"depth":genome.depth,
            "role":role,"router":actual_router,"phase":"neutral_map_free_warmup" if warm else "search",
            "score":score,"accepted":accepted,"rejections":ev.metrics.get("rejections",[]),
            "rank_ic":ev.metrics.get("rank_ic"),"raw_t":ev.metrics.get("raw_t"),"t_dsr":ev.metrics.get("t_dsr"),
            "positive_daily_fraction":ev.metrics.get("positive_daily_fraction"),
            "positive_period_ratio":ev.metrics.get("positive_period_ratio"),"stability_gap":ev.metrics.get("stability_gap"),
            "signal_coverage":ev.metrics.get("signal_coverage"),"gross_to_net_retention":ev.metrics.get("gross_to_net_retention"),
            "max_drawdown":ev.metrics.get("max_drawdown"),"missing_execution_data":ev.metrics.get("missing_execution_data"),
            "net_cumulative_return":ev.metrics.get("net_cumulative_return"),
            "gross_cumulative_return":ev.metrics.get("gross_cumulative_return"),
            "transaction_cost_sum":ev.metrics.get("transaction_cost_sum"),
            "taker_fee_sum":ev.metrics.get("taker_fee_sum"),
            "spread_cost_sum":ev.metrics.get("spread_cost_sum"),
            "impact_cost_sum":ev.metrics.get("impact_cost_sum"),
            "funding_pnl_sum":ev.metrics.get("funding_pnl_sum"),
            "funding_charge_abs_sum":ev.metrics.get("funding_charge_abs_sum"),
            "effective_spread_bps_proxy":ev.metrics.get("mean_effective_spread_bps_proxy"),
            "turnover":ev.metrics.get("turnover"),"niche_id":niche_id,"niche_born":niche_born,
            "pool_item_added":pool_item_added,"genome":genome.to_dict(),
            "descriptor_scaled":z.tolist(),"descriptor_raw":ev.descriptor.tolist(),
            "execution_data_coverage":ev.metrics.get("execution_data_coverage"),
            "liquidity_masked_signal_observations":ev.metrics.get("liquidity_masked_signal_observations"),
            "niche_improved":improved,"duplicate_expression":duplicate,
            "map_generation":archive.geometry_generation if isinstance(archive,MentalMap) else None,"elapsed_seconds":time.time()-start}
        ef.write(json.dumps(_safe(out),allow_nan=False)+"\n");ef.flush()
        if warm:
            decision={"router":"neutral_map_free_warmup","role":role,"step":i,"phase":"neutral_map_free_warmup"}
        decision.update({"evaluation_id":i,"accepted":accepted,"niche_born":niche_born,
            "pool_item_added":pool_item_added,"niche_improved":improved,"reward":reward,
            "reward_observed_by_router":not warm})
        df.write(json.dumps(_safe(decision),allow_nan=False)+"\n");df.flush()
    with (output_dir/"evaluations.jsonl").open("w",encoding="utf-8") as ef, (output_dir/"routing.jsonl").open("w",encoding="utf-8") as df:
        # Fit only after the charged warm-up. Warm-up records count toward yield
        # and budget but do not train the router or seed the mapped archive.
        for i,(genome,ev,z,role,decision) in enumerate(warmup):
            record_candidate(i,genome,ev,z,role,decision,warm=True)
        for i in range(warmup_count,budget):
            role,decision=router.choose(archive)
            genome=propose(role,rng,features,config.max_depth,archive)
            ev=evaluate(panel,genome,config,split="development",trials=budget,engine=engine)
            z=scale_descriptor(ev.descriptor,calibration["median"],calibration["scale"]) if np.isfinite(ev.descriptor).all() else np.full(6,np.nan)
            record_candidate(i,genome,ev,z,role,decision)
            rechart_interval=max(1,int(math.ceil(0.20*(budget-warmup_count))))
            completed_search=i+1-warmup_count
            if arm=="rechart" and completed_search>0 and completed_search%rechart_interval==0 and i+1<budget:
                archive.rechart(np.asarray(warmup_points+descriptor_history,float).reshape((-1,6)),seed+9109+completed_search,record_id=i)
            if (i+1)%25==0:print(f"[{arm}/{actual_router}/seed{seed}] {i+1}/{budget}; admitted={len(accepted_records)}; niches={len(archive.occupied) if archive else 0}; elapsed={time.time()-start:.1f}s",flush=True)
    archive_audit=archive.audit(centers) if archive else {"mode":"no_map","initial_sites":0,"final_sites":0,"occupied_niches":0,"fixed_center_invariant_holds":True}
    static_admissibility=None
    if arm in ("static","static_matched","moving","rechart"):
        errors=np.asarray(archive.quantization_errors,float)
        mean_error=float(errors.mean()) if len(errors) else float("inf")
        p90=float(np.quantile(errors,.90)) if len(errors) else float("inf")
        max_error=float(errors.max()) if len(errors) else float("inf")
        static_invariants_hold=(bool(archive_audit["fixed_center_invariant_holds"] and
            archive_audit["initial_sites"]==archive_audit["final_sites"] and archive_audit["nodes_created"]==0 and
            archive_audit["nodes_deleted"]==0 and archive_audit["merges_splits_refits"]==0 and archive_audit["center_move_events"]==0)
            if arm in ("static","static_matched") else None)
        static_admissibility={"capacity_policy":capacity_policy,"warmup_evaluations":warmup_count,
            "capacity":len(centers),"geometry_policy":"frozen" if arm in ("static","static_matched") else "periodically_redrawn" if arm=="rechart" else "mean_tracking",
            "quantization_error_mean":mean_error,"quantization_error_p90":p90,
            "quantization_error_max":max_error,"threshold":config.niche_radius,
            "quantization_error_definition":"mean nearest-current-centre Euclidean distance recorded at evaluation time, including warm-up",
            "quantization_admissible":bool(mean_error<=config.niche_radius),
            "static_invariants_hold":static_invariants_hold}
        _write_json(output_dir/"static_admissibility.json",static_admissibility)
        if arm in ("static","static_matched") and not static_invariants_hold:
            _write_json(output_dir/"archive_audit.json",archive_audit)
            raise ProtocolViolation("Static-map invariant assertion failed; run aborted")
        if not static_admissibility["quantization_admissible"]:
            _write_json(output_dir/"archive_audit.json",archive_audit)
            raise ProtocolViolation("Map siting failed the pre-registered quantization-error check; run aborted")
    if static_admissibility is not None:archive_audit["static_admissibility"]=static_admissibility
    rho_values=sorted(set((0.30,0.50,0.70,0.90,float(config.redundancy_threshold))))
    yield_sweep={str(rho):_effective_yield(yield_records,float(calibration["q_floor"]),rho) for rho in rho_values}
    selected=yield_sweep[str(float(config.redundancy_threshold))]
    selected["redundancy_sensitivity"]={rho:{"effective_yield":value["effective_yield"],
        "quality_weighted_yield":value["quality_weighted_yield"],"eligible_count":value["eligible_count"],
        "mean_abs_spearman_among_qualified":value["mean_abs_spearman_among_qualified"],
        "max_abs_spearman_among_qualified":value["max_abs_spearman_among_qualified"]} for rho,value in yield_sweep.items()}
    selected_ids=set(selected["selected_record_ids"])
    selected_records=[r for r in yield_records if r["record_id"] in selected_ids]
    _write_json(output_dir/"locked_development_population.json",{
        "selection":"development effective-yield; saved before any OOS evaluation",
        "quality_floor":calibration["q_floor"],
        "factors":[{k:r[k] for k in ("record_id","genome","expression","evaluation")} for r in selected_records]})
    locked=[];oos_records=[]
    for rec in selected_records:
        genome=Genome.from_dict(rec["genome"])
        oos=evaluate(panel,genome,config,split="oos",trials=budget,engine=engine)
        locked.append({"record_id":rec["record_id"],"genome_id":genome.key,
            "development_score":rec["evaluation"]["score"],"oos_score":oos.metrics["score"],
            "oos_rank_ic":oos.metrics.get("rank_ic"),"oos_net_cumulative_return":oos.metrics.get("net_cumulative_return"),
            "oos_rejections":oos.metrics.get("rejections",[])})
        oos_records.append(oos.metrics)
    dev_excess=np.asarray([max(r["evaluation"]["score"]-calibration["q_floor"],0) for r in selected_records])
    oos_excess=np.asarray([max(r["score"]-calibration["q_floor"],0) for r in oos_records])
    retention=float(oos_excess.sum()/dev_excess.sum()) if len(dev_excess) and dev_excess.sum()>0 else None
    summary={"status":"complete","protocol_version":PROTOCOL_VERSION,"arm":arm,"router":actual_router,"seed":seed,"budget":budget,"evaluations":budget,
        "warmup_evaluations":warmup_count,"search_evaluations":budget-warmup_count,
        "accepted_candidates":len(accepted_records),"admission_rate":len(accepted_records)/max(budget,1),
        "unique_expressions":len(set(seen)),"mean_score_all_evaluations":float(np.mean(score_history)),
        "best_score_all_evaluations":float(np.max(score_history)),"positive_score_evaluations":int(np.sum(np.asarray(score_history)>0)),
        "max_score_all_evaluations":float(np.max(score_history)),"effective_yield":selected["effective_yield"],
        "quality_weighted_yield":selected["quality_weighted_yield"],"qualified_factor_count":selected["eligible_count"],
        "mean_abs_spearman_among_qualified":selected["mean_abs_spearman_among_qualified"],
        "q_floor":calibration["q_floor"],"locked_oos_population_size":len(locked),
        "oos_quality_retention":retention,"oos_mean_score":float(np.mean([x["oos_score"] for x in locked])) if locked else None,
        "archive":archive_audit,"router_pulls":router.state.pulls,"enabled_roles":list(enabled_roles),
        "requested_static_capacity":static_capacity if arm=="static_matched" else None,
        "realized_initial_capacity":len(centers) if arm in ("static","static_matched","moving","rechart") else None,
        "static_capacity_matched":static_capacity is not None if arm=="static_matched" else None,
        "rechart_interval_search_evaluations":max(1,int(math.ceil(0.20*(budget-warmup_count)))) if arm=="rechart" else None,
        "static_admissibility":static_admissibility,"runtime_seconds":time.time()-start}
    _write_json(output_dir/"summary.json",summary);_write_json(output_dir/"effective_yield.json",selected)
    _write_json(output_dir/"archive_audit.json",archive_audit)
    _write_json(output_dir/"locked_oos_population.json",{"selection":"development effective-yield factors; no OOS filtering, refit or reranking",
        "retention":"sum(max(OOS score-q*,0))/sum(max(development score-q*,0)) on this same locked factor set","factors":locked})
    return summary

def run_experiment(panel:Panel,config:Config,*,budget:int|None=None,seeds:tuple[int,...]|None=None,
                   arms:tuple[str,...]=("adaptive","static","static_matched","moving","rechart","moving_adaptive","no_map"),
                   routers:tuple[str,...]=("ucb",),output_dir:str|Path|None=None,
                   role_sets:tuple[str,...]=("all",))->dict:
    budget=config.budget if budget is None else budget
    if budget<=0:raise ValueError("budget must be positive")
    config=config.with_overrides(budget=budget)
    seeds=seeds or config.seeds
    if not arms or not routers or not seeds or not role_sets:raise ValueError("arms, routers, seeds and role_sets must not be empty")
    if len(set(seeds))!=len(seeds) or len(set(arms))!=len(arms) or len(set(routers))!=len(routers) or len(set(role_sets))!=len(role_sets):
        raise ValueError("Duplicate experiment configurations are not allowed")
    if any(a not in ARMS for a in arms):raise ValueError(f"Unknown archive arm: {arms}")
    if "static_matched" in arms and "adaptive" not in arms:raise ValueError("static_matched requires adaptive in the same experiment")
    if any(r not in ("ucb","round_robin","heuristic_queen") for r in routers):raise ValueError(f"Unknown router: {routers}")
    if any(r not in ROLE_SETS for r in role_sets):raise ValueError(f"Unknown role set: {role_sets}")
    root=Path(output_dir or config.output_dir)/time.strftime("run-%Y%m%d-%H%M%S");root.mkdir(parents=True,exist_ok=False)
    _write_json(root/"data_manifest.json",panel.manifest);summaries=[]
    _write_json(root/"run_config.json",asdict(config))
    source_hashes={str(p.name):__import__("hashlib").sha256(p.read_bytes()).hexdigest() for p in sorted(Path(__file__).parent.glob("*.py"))}
    source_dir=root/"source_snapshot";source_dir.mkdir()
    for p in sorted(Path(__file__).parent.glob("*.py")):(source_dir/p.name).write_bytes(p.read_bytes())
    _write_json(root/"protocol.json",{"version":PROTOCOL_VERSION,"source_sha256":source_hashes,
        "arms":arms,"routers":routers,"seeds":seeds,"role_sets":role_sets,"budget_per_arm":budget,
        "warmup_rule":"static, moving, and rechart maps share round-robin worker proposals over a map-free FlatPool and adaptive birth-rule sites; static_matched warm-up is max(ceil(.20*budget), matched capacity, 1), capped at budget-1; all warm-up calls are charged",
        "rechart_rule":"fixed-capacity redraw every ceil(.20*charged post-warm-up search budget) evaluations from that arm’s past finite descriptors only; remap and retain the best elite per new cell; log collisions and skipped redraws",
        "static_siting":"default capacity uses the adaptive birth rule on its charged map-free warm-up cloud; static arms must pass fixed-geometry audit, while all non-adaptive maps must pass contemporaneous mean nearest-centre quantization error <= niche radius",
        "scaler_and_null":"one development-only calibration shared by all arms and seeds; separate preprocessing cost"})
    calibration=calibrate(panel,config,Engine(panel.features,cache_size=64))
    _write_json(root/"calibration.json",calibration)
    for role_set in role_sets:
        for seed in seeds:
            for router in routers:
                ordered=(["adaptive"] if "adaptive" in arms else [])+[a for a in arms if a!="adaptive"]
                adaptive_capacity=None
                for arm in ordered:
                    base=root if role_set=="all" else root/f"roles-{role_set}"
                    arm_dir=base/f"seed-{seed}"/arm/router
                    try:
                        summary=run_arm(panel,config,seed=seed,budget=budget,arm=arm,router_method=router,
                            calibration=calibration,output_dir=arm_dir,static_capacity=adaptive_capacity,
                            enabled_roles=ROLE_SETS[role_set])
                    except ProtocolViolation as error:
                        summary={"status":"invalid_protocol","protocol_version":PROTOCOL_VERSION,
                            "arm":arm,"router":router,"seed":seed,"role_set":role_set,
                            "budget":budget,"reason":str(error)}
                        _write_json(arm_dir/"failure.json",summary)
                        print(f"[{arm}/{router}/seed{seed}] invalid protocol: {error}",flush=True)
                    summary["role_set"]=role_set
                    summaries.append(summary)
                    if arm=="adaptive" and summary["status"]=="complete":adaptive_capacity=int(summary["archive"]["final_sites"])
                    _write_json(root/"experiment_progress.json",{"runs":summaries,"finished_configurations":len(summaries),
                        "planned_configurations":len(role_sets)*len(seeds)*len(routers)*len(arms)})
    _write_json(root/"experiment_summary.json",{"protocol_version":PROTOCOL_VERSION,"runs":summaries,"data_manifest":panel.manifest,
        "limitations":["heuristic_queen is not the unavailable distilled model","execution costs are explicit assumptions, not observed quotes","fixed basket survivorship and source publication-time leakage are not fully resolved"]})
    return {"output_dir":str(root),"runs":summaries}

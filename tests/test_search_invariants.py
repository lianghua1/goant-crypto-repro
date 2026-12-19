from pathlib import Path
import numpy as np

from goant_crypto.archive import FlatPool, MentalMap
from goant_crypto.genome import Genome
from goant_crypto.search import _effective_yield


def test_static_site_sampler_has_exact_zero_and_no_duplicate_sites():
    descriptors=np.array([[0,0,0,0,0,0],[0,0,0,0,0,0],[1,1,1,1,1,1]],float)
    assert MentalMap.farthest_sites(descriptors,0,101).shape==(0,6)
    sites=MentalMap.farthest_sites(descriptors,48,101)
    assert sites.shape==(2,6)
    assert len(np.unique(sites,axis=0))==2


def test_flat_pool_keeps_unique_best_elites_without_niches():
    pool=FlatPool()
    a=Genome("feature",parameter="ret_1")
    b=Genome("feature",parameter="ret_4")
    assert pool.update(np.zeros(6),a,1.0,0)==(None,True,True)
    assert pool.update(np.zeros(6),a,0.5,1)==(None,False,False)
    assert pool.update(np.zeros(6),a,2.0,2)==(None,False,True)
    assert pool.update(np.zeros(6),b,1.5,3)==(None,True,True)
    assert [e.score for _,e in pool.elites()]==[2.0,1.5]
    assert pool.mutual_neighbor_pairs()==[]
    assert pool.audit()["mode"]=="flat_greedy_pool"


def _record(record_id,score,signal):
    return {"record_id":record_id,"signal":np.asarray(signal,float),
            "evaluation":{"score":score,"accepted":True}}


def test_effective_yield_uses_pairwise_complete_rank_correlations():
    records=[
        _record(1,3.0,[1,2,3,np.nan]),
        _record(2,2.0,[3,1,2,4]),
        _record(3,1.0,[3,2,1,np.nan]),
    ]
    result=_effective_yield(records,0.0,0.70)
    # The first two have |rho|=.5 on three overlapping points; the third
    # duplicates the first in reverse rank and is therefore excluded.
    assert result["selected_record_ids"]==[1,2]
    assert result["effective_yield"]==2
    assert result["min_pairwise_observations"]==3
    assert result["correlation_policy"].startswith("pairwise complete")


def test_undefined_pairwise_correlation_is_conservatively_redundant():
    records=[_record(1,3.0,[1,2,np.nan,np.nan]),_record(2,2.0,[2,1,3,4])]
    result=_effective_yield(records,0.0,0.70)
    assert result["selected_record_ids"]==[1]
    assert result["max_abs_spearman_among_qualified"]==1.0
    assert result["min_pairwise_observations"]==2

def test_static_map_records_out_of_bounds_without_mutating_geometry():
    center=np.zeros(6)
    archive=MentalMap(radius=0.65,allow_new=False,initial_centers=np.array([center]))
    genome=Genome("feature",parameter="ret_1")
    idx,born,improved=archive.update(np.ones(6),genome,1.0,0)
    audit=archive.audit(np.array([center]))
    assert idx==0 and not born and improved
    assert audit["initial_sites"]==audit["final_sites"]==1
    assert audit["out_of_bounds_candidates"]==1
    assert audit["nodes_created"]==audit["nodes_deleted"]==0
    assert audit["merges_splits_refits"]==audit["center_move_events"]==0
    assert audit["fixed_center_invariant_holds"]


def test_moving_archive_uses_birth_position_to_decide_new_cells():
    centers=np.zeros((1,6))
    archive=MentalMap(radius=0.65,allow_new=True,moving_centers=True,initial_centers=centers)
    genome=Genome("feature",parameter="ret_1")
    archive.update(np.full(6,0.2),genome,1.0,0)
    idx,born,_=archive.update(np.full(6,0.4),genome,2.0,1)
    assert born and idx==1
    audit=archive.audit(centers)
    assert audit["nodes_created"]==1
    assert audit["center_move_events"]==1
    assert audit["moving_center_drift_observed"]


def test_adaptive_birth_sites_replays_radius_rule_on_ordered_build_cloud():
    points=np.array([[0.0]*6,[0.2]*6,[1.0]*6,[1.2]*6,[2.1]*6])
    sites=MentalMap.adaptive_birth_sites(points,0.65)
    assert np.allclose(sites,points[[0,2,4]])


def test_router_never_allocates_to_a_disabled_role():
    from goant_crypto.workers import Router
    router=Router("round_robin",101,enabled_roles=("Explorer","Connector"))
    selected=[router.choose(None)[0] for _ in range(8)]
    assert set(selected)=={"Explorer","Connector"}
    assert router.state.pulls["Exploiter"]==0


def test_router_rejects_an_empty_role_set():
    from goant_crypto.workers import Router
    try:
        Router("ucb",101,enabled_roles=())
    except ValueError as exc:
        assert "non-empty subset" in str(exc)
    else:
        raise AssertionError("empty role set must fail")


def test_rechart_moves_geometry_but_preserves_best_elite_per_new_cell():
    archive=MentalMap(radius=0.65,rechart_enabled=True,
        initial_centers=np.array([[0.0,0.0],[0.01,0.01]]))
    low=Genome("feature",parameter="ret_1")
    high=Genome("feature",parameter="ret_4")
    archive.update(np.array([0.0,0.0]),low,1.0,1)
    archive.update(np.array([0.01,0.01]),high,2.0,2)
    past=np.array([[5.0,5.0],[5.1,5.1]])
    assert archive.rechart(past,101,record_id=9)
    assert len(archive.niches)==2
    assert len(archive.occupied)==1
    elite=archive.niches[archive.occupied[0]].elite
    assert elite is not None and elite.score==2.0 and elite.record_id==2
    audit=archive.audit(np.array([[0.0,0.0],[0.01,0.01]]))
    assert audit["rechart_events"]==1
    assert audit["rechart_elite_collisions"]==1
    assert audit["merges_splits_refits"]==1
    assert audit["mode"]=="rechart"
    assert not audit["fixed_center_invariant_holds"]


def test_rechart_arm_charges_warmup_and_locks_development_before_oos(tmp_path,monkeypatch):
    from types import SimpleNamespace
    import json
    import goant_crypto.search as search
    from goant_crypto.config import Config
    from goant_crypto.data import Panel

    panel=Panel(timestamps=np.arange(20,dtype=np.int64),symbols=("A","B"),
        features={"ret_1":np.zeros((20,2))},returns=np.zeros((20,2)),
        quote_volume=np.full((20,2),10_000.),funding=np.zeros((20,2)),
        valid=np.ones((20,2),bool),dev=np.r_[np.ones(12,bool),np.zeros(8,bool)],
        oos=np.r_[np.zeros(12,bool),np.ones(8,bool)],manifest={"fixture":True})
    config=Config(root=tmp_path,bars_dir=tmp_path,bookdepth_dir=tmp_path,
        output_dir=tmp_path,symbols=("A","B"),include_l2=False,budget=10,
        niche_radius=0.65,minimum_cross_section=1)
    counter={"calls":0,"oos":0}
    out=tmp_path/"rechart-run"
    def fake_evaluate(panel,genome,config,*,split="development",trials=None,engine=None):
        counter["calls"]+=1
        if split=="oos":
            counter["oos"]+=1
            assert (out/"locked_development_population.json").is_file()
        x=counter["calls"]*.001
        desc=np.arange(1,7,dtype=float)*x
        signal=np.stack([np.sin(np.arange(12)+counter["calls"]),
                         np.cos(np.arange(12)*.7+counter["calls"])],axis=1)
        metrics={"score":5.0,"accepted":True,"rejections":[],"rank_ic":.1,
                 "net_cumulative_return":.01,"execution_data_coverage":1.0}
        return SimpleNamespace(metrics=metrics,descriptor=desc,signal=signal)
    monkeypatch.setattr(search,"evaluate",fake_evaluate)
    calibration={"median":np.zeros(6),"scale":np.ones(6),"q_floor":0.0}
    result=search.run_arm(panel,config,seed=101,budget=10,arm="rechart",
        router_method="round_robin",calibration=calibration,output_dir=out)
    assert result["status"]=="complete"
    assert result["evaluations"]==10 and result["warmup_evaluations"]==2
    assert result["rechart_interval_search_evaluations"]==2
    assert result["archive"]["rechart_events"]==3
    assert result["archive"]["geometry_generation"]==3
    assert [event["record_id"] for event in result["archive"]["rechart_history"]]==[3,5,7]
    assert [event["unique_past_descriptors"] for event in result["archive"]["rechart_history"]]==[4,6,8]
    assert result["static_admissibility"]["static_invariants_hold"] is None
    assert result["static_admissibility"]["quantization_admissible"]
    assert counter["oos"]>0
    warm_rows=[json.loads(line) for line in (out/"warmup_evaluations.jsonl").read_text().splitlines()]
    assert len(warm_rows)==2 and all(r["phase"]=="neutral_map_free_warmup" for r in warm_rows)
    rows=[json.loads(line) for line in (out/"evaluations.jsonl").read_text().splitlines()]
    assert len(rows)==10
    assert [r["map_generation"] for r in rows]==[0,0,0,0,1,1,2,2,3,3]
    locked=json.loads((out/"locked_development_population.json").read_text())
    oos=json.loads((out/"locked_oos_population.json").read_text())
    assert locked["selection"].endswith("before any OOS evaluation")
    assert len(locked["factors"])==len(oos["factors"])>0





def test_zero_capacity_matched_static_fails_before_spending_calls(tmp_path,monkeypatch):
    from types import SimpleNamespace
    import pytest
    import goant_crypto.search as search
    from goant_crypto.search import ProtocolViolation

    def should_not_evaluate(*args,**kwargs):
        raise AssertionError("zero-capacity control must be rejected before warm-up")
    monkeypatch.setattr(search,"evaluate",should_not_evaluate)
    output=tmp_path/"zero-static"
    with pytest.raises(ProtocolViolation,match="zero-site adaptive archive"):
        search.run_arm(SimpleNamespace(features={}),SimpleNamespace(),seed=101,budget=10,
            arm="static_matched",router_method="ucb",calibration={},output_dir=output,static_capacity=0)
    assert not output.exists()

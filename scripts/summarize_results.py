from __future__ import annotations
import argparse
import csv
import json
from collections import Counter
from pathlib import Path

FIELDS=("arm","router","seed","status","budget","warmup_evaluations","accepted_candidates",
        "admission_rate","effective_yield","quality_weighted_yield","q_floor",
        "locked_oos_population_size","oos_mean_score","final_sites","occupied_niches",
        "rechart_events","rechart_skipped_events","quantization_error_mean",
        "mean_execution_coverage","mean_net_return","mean_spread_bps_proxy","mean_abs_rank_ic","mean_t_dsr","mean_positive_daily_fraction","top_rejections","locked_dev_oos_selection_match","failure_reason")

def runs_from(root:Path)->list[dict]:
    for name in ("experiment_progress.json","experiment_summary.json"):
        path=root/name
        if path.is_file():
            raw=json.loads(path.read_text(encoding="utf-8"))
            return raw.get("runs",[])
    runs=[]
    for path in root.glob("seed-*/*/*/summary.json"):
        raw=json.loads(path.read_text(encoding="utf-8"));raw.setdefault("status","complete");runs.append(raw)
    for path in root.glob("seed-*/*/*/failure.json"):
        raw=json.loads(path.read_text(encoding="utf-8"));raw.setdefault("status","invalid_protocol");runs.append(raw)
    return runs

def row_for(root:Path,run:dict)->dict:
    archive=run.get("archive") or {};admissibility=run.get("static_admissibility") or {}
    role_set=run.get("role_set","all");base=root if role_set=="all" else root/f"roles-{role_set}"
    eval_path=base/f"seed-{run.get('seed')}"/str(run.get("arm"))/str(run.get("router"))/"evaluations.jsonl"
    rejection_counts=Counter();coverage=[];net=[];spread=[];rank=[];dsr=[];positive_days=[]
    if eval_path.is_file():
        with eval_path.open(encoding="utf-8") as stream:
            for line in stream:
                item=json.loads(line);rejection_counts.update(item.get("rejections",[]))
                if item.get("execution_data_coverage") is not None:coverage.append(float(item["execution_data_coverage"]))
                if item.get("net_cumulative_return") is not None:net.append(float(item["net_cumulative_return"]))
                if item.get("effective_spread_bps_proxy") is not None:spread.append(float(item["effective_spread_bps_proxy"]))
                if item.get("rank_ic") is not None:rank.append(float(item["rank_ic"]))
                if item.get("t_dsr") is not None:dsr.append(float(item["t_dsr"]))
                if item.get("positive_daily_fraction") is not None:positive_days.append(float(item["positive_daily_fraction"]))
    locked_path=base/f"seed-{run.get('seed')}"/str(run.get("arm"))/str(run.get("router"))/"locked_development_population.json"
    oos_path=base/f"seed-{run.get('seed')}"/str(run.get("arm"))/str(run.get("router"))/"locked_oos_population.json"
    locked_ok=False
    if locked_path.is_file() and oos_path.is_file():
        lock=json.loads(locked_path.read_text(encoding="utf-8"));oos=json.loads(oos_path.read_text(encoding="utf-8"))
        locked_ids=[item.get("record_id") for item in lock.get("factors",[])]
        oos_ids=[item.get("record_id") for item in oos.get("factors",[])]
        locked_ok=(lock.get("selection")=="development effective-yield; saved before any OOS evaluation"
                   and locked_ids==oos_ids
                   and all(item.get("oos_score") is not None for item in oos.get("factors",[])))
    return {"arm":run.get("arm"),"router":run.get("router"),"seed":run.get("seed"),
        "status":run.get("status"),"budget":run.get("budget"),
        "warmup_evaluations":run.get("warmup_evaluations"),"accepted_candidates":run.get("accepted_candidates"),
        "admission_rate":run.get("admission_rate"),"effective_yield":run.get("effective_yield"),
        "quality_weighted_yield":run.get("quality_weighted_yield"),"q_floor":run.get("q_floor"),
        "locked_oos_population_size":run.get("locked_oos_population_size"),"oos_mean_score":run.get("oos_mean_score"),
        "final_sites":archive.get("final_sites"),"occupied_niches":archive.get("occupied_niches"),
        "rechart_events":archive.get("rechart_events"),"rechart_skipped_events":archive.get("rechart_skipped_events"),
        "quantization_error_mean":admissibility.get("quantization_error_mean"),
        "mean_execution_coverage":sum(coverage)/len(coverage) if coverage else None,
        "mean_net_return":sum(net)/len(net) if net else None,
        "mean_spread_bps_proxy":sum(spread)/len(spread) if spread else None,
        "mean_abs_rank_ic":sum(abs(value) for value in rank)/len(rank) if rank else None,
        "mean_t_dsr":sum(dsr)/len(dsr) if dsr else None,
        "mean_positive_daily_fraction":sum(positive_days)/len(positive_days) if positive_days else None,
        "top_rejections":"; ".join(f"{key}:{count}" for key,count in rejection_counts.most_common(5)),
        "locked_dev_oos_selection_match":locked_ok if run.get("status")=="complete" else None,
        "failure_reason":run.get("reason")}

def main()->int:
    parser=argparse.ArgumentParser(description="Summarize an auditable GoAnt experiment batch.")
    parser.add_argument("root",type=Path,help="run directory containing experiment_progress.json or experiment_summary.json")
    parser.add_argument("--csv",type=Path,default=None,help="optional CSV output path")
    args=parser.parse_args();runs=sorted(runs_from(args.root),key=lambda r:(r.get("seed",0),r.get("router",""),r.get("arm","")))
    rows=[row_for(args.root,run) for run in runs]
    if not rows:print(f"No run summaries found in {args.root}");return 1
    if args.csv:
        args.csv.parent.mkdir(parents=True,exist_ok=True)
        with args.csv.open("w",newline="",encoding="utf-8-sig") as stream:
            writer=csv.DictWriter(stream,fieldnames=FIELDS);writer.writeheader();writer.writerows(rows)
        print(args.csv.resolve());return 0
    widths={name:max(len(name),*(len(str(row.get(name) if row.get(name) is not None else "")) for row in rows)) for name in FIELDS}
    print(" | ".join(name.ljust(widths[name]) for name in FIELDS));print("-+-".join("-"*widths[name] for name in FIELDS))
    for row in rows:print(" | ".join(str(row.get(name) if row.get(name) is not None else "").ljust(widths[name]) for name in FIELDS))
    return 0

if __name__=="__main__":raise SystemExit(main())

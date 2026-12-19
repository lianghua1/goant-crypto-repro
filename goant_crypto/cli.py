from __future__ import annotations
import argparse
from dataclasses import replace
import json
from pathlib import Path
import sys
from .config import Config
from .data import inventory,load_panel
from .search import ARMS,run_experiment,run_arm,calibrate,_write_json
from .genome import Engine


def make_parser()->argparse.ArgumentParser:
    p=argparse.ArgumentParser(prog="goant-crypto",description="Crypto-market GoAnt reproduction on local Parquet data")
    p.add_argument("--config",default="configs/crypto.toml")
    sub=p.add_subparsers(dest="command",required=True)
    a=sub.add_parser("audit",help="inspect local parquet inventory and verify the research panel")
    a.add_argument("--load-data",action="store_true",help="read the configured Parquet files and emit a manifest")
    a.add_argument("--last-days",type=int,default=None)
    r=sub.add_parser("run",help="run one search arm and one seed")
    r.add_argument("--arm",choices=ARMS,default="adaptive")
    r.add_argument("--router",choices=("ucb","round_robin","heuristic_queen"),default="ucb")
    r.add_argument("--seed",type=int,default=101)
    r.add_argument("--budget",type=int,default=None)
    r.add_argument("--last-days",type=int,default=None)
    r.add_argument("--calibration-genomes",type=int,default=None)
    r.add_argument("--null-genomes",type=int,default=None)
    r.add_argument("--output",default=None)
    m=sub.add_parser("matrix",help="run matched map ablations, routers and seeds")
    m.add_argument("--arms",default="adaptive,static,static_matched,moving,rechart,moving_adaptive,no_map")
    m.add_argument("--routers",default="ucb")
    m.add_argument("--seeds",default=None,help="comma-separated; default is config seeds")
    m.add_argument("--budget",type=int,default=None)
    m.add_argument("--last-days",type=int,default=None)
    m.add_argument("--calibration-genomes",type=int,default=None)
    m.add_argument("--null-genomes",type=int,default=None)
    m.add_argument("--output",default=None)
    m.add_argument("--role-sets",default="all",help="all, explorer, exploiter, connector, explorer_exploiter, explorer_connector, exploiter_connector")
    return p


def _override(c:Config,args:argparse.Namespace)->Config:
    d={}
    for k in ("budget","calibration_genomes","null_genomes"):
        v=getattr(args,k,None)
        if v is not None:d[k]=v
    return c.with_overrides(**d) if d else c


def main(argv:list[str]|None=None)->int:
    args=make_parser().parse_args(argv)
    cfg=Config.from_toml(args.config)
    cfg=_override(cfg,args)
    if args.command=="audit":
        info=inventory(cfg)
        if args.load_data:
            panel=load_panel(cfg,last_days=args.last_days)
            out={"inventory":info,"panel_manifest":panel.manifest}
            cfg.output_dir.mkdir(parents=True,exist_ok=True)
            suffix=f"-{args.last_days}d" if args.last_days is not None else ""
            dest=cfg.output_dir/f"latest_data_audit{suffix}.json"
            dest.write_text(json.dumps(out,indent=2,ensure_ascii=False),encoding="utf-8")
            print(json.dumps({"audit_file":str(dest),"inventory":info,"panel":{"hours":panel.manifest["hours"],"development_hours":panel.manifest["development_hours"],"oos_hours":panel.manifest["oos_hours"],"symbols":panel.manifest["symbols"]}},indent=2,ensure_ascii=False))
        else:print(json.dumps(info,indent=2,ensure_ascii=False))
        return 0
    budget=cfg.budget if args.budget is None else args.budget
    panel=load_panel(cfg,last_days=args.last_days)
    if budget<=0:raise ValueError("budget must be positive")
    if args.command=="run":
        cfg=cfg.with_overrides(budget=budget)
        output=Path(args.output) if args.output else cfg.output_dir
        seed=args.seed
        cal=calibrate(panel,cfg,Engine(panel.features,cache_size=64))
        run_dir=output/f"manual-{args.arm}-{args.router}-seed{seed}-budget{budget}"
        _write_json(run_dir/"data_manifest.json",panel.manifest)
        _write_json(run_dir/"calibration.json",{k:v for k,v in cal.items() if k!="calibration_descriptors"})
        result=run_arm(panel,cfg,seed=seed,budget=budget,arm=args.arm,router_method=args.router,calibration=cal,output_dir=run_dir)
        print(json.dumps({"output_dir":str(run_dir),"summary":result},indent=2,ensure_ascii=False))
        return 0
    arms=tuple(x.strip() for x in args.arms.split(",") if x.strip())
    routers=tuple(x.strip() for x in args.routers.split(",") if x.strip())
    seeds=tuple(int(x) for x in args.seeds.split(",")) if args.seeds else cfg.seeds
    role_sets=tuple(x.strip() for x in args.role_sets.split(",") if x.strip())
    result=run_experiment(panel,cfg,budget=budget,seeds=seeds,arms=arms,routers=routers,
                          output_dir=args.output,role_sets=role_sets)
    print(json.dumps({"output_dir":result["output_dir"],"run_count":len(result["runs"]),"runs":result["runs"]},indent=2,ensure_ascii=False))
    return 0

if __name__=="__main__":raise SystemExit(main())

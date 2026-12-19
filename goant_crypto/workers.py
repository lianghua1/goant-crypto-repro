from __future__ import annotations
from dataclasses import asdict, dataclass
import math
import numpy as np
from .archive import FlatPool, MentalMap
from .genome import Genome, crossover, mutate, random_genome

ROLES=("Explorer","Exploiter","Connector")

@dataclass
class RouteState:
    pulls: dict[str,int]
    reward_sum: dict[str,float]
    reward_square_sum: dict[str,float]
    last_new_niche: int
    last_improvement: int
    step: int

class Router:
    def __init__(self,method: str,seed: int,enabled_roles:tuple[str,...]=ROLES):
        if method not in ("ucb","round_robin","heuristic_queen"):
            raise ValueError(method)
        if not enabled_roles or len(set(enabled_roles))!=len(enabled_roles) or any(x not in ROLES for x in enabled_roles):
            raise ValueError("enabled_roles must be a non-empty subset of known roles")
        self.method=method;self.seed=seed;self.enabled_roles=tuple(r for r in ROLES if r in enabled_roles)
        self.state=RouteState({r:0 for r in ROLES},{r:0.0 for r in ROLES},{r:0.0 for r in ROLES},0,0,0)
        self.rng=np.random.default_rng(seed+771)

    def choose(self,archive: MentalMap|FlatPool|None)->tuple[str,dict]:
        s=self.state;roles=self.enabled_roles
        if self.method=="round_robin":
            role=roles[s.step%len(roles)]
        elif self.method=="ucb":
            unseen=[r for r in roles if s.pulls[r]==0]
            if unseen:role=unseen[0]
            else:
                total=sum(s.pulls[r] for r in roles)
                values={r:s.reward_sum[r]/s.pulls[r]+math.sqrt(2*math.log(max(total,1))/s.pulls[r]) for r in roles}
                role=max(roles,key=lambda r:(values[r],-ROLES.index(r)))
        else:
            niches=len(archive.occupied) if archive else 0
            stale=s.step-s.last_new_niche
            if "Explorer" in roles and (niches<4 or stale>=max(18,int(.08*max(s.step,1)))):
                role="Explorer"
            elif "Exploiter" in roles and s.step-s.last_improvement>=max(24,int(.12*max(s.step,1))):
                role="Exploiter"
            elif "Connector" in roles and len(archive.mutual_neighbor_pairs())>0:
                role="Connector"
            elif "Exploiter" in roles:
                role="Exploiter"
            elif "Explorer" in roles:
                role="Explorer"
            else:
                role="Connector"
        is_flat=bool(archive is not None and isinstance(archive,FlatPool))
        diagnostic={"router":self.method,"role":role,"enabled_roles":list(roles),"step":s.step,
            "pulls":dict(s.pulls),"mean_rewards":{r:(s.reward_sum[r]/s.pulls[r] if s.pulls[r] else 0.0) for r in ROLES},
            "niches":0 if is_flat else (len(archive.occupied) if archive else 0),
            "pool_elites":len(archive.occupied) if is_flat else None,
            "evaluations_since_new_niche":s.step-s.last_new_niche,
            "evaluations_since_improvement":s.step-s.last_improvement}
        s.pulls[role]+=1;s.step+=1
        return role,diagnostic

    def observe(self,role: str,reward: float,born: bool,improved: bool)->None:
        self.state.reward_sum[role]+=float(reward)
        self.state.reward_square_sum[role]+=float(reward)**2
        if born:self.state.last_new_niche=self.state.step
        if improved:self.state.last_improvement=self.state.step


def propose(role: str,rng: np.random.Generator,features: tuple[str,...],max_depth: int,
            archive: MentalMap|FlatPool|None)->Genome:
    if role=="Explorer" or archive is None:
        return random_genome(rng,features,max_depth)
    if role=="Exploiter":
        parents=archive.elites() if archive and archive.elites() else []
        if parents:
            ordered=sorted([e for _,e in parents],key=lambda e:e.score,reverse=True)
            elite=ordered[int(rng.integers(min(len(ordered),max(1,math.ceil(len(ordered)*.6)))))]
            return mutate(elite.genome,rng,features,max_depth,local=True)
        return random_genome(rng,features,max_depth)
    # Connector: recombine elites on mutually k-NN niches; fallback to global pool.
    if archive:
        edges=archive.mutual_neighbor_pairs()
        if edges:
            left,right=edges[int(rng.integers(len(edges)))]
            a,b=archive.niches[left].elite,archive.niches[right].elite
            if a and b:return crossover(a.genome,b.genome,rng,max_depth)
        parents=archive.elites()
        if len(parents)>=2:
            ids=rng.choice(len(parents),size=2,replace=False)
            return crossover(parents[int(ids[0])][1].genome,parents[int(ids[1])][1].genome,rng,max_depth)
    return random_genome(rng,features,max_depth)


def reward_for_candidate(score: float,accepted: bool,born: bool,improved: bool)->float:
    if not accepted:return 0.0
    return 0.15+0.25*math.tanh(max(score,0)/8)+0.35*float(born)+0.25*float(improved)

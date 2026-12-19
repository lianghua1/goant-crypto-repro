from __future__ import annotations
from dataclasses import dataclass
from collections import OrderedDict
import hashlib
import json
import numpy as np
import pandas as pd
from scipy.stats import rankdata

UNARY=("neg","abs","signed_log","rank","zscore","mean","std","delta","ema")
BINARY=("add","sub","mul","div","min","max")
WINDOWS=(2,4,8,16,24,48,96)

@dataclass(frozen=True)
class Genome:
    op: str
    children: tuple["Genome", ...] = ()
    parameter: str | int | float | None = None

    @property
    def depth(self) -> int:
        return 0 if not self.children else 1+max(c.depth for c in self.children)

    def to_dict(self) -> dict:
        return {"op":self.op,"children":[c.to_dict() for c in self.children],"parameter":self.parameter}

    @classmethod
    def from_dict(cls, obj: dict) -> "Genome":
        return cls(str(obj["op"]),tuple(cls.from_dict(c) for c in obj.get("children",[])),obj.get("parameter"))

    @property
    def key(self) -> str:
        return hashlib.sha256(json.dumps(self.to_dict(),sort_keys=True,separators=(",",":")).encode()).hexdigest()[:20]

    def __str__(self) -> str:
        if self.op=="feature": return str(self.parameter)
        if self.op=="const": return str(self.parameter)
        args=",".join(map(str,self.children))
        return f"{self.op}({args}{','+str(self.parameter) if self.parameter is not None else ''})"


def cross_rank(values: np.ndarray) -> np.ndarray:
    finite=np.isfinite(values)
    ranked=rankdata(np.where(finite,values,np.inf),axis=1,method="average")
    return np.where(finite,ranked,np.nan)


class Engine:
    def __init__(self, features: dict[str,np.ndarray], cache_size: int=32):
        self.features=features
        self.shape=next(iter(features.values())).shape
        self.cache: OrderedDict[str,np.ndarray]=OrderedDict()
        self.cache_size=cache_size

    def run(self,g: Genome) -> np.ndarray:
        key=g.key
        if key in self.cache:
            self.cache.move_to_end(key)
            return self.cache[key]
        if g.op=="feature":
            if str(g.parameter) not in self.features: raise ValueError(f"Unknown feature {g.parameter}")
            return self.features[str(g.parameter)]
        if g.op=="const": return np.full(self.shape,float(g.parameter),dtype=np.float32)
        args=[self.run(c) for c in g.children]
        with np.errstate(divide="ignore",invalid="ignore",over="ignore"):
            if g.op=="neg": y=-args[0]
            elif g.op=="abs": y=np.abs(args[0])
            elif g.op=="signed_log": y=np.sign(args[0])*np.log1p(np.abs(args[0]))
            elif g.op=="rank": y=cross_rank(args[0])
            elif g.op in ("mean","std","delta","zscore","ema"):
                w=int(g.parameter)
                if w not in WINDOWS: raise ValueError(f"Invalid window {w}")
                f=pd.DataFrame(args[0])
                if g.op=="mean": y=f.rolling(w,min_periods=w).mean().to_numpy()
                elif g.op=="std": y=f.rolling(w,min_periods=w).std(ddof=0).to_numpy()
                elif g.op=="delta": y=(f-f.shift(w)).to_numpy()
                elif g.op=="ema": y=f.ewm(span=w,adjust=False,min_periods=w).mean().to_numpy()
                else:
                    r=f.rolling(w,min_periods=w)
                    y=((f-r.mean())/r.std(ddof=0).replace(0,np.nan)).to_numpy()
            elif g.op=="add": y=args[0]+args[1]
            elif g.op=="sub": y=args[0]-args[1]
            elif g.op=="mul": y=args[0]*args[1]
            elif g.op=="div": y=np.divide(args[0],args[1],out=np.full(self.shape,np.nan,dtype=np.float32),where=np.abs(args[1])>1e-8)
            elif g.op=="min": y=np.minimum(args[0],args[1])
            elif g.op=="max": y=np.maximum(args[0],args[1])
            else: raise ValueError(f"Unknown operator {g.op}")
        y=np.asarray(y,dtype=np.float32)
        y=np.where(np.isfinite(y),np.clip(y,-1e10,1e10),np.nan).astype(np.float32)
        self.cache[key]=y
        if len(self.cache)>self.cache_size:self.cache.popitem(last=False)
        return y


def random_genome(rng: np.random.Generator,features: tuple[str,...],max_depth: int=5) -> Genome:
    if max_depth<=0 or rng.random()<0.32:
        return Genome("feature",parameter=str(rng.choice(features)))
    if rng.random()<0.60:
        op=str(rng.choice(UNARY))
        return Genome(op,(random_genome(rng,features,max_depth-1),),int(rng.choice(WINDOWS)) if op in ("mean","std","delta","zscore","ema") else None)
    op=str(rng.choice(BINARY))
    return Genome(op,tuple(random_genome(rng,features,max_depth-1) for _ in range(2)))


def nodes(g: Genome, path: tuple[int,...]=()) -> list[tuple[tuple[int,...],Genome]]:
    out=[(path,g)]
    for i,c in enumerate(g.children):out.extend(nodes(c,path+(i,)))
    return out


def replace_subtree(g: Genome,path: tuple[int,...],new: Genome) -> Genome:
    if not path:return new
    c=list(g.children)
    c[path[0]]=replace_subtree(c[path[0]],path[1:],new)
    return Genome(g.op,tuple(c),g.parameter)


def mutate(g: Genome,rng: np.random.Generator,features: tuple[str,...],max_depth: int=5,local: bool=False) -> Genome:
    choices=nodes(g)
    path,node=choices[int(rng.integers(len(choices)))]
    if local:
        if node.op=="feature": new=Genome("feature",parameter=str(rng.choice(features)))
        elif node.op in ("mean","std","delta","zscore","ema"):
            w=WINDOWS.index(int(node.parameter)); w=int(np.clip(w+int(rng.choice([-1,1])),0,len(WINDOWS)-1))
            new=Genome(node.op,node.children,WINDOWS[w])
        elif len(node.children)==1:new=Genome("neg",(node,)) if rng.random()<.4 else node.children[0]
        elif len(node.children)==2:new=Genome(str(rng.choice(BINARY)),node.children)
        else:new=random_genome(rng,features,max_depth-len(path))
    else:new=random_genome(rng,features,max_depth-len(path))
    result=replace_subtree(g,path,new)
    return result if result.depth<=max_depth else g


def crossover(a: Genome,b: Genome,rng: np.random.Generator,max_depth: int=5) -> Genome:
    aa,bb=nodes(a),nodes(b)
    for _ in range(12):
        path,_=aa[int(rng.integers(len(aa)))]; _,node=bb[int(rng.integers(len(bb)))]
        out=replace_subtree(a,path,node)
        if out.depth<=max_depth:return out
    return a

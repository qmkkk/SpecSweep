"""Run on the A100 in the SpecSweep checkout. No local embeddings are read."""
import sys, time, hashlib, json, argparse, os
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.hypergraph import load_hgr, Hypergraph
from src.affine_sweep import AffineSweep
from src.origin_baseline import Origin
from src.spectral import solve

CORE="sparcT1_core neuron stereo_vision segmentation dart openCV".split()

def directions(device):
    axes=np.eye(36)
    i,j=np.triu_indices(12,1)
    u=np.vstack((axes,axes[i]+axes[j],axes[i]-axes[j],np.random.default_rng(42).normal(size=(344,36))))
    return torch.as_tensor(u/np.linalg.norm(u,axis=1,keepdims=True),device=device,dtype=torch.float32)

def compare(name,g,x):
    orig=Origin(g,.02,device=x.device)
    sweeps=[AffineSweep.from_graph(g,x,e,chunk=32) for e in (.02,.20)]
    out=[]
    for u in directions(x.device).split(32):
        labels=((u@x.T)>0).T.byte()
        counts=orig.counts(labels)
        zero=((counts>0)&(counts<orig.degree)).sum(0)
        sizes=labels.sum(0)
        out.append(torch.stack([sizes,zero]+[s(u)[0] for s in sweeps],dim=1))
    a=torch.cat(out).cpu().numpy()
    rows=[]
    for i,eps in enumerate((.02,.2)):
        lo,hi=g.bounds(eps)
        ok=(a[:,0]>=lo)&(a[:,0]<=hi)
        gap=a[ok,1]-a[ok,2+i]
        rows.append(dict(design=name,eps=eps,directions=len(a),origin_feasible=int(ok.sum()),strict=int((gap>0).sum()),ties=int((gap==0).sum()),violations=int((gap<0).sum())))
    return rows,a

def capture(g,x):
    # Illustrate one common direction. Keep every pin in the exact curve.
    xx=x[:,:2].cpu().numpy().astype(float)
    l,h=g.bounds(.02)
    options=[]
    for angle in np.arange(0,180,2):
        u=np.array([np.cos(np.radians(angle)),np.sin(np.radians(angle))])
        score=xx@u
        z=int((score<=0).sum())
        if not .3*g.n<z<.7*g.n:continue
        order=score.argsort(kind="stable")
        rank=np.empty_like(order)
        rank[order]=np.arange(g.n)
        pins=rank[g.e_cells]
        delta=np.bincount(np.minimum.reduceat(pins,g.e_ptr[:-1]),minlength=g.n)-np.bincount(np.maximum.reduceat(pins,g.e_ptr[:-1]),minlength=g.n)
        curve=np.r_[0,delta.cumsum()]
        t=l+curve[l:h+1].argmin()
        tau=score[order[t-1:t+1]].mean()
        if (score<=tau).sum()!=t:continue
        key=(not ((z<l or z>h) and curve[z]>curve[t]),curve[t])
        if not options or key<options[0]:
            options=[key,dict(x=xx,u=u,t=t,z=z,curve=curve,l=l,h=h,tau=tau)]
    if not options:raise RuntimeError("No nondegenerate Fig. 1 direction")
    return options[1]

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--self-test",action="store_true")
    parser.add_argument("--server-results",type=Path,default=ROOT/"server_results")
    a=parser.parse_args()
    torch.set_num_threads(2)
    if a.self_test:
        rng=np.random.default_rng(42)
        g=Hypergraph(np.ones(100,np.int64),np.ones(45,np.int64),np.arange(0,181,4),rng.integers(100,size=180,dtype=np.int32))
        x=torch.tensor(rng.normal(size=(100,36)),dtype=torch.float32)
        rows,raw=compare("test",g,x)
        scores=(directions("cpu")@x.T).numpy()
        for i,score in enumerate(scores):
            ids=np.argsort(score,kind="stable")
            cuts=lambda labels:int(np.count_nonzero(np.ptp(labels[g.e_cells].reshape(45,4).astype(int),axis=1)))
            assert cuts(score>0)==raw[i,1]
            for j,(lo,hi) in enumerate([(48,52),(30,70)]):
                assert min(cuts(np.argsort(ids)<t) for t in range(lo,hi+1))==raw[i,2+j]
        assert sum(r["directions"] for r in rows)*6==6144 and not sum(r["violations"] for r in rows)
        print("PASS synthetic CPU replay, 512 directions x 2 bounds, no files written")
        return
    gpu=torch.cuda.get_device_name()
    if "A100" not in gpu.upper():raise SystemExit("Refusing non-A100 GPU: "+gpu)
    torch.backends.cuda.matmul.allow_tf32=False
    t=time.perf_counter()
    out=a.server_results/"frozen"
    out.mkdir(exist_ok=True,parents=True)
    rows=[];data={};sizes={}
    for suite in ["titan23","lhg"]:
        for p in (ROOT/"benchmarks"/(suite+"_full")).glob("*.hgr"):
            with p.open("rb") as f:sizes[p.stem]=int(f.readline().split()[1])
    for name in CORE:
        g=load_hgr(ROOT/"benchmarks/titan23_full"/(name+".hgr"))
        basis,_,res=solve(g,36,backend="cuda",seed=42,tol=5e-5)
        x=torch.as_tensor(basis,dtype=torch.float32,device="cuda")
        group,data[name]=compare(name,g,x)
        rows.extend(group)
        if name==CORE[0]:data.update(capture(g,x))
        print(name,group,flush=True)
    totals={k:sum(r[k] for r in rows) for k in ("directions","origin_feasible","strict","ties","violations")}
    if totals["directions"]!=6144 or totals["violations"]:raise RuntimeError(totals)
    file=out/"a100_profiles.npz"
    np.savez(file,**data)
    report=dict(gpu_name=gpu,seed=42,rows=rows,vertices=sizes,seconds=time.perf_counter()-t,profiles_sha256=hashlib.sha256(file.read_bytes()).hexdigest(),**totals)
    tmp=out/"dominance.tmp"
    tmp.write_text(json.dumps(report,indent=2))
    os.replace(tmp,out/"a100_matched_dominance.json")
    print(totals,report["seconds"])
if __name__=="__main__":main()


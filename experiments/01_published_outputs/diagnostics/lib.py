import json, math, subprocess, sys, tempfile, os, ast
from pathlib import Path
import numpy as np
R=Path(__file__).resolve().parents[3]/'external'
OFF=R/'DimABSA2026'; NCH=R/'nchellwig-dimabsa/results'
M={'M':'unsloth_Mistral-Small-3.2-24B-Instruct-2506-bnb-4bit','G':'unsloth_gemma-3-27b-it-bnb-4bit','Q':'unsloth_Qwen3-32B-unsloth-bnb-4bit'}
MD={'G':M['G'],'Q':'unsloth_Qwen3-32B-bnb-4bit'}
CORP=[('rus','restaurant'),('ukr','restaurant'),('tat','restaurant'),('eng','restaurant'),('eng','laptop'),('jpn','hotel'),('zho','restaurant'),('zho','laptop')]
LK={2:'Triplet',3:'Quadruplet'}; KF={2:('Aspect','Opinion'),3:('Aspect','Opinion','Category')}
def rj(p): return [json.loads(l) for l in open(p,encoding='utf-8') if l.strip()]
def goldpath(t,l,d,split): return OFF/f'task-dataset/track_a/subtask_{t}/{l}/{l}_{d}_{split}_task{t}.jsonl'
def anspath(t,l,d,split,m,seed,i,g='no'):
    b= NCH/'results_dev-train'/MD[m] if split=='dev' else NCH/f'results_test-train_dev/{seed}'/M[m]
    return b/f'{t}_{l}_{d}_0_temp0.8_{g}_guidance_run{i}.jsonl'
DM=math.sqrt(128)
def dump(name,obj):
    """Числа для отчёта run.py: рядом со скриптом, <name>.json"""
    Path(__file__).with_name(name+'.json').write_text(json.dumps(obj,ensure_ascii=False,indent=1,default=float)+'\n',encoding='utf-8')
class Corpus:
    """models: список (имя, seed, guidance); все ответы в одной матрице кандидатов."""
    def __init__(s,t,l,d,split,pools,n=15):
        s.t,s.l,s.d,s.split=t,l,d,split
        s.gp=goldpath(t,l,d,split); g=rj(s.gp); s.gold=g
        ids=[r['ID'] for r in g]; assert len(set(ids))==len(ids)
        s.ids=ids; sidx={x:i for i,x in enumerate(ids)}
        rev=[x.rsplit(':',1)[0] if ':' in x else x for x in ids]
        ur={}; s.srev=np.array([ur.setdefault(x,len(ur)) for x in rev]); s.revnames=list(ur); s.nr=len(ur)
        s.pool={}; recs=[]; col=0; cand={}; s.bad=0
        for name,(m,seed,gd) in pools.items():
            s.pool[name]=np.arange(col,col+n)
            for i in range(n):
                rows=rj(anspath(t,l,d,split,m,seed,i,gd))
                assert [r['ID'] for r in rows]==ids or sorted(r['ID'] for r in rows)==sorted(ids),(name,i)
                for r in rows:
                    seen=set()
                    for q in r[LK[t]]:
                        k=(sidx[r['ID']],)+tuple(q[f] for f in KF[t])
                        if k in seen: s.bad+=1; continue
                        seen.add(k); v,a=map(float,q['VA'].split('#'))
                        recs.append((cand.setdefault(k,len(cand)),col,v,a))
                col+=1
        s.cand=list(cand); nc=len(cand); s.na=col
        s.P=np.zeros((nc,col)); s.V=np.zeros((nc,col)); s.A=np.zeros((nc,col))
        for c,j,v,a in recs: s.P[c,j]=1; s.V[c,j]=v; s.A[c,j]=a
        s.csent=np.array([k[0] for k in s.cand]); s.crev=s.srev[s.csent]
        low={}; s.clow=np.array([low.setdefault((k[0],)+tuple(x.lower() for x in k[1:]),len(low)) for k in s.cand])
        s.nlow=len(low)
        gl=[];gv=[];gr=[]
        s.ng=np.zeros(s.nr)
        for r in g:
            i=sidx[r['ID']]
            for q in r[LK[t]]:
                k=(i,)+tuple(q[f].lower() for f in KF[t]); gl.append(low.get(k,-1)); gv.append(tuple(map(float,q['VA'].split('#')))); gr.append(s.srev[i]); s.ng[s.srev[i]]+=1
        s.gl=np.array(gl); s.gv=np.array(gv); s.gr=np.array(gr)
        s.hit=np.zeros(nc,bool); s.hit[np.isin(s.clow,s.gl[s.gl>=0])]=True
    def vote(s,cols,thr,shift=None):
        """-> sel mask, v, a ; shift: массив по столбцам или число (после среднего)"""
        n=s.P[:,cols].sum(1); sel=n>=thr
        d=np.maximum(n,1)
        v=s.V[:,cols].sum(1)/d; a=s.A[:,cols].sum(1)/d
        if shift is not None: a=np.clip(a-shift,1,9)
        return sel,np.round(v+1e-12,2),np.round(a+1e-12,2)
    def counts(s,sel,v,a):
        """по отзывам: cTP, npred, ngold, TP(пары), sum err A"""
        out=np.zeros((s.nr,5)); out[:,2]=s.ng
        np.add.at(out[:,1],s.crev[sel],1)
        nl=np.bincount(s.clow[sel],minlength=s.nlow); rep=np.full(s.nlow,-1); rep[s.clow[sel]]=np.where(sel)[0]
        ok=(s.gl>=0)&(nl[s.gl]==1); c=rep[s.gl[ok]]; gv=s.gv[ok]
        q=1-np.hypot(v[c]-gv[:,0],a[c]-gv[:,1])/DM; q[(v[c]<1)|(v[c]>9)|(a[c]<1)|(a[c]>9)]=0
        np.add.at(out[:,0],s.gr[ok],np.maximum(q,0)); np.add.at(out[:,3],s.gr[ok],1); np.add.at(out[:,4],s.gr[ok],a[c]-gv[:,1])
        return out
    def run(s,cols,thr,shift=None): return s.counts(*s.vote(cols,thr,shift))
    def official(s,sel,v,a):
        by={i:[] for i in s.ids}
        for c in np.where(sel)[0]:
            k=s.cand[c]; by[s.ids[k[0]]].append({**dict(zip(KF[s.t],k[1:])),'VA':'%.2f#%.2f'%(v[c],a[c])})
        f=tempfile.NamedTemporaryFile('w',suffix='.jsonl',delete=False,encoding='utf-8')
        for i in s.ids: f.write(json.dumps({'ID':i,LK[s.t]:by[i]},ensure_ascii=False)+'\n')
        f.close()
        o=subprocess.run([sys.executable,'-I','-X','utf8',str(OFF/'evaluation_script/metrics_subtask_1_2_3.py'),'-t',str(s.t),'-p',f.name,'-g',str(s.gp)],capture_output=True,text=True).stdout
        os.unlink(f.name); return ast.literal_eval(o.rsplit('Final Results: ',1)[1].strip())
def f1(c): x=c.sum(0); return 200*x[0]/(x[1]+x[2])
def summ(c):
    x=c.sum(0); return dict(cF1=200*x[0]/(x[1]+x[2]),F1=200*x[3]/(x[1]+x[2]),P=100*x[3]/x[1],R=100*x[3]/x[2],VA=100*x[0]/x[3],n=x[1],TP=x[3],dA=x[4]/x[3])
def mean(L): return {k:float(np.mean([d[k] for d in L])) for k in L[0]}
def fmt(d): return ' '.join(f'{k}={v:.2f}' for k,v in d.items())
def mixes(C,a,ka,b,kb,thr,S,rng,shift=None):
    return [C.run(np.r_[rng.choice(C.pool[a],ka,False),rng.choice(C.pool[b],kb,False)],thr,shift) for _ in range(S)]
def boot(A,B,nb=10000,seed=1,ids=None):
    """A,B: списки матриц counts. Разность средних cF1, бутстрэп по отзывам"""
    A=np.array(A);B=np.array(B); w=np.random.default_rng(seed).multinomial(A.shape[1],np.ones(A.shape[1])/A.shape[1],nb).astype(np.float32)
    def f(X):
        return np.mean([200*(w@x[:,0])/(w@(x[:,1]+x[:,2])) for x in X.astype(np.float32)],0)
    d=f(B)-f(A); return np.mean([f1(x) for x in B])-np.mean([f1(x) for x in A]),*np.quantile(d,[.025,.975])

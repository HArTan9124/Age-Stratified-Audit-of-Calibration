import sys, json, os, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from common import *
ix=np.load(f'{EXP}/split_index.npz'); PID=ix['patient_id_test'] if 'patient_id_test' in ix.files else None
def ece(y,p,nb=15):
    e=np.linspace(0,1,nb+1); i=np.clip(np.digitize(p,e)-1,0,nb-1); out=0
    for b in range(nb):
        m=i==b
        if m.any(): out+=m.sum()/len(p)*abs(y[m].mean()-p[m].mean())
    return out
def run(mem, wsplit, rule, rng_seed=0, boot=True):
    w,p,pc,T=ensemble(mem,wsplit)
    th = thr_submitted if rule=='submitted' else (lambda a,b: thr_valid(a,b)[0])
    g=th(pc['cal'],Y['cal'])
    mt={b:th(pc['cal'][BAND['cal']==b],Y['cal'][BAND['cal']==b]) for b in BANDS}
    inf={b:thr_valid(pc['cal'][BAND['cal']==b],Y['cal'][BAND['cal']==b])[1] for b in BANDS}
    yt,pt,bt,at=Y['test'],pc['test'],BAND['test'],AGE['test']
    S={'global':(pt>=g).astype(int),'mondrian':np.zeros_like(yt)}
    for b in BANDS: S['mondrian'][bt==b]=(pt[bt==b]>=mt[b]).astype(int)
    exact=((pt>=.5)==yt).all(1).astype(float)
    res=dict(weights=w.tolist(),T=T.tolist(),auc=macro_auc(yt,p['test']),infeasible=inf,
             exact_overall=exact.mean())
    lab=yt.sum(1)>0
    for sch,P in S.items():
        rows={}
        for b in BANDS:
            m=bt==b; Pm,Ym=P[m],yt[m]; L=lab[m]
            rows[b]=dict(n=int(m.sum()),size=Pm.sum(1).mean(),excess=(Pm.sum(1)-Ym.sum(1)).mean(),
                full_cov_lab=(Pm[L]>=Ym[L]).all(1).mean(),
                cov={c:(Pm[Ym[:,k]==1,k].mean() if (Ym[:,k]==1).any() else np.nan) for k,c in enumerate(C)})
        sz=P.sum(1).astype(float)
        bm=[rows[b]['size'] for b in BANDS]
        res[sch]=dict(bands=rows, midpoint_slope=float(np.polyfit(MIDS,bm,1)[0]*10),
                      ols_slope=float(np.polyfit(at,sz,1)[0]*10), monotone=bool(all(np.diff(bm)>0)))
    res['exact']={b:exact[bt==b].mean() for b in BANDS}
    res['exact_slope_ols']=float(np.polyfit(at,exact,1)[0]*10)
    res['ece_uncal']={b:np.mean([ece(yt[bt==b,k],p['test'][bt==b,k]) for k in range(5)]) for b in BANDS}
    res['ece_cal']={b:np.mean([ece(yt[bt==b,k],pt[bt==b,k]) for k in range(5)]) for b in BANDS}
    if boot and PID is not None:  # patient-clustered bootstrap of OLS slopes
        rng=np.random.default_rng(rng_seed); up=np.unique(PID); pos={u:np.where(PID==u)[0] for u in up}
        bs={'global':[],'mondrian':[],'exact':[],'ece':[]}
        for _ in range(1000):
            idx=np.concatenate([pos[u] for u in rng.choice(up,len(up))])
            for sch in ('global','mondrian'): bs[sch].append(np.polyfit(at[idx],S[sch][idx].sum(1),1)[0]*10)
            bs['exact'].append(np.polyfit(at[idx],exact[idx],1)[0]*10)
            bs['ece'].append(np.polyfit(at[idx],np.abs(pt[idx]-yt[idx]).mean(1),1)[0]*10)
        res['cluster_ci']={k:[float(np.percentile(v,2.5)),float(np.percentile(v,97.5))] for k,v in bs.items()}
        res['absdiff_slope']=float(np.polyfit(at,np.abs(pt-yt).mean(1),1)[0]*10)
    return res
out={}
out['seed42_submitted']=run(members(42,42),'cal','submitted',boot=False)
out['seed42_corrected']=run(members(42,42),'val','valid')
out['seed42_validrule_calweights']=run(members(42,42),'cal','valid',boot=False)
for s in (1,7,13):
    out[f'seed{s}_nb13_corrected']=run(members(s,42),'val','valid',boot=False)
    out[f'seed{s}_nb14_corrected']=run(members(s,s),'val','valid',boot=False)
    out[f'seed{s}_nb14_submitted']=run(members(s,s),'cal','submitted',boot=False)
json.dump(out,open(os.environ.get('RERUN_OUT', str(pathlib.Path(__file__).resolve().parent/'corrected_results.json')),'w'),indent=1,default=float)
def show(k):
    r=out[k]; print(f'\n== {k}  w={np.round(r["weights"],4)}  AUC={r["auc"]:.4f}  exact={r["exact_overall"]:.4f}')
    print('   infeasible:',{b:v for b,v in r['infeasible'].items() if v})
    for sch in ('global','mondrian'):
        R=r[sch]; print(f'   {sch:8s} size',' / '.join(f'{R["bands"][b]["size"]:.2f}' for b in BANDS),
          f'| excess',' / '.join(f'{R["bands"][b]["excess"]:.2f}' for b in BANDS),
          f'| fullcov(lab)',' / '.join(f'{R["bands"][b]["full_cov_lab"]:.3f}' for b in BANDS),
          f'| ols {R["ols_slope"]:+.4f}/dec mono={R["monotone"]}')
    print('   exact',' / '.join(f'{r["exact"][b]:.3f}' for b in BANDS),
          '| ECE uncal',' / '.join(f'{r["ece_uncal"][b]:.4f}' for b in BANDS),
          '| ECE cal',' / '.join(f'{r["ece_cal"][b]:.4f}' for b in BANDS))
    if 'cluster_ci' in r: print('   cluster CIs',{k:np.round(v,4).tolist() for k,v in r['cluster_ci'].items()}, 'absdiff slope %.4f'%r['absdiff_slope'])
for k in out: show(k)
r=out['seed42_corrected']
print('\nPer-class coverage over positives, seed 42 corrected:')
for sch in ('global','mondrian'):
    for b in BANDS: print(f'  {sch:8s} {b:6s}',{c:round(v,3) for c,v in r[sch]['bands'][b]['cov'].items()})

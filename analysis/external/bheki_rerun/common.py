import numpy as np, pandas as pd, math
from scipy.optimize import minimize_scalar
from sklearn.metrics import roc_auc_score
# Paths only: the two absolute paths from the machine this was written on were
# replaced with this repository's own locations (override with RERUN_EXPORT_DIR /
# RERUN_META_CSV) so the script runs here. Nothing else in this file was changed.
import os, pathlib
_ROOT=pathlib.Path(__file__).resolve().parents[3]
EXP=os.environ.get('RERUN_EXPORT_DIR', str(_ROOT/'outputs'/'cached_probabilities'))
META=os.environ.get('RERUN_META_CSV', str(_ROOT/'data'/'processed'/'MASTER_RESEARCH_METADATA.csv'))
C=['NORM','MI','STTC','CD','HYP']; M=['DualBranchECGNet','InceptionTime1D','ResNet1D101']
BANDS=['<40','40-65','65-80','80+']; MIDS=np.array([32.5,52.5,72.5,85.0])
def band(a): return np.select([a<40,a<65,a<80],BANDS[:3],'80+')
d=pd.read_csv(META,low_memory=False)
ix=np.load(f'{EXP}/split_index.npz')
SPL={'val':'VALIDATION','cal':'CONFORMAL_CALIBRATION','test':'TEST'}
Y,AGE={},{}
for s,name in SPL.items():
    m=d[d.split==name].reset_index(drop=True)
    assert np.array_equal(m.ecg_id.values, ix[f'ecg_id_{s}']), s
    Y[s]=m[['is_'+c for c in C]].values.astype(int); AGE[s]=m.age.values.astype(float)
    assert np.array_equal(Y[s], ix[f'y_{s}'].astype(int)), s
BAND={s:band(AGE[s]) for s in AGE}
def load(seed): return np.load(f'{EXP}/probs_seed{seed:02d}.npz')
def members(seed_anchor, seed_others):
    a,o=load(seed_anchor),load(seed_others)
    return {m:{s:(a if m=='InceptionTime1D' else o)[f'p_{s}_{m}'] for s in SPL} for m in M}
def macro_auc(y,p): return float(np.mean([roc_auc_score(y[:,k],p[:,k]) for k in range(5)]))
EPS=1e-6
def logit(p): return np.log(np.clip(p,EPS,1-EPS)/np.clip(1-p,EPS,1-EPS))
def fit_T(z,y):
    def nll(T):
        p=np.clip(1/(1+np.exp(-z/T)),1e-7,1-1e-7); return -np.mean(y*np.log(p)+(1-y)*np.log(1-p))
    return float(minimize_scalar(nll,bounds=(0.25,5.0),method='bounded').x)
def ensemble(mem, weight_split):
    w=np.array([macro_auc(Y[weight_split],mem[m][weight_split]) for m in M]); w/=w.sum()
    p={s:sum(w[i]*mem[m][s] for i,m in enumerate(M)) for s in SPL}
    z={s:logit(p[s]) for s in SPL}
    T=np.array([fit_T(z['cal'][:,k],Y['cal'][:,k]) for k in range(5)])
    pc={s:1/(1+np.exp(-z[s]/T)) for s in SPL}
    return w,p,pc,T
# submitted (clipped) rule
def thr_submitted(p,y,alpha=0.10):
    t=np.zeros(5)
    for k in range(5):
        s=1-p[y[:,k]==1,k]; n=len(s)
        q=min(1.0,math.ceil((n+1)*(1-alpha))/n); t[k]=1-np.quantile(s,q,method='higher')
    return t
# valid rule
def thr_valid(p,y,alpha=0.10):
    t=np.zeros(5); inf=[]
    for k in range(5):
        s=np.sort(1-p[y[:,k]==1,k]); n=len(s); r=math.ceil((n+1)*(1-alpha))
        if n==0 or r>n: t[k]=-np.inf; inf.append(C[k])
        else: t[k]=1-s[r-1]
    return t,inf

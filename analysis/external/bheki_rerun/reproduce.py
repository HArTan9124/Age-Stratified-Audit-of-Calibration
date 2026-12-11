import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from common import *
mem=members(42,42)
w,p,pc,T=ensemble(mem,'cal')
print('weights',w.round(10)); print('T',T.round(3)); print('test AUC',macro_auc(Y['test'],p['test']))
g=thr_submitted(pc['cal'],Y['cal']); print('global thr',g.round(3))
mt={b:thr_submitted(pc['cal'][BAND['cal']==b],Y['cal'][BAND['cal']==b]) for b in BANDS}
for b in BANDS:
    m=BAND['test']==b
    print(b,'global %.4f mondrian %.4f'%((pc['test'][m]>=g).sum(1).mean(),(pc['test'][m]>=mt[b]).sum(1).mean()),
          'exact@0.5 cal %.3f uncal %.3f'%(((pc['test'][m]>=.5)==Y['test'][m]).all(1).mean(),((p['test'][m]>=.5)==Y['test'][m]).all(1).mean()))
print('overall exact@0.5 cal %.4f uncal %.4f'%(((pc['test']>=.5)==Y['test']).all(1).mean(),((p['test']>=.5)==Y['test']).all(1).mean()))

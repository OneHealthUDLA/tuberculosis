import pandas as pd, numpy as np
import statsmodels.api as sm
import statsmodels.formula.api as smf
from libpysal.weights import KNN
from esda.moran import Moran

d = pd.read_csv('/tmp/tbreanalisis/altitude_model_data.csv')
d['lpy'] = np.log(d.pyears)
coords = d[['x','y']].values
w = KNN.from_array(coords, k=6); w.transform='r'
W = np.array(w.full()[0]); W = (W+W.T)/2  # symmetrize
n = len(d)
M = np.eye(n) - np.ones((n,n))/n
evals, evecs = np.linalg.eigh(M @ W @ M)
idx = np.argsort(evals)[::-1]
evals, evecs = evals[idx], evecs[:,idx]
# candidatos: autovectores con autovalor positivo grande (MC positivo)
cand = [i for i in range(n) if evals[i] > 0.25*evals[0]]
print("candidatos ESF:", len(cand))

alpha = 0.09
base = 'deaths ~ alt_km + poverty + C(region)'
X = d.copy()
sel = []
def fit(formula, data):
    return smf.glm(formula, data=data, family=sm.families.NegativeBinomial(alpha=alpha), offset=data.lpy).fit()

m = fit(base, X)
mi = Moran(m.resid_deviance, w, permutations=999).I
# seleccion escalonada: anadir el EV que mas reduce |Moran I| residual
for step in range(15):
    best = None
    for i in cand:
        if i in sel: continue
        X[f'EV{i}'] = evecs[:,i]
        f2 = base + ' + ' + ' + '.join(f'EV{j}' for j in sel+[i])
        try:
            m2 = fit(f2, X)
            I2 = abs(Moran(m2.resid_deviance, w, permutations=0).I)
        except Exception:
            continue
        if best is None or I2 < best[1]:
            best = (i, I2)
    if best is None: break
    sel.append(best[0])
    f2 = base + ' + ' + ' + '.join(f'EV{j}' for j in sel)
    m = fit(f2, X)
    mi_now = Moran(m.resid_deviance, w, permutations=999)
    print(f"step {step+1}: +EV{best[0]} -> Moran I={mi_now.I:.4f} p={mi_now.p_sim:.3f}")
    if mi_now.p_sim > 0.10 and abs(mi_now.I) < 0.05:
        break

ci = m.conf_int()
print("\n=== NB + ESF (espacial) ===")
for v in ['alt_km','poverty']:
    rr, lo, hi = np.exp(m.params[v]), np.exp(ci.loc[v,0]), np.exp(ci.loc[v,1])
    print(f"{v:10s} RR={rr:.3f} ({lo:.3f}-{hi:.3f}) p={m.pvalues[v]:.4g}")
mif = Moran(m.resid_deviance, w, permutations=9999)
print(f"Moran final: I={mif.I:.4f}, p={mif.p_sim:.4f} | EVs usados: {len(sel)}")

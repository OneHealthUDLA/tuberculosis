import pandas as pd, numpy as np
import statsmodels.api as sm
import statsmodels.formula.api as smf
from libpysal.weights import KNN
from esda.moran import Moran

d = pd.read_csv("/sessions/adoring-magical-wozniak/mnt/Tuberculosis en Ecuador/analisis_altitud/canton_rates_pov.csv")
c = pd.read_csv("/sessions/adoring-magical-wozniak/mnt/outputs/centroids.csv")
d = d.merge(c[['code','x','y']], on='code', how='left')
print("cantones:", len(d), "| sin centroide:", d.x.isna().sum())
d = d.dropna(subset=['x','y','poverty','alt_km','pyears']).reset_index(drop=True)
print("analizados:", len(d), "| muertes totales:", d.deaths.sum())

# --- Poisson then NB (deaths ~ alt + poverty + region, offset log pyears)
d['lpy'] = np.log(d['pyears'])
f = 'deaths ~ alt_km + poverty + C(region)'
pois = smf.glm(f, data=d, family=sm.families.Poisson(), offset=d.lpy).fit()
disp = pois.pearson_chi2 / pois.df_resid
print(f"\nPoisson dispersion (Pearson chi2/df): {disp:.2f}")

# estimate NB alpha via auxiliary OLS regression
mu = pois.mu
aux = ((d.deaths - mu)**2 - mu) / mu
alpha = sm.OLS(aux, mu).fit().params.iloc[0]
alpha = max(alpha, 0.01)
print(f"NB alpha (aux): {alpha:.3f}")
nb = smf.glm(f, data=d, family=sm.families.NegativeBinomial(alpha=alpha), offset=d.lpy).fit()
ci = nb.conf_int()
print("\n=== NB ajustado (RR, IC95%) ===")
for v in nb.params.index:
    rr, lo, hi = np.exp(nb.params[v]), np.exp(ci.loc[v,0]), np.exp(ci.loc[v,1])
    print(f"{v:35s} RR={rr:6.3f} ({lo:.3f}-{hi:.3f}) p={nb.pvalues[v]:.4g}")

# NB sin ajustar (solo altitud)
nb0 = smf.glm('deaths ~ alt_km', data=d, family=sm.families.NegativeBinomial(alpha=alpha), offset=d.lpy).fit()
ci0 = nb0.conf_int()
print(f"\nNB crudo alt_km: RR={np.exp(nb0.params['alt_km']):.3f} ({np.exp(ci0.loc['alt_km',0]):.3f}-{np.exp(ci0.loc['alt_km',1]):.3f}) p={nb0.pvalues['alt_km']:.4g}")

# --- Moran's I sobre residuos deviance del NB ajustado (KNN k=6, excluyendo Galapagos? mantener todo)
coords = d[['x','y']].values
w = KNN.from_array(coords, k=6); w.transform='r'
resid = nb.resid_deviance
mi = Moran(resid, w, permutations=9999)
print(f"\nMoran's I (residuos NB, KNN k=6): I={mi.I:.4f}, p(perm)={mi.p_sim:.4f}")
# tambien sobre la tasa cruda
mi2 = Moran(d.mort_rate.values, w, permutations=9999)
print(f"Moran's I (tasa cruda): I={mi2.I:.4f}, p={mi2.p_sim:.4f}")

# sensibilidad k=4 y k=8
for k in (4,8):
    wk = KNN.from_array(coords, k=k); wk.transform='r'
    mk = Moran(resid, wk, permutations=9999)
    print(f"Moran's I residuos k={k}: I={mk.I:.4f}, p={mk.p_sim:.4f}")
d.to_csv('/tmp/tbreanalisis/altitude_model_data.csv', index=False)

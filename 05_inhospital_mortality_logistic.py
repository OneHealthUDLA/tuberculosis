# Auditoría de Ns + modelo logístico de mortalidad intrahospitalaria + sensibilidad 2015-2024
import pandas as pd, numpy as np, pyreadstat, sys
import statsmodels.formula.api as smf

f = sys.argv[1]
print("Leyendo:", f)
df, meta = pyreadstat.read_sav(f, apply_value_formats=False)
print("filas totales:", len(df))

# localizar columna de causa
causecol = next((c for c in ['causa3','cau_cie10','causa','cau221rx'] if c in df.columns), None)
cc = df[causecol].astype(str).str.upper().str.strip()
tb = df[cc.str[:3].isin(['A15','A16','A17','A18','A19'])].copy()
print(f"Egresos TB (A15-A19) por {causecol}:", len(tb))

# año
yearcol = next((c for c in ['anio_real','anio_egr','anio_base'] if c in tb.columns), None)
tb['year'] = pd.to_numeric(tb[yearcol], errors='coerce')
print(tb['year'].value_counts().sort_index())

# outcome: con_egrpa 1=vivo 2,3=fallecido
tb['death'] = tb['con_egrpa'].isin([2,3]).astype(int)
print("muertes intrahosp:", tb.death.sum(), "| CFR:", round(100*tb.death.mean(),2), "%")

# covariables: edad (EDADREAL2 o edad con cod_edad), sexo, sector, region
agecol = next((c for c in ['EDADREAL2','edad'] if c in tb.columns), None)
tb['age'] = pd.to_numeric(tb[agecol], errors='coerce')
tb.loc[tb.cod_edad.isin([1,2,3]), 'age'] = 0  # menores de 1 año
tb['agegrp'] = pd.cut(tb.age, [0,15,30,45,60,75,200], right=False)
tb['sex'] = tb['sexo'].map({1:'M',2:'F'})
tb['sector_lab'] = tb['sector'].map({1:'Public',2:'PrivateFP',3:'PrivateNFP'})
regcol = next((c for c in ['Regiones','prov_ubi'] if c in tb.columns), None)
tb['period'] = pd.cut(tb.year, [2003,2009,2014,2019,2025], labels=['2004-09','2010-14','2015-19','2020-24'])

# auditoria de missing
vars_ = ['agegrp','sex','sector_lab',regcol,'period','death']
print("\n--- Missing por variable ---")
for v in vars_: print(v, tb[v].isna().sum())
cc_df = tb.dropna(subset=vars_)
print("Complete-case N:", len(cc_df), "| excluidos:", len(tb)-len(cc_df))

# modelo principal
f_main = f"death ~ C(agegrp) + C(sex) + C(sector_lab, Treatment('PrivateFP')) + C({regcol}) + C(period)"
m = smf.logit(f_main, data=cc_df).fit(disp=0)
ci = m.conf_int()
print("\n--- OR ajustados (modelo principal) ---")
for v in m.params.index:
    if 'sector' in v:
        print(f"{v}: OR={np.exp(m.params[v]):.2f} ({np.exp(ci.loc[v,0]):.2f}-{np.exp(ci.loc[v,1]):.2f}) p={m.pvalues[v]:.3g}")

# sensibilidad 2015-2024
s = cc_df[cc_df.year>=2015]
m2 = smf.logit(f_main.replace(" + C(period)"," + C(year)"), data=s).fit(disp=0)
ci2 = m2.conf_int()
print(f"\n--- Sensibilidad 2015-2024 (N={len(s)}) ---")
for v in m2.params.index:
    if 'sector' in v:
        print(f"{v}: OR={np.exp(m2.params[v]):.2f} ({np.exp(ci2.loc[v,0]):.2f}-{np.exp(ci2.loc[v,1]):.2f}) p={m2.pvalues[v]:.3g}")

tb.to_pickle('/tmp/tbreanalisis/tb_individual.pkl')

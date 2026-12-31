import pandas as pd, numpy as np
import statsmodels.api as sm
import statsmodels.formula.api as smf

d = pd.read_csv("/sessions/adoring-magical-wozniak/mnt/Tuberculosis en Ecuador/analisis_altitud/tb_ecuador_dataset/data/tb_canton_year_sex.csv")
ann = d.groupby('year').agg(deaths=('tb_deaths','sum'), disch=('tb_hospital_discharges','sum'), pop=('population','sum')).reset_index()
ann['lpop']=np.log(ann['pop'])

def seg_poisson(df, ycol, years_excl=()):
    df = df[~df.year.isin(years_excl)].reset_index(drop=True)
    df['t']=df.year-df.year.min()
    m0 = smf.glm(f'{ycol} ~ t', data=df, family=sm.families.Poisson(), offset=df.lpop).fit()
    best=None
    for bp in range(3, df.t.max()-2):
        df['t2']=np.maximum(df.t-bp,0)
        m1 = smf.glm(f'{ycol} ~ t + t2', data=df, family=sm.families.Poisson(), offset=df.lpop).fit()
        if best is None or m1.deviance < best[1].deviance: best=(bp,m1)
    bp, m1 = best
    # breakpoint CI por perfil de verosimilitud (dev < min+3.84)
    devs={}
    for b in range(3, df.t.max()-2):
        df['t2']=np.maximum(df.t-b,0)
        devs[b]=smf.glm(f'{ycol} ~ t + t2', data=df, family=sm.families.Poisson(), offset=df.lpop).fit().deviance
    ci_bp=[b for b,v in devs.items() if v <= m1.deviance+3.84]
    # test LRT con bootstrap parametrico bajo H0 (sin breakpoint) para p que respeta seleccion
    lrt_obs = m0.deviance - m1.deviance
    rng=np.random.default_rng(42); nboot=500; cnt=0
    mu0 = m0.mu
    for _ in range(nboot):
        ysim = rng.poisson(mu0)
        dfs=df.copy(); dfs['ysim']=ysim
        ms0=smf.glm('ysim ~ t', data=dfs, family=sm.families.Poisson(), offset=dfs.lpop).fit()
        dbest=np.inf
        for b in range(3, df.t.max()-2):
            dfs['t2']=np.maximum(dfs.t-b,0)
            dv=smf.glm('ysim ~ t + t2', data=dfs, family=sm.families.Poisson(), offset=dfs.lpop).fit().deviance
            dbest=min(dbest,dv)
        if ms0.deviance - dbest >= lrt_obs: cnt+=1
    pboot=(cnt+1)/(nboot+1)
    # APCs
    df['t2']=np.maximum(df.t-bp,0)
    m1 = smf.glm(f'{ycol} ~ t + t2', data=df, family=sm.families.Poisson(), offset=df.lpop).fit()
    b1=m1.params['t']; b2=m1.params['t']+m1.params['t2']
    ci1=m1.conf_int().loc['t']
    # delta para b1+b2
    v=m1.cov_params(); se2=np.sqrt(v.loc['t','t']+v.loc['t2','t2']+2*v.loc['t','t2'])
    apc1=(np.exp(b1)-1)*100; apc1l=(np.exp(ci1[0])-1)*100; apc1u=(np.exp(ci1[1])-1)*100
    apc2=(np.exp(b2)-1)*100; apc2l=(np.exp(b2-1.96*se2)-1)*100; apc2u=(np.exp(b2+1.96*se2)-1)*100
    yr0=df.year.min()
    print(f"\n--- {ycol} ---")
    print(f"joinpoint: {yr0+bp} (IC dev-perfil: {yr0+min(ci_bp)}-{yr0+max(ci_bp)}); LRT={lrt_obs:.1f}, p(boot,H0 sin cambio)={pboot:.3f}")
    print(f"APC segmento 1 ({yr0}-{yr0+bp}): {apc1:.1f}% ({apc1l:.1f} a {apc1u:.1f})")
    print(f"APC segmento 2 ({yr0+bp}-{df.year.max()}): {apc2:.1f}% ({apc2l:.1f} a {apc2u:.1f})")
    # sobredispersion
    print(f"dispersion: {m1.pearson_chi2/m1.df_resid:.2f}")

seg_poisson(ann,'deaths')
seg_poisson(ann,'disch', years_excl=(2005,))

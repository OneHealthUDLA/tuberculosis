import pandas as pd, numpy as np
import statsmodels.api as sm, statsmodels.formula.api as smf
d = pd.read_csv("/sessions/adoring-magical-wozniak/mnt/Tuberculosis en Ecuador/analisis_altitud/tb_ecuador_dataset/data/tb_canton_year_sex.csv")
ann = d.groupby('year').agg(deaths=('tb_deaths','sum'), disch=('tb_hospital_discharges','sum'), pop=('population','sum')).reset_index()
ann['lpop']=np.log(ann['pop'])
for ycol, bpyr, excl in [('deaths',2016,()),('disch',2020,(2005,))]:
    df=ann[~ann.year.isin(excl)].reset_index(drop=True)
    df['t']=df.year-df.year.min(); bp=bpyr-df.year.min()
    df['t2']=np.maximum(df.t-bp,0)
    m=smf.glm(f'{ycol} ~ t + t2', data=df, family=sm.families.Poisson(), offset=df.lpop).fit(scale='X2')
    b1=m.params['t']; b2=b1+m.params['t2']
    ci1=m.conf_int().loc['t']
    v=m.cov_params(); se2=np.sqrt(v.loc['t','t']+v.loc['t2','t2']+2*v.loc['t','t2'])
    print(f"{ycol}: APC1={(np.exp(b1)-1)*100:.1f}% ({(np.exp(ci1[0])-1)*100:.1f} a {(np.exp(ci1[1])-1)*100:.1f}) | APC2={(np.exp(b2)-1)*100:.1f}% ({(np.exp(b2-1.96*se2)-1)*100:.1f} a {(np.exp(b2+1.96*se2)-1)*100:.1f}) [quasi-Poisson, scale={m.scale:.1f}]")

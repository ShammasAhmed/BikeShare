"""Trip-duration model comparison (fit on train, scored on test).
Scores: mean |log error| of the median prediction, CRPS of the predictive distribution (minutes, on a
200k test subsample), and KS distance between simulated and observed duration distributions."""
import sys; sys.path.insert(0,'.')
from common import *
trips, st, days = load_base()
ok=(trips['e']>=0)&~trips['dockless']
dur=(trips['te']-trips['ts'])*60
s,e=trips['s'],trips['e']
D=haversine_km(st.lat.values[s],st.lon.values[s],st.lat.values[np.maximum(e,0)],st.lon.values[np.maximum(e,0)])
h=(trips['ts']%24).astype(int); d=(trips['ts']//24).astype(int); wk=days.weekend.to_numpy()[d]
eb=trips['ebike']; mem=trips['member']; rt=(s==e)
ok&=(dur>=1)&(dur<=24*60)
tr=ok&~trips['is_test']; te=ok&trips['is_test']
y=np.log(dur)
blk=np.searchsorted([6,10,16,20],h,side='right')
def X(m):
    ld=np.log(np.maximum(D[m],0.05))
    cols=[np.ones(m.sum()),ld,ld**2,eb[m],mem[m],eb[m]*ld,mem[m]*ld,wk[m],wk[m]*~mem[m],rt[m]]+[(blk[m]==b) for b in range(1,5)]
    return np.column_stack(cols).astype(float)
nr=~rt
beta=np.linalg.lstsq(X(tr),y[tr],rcond=None)[0]
res=y[tr]-X(tr)@beta
# residual groups: member x ebike x roundtrip x distance-bin
dbin=lambda m: np.digitize(D[m],[0.5,1,2,4])
gkey=lambda m: (mem[m]*2+eb[m])*12+rt[m]*6+dbin(m)
gk=gkey(tr); groups={k:np.sort(res[gk==k]) for k in np.unique(gk)}
rng=np.random.default_rng(0)
sub=np.where(te)[0]; sub=rng.choice(sub,200000,replace=False); msub=np.zeros(len(te),bool); msub[sub]=True
yt=dur[msub]
def crps_samples(samples,obs):  # samples (n,k)
    k=samples.shape[1]; a=np.abs(samples-obs[:,None]).mean(1)
    ss=np.sort(samples,1); i=np.arange(1,k+1); b=(2*(i-k)+... if False else None)
    # E|X-X'| via sorted formula
    b=(ss*(2*i-k-1)).sum(1)*2/(k*k)
    return np.mean(a-0.5*b)
from scipy.stats import ks_2samp
out=[]
# M0 old: fixed speed 1.4*dist/speed, roundtrip 13.1
sp=np.where(eb[msub],15.2,11.2); m0=np.where(rt[msub],13.1,1.4*D[msub]/sp*60)
out.append(('M0 fixed speed (old)',np.mean(np.abs(np.log(np.maximum(m0,0.5))-np.log(yt))),np.mean(np.abs(m0-yt)),ks_2samp(m0,yt).statistic))
# M1 regression + empirical residual by group
mu=X(msub)@beta; gt=gkey(msub); K=50
samp=np.empty((msub.sum(),K))
for k in np.unique(gt):
    idx=np.where(gt==k)[0]; pool=groups.get(k,res)
    samp[idx]=np.exp(mu[idx,None]+pool[rng.integers(0,len(pool),(len(idx),K))])
med=np.median(samp,1)
out.append(('M1 log-regression + empirical residuals',np.mean(np.abs(np.log(med)-np.log(yt))),crps_samples(samp,yt),ks_2samp(samp[:,0],yt).statistic))
# M2: + arc effect (shrunk mean residual of arc, k0=10)
arc=s.astype(np.int64)*len(st)+e
ar=pd.DataFrame({'a':arc[tr],'r':res}).groupby('a').r.agg(['sum','count'])
eff=(ar['sum']/(ar['count']+10))
res2=res-eff.reindex(arc[tr]).fillna(0).to_numpy()
groups2={k:np.sort(res2[gk==k]) for k in np.unique(gk)}
mu2=mu+eff.reindex(arc[msub]).fillna(0).to_numpy()
for k in np.unique(gt):
    idx=np.where(gt==k)[0]; pool=groups2.get(k,res2)
    samp[idx]=np.exp(mu2[idx,None]+pool[rng.integers(0,len(pool),(len(idx),K))])
med=np.median(samp,1)
out.append(('M2 + shrunk arc effects',np.mean(np.abs(np.log(med)-np.log(yt))),crps_samples(samp,yt),ks_2samp(samp[:,0],yt).statistic))
r=pd.DataFrame(out,columns=['model','mean_abs_log_err(median)','CRPS_min (M0: MAE)','KS']); print(r.to_string()); r.to_csv('output/duration_model_comparison.csv',index=False)
print('coefs',dict(zip(['c','ld','ld2','eb','mem','eb*ld','mem*ld','wk','wk*cas','rt','b1','b2','b3','b4'],beta.round(3))))

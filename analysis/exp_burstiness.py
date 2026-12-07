import sys; sys.path.insert(0,'.')
from demand import *; from censoring import *
trips, st, days = load_base(); S=len(st)
N=np.load('cache/pickups.npy'); act=np.load('cache/active.npy'); expo=np.repeat(act[:,:,None],NH,2)
F=features(days); dtype=days.weekend.to_numpy().astype(int)
train=np.where(days.split=='train')[0]
names=FEATURE_SETS['full+season']; X=np.stack([F[n] for n in names],2)
m=DemandModel(names,np.zeros(S,int),1).fit(N,expo,X,dtype,train); mu=m.mean(X,dtype,expo)
fac=N.sum(0)/np.maximum(mu.sum(0),1e-9)   # realized system day-hour factor
o=np.lexsort((trips['ts'],trips['s'])); s=trips['s'][o]; ts=trips['ts'][o]; e=trips['e'][o]
bounds=np.searchsorted(s,np.arange(S+1))
res={'trips':[],'parties':[],'parties_fac':[]}
rng=np.random.default_rng(0)
for i in rng.choice(np.where(N.sum((1,2))>3000)[0],300,replace=False):
    t=ts[bounds[i]:bounds[i+1]]; d=e[bounds[i]:bounds[i+1]]
    pt,sz=party_times(t,d); ms=sz.mean()
    for key,tt,rate in [('trips',t,mu[i]),('parties',pt,mu[i]/ms),('parties_fac',pt,mu[i]*fac/ms)]:
        C=cum_intensity(rate[None])[0]; L=np.diff(interp_cum(C,tt)); res[key].append(1-np.exp(-L))
bins=np.linspace(0,1,11)
for k,v in res.items():
    h=np.histogram(np.concatenate(v),bins)[0]; print(f'{k:12s}', np.round(h/h.sum()*10,3))
print('--- realized station-level factors (in-sample, diagnostic only)')
res={'party x station-day':[],'party x station-day-3h':[],'party gaps>2min only, sd':[]}
for i in rng.choice(np.where(N.sum((1,2))>3000)[0],300,replace=False):
    t=ts[bounds[i]:bounds[i+1]]; d=e[bounds[i]:bounds[i+1]]
    pt,sz=party_times(t,d); ms=sz.mean()
    fd=N[i].sum(1)/np.maximum(mu[i].sum(1),1e-9)
    r3=N[i].reshape(ND,8,3).sum(2)/np.maximum(mu[i].reshape(ND,8,3).sum(2),1e-9)
    for key,rate in [('party x station-day',mu[i]*fd[:,None]/ms),('party x station-day-3h',mu[i]*np.repeat(r3,3,1)/ms)]:
        C=cum_intensity(rate[None])[0]; L=np.diff(interp_cum(C,pt)); res[key].append(1-np.exp(-L))
for k,v in res.items():
    if v: h=np.histogram(np.concatenate(v),bins)[0]; print(f'{k:24s}', np.round(h/h.sum()*10,3))

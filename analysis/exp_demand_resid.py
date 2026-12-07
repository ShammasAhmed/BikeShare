import sys; sys.path.insert(0, '.')
from demand import *
trips, st, days = load_base(); S=len(st)
N=np.load('cache/pickups.npy'); act=np.load('cache/active.npy'); expo=np.repeat(act[:,:,None],NH,2)
F=features(days); dtype=days.weekend.to_numpy().astype(int)
train=np.where(days.split=='train')[0]; test=np.where(days.split=='test')[0]
names=FEATURE_SETS['full']; X=np.stack([F[n] for n in names],2)
m=DemandModel(names,np.zeros(S,int),1).fit(N,expo,X,dtype,train); mu=m.mean(X,dtype,expo)
y=N.sum(0); p=mu.sum(0)
mon=days.date.dt.month.to_numpy()
print('train obs/pred by month x hour-block (weekday)')
for mo in (8,9,10):
    sel=[d for d in train if mon[d]==mo and dtype[d]==0]
    r=[y[sel][:,a:b].sum()/p[sel][:,a:b].sum() for a,b in [(0,6),(6,10),(10,16),(16,19),(19,21),(21,24)]]
    print(mo, np.round(r,3))
print('test daily obs/pred:'); print(pd.DataFrame({'date':days.date[test].dt.date.values,'obs':y[test].sum(1),'ratio':(y[test].sum(1)/p[test].sum(1)).round(3)}).to_string())
lr=np.log(y[train].sum(1)/p[train].sum(1)); print('train daily log-resid sd',lr.std().round(3))

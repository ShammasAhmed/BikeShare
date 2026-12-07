"""Destination model comparison. Hyper-parameters chosen on a validation subset of TRAIN days;
test days are scored once at the end."""
import sys; sys.path.insert(0,'.')
from common import *
import itertools
trips, st, days = load_base(); S=len(st)
ok = trips['e']>=0
s,e,ts = trips['s'][ok], trips['e'][ok], trips['ts'][ok]
d = (ts//24).astype(int); h=(ts%24).astype(int)
wk = days.weekend.to_numpy()[d].astype(int)
blk_edges = np.array([0,6,10,16,20,24]); blk = np.searchsorted(blk_edges, h, side='right')-1 + 5*wk   # 10 blocks
split = days.split.to_numpy()[d]
rng = np.random.default_rng(1); trd = days.d[days.split=='train'].to_numpy()
val_days = set(rng.choice(trd, 12, replace=False))
isval = np.isin(d, list(val_days)); fit = (split=='train') & ~isval; tst = split=='test'
D = haversine_km(st.lat.values[:,None], st.lon.values[:,None], st.lat.values[None,:], st.lon.values[None,:])

def model(fitmask, gamma, alpha, L, use_gravity=True):
    A = np.bincount(e[fitmask], minlength=S).astype(float) + 1
    if use_gravity:
        G = A[None,:]*np.exp(-D/L); G /= G.sum(1, keepdims=True)
    n_i = np.bincount(s[fitmask], minlength=S).astype(float)
    key = s.astype(np.int64)*S + e
    cnt = pd.Series(key[fitmask]).value_counts()
    kb = (key*10 + blk)
    cntb = pd.Series(kb[fitmask]).value_counts()
    n_ib = np.bincount(s[fitmask]*10+blk[fitmask], minlength=S*10).astype(float)
    def prob(mask):
        k = key[mask]; ii = s[mask]; jj = e[mask]; bb = blk[mask]
        nij = cnt.reindex(k).fillna(0).to_numpy()
        g = G[ii,jj] if use_gravity else 0
        p_all = (nij + gamma*g)/(n_i[ii] + gamma)
        if alpha is None: return p_all
        nijb = cntb.reindex(k*10+bb).fillna(0).to_numpy()
        return (nijb + alpha*p_all)/(n_ib[ii*10+bb] + alpha)
    return prob
def score(p): return np.mean(np.log(np.maximum(p,1e-12)))
rows=[]
# D1 / D2 without gravity (unseen arcs get prob 0 -> floored at 1e-12, so report also seen-only)
best=None
for gamma, alpha, L in itertools.product([0.5,2,8],[None,10,30,100,300,1000],[0.8,1.5,3.0]):
    p = model(fit, gamma, alpha, L)(isval); sc=score(p)
    rows.append(dict(gamma=gamma, alpha=alpha, L=L, val_ll=sc))
    if best is None or sc>best[0]: best=(sc,gamma,alpha,L)
r=pd.DataFrame(rows); print(r.sort_values('val_ll',ascending=False).head(8).to_string())
print('best on validation', best)
_,g,a,L = best
full = split=='train'
for name,(gg,aa,ug) in {'D1 all-hours, no gravity':(1e-9,None,True),'D2 blocks a=1000, no gravity':(1e-9,1000,True),
                        'D3 all-hours + gravity':(g,None,True),'D3 blocks + gravity (chosen)':(g,a,True)}.items():
    p = model(full, gg, aa, L, ug)(tst)
    seen = p>1e-6
    print(f'{name:32s} test ll/trip {score(p):8.3f}   ll on seen arcs {score(p[seen]):7.3f}  share of test trips w/ p<1e-6 {1-seen.mean():.3f}')

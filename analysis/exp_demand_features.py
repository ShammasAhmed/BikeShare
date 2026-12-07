import sys; sys.path.insert(0, '.')
from demand import *
trips, st, days = load_base()
S = len(st)
N = count_array(trips['s'], trips['ts'], S)
np.save('cache/pickups.npy', N)
np.save('cache/returns.npy', count_array(trips['e'], trips['te'], S))
act = active_mask(trips, S); np.save('cache/active.npy', act)
expo = np.repeat(act[:, :, None], NH, 2)
F = features(days)
dtype = days.weekend.to_numpy().astype(int)
train = np.where(days.split == 'train')[0]; test = np.where(days.split == 'test')[0]
# station casual share (train)
trm = ~trips['is_test']
cas = np.bincount(trips['s'][trm], weights=~trips['member'][trm], minlength=S) / np.maximum(np.bincount(trips['s'][trm], minlength=S), 1)
groupings = {'1 group': (np.zeros(S, int), 1)}
for q in (3, 5, 8):
    groupings[f'casual-share {q}'] = (np.minimum((pd.Series(cas).rank(pct=True).to_numpy() * q).astype(int), q - 1), q)
rows = []
for fs, names in FEATURE_SETS.items():
    X = np.stack([F[n] for n in names], 2) if names else np.zeros((ND, NH, 0))
    for gname, (g, G) in groupings.items():
        if not names and gname != '1 group': continue
        m = DemandModel(names, g, G).fit(N, expo, X, dtype, train)
        rows.append(evaluate(N, m.mean(X, dtype, expo), test, f'{fs} | {gname}'))
        print(rows[-1], flush=True)
        if fs == 'full' and gname == 'casual-share 5':
            print(pd.DataFrame(m.beta, columns=names).round(3).to_string())
pd.DataFrame(rows).to_csv('output/demand_feature_comparison.csv', index=False)

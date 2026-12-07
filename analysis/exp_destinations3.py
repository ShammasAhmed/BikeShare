import sys; sys.path.insert(0,'.')
exec(open('analysis/exp_destinations.py').read().split('rows=[]')[0])
EDGES = np.r_[np.arange(0,3,0.2), np.arange(3,8,0.5), np.arange(8,16,1.0), 100]
def emp_decay(fitmask, A, iters=6):
    bins = np.digitize(D, EDGES)-1
    n_i = np.bincount(s[fitmask], minlength=S).astype(float)
    obs = np.bincount(bins[s[fitmask], e[fitmask]], minlength=len(EDGES))
    f = np.ones(len(EDGES))
    for _ in range(iters):
        G = A[None,:]*f[bins]; G /= G.sum(1,keepdims=True)
        exp_ = np.bincount(bins.ravel(), weights=(n_i[:,None]*G).ravel(), minlength=len(EDGES))
        f *= np.where(exp_>0, obs/np.maximum(exp_,1e-9), 1)
    G = A[None,:]*f[bins]; G /= G.sum(1,keepdims=True); return G, f
def model3(fitmask, gamma, alpha, eta, return_mats=False):
    A = np.bincount(e[fitmask], minlength=S).astype(float) + 1
    G,f = emp_decay(fitmask, A)
    n_i = np.bincount(s[fitmask], minlength=S).astype(float)
    cnt = np.zeros((S,S)); np.add.at(cnt,(s[fitmask],e[fitmask]),1)
    P_all = (cnt + gamma*G)/(n_i[:,None]+gamma)
    Ajb = np.zeros((10,S)); np.add.at(Ajb,(blk[fitmask],e[fitmask]),1)
    r = ((Ajb+5)/(Ajb+5).sum(1,keepdims=True)) / (A/A.sum())[None,:]
    def prob(mask):
        ii=s[mask]; jj=e[mask]; bb=blk[mask]; out=np.empty(mask.sum())
        for b in range(10):
            m = bb==b
            Pb = P_all * r[b][None,:]**eta; Pb /= Pb.sum(1,keepdims=True)
            out[m] = Pb[ii[m],jj[m]]
            nb = np.zeros((S,S)); fm = fitmask & (blk==b); np.add.at(nb,(s[fm],e[fm]),1)
            out[m] = (nb[ii[m],jj[m]] + alpha*out[m])/(nb.sum(1)[ii[m]] + alpha)
        return out
    return prob, f
rows=[]
for gamma,alpha,eta in itertools.product([16,32,64,128],[1000,3000,10000],[1.0,1.5]):
    sc=score(model3(fit,gamma,alpha,eta)[0](isval)); rows.append(dict(gamma=gamma,alpha=alpha,eta=eta,val_ll=sc)); 
r=pd.DataFrame(rows).sort_values('val_ll',ascending=False); print(r.head(8).to_string())
b=r.iloc[0]; print('best',b.to_dict())
r.to_csv('output/destination_model_grid_empdecay.csv',index=False)
p,f=model3(split=='train',b.gamma,b.alpha,b.eta); print(f'empirical-decay chosen: test ll/trip {score(p(tst)):.4f}')
print('decay f by distance bin:', dict(zip(np.round(EDGES[:12],1), np.round(f[:12]/f.max(),3))))

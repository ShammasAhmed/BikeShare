import sys; sys.path.insert(0,'.')
exec(open('analysis/exp_destinations.py').read().split('rows=[]')[0])
def model2(fitmask, gamma, alpha, L, eta):
    A = np.bincount(e[fitmask], minlength=S).astype(float) + 1
    G = A[None,:]*np.exp(-D/L); G /= G.sum(1, keepdims=True)
    n_i = np.bincount(s[fitmask], minlength=S).astype(float)
    cnt = np.zeros((S,S)); np.add.at(cnt,(s[fitmask],e[fitmask]),1)
    P_all = (cnt + gamma*G)/(n_i[:,None]+gamma)
    # destination time-of-day attractiveness r_jb
    Ajb = np.zeros((10,S)); np.add.at(Ajb,(blk[fitmask],e[fitmask]),1)
    r = ((Ajb+5)/(Ajb+5).sum(1,keepdims=True)) / (A/A.sum())[None,:]
    def prob(mask):
        ii=s[mask]; jj=e[mask]; bb=blk[mask]; out=np.empty(mask.sum())
        for b in range(10):
            m = bb==b
            if not m.any(): continue
            Pb = P_all * r[b][None,:]**eta; Pb /= Pb.sum(1,keepdims=True)
            out[m] = Pb[ii[m],jj[m]]
            if alpha is not None:
                nb = np.zeros((S,S)); fm = fitmask & (blk==b); np.add.at(nb,(s[fm],e[fm]),1)
                out[m] = (nb[ii[m],jj[m]] + alpha*out[m])/(nb.sum(1)[ii[m]] + alpha)
        return out
    return prob
rows=[]
for gamma,alpha,L,eta in itertools.product([8,32],[None,100,300,1000,3000],[3.0,5.0],[0,0.5,1.0]):
    sc=score(model2(fit,gamma,alpha,L,eta)(isval)); rows.append(dict(gamma=gamma,alpha=alpha,L=L,eta=eta,val_ll=sc))
r=pd.DataFrame(rows).sort_values('val_ll',ascending=False); print(r.head(10).to_string())
b=r.iloc[0]; print('best',b.to_dict())
r.to_csv('output/destination_model_grid.csv',index=False)
for name,(g,a,L,eta) in {'gravity+blocks, no dest-ToD (eta=0)':(b.gamma,1000,b.L,0),'chosen':(b.gamma,None if pd.isna(b.alpha) else b.alpha,b.L,b.eta)}.items():
    p=model2(split=='train',g,a,L,eta)(tst); print(f'{name:40s} test ll/trip {score(p):.4f}')

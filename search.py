"""Offline search: policies see coordinates and queried outcomes only."""
import numpy as np
import pandas as pd
from scipy.stats import qmc
from scipy.spatial import cKDTree
from scipy.special import ndtr
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern
from sklearn.ensemble import RandomForestRegressor

BUDGETS = [5,10,20,27,32,64,100,200,500,1000]


def feasible(y, floor, deadline):
    return (y[...,1] <= deadline) & (y[...,2] >= floor)


def best(y, ids, floor, deadline):
    ids = np.asarray(ids)
    valid = ids[feasible(y[ids],floor,deadline)]
    return valid[y[valid,0].argmin()] if len(valid) else None


def latin(x, ref, n, seed):
    points = qmc.LatinHypercube(3,seed=seed).random(n-1)
    used = {ref}
    order = [ref]
    for candidates in cKDTree(x).query(points,k=min(32,len(x)))[1]:
        j = next((i for i in candidates if i not in used),None)
        if j is None:
            j = next(i for i in range(len(x)) if i not in used)
        used.add(j)
        order.append(j)
    return order


def adaptive(x, y, ref, seed, method, floor, deadline):
    ids = latin(x,ref,16,seed)
    while len(ids)<64:
        observed = y[ids]
        if method == 'RF':
            model = RandomForestRegressor(n_estimators=40,random_state=seed)
            model.fit(x[ids], observed)
            pred = model.predict(x)
            score = -pred[:,0]
            score[~feasible(pred,floor,deadline)] -= 1000
        else:
            gp = GaussianProcessRegressor(kernel=Matern(.35,nu=2.5),
                    optimizer=None,normalize_y=True,alpha=1e-5)
            gp.fit(x[ids],observed)
            mu,sd = gp.predict(x,return_std=True)
            sd = np.maximum(sd,1e-9)
            if method == 'GP':
                score = -mu[:,0]
                score[~feasible(mu,floor,deadline)] -= 1000
            else:
                incumbent = y[best(y,ids,floor,deadline),0]
                z = (incumbent-mu[:,0])/sd[:,0]
                ei = sd[:,0]*(z*ndtr(z)+np.exp(-z*z/2)/np.sqrt(2*np.pi))
                score = ei * ndtr((deadline-mu[:,1])/sd[:,1])*ndtr((mu[:,2]-floor)/sd[:,2])
        score[ids] = -np.inf
        ids.extend(np.argsort(-score,kind='stable')[:8])
    return ids


def run(grid):
    x,y = grid[:,:3],grid[:,3:]
    x = (x-x.min(0))/np.ptp(x,axis=0)
    ref = np.argmax(x.sum(1))
    floor = y[ref,2]-.02
    optimum = best(y,np.arange(len(x)),floor,1)
    rows = []

    def record(name, seed, ids):
        j = best(y,ids,floor,1)
        rows.append((name,seed,len(ids),j,*y[j],y[j,0]-y[optimum,0],
                     100*(1-y[j,0]/y[ref,0])))

    record('reference',0,[ref])
    record('grid',0,np.where(np.isin(np.rint(9*x),[0,5,9]).all(1))[0])
    others = np.delete(np.arange(len(x)),ref)
    for seed in range(1000):
        seq = np.r_[ref,np.random.default_rng(seed).permutation(others)]
        for n in BUDGETS:
            record('random',seed,seq[:n])
        if seed<100:
            for n in BUDGETS:
                record('LHS',seed,latin(x,ref,n,seed) if n<1000 else seq)
        if seed<20:
            for method in ['GP','RF','BO']:
                record(method,seed,adaptive(x,y,ref,seed,method,floor,1))
    result = pd.DataFrame(rows,columns='method seed budget row watts delay AP1 regret_W saved_pct'.split())
    result.to_csv('trials.csv',index=False)
    rng = np.random.default_rng(5)
    table = []
    for (method,n), group in result.groupby(['method','budget']):
        regret = group.regret_W.to_numpy()
        low,high = np.percentile(rng.choice(regret,(2000,len(group))).mean(1),[2.5,97.5])
        table.append([method,n,len(group),group.watts.mean(),group.saved_pct.mean(),
                      regret.mean(),low,high,(regret<1e-8).mean()])
    pd.DataFrame(table,columns='method budget seeds mean_W saving_pct regret_W low95 high95 hit_rate'.split()).to_csv('budgets.csv',index=False)


if __name__ == '__main__':
    run(pd.read_csv('grid.csv').values)

"""Separate the 1,000-row aggregate grid from the incomplete image panel."""
import numpy as np
import pandas as pd
from search import best, feasible


def frontier(y):
    cost = y*[1,1,-1]
    return np.array([not ((cost<=r).all(1)&(cost<r).any(1)).any() for r in cost])


def sweep(y,ref):
    records = []
    for d in [.3,.4,.5,.75,1,1.5,2]:
        for gap in [0,.005,.01,.015,.02,.03,.05]:
            floor = y[ref,2]-gap
            j = best(y,np.arange(len(y)),floor,d)
            records.append([d,gap,feasible(y,floor,d).sum(),j,
                            *(y[j] if j is not None else [np.nan]*3)])
    pd.DataFrame(records,columns='deadline AP_gap feasible row watts delay AP1'.split()).to_csv('sensitivity.csv',index=False)


def stress(y,ref):
    rng = np.random.default_rng(29)
    floor = y[ref,2]-.02
    rows = []
    for level in [0,.01,.03,.05,.10]:
        chosen = []
        for _ in range(1000):
            noisy = y.copy()
            noisy[:,:2] *= 1+level*rng.normal(size=(len(y),2))
            noisy[:,2] += level*.1*rng.normal(size=len(y))
            chosen.append(best(noisy,np.arange(len(y)),floor,1))
        truth = y[chosen]
        ok = feasible(truth,floor,1)
        rows.append([level,ok.mean(),truth[ok,0].mean(),len(set(chosen))])
    pd.DataFrame(rows,columns='sigma pass_rate mean_valid_W distinct'.split()).to_csv('noise.csv',index=False)


def holdout(y,ref,panel):
    ids = panel[:,0].astype(int)
    assert len(set(ids)) == len(ids) and np.isfinite(panel).all()
    base = np.where(ids==ref)[0].item()
    def metrics(cols):
        ap = panel[:,1:151][:,cols].mean(1)
        delay = np.quantile(panel[:,151:][:,cols],.95,axis=1,method='higher')
        return np.column_stack([y[ids,0],delay,ap])
    rows = []
    for seed in range(100):
        idx = np.random.default_rng(seed).permutation(150)
        train,test = metrics(idx[:100]),metrics(idx[100:])
        for d in [.5,1,2]:
            for margin in [0,.005,.01]:
                j = best(train,np.arange(len(ids)),train[base,2]-.02+margin,d)
                if j is None:
                    rows.append([seed,d,margin,None,None,None,None,False,False,False])
                    continue
                power,p95,ap = test[j]
                quality = ap >= test[base,2]-.02
                rows.append([seed,d,margin,ids[j],power,p95,ap,quality,
                             p95<=d,quality and p95<=d])
    frame = pd.DataFrame(rows,columns='seed deadline margin row watts p95 AP quality_ok delay_ok pass_both'.split())
    frame.to_csv('splits.csv',index=False)
    print(frame.groupby(['deadline','margin']).pass_both.sum())


if __name__ == '__main__':
    grid = pd.read_csv('grid.csv')
    ref = np.where((grid.iloc[:,:3].values==[100,1,280]).all(1))[0].item()
    y = grid.values[:,3:]
    grid[frontier(y)].to_csv('pareto.csv',index_label='row')
    sweep(y,ref)
    stress(y,ref)
    holdout(y,ref,np.loadtxt('panel.csv',delimiter=','))

from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from .config import SOURCE_PAIRS

@dataclass
class PiecewiseLinearBaseline:
    edges: np.ndarray
    slope: np.ndarray
    intercept: np.ndarray
    def predict(self,a):
        a=np.asarray(a,float); b=np.searchsorted(self.edges[1:-1],a,side='right')
        b=np.clip(b,0,len(self.slope)-1); return self.slope[b]*a+self.intercept[b]
    def to_dict(self): return {'edges':self.edges.tolist(),'slope':self.slope.tolist(),'intercept':self.intercept.tolist()}
    @classmethod
    def from_dict(cls,d): return cls(np.asarray(d['edges'],float),np.asarray(d['slope'],float),np.asarray(d['intercept'],float))

def _fit_one(a,y,n_bins=20):
    a=np.asarray(a,float); y=np.asarray(y,float)
    qs=np.linspace(0,1,n_bins+1); edges=np.quantile(a,qs); edges[0]=-np.inf; edges[-1]=np.inf
    # enforce monotonic internal boundaries to keep searchsorted stable under ties
    for i in range(1,len(edges)-1):
        if edges[i] <= edges[i-1]: edges[i]=np.nextafter(edges[i-1],np.inf)
    slopes=[]; ints=[]; global_mean=float(np.mean(y))
    for b in range(n_bins):
        m=(a>=edges[b])&(a<edges[b+1])
        if m.sum()>=3 and np.ptp(a[m])>1e-12:
            X=np.column_stack([a[m],np.ones(m.sum())]); coef=np.linalg.lstsq(X,y[m],rcond=None)[0]; s,c=float(coef[0]),float(coef[1])
        elif m.sum(): s,c=0.0,float(np.mean(y[m]))
        else: s,c=0.0,global_mean
        slopes.append(s); ints.append(c)
    return PiecewiseLinearBaseline(np.asarray(edges,float),np.asarray(slopes,float),np.asarray(ints,float))

def fit_baseline_bank(obs,train_lines,n_bins=20):
    bank={}
    for t0,t1 in SOURCE_PAIRS:
        aa=[]; yy=[]
        for line in train_lines:
            aa.append(obs.frame(line,t0)['abs_z'].to_numpy(float)); yy.append(obs.frame(line,t1)['abs_z'].to_numpy(float))
        bank[(t0,t1)] = _fit_one(np.concatenate(aa),np.concatenate(yy),n_bins)
    return bank

def bank_to_dict(bank): return {f'{a}_{b}':v.to_dict() for (a,b),v in bank.items()}
def bank_from_dict(d):
    out={}
    for k,v in d.items():
        a,b=map(int,k.split('_')); out[(a,b)]=PiecewiseLinearBaseline.from_dict(v)
    return out


# ---------------------------------------------------------------------------
# Gene-specific source-trajectory baseline (revision v3)
# ---------------------------------------------------------------------------
# The piecewise-linear baseline above uses only each gene's origin magnitude.
# It can induce similar rankings across horizons, but its independently fitted
# slopes and intercepts do not enforce monotonicity. The source-trajectory
# baseline instead uses the same gene's future magnitude in the source lines:
#   b_{g,line,t1} = mean_{s in sources, s != line} |z_{g,s,t1}|
# For a training line this is leave-one-source-out, so a training example never
# sees its own future. For a held-out target it is the mean over all sources,
# i.e. the `source_mean_future_abs` comparator. Requires >= 2 training lines.

BASELINE_MODES = ('piecewise', 'source_trajectory')


class SourceTrajectoryBank:
    mode = 'source_trajectory'

    def __init__(self, obs, train_lines):
        self.train_lines = [str(x) for x in train_lines]
        if len(set(self.train_lines)) != len(self.train_lines):
            raise ValueError("duplicate source lines")
        if len(self.train_lines) < 2:
            raise ValueError('source_trajectory baseline needs >= 2 training lines '
                             '(leave-one-source-out for training examples)')
        self._obs = obs

    def vector(self, line, future_h):
        others = [s for s in self.train_lines if s != str(line)]
        return np.mean(
            [self._obs.frame(s, int(future_h))['abs_z'].to_numpy(float) for s in others], axis=0
        )

    def to_dict(self):
        return {'mode': self.mode, 'train_lines': list(self.train_lines)}


def make_baseline(obs, train_lines, mode='piecewise', n_bins=20):
    if mode == 'piecewise':
        return fit_baseline_bank(obs, train_lines, n_bins)
    if mode == 'source_trajectory':
        return SourceTrajectoryBank(obs, train_lines)
    raise ValueError(f'unknown baseline mode {mode!r}; expected one of {BASELINE_MODES}')


def baseline_vector(bank, line, abs_origin, origin_h, future_h):
    """Per-gene baseline magnitude for predicting `line` at future_h from origin_h."""
    if isinstance(bank, SourceTrajectoryBank):
        return bank.vector(line, future_h)
    return bank[(int(origin_h), int(future_h))].predict(abs_origin)


def baseline_to_dict(bank):
    if isinstance(bank, SourceTrajectoryBank):
        return bank.to_dict()
    return {'mode': 'piecewise', 'bank': bank_to_dict(bank)}

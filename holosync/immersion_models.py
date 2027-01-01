"""Offline supplementary SciPy fits on a private immersion analysis export.

H1 integrates two crossed Gaussian intercepts by the Laplace approximation.
H3 integrates a single Gaussian intercept by Gauss-Hermite quadrature. The
variance parameters are optimized directly so the zero boundary is visible.
No Wald p-value is issued for boundary or poorly determined mixed models.
"""
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.linalg.lapack import dpotri
from scipy.optimize import minimize
from scipy.special import expit, log_expit, logit, logsumexp, roots_hermitenorm
from scipy.stats import norm, t as student_t

from .immersion_analysis import PROFILES, _holm, _read, analysis_plan


_VAR = (1e-9, 100.)
_BOUNDARY = 1e-6
_Z = float(norm.ppf(.975))
_TERMS = ('sequence', 'registered', 'interaction', 'period2', 'period3', 'period4')
_H1 = ('intercept', *_TERMS, *PROFILES[1:])


def _design(c, period, profile=None):
    if c not in ('A','B','C','D') or period not in range(1,5):
        raise ValueError('Unknown condition or period')
    row = [c in ('B','D'), c in ('C','D'), c=='D', *(period==j for j in range(2,5))]
    if profile is None:
        return row
    if profile not in PROFILES:
        raise ValueError('Unknown motion profile')
    return [1, *row, *(profile==p for p in PROFILES[1:])]


def _nodes(n):
    nodes, weights = roots_hermitenorm(n)
    return nodes, weights/weights.sum()


class _Laplace:
    """Return negative log likelihood and analytic gradient for Bernoulli rows.

    Use standard normal u and Z = [sd_slot * S, sd_item * I]. The conditional
    mode solves Z'(p-y)+u=0. H=I+Z'WZ is positive definite. The marginal NLL
    adds 0.5 log|H| at that mode, including its dependence on all parameters.
    """
    def __init__(self, X, y, slot, item):
        self.X, self.y = X, y
        _, self.s = np.unique(slot, return_inverse=True)
        _, self.j = np.unique(item, return_inverse=True)
        self.ns, self.nj = int(max(self.s)+1), int(max(self.j)+1)
        self.pair = self.s*self.nj + self.j
        self.dim = self.ns+self.nj
        self.diag = np.diag_indices(self.dim)
        self.tri = np.tril_indices(self.dim,-1)

    def __call__(self, par):
        s, j, n, y, X = self.s, self.j, self.ns, self.y, self.X
        sv, jv = par[-2:]
        a,b = np.sqrt([sv,jv])
        def project(v):
            return a*v[s]+b*v[n+j]

        def transpose(v):
            return np.r_[a*np.bincount(s,v), b*np.bincount(j,v)]

        fixed = X@par[:-2]
        u = np.zeros(self.dim)
        for _ in range(60):
            eta = fixed + project(u)
            p = expit(eta)
            w = p*(1-p)
            residual = p-y
            g = transpose(residual)+u
            h = np.empty((self.dim, self.dim), order='F')
            h[:] = 0.
            h[self.diag] = 1+np.r_[sv*np.bincount(s,w), jv*np.bincount(j,w)]
            h[n:,:n] = (a*b*np.bincount(self.pair,w,minlength=n*self.nj).reshape(n,-1)).T
            L = cho_factor(h, lower=True, overwrite_a=True, check_finite=False)
            f = np.logaddexp(0,(1-2*y)*eta).sum()+.5*(u@u)
            if np.max(np.abs(g)) < 1e-9:
                break
            step = cho_solve(L,g,check_finite=False)
            while True:
                next_u = u-step
                loss = np.logaddexp(0,(1-2*y)*(fixed+project(next_u))).sum()+.5*(next_u@next_u)
                if loss <= f-1e-4*(g@step)+1e-10:
                    u = next_u
                    break
                if max(abs(step))<1e-11:
                    raise ArithmeticError('Conditional mode line search failed')
                step *= .5
        else:
            raise ArithmeticError('Conditional mode failed to converge')
        nll = f + np.log(np.diag(L[0])).sum()
        C, info = dpotri(L[0],lower=1)
        if info:
            raise ArithmeticError('Conditional information matrix is singular')
        C[self.tri[1],self.tri[0]] = C[self.tri]
        ss, sj, jj = C[s,s], C[s,n+j], C[n+j,n+j]
        # diag(Z C Z') multiplies dW. An adjoint solve propagates du/dtheta.
        leverage = sv*ss + 2*a*b*sj + jv*jj
        dW = .5*leverage*w*(1-2*p)
        adjoint = C@transpose(dW)
        common = residual+dW-w*project(adjoint)
        da = (common@u[s]-residual@adjoint[s]+w@(a*ss+b*sj))/(2*a)
        db = (common@u[n+j]-residual@adjoint[n+j]+w@(b*jj+a*sj))/(2*b)
        return float(nll), np.r_[X.T@common,da,db]


class _Ordinal:
    """Cumulative logit P(Y<=k|u) = expit(cut[k] - X beta - sd*u)."""
    def __init__(self, X, y, slot, nodes):
        self.X = X
        self.levels,self.y = np.unique(y, return_inverse=True)
        _, self.group = np.unique(slot, return_inverse=True)
        self.order = np.argsort(self.group)
        self.starts = np.r_[0, np.cumsum(np.bincount(self.group))[:-1]]
        self.z, weights = _nodes(nodes)
        self.log_weights = np.log(weights)
        self.k = len(self.levels)-1

    def initial(self):
        cuts = logit(np.cumsum(np.bincount(self.y))[:-1]/len(self.y))
        return np.r_[cuts[0],np.log(np.diff(cuts)),np.zeros(self.X.shape[1]),.25]

    def __call__(self, par):
        k, y = self.k, self.y
        sd = np.sqrt(par[-1])
        gaps = np.exp(par[1:k])
        cuts = np.r_[-np.inf,par[0]+np.cumsum(np.r_[0,gaps]),np.inf]
        eta = (self.X@par[k:-1])[:,None]+sd*self.z
        hi = cuts[y+1,None]-eta
        lo = cuts[y,None]-eta
        # Stable log(expit(hi)-expit(lo)), including the two open tails.
        p = log_expit(hi)+log_expit(-lo)+np.log(-np.expm1(lo-hi))
        joint = np.add.reduceat(p[self.order],self.starts,axis=0)+self.log_weights
        log_prob = logsumexp(joint,axis=1)
        weight = np.exp(joint-log_prob[:,None])[self.group]
        up, low = expit(hi), expit(lo)
        d_eta = weight*(up+low-1)
        cross = np.exp(lo-hi)/(-np.expm1(lo-hi))
        d_hi = np.sum(weight*(1-up+cross), axis=1)
        d_lo = np.sum(weight*(-low-cross), axis=1)
        d_cut = np.bincount(y,d_hi)[:-1]+np.bincount(y,d_lo)[1:]
        d_loggap = np.cumsum(d_cut[::-1])[::-1][1:]*gaps
        d_beta = self.X.T@d_eta.sum(axis=1)
        d_var = np.sum(d_eta*self.z)/(2*sd)
        return -float(log_prob.sum()), -np.r_[d_cut.sum(),d_loggap,d_beta,d_var]


def _derivative(fun, x, bounds):
    """Centered differences of an analytic score or smooth scalar estimand."""
    steps = np.minimum(1e-4*np.maximum(1.,abs(x)),.2*np.min(abs(np.array(bounds)-x[:,None]),axis=1))
    if np.any(steps < 1e-10):
        raise ArithmeticError('Curvature cannot be resolved near a boundary')
    return np.array([(fun(x+d)-fun(x-d))/(2*h) for d,h in zip(np.diag(steps),steps)]).T


def _result(name, n, plan):
    return dict(contrast=plan.hypotheses[name], n=n, status='unidentified', reason='', estimate=None,
                lo95=None,hi95=None,p=None,p_holm=None)


def _mixed(out, model, start, bounds, names, effect, *, odds=False, fine=None):
    fit = minimize(model,start,jac=True,method='L-BFGS-B',bounds=bounds,
                   options={'ftol':1e-13,'gtol':1e-7,'maxiter':400,'maxls':50})
    theta = fit.x
    if not np.all(np.isfinite(theta)) or not np.isfinite(fit.fun):
        raise ArithmeticError('Non-finite solution')
    out['parameters'] = dict(zip(names,map(float,theta)))
    out['iterations'] = int(fit.nit)
    out['nll'] = float(fit.fun)
    low, high = np.array(bounds).T
    pg = theta-np.clip(theta-fit.jac,low,high)
    out['max_projected_gradient'] = float(np.max(np.abs(pg)))
    if not fit.success or out['max_projected_gradient'] > 2e-3:
        out.update(status='unstable',reason='Optimization incomplete or gradient too large')
        return
    if fine is not None:
        value, gradient = fine(theta)
        out['quadrature_nll_change'] = float(abs(value-fit.fun))
        if abs(value-fit.fun)>1e-4 or max(abs(gradient-fit.jac))>1e-3:
            out.update(status='unstable',reason='Quadrature refinement disagrees')
            return
    e = float(effect(theta))
    transform = np.exp if odds else float
    out['estimate'] = float(transform(e))
    boundary = [key for key,val in out['parameters'].items() if key.endswith('_var') and val <= _BOUNDARY]
    if boundary:
        out.update(status='singular', reason='Estimated variance at zero boundary: '+', '.join(boundary))
        return
    if min(np.minimum(theta-low, high-theta))<=1e-6:
        out.update(status='unstable',reason='Parameter reached numerical bounds')
        return
    info = _derivative(lambda x:model(x)[1],theta,bounds)
    eig = np.linalg.eigvalsh((info+info.T)/2)
    out['min_information_eigenvalue'] = float(eig[0])
    if eig[0] <= max(1e-7, 1e-8*eig[-1]) or np.max(abs(info-info.T))>1e-3*max(1.,eig[-1]):
        out.update(status='singular', reason='Observed information poorly determined')
        return
    de = _derivative(effect,theta,bounds)
    se = float(np.sqrt(de@np.linalg.solve((info+info.T)/2,de)))
    if not 1e-10 < se < 100:
        out.update(status='unstable',reason='Unreliable standard error')
        return
    out.update(status='ok',lo95=float(transform(e-_Z*se)),hi95=float(transform(e+_Z*se)),
               p=float(2*norm.sf(abs(e/se))))


def _h1(rows, out, plan):
    X = np.array([_design(r['condition'],int(r['period']),r['profile']) for r in rows], float)
    y = np.array([int(r['hit']) for r in rows],float)
    slot,item = ([r[k] for r in rows] for k in ('slot','stimulus'))
    out.update(n_slots=len(set(slot)),n_items=len(set(item)))
    if (len(np.unique(y))<2 or not set(y)<={0,1} or min(len(set(slot)),len(set(item)))<2 or
            max(Counter(slot).values())<2 or max(Counter(item).values())<2 or
            np.linalg.matrix_rank(X)<len(_H1)):
        out['reason']='Need varying outcomes, crossed slot/item observations and full design rank'
        return
    model = _Laplace(X,y,slot,item)
    grid = np.array([_design(c,p,k) for c in ('D',plan.baseline) for p in range(1,5) for k in PROFILES],float)
    z, w = _nodes(61)
    def effect(theta):
        eta = grid@theta[:-2]
        deviations = np.sqrt(theta[-2:].sum())*z
        marginal = expit(eta[:,None]+deviations)@w
        return np.mean(marginal[:16]-marginal[16:])
    start = np.r_[logit(y.mean()),np.zeros(len(_H1)-1),.25,1.]
    _mixed(out,model,start,[(-20.,20.)]*len(_H1)+[_VAR,_VAR],
           [*_H1,'slot_var','stimulus_var'],effect)


def _h2(rows, out, plan):
    available = {(r['slot'],r['condition']):float(r[plan.subscale]) for r in rows if r[plan.subscale]}
    diffs = [available[s,'D']-available[s,plan.baseline] for s,c in available
             if c=='D' and (s,plan.baseline) in available]
    out['n']=n=len(diffs)
    if n<2:
        out['reason']='Fewer than two paired slots'
        return
    e = float(np.mean(diffs))
    se = float(np.std(diffs,ddof=1)/np.sqrt(n))
    out['estimate']=e
    if se < 1e-10:
        out['reason']='No variation among paired differences'
        return
    h = float(student_t.ppf(.975,n-1)*se)
    out.update(status='ok',lo95=e-h,hi95=e+h,p=float(2*student_t.sf(abs(e/se),n-1)))


def _h3(rows, out, plan):
    rows=[r for r in rows if r['mreq23']]
    X=np.array([_design(r['condition'],int(r['period'])) for r in rows],float)
    y=np.array([int(r['mreq23']) for r in rows])
    slot=[r['slot'] for r in rows]
    out.update(n=len(rows),n_slots=len(set(slot)),levels=sorted(set(map(int,y))))
    if (len(set(y))<3 or not set(y)<=set(range(1,8)) or len(set(slot))<2 or max(Counter(slot).values())<2 or
            np.linalg.matrix_rank(np.column_stack([np.ones(len(y)),X]))<len(_TERMS)+1):
        out['reason']='Need ordinal variation, repeated slots and full design rank'
        return
    model=_Ordinal(X,y,slot,41)
    k=model.k
    names=['threshold_1',*[f'log_spacing_{j}' for j in range(2,k+1)],*_TERMS,'slot_var']
    bounds=[(-20.,20.)]+[(-12.,4.)]*(k-1)+[(-20.,20.)]*len(_TERMS)+[_VAR]
    _mixed(out,model,model.initial(),bounds,names,lambda x:x[k+1]+x[k+2],
           odds=True,fine=_Ordinal(X,y,slot,81))


def _thresholds(rows):
    # Descriptive, unadjusted marginal odds at every cut. Empty cells are
    # reported, not replaced with a pseudocount. No extra hypothesis tests.
    stats = []
    for cut in range(1,7):
        rates = {}
        for c in 'BD':
            ys = [int(r['mreq23']) for r in rows if r['condition']==c and r['mreq23']]
            yes = sum(y>cut for y in ys)
            rates[c] = (yes,len(ys)-yes)
        (a,b),(c,d) = rates['D'],rates['B']
        stats.append(dict(cut=cut,D_above=a,D_other=b,B_above=c,B_other=d,
                          crude_or=a*d/(b*c) if min(a,b,c,d)>0 else None))
    return stats


def _write(directory, result):
    src, models = result['data_source'],result['models']
    plan = analysis_plan(result['protocol_version'])
    def fmt(v):
        return '—' if v is None else f'{v:.5g}'
    body = [
        '# Supplementary model diagnostics', '',
        (f'**{src} ONLY.** Workflow verification. No human evidence.' if src!='OBSERVED'
         else '**OBSERVED.** Review eligibility, exclusions, model assumptions and convergence before inference.'),
        '',
        '|Test|Contrast|n|Fit|Estimate|95% interval|p|Holm p|',
        '|---|---|---:|---|---:|---:|---:|---:|',
    ]
    with (directory/'scipy_models.csv').open('w',encoding='utf-8-sig',newline='') as stream:
        w = csv.writer(stream)
        keys = ('contrast','n','status','reason','estimate','lo95','hi95','p','p_holm')
        w.writerow(['data_source','hypothesis',*keys])
        for name,row in models.items():
            w.writerow([src,name,*(row[k] for k in keys)])
            interval = '—' if row['lo95'] is None else f"{fmt(row['lo95'])} to {fmt(row['hi95'])}"
            body.append(f"|{name}|{row['contrast']}|{row['n']}|{row['status']}|{fmt(row['estimate'])}|"
                        f"{interval}|{fmt(row['p'])}|{fmt(row['p_holm'])}|")
    body += ['', '## Interpretation', '']
    for k,row in models.items():
        if row['reason']:
            body.append(f"- {k} — {row['reason']}. Any estimate shown for this row is descriptive only.")
    body += [
        '- H1 uses valid trials, including uncertainty and timeouts as misses. The Laplace logistic model '
        'crosses random intercepts for slot and stimulus. The probability difference is in fractions. '
        'It averages equally over periods and detour profiles and integrates over both Gaussian intercepts. '
        'The R template separately evaluates probabilities at zero random effects, so those differences can vary.',
        f'- H2 uses paired slots and a two-sided t test on the {plan.subscale_title} subscale. '
        'The separate paired summary provides the resampled interval.',
        '- H3 uses rated blocks and a proportional-odds model with a slot intercept. '
        'The odds ratio above one favors D. Integration uses 41 normal quadrature points, checked against 81.',
        '- Mixed-model intervals are unadjusted asymptotic Wald intervals. Unidentified, singular or unstable '
        'fits have no p-value. Holm adjustments keep three slots in the test family. No model terms are dropped.',
        '', '## H3 threshold check', '',
        'Crude odds of scoring above each cut ignore pairing and period. Investigate variation, empty cells and '
        'crossings before assuming proportional odds. Use the separate R script for adjusted threshold-specific checks.',
        '', '|Cut|D above / other|B above / other|Crude OR|', '|---:|---:|---:|---:|',
    ]
    for t in result['h3_thresholds']:
        body.append(f"|{t['cut']}|{t['D_above']} / {t['D_other']}|{t['B_above']} / {t['B_other']}|{fmt(t['crude_or'])}|")
    (directory/'scipy_models.md').write_text('\n'.join(body)+'\n',encoding='utf-8')
    (directory/'scipy_models.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n',encoding='utf-8')


def fit_models(output_dir: Path):
    """Fit H1–H3 from private scoring exports, preserving the original source label."""
    folder = Path(output_dir)
    paths = [folder/name for name in ('summary.json','trials_scored.csv','blocks.csv')]
    hashes = {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    meta = json.loads(paths[0].read_text(encoding='utf-8-sig'))
    plan = analysis_plan(meta.get('protocol_version',1))
    if meta.get('hypotheses', plan.hypotheses) != plan.hypotheses:
        raise ValueError('Scoring plan conflicts with the protocol version')
    original = _read(paths[1],'data_source trial_id valid slot period stimulus profile condition hit')
    blocks = _read(paths[2],f'data_source slot period condition {plan.subscale} mreq23')
    source = meta.get('data_source')
    if (source not in ('SIMULATED','REHEARSAL','OBSERVED') or
            meta.get('simulated') is not (source!='OBSERVED') or
            any(r['data_source'] != source for r in original+blocks)):
        raise ValueError('Mixed data sources in scored export')
    trials = [r for r in original if r['valid']=='1']
    block_keys = {(r['slot'],r['condition']):r['period'] for r in blocks}
    if (len(trials)!=meta.get('n_valid') or len(block_keys)!=len(blocks) or
            len({r['trial_id'] for r in original})!=len(original) or
            any(r['hit'] not in ('0','1') or block_keys.get((r['slot'],r['condition']))!=r['period'] for r in trials)):
        raise ValueError('Inconsistent scored export')
    if hashes!={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}:
        raise ValueError('Export changed while fitting')
    models = {}
    for name, fit, rows in [('H1',_h1,trials),('H2',_h2,blocks),('H3',_h3,blocks)]:
        row = models[name] = _result(name,len(rows),plan)
        try:
            with np.errstate(invalid='raise',over='raise',divide='raise'):
                fit(rows,row,plan)
        except (ArithmeticError,np.linalg.LinAlgError) as exc:
            row.update(status='unstable',reason=str(exc),lo95=None,hi95=None,p=None)
    for row,p in zip(models.values(),_holm([r['p'] for r in models.values()])):
        row['p_holm']=p
    result = dict(data_source=source,simulated=meta['simulated'],input_sha256=hashes,protocol_version=plan.version,
                  models=models,h3_thresholds=_thresholds(blocks),variance_boundary=_BOUNDARY)
    _write(folder,result)
    return result

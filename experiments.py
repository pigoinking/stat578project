import json
import os
import time
import numpy as np
from scipy.linalg import eigh

from cmnist import load_mnist, Rep, colors, exact_moments, shifts
from spectral import fit, influence_exact, loo_values, Probe, greedy_curate

HERE = os.path.dirname(os.path.abspath(__file__))

K, D_PCA, A_SHIFT = 10, 64, 2
N, P_SP, A_MAX = 1000, 0.6, 3
RHO0, S0 = 2.0, 0.3
SUBSETS = [(0, 1), (1000, 2)]
RING = np.array([max(abs(dx), abs(dy)) for dx, dy in shifts(A_MAX)])
T_SHIFTS = len(RING)
S_GRID = np.round(np.arange(11) * 0.1, 2)
R_GRID = np.arange(13) * 0.25
TOL, H = 1e-3, 1e-4
N_LAB, N_DRAWS, BUDGETS = 100, 100, [20, 50, 100, 500, 5000]


def _log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _make_probe(X, y):
    Xc = X - X.mean(0)
    Y = np.eye(10)[y]
    Y = Y - Y.mean(0)
    return Probe(Xc.T @ Xc / len(X), Xc.T @ Y / len(X))


def _color_probe(X, c):
    Xc, Yc = X - X.mean(0), c - c.mean(0)
    return Probe(Xc.T @ Xc / len(X), Xc.T @ Yc / len(X))


def _shift_dist(rho):
    # Continuous shift range via linear down-weighting of the outer ring.
    w = np.clip(rho - RING + 1, 0, 1)
    return w / w.sum()


def _tail_share(x, f):
    o = np.sort(x)[::-1]
    j = int(f * len(x))
    return float(o[:j].sum() / o.sum())


def _removal_min(a, b, f, iters=200):
    # Exact minimum of (q @ a) / (q @ b) over mass-f removals via Dinkelbach's method.
    n = len(a)
    cap, t = 1.0 / (n * (1.0 - f)), a.sum() / b.sum()
    for _ in range(iters):
        order = np.argsort(a - t * b)
        q = np.zeros(n)
        full = min(int(np.floor(1.0 / cap + 1e-9)), n)
        q[order[:full]] = cap
        if full < n:
            q[order[full]] = max(1.0 - full * cap, 0.0)
        t_new = (q @ a) / (q @ b)
        if abs(t_new - t) <= 1e-13 * t:
            break
        t = t_new
    return float(t_new), np.flatnonzero(q == 0)


def _removal_to_match(a, b, target):
    lo, hi = 0.0, 0.99
    for _ in range(50):
        mid = (lo + hi) / 2.0
        lo, hi = (lo, mid) if _removal_min(a, b, mid)[0] <= target else (mid, hi)
    return float(hi)


class ColoredMNISTTestbed:
    def __init__(self):
        rng = np.random.default_rng(0)
        self.Xtr, self.ytr = load_mnist('train')
        self.Xte, self.yte = load_mnist('test')
        self.perm = rng.permutation(len(self.Xtr))
        self.rep = Rep(self.Xtr[self.perm[:3000]], rng, d=D_PCA, a=A_SHIFT)
        self.POOL = self.perm[3000:]

        cA = rng.uniform(0, 1, (5000, 3))
        self.XA = self.rep.clean(self.Xte[:5000], cA)
        self.yA = self.yte[:5000]
        self.cA = cA

        # Unused draw retained to keep RNG stream aligned with prior runs.
        cB = rng.uniform(0, 1, (5000, 3))
        _ = self.rep.clean(self.Xte[5000:10000], cB)

        idx_c = self.POOL[-5000:]
        cC = np.random.default_rng(578).uniform(0, 1, (5000, 3))
        self.XC = self.rep.clean(self.Xtr[idx_c], cC)
        self.yC = self.ytr[idx_c]
        self.cC = cC

        self.probeA = _make_probe(self.XA, self.yA)
        self.probeC = _make_probe(self.XC, self.yC)
        self.tasks = {
            'digit': (self.probeA, self.probeC),
            'color': (_color_probe(self.XA, self.cA), _color_probe(self.XC, self.cC)),
        }
        self.lab = {
            'digit': (np.eye(10)[self.yA], np.eye(10)[self.yC]),
            'color': (self.cA, self.cC),
        }
        self.draws = {}
        for n in BUDGETS:
            if n >= len(self.XA):
                self.draws[n] = [np.arange(len(self.XA))]
            else:
                r = np.random.default_rng(578 + n)
                self.draws[n] = [r.choice(len(self.XA), n, replace=False) for _ in range(N_DRAWS)]

    def R(self, probe, W):
        return probe.excess(W[:, :K]) / probe.b2

    def accuracy_C(self, Wk):
        FA = np.c_[self.XA @ Wk, np.ones(len(self.XA))]
        FC = np.c_[self.XC @ Wk, np.ones(len(self.XC))]
        coef = np.linalg.lstsq(FA, np.eye(10)[self.yA], rcond=None)[0]
        return float(((FC @ coef).argmax(1) == self.yC).mean())

    def probe_few(self, W, task, n=N_LAB):
        YA, YC = self.lab[task]
        FA = np.c_[self.XA @ W[:, :K], np.ones(len(self.XA))]
        FC = np.c_[self.XC @ W[:, :K], np.ones(len(self.XC))]
        var = ((YC - YC.mean(0)) ** 2).sum()
        err, acc = [], []
        for idx in self.draws[n]:
            Pr = FC @ np.linalg.lstsq(FA[idx], YA[idx], rcond=None)[0]
            err.append(((YC - Pr) ** 2).sum() / var)
            if task == 'digit':
                acc.append((Pr.argmax(1) == self.yC).mean())
        out = dict(err=float(np.mean(err)), err_sd=float(np.std(err)))
        if acc:
            out.update(acc=float(np.mean(acc)), acc_sd=float(np.std(acc)))
        return out

    def setup_fixed(self, n, p, s, a=A_SHIFT, seed=1, offset=0):
        idx = self.POOL[offset:offset + n]
        D, y = self.Xtr[idx], self.ytr[idx]
        c, spur = colors(y, p, np.random.default_rng(seed))
        alpha, beta = self.rep.basis(D, a)
        m, Gsh, Gco = exact_moments(alpha, beta, c, s, split=True)
        mbar = m.mean(0)
        return dict(idx=idx, y=y, c=c, spur=spur, alpha=alpha, beta=beta, m=m - mbar, mbar=mbar, Gsh=Gsh, Gco=Gco)

    def make_subset_data(self, offset, seed):
        return SubsetData(self, offset, seed)


class SubsetData:
    """Precomputed tensors for fast exact (B, Sigma) evaluation at any (s, rho)."""

    def __init__(self, tb, offset, seed):
        idx = tb.POOL[offset:offset + N]
        D, self.y = tb.Xtr[idx], tb.ytr[idx]
        c, self.spur = colors(self.y, P_SP, np.random.default_rng(seed))
        alpha, self.beta = tb.rep.basis(D, A_MAX)
        self.X0 = alpha + np.einsum('itdc,ic->itd', self.beta, c)
        self.X1 = np.einsum('itdc,ic->itd', self.beta, 0.5 - c)
        d = self.d = alpha.shape[2]
        r0, r1 = self.X0.reshape(N, -1), self.X1.reshape(N, -1)
        self.C = [
            (r0.T @ r0 / N).reshape(T_SHIFTS, d, T_SHIFTS, d),
            ((r0.T @ r1 + r1.T @ r0) / N).reshape(T_SHIFTS, d, T_SHIFTS, d),
            (r1.T @ r1 / N).reshape(T_SHIFTS, d, T_SHIFTS, d),
        ]
        self.Cdiag = [np.einsum('tdte->tde', C) for C in self.C]
        self.xbar = [self.X0.mean(0), self.X1.mean(0)]
        bt = self.beta.transpose(1, 0, 3, 2).reshape(T_SHIFTS, N * 3, d)
        self.Bt = np.einsum('tna,tnb->tab', bt, bt) / N

    def BS(self, s, rho):
        pi = _shift_dist(rho)
        coef = (1, s, s * s)
        c = pi @ (self.xbar[0] + s * self.xbar[1])
        B = sum(q * np.einsum('t,tdse,s->de', pi, C, pi, optimize=True) for q, C in zip(coef, self.C)) - np.outer(c, c)
        S = (
            sum(q * np.einsum('t,tde->de', pi, Cd) for q, Cd in zip(coef, self.Cdiag))
            - np.outer(c, c)
            + (s * s / 12.0) * np.einsum('t,tde->de', pi, self.Bt)
        )
        return B, S

    def pairs(self, s, rho):
        pi = _shift_dist(rho)
        xb = self.X0 + s * self.X1
        return xb - pi @ xb.mean(0), pi

    def image_moments(self, s, rho):
        xb, pi = self.pairs(s, rho)
        m = np.einsum('t,itd->id', pi, xb)
        P = np.einsum('ia,ib->iab', m, m)
        Gam = (
            np.einsum('t,itd,ite->ide', pi, xb, xb, optimize=True)
            - P
            + (s * s / 12.0) * np.einsum('t,itdc,itec->ide', pi, self.beta, self.beta, optimize=True)
        )
        return P, Gam


def _filter_curve(S, P, probe, rounds, per_round=10):
    keep = np.arange(len(S))
    Ws = [fit(S.mean(0), P.mean(0), K)[1]]
    for _ in range(rounds):
        v, _ = loo_values(S[keep], P[keep], probe, K)
        keep = np.setdiff1d(keep, keep[np.argsort(v)[:per_round]])
        Ws.append(fit(S[keep].mean(0), P[keep].mean(0), K)[1])
    return Ws, keep


def _tune_aug(tb, data, s, rho):
    # Coordinate descent on (s, rho) guided by first-order augmentation gradients.
    fits = 0

    def solve(S, B):
        nonlocal fits
        fits += 1
        return fit(S, B)

    def task_G(W):
        a, rh = tb.probeA.grad_parts(W, K)
        return 2.0 * a @ rh.T

    def aug_grads(cur_s, cur_r, lam, W, G):
        B0, S0_ = data.BS(cur_s, cur_r)
        Wk, Wd = W[:, :K], W[:, K:]
        gap = lam[:K, None] - lam[None, K:]
        out = {}
        for param, step, lo, hi, cur in (('s', 0.1, 0, 1, cur_s), ('rho', 0.25, 0, 3, cur_r)):
            for sign in (+1, -1):
                if not lo - 1e-9 <= cur + sign * step <= hi + 1e-9:
                    continue
                e = sign * H
                B1, S1 = data.BS(cur_s + e, cur_r) if param == 's' else data.BS(cur_s, cur_r + e)
                dB, dS = (B1 - B0) / H, (S1 - S0_) / H
                Tt = (Wk.T @ dB @ Wd - lam[:K, None] * (Wk.T @ dS @ Wd)) / gap
                out[(param, sign)] = -float((G * Tt).sum()) * step / tb.probeA.b2
        return out

    i_s, i_r = int(round(s * 10)), int(round(rho * 4))
    lam, W = solve(*data.BS(S_GRID[i_s], R_GRID[i_r])[::-1])
    R_cur = tb.R(tb.probeA, W)
    for _ in range(40):
        pred = aug_grads(S_GRID[i_s], R_GRID[i_r], lam, W, task_G(W))
        moved = False
        for (param, sign), dR in sorted(pred.items(), key=lambda kv: kv[1]):
            if dR > -TOL:
                break
            j_s, j_r = (i_s + sign, i_r) if param == 's' else (i_s, i_r + sign)
            lam1, W1 = solve(*data.BS(S_GRID[j_s], R_GRID[j_r])[::-1])
            R1 = tb.R(tb.probeA, W1)
            if R1 < R_cur:
                i_s, i_r, lam, W, R_cur, moved = j_s, j_r, lam1, W1, R1, True
                break
        if not moved:
            break
    return float(S_GRID[i_s]), float(R_GRID[i_r]), fits


def run_experiment_1(tb):
    _log("Experiment 1: s = 1, rho = 2 (color vs. digit task)")
    runs = []
    for sub, (offset, seed) in enumerate(SUBSETS):
        data = tb.make_subset_data(offset, seed)
        out = dict(subset=sub)
        Wg = [fit(*data.BS(s, RHO0)[::-1], K)[1] for s in S_GRID]
        curves = {t: dict(A=[tb.R(pa, W) for W in Wg], C=[tb.R(pc, W) for W in Wg]) for t, (pa, pc) in tb.tasks.items()}

        leak = {}
        for s in (S0, 1.0):
            xb, pi = data.pairs(s, RHO0)
            m = np.einsum('t,itd->id', pi, xb)
            delta = -(1.0 - s) * np.einsum('t,itd->id', pi, data.X1)
            leak[str(s)] = float(((delta - delta.mean(0)) ** 2).sum() / (m ** 2).sum())
        out['color_leak_share'] = leak

        P, Gam = data.image_moments(1.0, RHO0)
        S = P + Gam
        W0 = fit(S.mean(0), P.mean(0), K)[1]
        rand_keep = [np.random.default_rng(sd).permutation(N)[int(0.05 * N):] for sd in range(5)]
        W_rand = [fit(S[kr].mean(0), P[kr].mean(0), K)[1] for kr in rand_keep]
        for t, (pa, pc) in tb.tasks.items():
            Ws, _ = _filter_curve(S, P, pa, rounds=5)
            iA = int(np.argmin(curves[t]['A']))
            r = dict(
                R0_C=tb.R(pc, W0),
                gain_curate_C=tb.R(pc, W0) - tb.R(pc, Ws[-1]),
                gain_random_C=[tb.R(pc, W0) - tb.R(pc, W) for W in W_rand],
                s_best_A=float(S_GRID[iA]),
                gain_knob_C=tb.R(pc, W0) - curves[t]['C'][iA],
            )
            enc = (('base', W0), ('curated', Ws[-1]), ('knob', Wg[iA]))
            r['probe100'] = {name: tb.probe_few(W_, t, N_LAB) for name, W_ in enc}
            out[t] = r

        lam, W = fit(S.mean(0), P.mean(0))
        xb, pi = data.pairs(1.0, RHO0)
        m = np.einsum('t,itd->id', pi, xb)
        Gcol = (1.0 / 12.0) * np.einsum('t,itdc,itec->ide', pi, data.beta, data.beta, optimize=True)
        Gsh = Gam - Gcol
        mean_t, _ = influence_exact(m, Gam, lam, W, K, split=True)
        Wk, Wd = W[:, :K], W[:, K:]
        gap = (lam[:K, None] - lam[None, K:])[None]
        unev = {
            name: -lam[:K][None, :, None] * np.einsum('aj,iab,bl->ijl', Wk, G - G.mean(0), Wd, optimize=True) / gap
            for name, G in (('shift', Gsh), ('color', Gcol))
        }
        E = dict(
            leak=float((mean_t ** 2).sum()),
            shift_uneven=float((unev['shift'] ** 2).sum()),
            color_uneven=float((unev['color'] ** 2).sum()),
        )
        tot = sum(E.values())
        out['influence_energy_shares'] = {k_: v / tot for k_, v in E.items()}
        runs.append(out)

    mean = lambda xs: float(np.mean(xs))
    cut = lambda r, t, nm: 100.0 * (r[t]['probe100']['base']['err'] - r[t]['probe100'][nm]['err']) / r[t]['probe100']['base']['err']
    return dict(
        color=dict(
            curate=[r['color']['gain_curate_C'] for r in runs],
            knob=[r['color']['gain_knob_C'] for r in runs],
            random_lo=min(min(r['color']['gain_random_C']) for r in runs),
            random_hi=max(max(r['color']['gain_random_C']) for r in runs),
            R0=[r['color']['R0_C'] for r in runs],
            s_best=[r['color']['s_best_A'] for r in runs],
        ),
        digit=dict(
            curate=[r['digit']['gain_curate_C'] for r in runs],
            knob=[r['digit']['gain_knob_C'] for r in runs],
            R0=[r['digit']['R0_C'] for r in runs],
            s_best=[r['digit']['s_best_A'] for r in runs],
        ),
        leak_share=dict(
            s03=mean([r['color_leak_share']['0.3'] for r in runs]),
            s1=mean([r['color_leak_share']['1.0'] for r in runs]),
        ),
        energy={k_: [r['influence_energy_shares'][k_] for r in runs] for k_ in runs[0]['influence_energy_shares']},
        probe100={
            t: dict(
                cut_curate=[cut(r, t, 'curated') for r in runs],
                cut_knob=[cut(r, t, 'knob') for r in runs],
                err_base=[r[t]['probe100']['base']['err'] for r in runs],
                **(
                    dict(
                        acc_base=[100.0 * r['digit']['probe100']['base']['acc'] for r in runs],
                        acc_curated=[100.0 * r['digit']['probe100']['curated']['acc'] for r in runs],
                    )
                    if t == 'digit'
                    else {}
                ),
            )
            for t in ('digit', 'color')
        },
    )


def run_experiment_2(tb):
    _log("Experiment 2: curation band vs. color jitter (s = 0.3, rho = 2)")
    st3, st1 = tb.setup_fixed(1000, 0.6, 0.3), tb.setup_fixed(1000, 0.6, 1.0)
    G3, G1 = (st['Gsh'] + st['Gco'] for st in (st3, st1))
    P3 = np.einsum('ia,ib->iab', st3['m'], st3['m'])
    B3, B1 = P3.mean(0), np.einsum('ia,ib->ab', st1['m'], st1['m']) / 1000.0
    kp, V = eigh(B3, G3.mean(0))
    kp, V = kp[::-1], V[:, ::-1]

    _, keepi = greedy_curate(P3 + G3, P3, tb.probeA, K, 50)
    Bq, Gq = P3[keepi].mean(0), G3[keepi].mean(0)

    feats = []
    for j in range(4):
        v = V[:, j]
        k1 = float((v @ B1 @ v) / (v @ G1.mean(0) @ v))
        a3, g3 = (st3['m'] @ v) ** 2, np.einsum('a,iab,b->i', v, G3, v)
        a1, g1 = (st1['m'] @ v) ** 2, np.einsum('a,iab,b->i', v, G1, v)
        eta, zeta = _tail_share(a3, 0.05), _tail_share(g3, 0.05)
        band_lo, band_hi = float((1.0 - eta) * kp[j]), float(kp[j] / (1.0 - zeta))
        k_curated = float((v @ Bq @ v) / (v @ Gq @ v))

        sig = np.sort(a3)[::-1]
        share = 1.0 - k1 / kp[j]
        cum = np.concatenate([[0.0], np.cumsum(sig) / sig.sum()])
        mm = int(np.searchsorted(cum, share))
        cost = float((mm - 1 + (share - cum[mm - 1]) / (sig[mm - 1] / sig.sum())) / len(sig))

        k_rm, removed = _removal_min(a3, g3, 0.05)
        cost_exact = _removal_to_match(a3, g3, k1)

        def aug_on(idx):
            a_, g_ = a3.copy(), g3.copy()
            a_[idx], g_[idx] = a1[idx], g1[idx]
            return float(a_.sum() / g_.sum())

        rng = np.random.default_rng(j)
        k_aug_same = aug_on(removed)
        k_aug_rand = float(np.mean([aug_on(rng.choice(len(a3), 50, replace=False)) for _ in range(20)]))

        feats.append(dict(
            j=j + 1,
            kappa=float(kp[j]),
            band_lo=band_lo,
            band_hi=band_hi,
            kappa_curated=k_curated,
            kappa_knob=k1,
            cost=cost,
            eta=eta,
            kappa_removal_min=k_rm,
            cost_exact=cost_exact,
            kappa_aug_same5=k_aug_same,
            kappa_aug_random5=k_aug_rand,
        ))
    return feats


def run_experiment_3(tb):
    _log("Experiment 3: tune augmentation first vs. filter only")
    runs = []
    for sub, (offset, seed) in enumerate(SUBSETS):
        data = tb.make_subset_data(offset, seed)
        s_t, r_t, n_fits = _tune_aug(tb, data, S0, RHO0)
        out = dict(subset=sub, tuned=[s_t, r_t], fits=n_fits)
        for arm, (s, rho) in (('filter only', (S0, RHO0)), ('tune, then filter', (s_t, r_t))):
            P, Gam = data.image_moments(s, rho)
            Ws, _ = _filter_curve(P + Gam, P, tb.probeA, rounds=30)
            p100 = [tb.probe_few(W, 'digit', N_LAB) for W in Ws]
            out[arm] = dict(
                removed_pct=list(range(31)),
                R_C=[tb.R(tb.probeC, W) for W in Ws],
                acc_C=[tb.accuracy_C(W[:, :K]) for W in Ws],
                acc100=[100.0 * p['acc'] for p in p100],
            )
        runs.append(out)

    fo, tf = 'filter only', 'tune, then filter'
    return dict(
        removed=list(range(31)),
        filter_only=[[r[fo]['R_C'][p] for r in runs] for p in range(31)],
        tune_then_filter=[[r[tf]['R_C'][p] for r in runs] for p in range(31)],
        acc_filter_only=[[r[fo]['acc_C'][p] for r in runs] for p in range(31)],
        acc_tune_then_filter=[[r[tf]['acc_C'][p] for r in runs] for p in range(31)],
        tuned=[r['tuned'] for r in runs],
        fits=[r['fits'] for r in runs],
        acc100_filter_only=[[r[fo]['acc100'][p] for r in runs] for p in range(31)],
        acc100_tune_then_filter=[[r[tf]['acc100'][p] for r in runs] for p in range(31)],
    )


def run_all(out_path=os.path.join(HERE, 'practice_data.json')):
    tb = ColoredMNISTTestbed()
    data = dict(
        level2=run_experiment_1(tb),
        band=run_experiment_2(tb),
        tune=run_experiment_3(tb),
    )
    with open(out_path, 'w') as fh:
        json.dump(data, fh, indent=1)
    _log(f"Saved {out_path}")
    return data


if __name__ == '__main__':
    run_all()

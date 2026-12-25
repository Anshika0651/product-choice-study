"""SIMULATION ONLY: no human data. Does personalised labelling reduce regret
more than one shared label rule, if shoppers follow a logit choice model?"""
import numpy as np, csv
L, J, N, TEST = 3, 4, 150, 200          # labels, products per screen, shoppers, test screens
MU = np.array([0.8, 0.6, 0.5])          # assumed average label effects (log-odds)

def catalogue(rng, n=40):
    q = rng.uniform(0, 1, n)            # latent quality, so better specs cost more
    specs = np.clip(q[:, None]*0.4 + rng.uniform(0, 0.6, (n, 4)), 0, 1)  # battery, sound, ANC, comfort
    cheap = np.clip(1 - q + rng.normal(0, 0.15, n), 0, 1)
    return np.column_stack([specs, cheap])

def screens(rng, T, n_items):           # T screens of J distinct products per shopper
    return np.argsort(rng.random((N, T, n_items)), axis=2)[:, :, :J]

def softmax(v):
    e = np.exp(v - v.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)

def fit(U, X, y, iters=40):
    """Empirical Bayes: shared beta, per-shopper label effects shrunk to a population prior."""
    mu, var, beta = np.zeros(L), np.ones(L), 5.0
    g = np.zeros((N, L))
    Y = np.eye(J)[y]
    for _ in range(iters):
        for _ in range(3):
            p = softmax(beta*U + np.einsum('ntjl,nl->ntj', X, g))
            xbar = np.einsum('ntj,ntjl->ntl', p, X)
            grad = np.einsum('ntj,ntjl->nl', Y - p, X) - (g - mu)/var
            H = (np.einsum('ntj,ntjl,ntjm->nlm', p, X, X)
                 - np.einsum('ntl,ntm->nlm', xbar, xbar) + np.diag(1/var))
            g += np.clip(np.linalg.solve(H, grad[..., None])[..., 0], -1, 1)
        p = softmax(beta*U + np.einsum('ntjl,nl->ntj', X, g))
        ubar = (p*U).sum(-1)
        beta += ((Y - p)*U).sum() / ((p*U**2).sum(-1) - ubar**2).sum()
        mu = g.mean(0)
        var = np.maximum(((g - mu)**2 + np.diagonal(np.linalg.inv(H), axis1=1, axis2=2)).mean(0), 1e-3)
    return g, mu

def run(seed, sigma=0.5, T=24, beta=8.0, pref_noise=0.0):
    rng = np.random.default_rng(seed)
    cat = catalogue(rng)
    w_true = rng.dirichlet(np.full(5, 2.0), N)
    w_said = np.abs(w_true + rng.normal(0, pref_noise, w_true.shape))
    w_said /= w_said.sum(1, keepdims=True)
    g_true = MU + rng.normal(0, sigma, (N, L))
    who = np.arange(N)[:, None, None]
    U_true, U_said = (w_true @ cat.T), (w_said @ cat.T)

    # calibration: label 0,1,2 or none (3), balanced, on a random product
    S = screens(rng, T, len(cat))
    lab = rng.permuted(np.tile(np.arange(T) % (L+1), (N, 1)), axis=1)
    pos = rng.integers(0, J, (N, T))
    X = np.zeros((N, T, J, L))
    n, t = np.nonzero(lab < L)
    X[n, t, pos[n, t], lab[n, t]] = 1
    P = softmax(beta*U_true[who, S] + np.einsum('ntjl,nl->ntj', X, g_true))
    y = (P.cumsum(-1) > rng.random((N, T, 1))*(1 - 1e-12)).argmax(-1)
    g_hat, mu_hat = fit(U_said[who, S], X, y)

    # test on new screens, using exact choice probabilities
    S = screens(rng, TEST, len(cat))
    ut, us = U_true[who, S], U_said[who, S]
    best = us.argmax(-1)
    regret = ut.max(-1, keepdims=True) - ut
    def score(label, where):            # label: (N,TEST) with -1 = none
        X = np.zeros((N, TEST, J, L))
        n, t = np.nonzero(label >= 0)
        X[n, t, where[n, t], label[n, t]] = 1
        p = softmax(beta*ut + np.einsum('ntjl,nl->ntj', X, g_true))
        return (p*regret).sum(-1).mean()
    full = lambda a: np.repeat(a[:, None], TEST, 1)
    shared = np.full((N, TEST), mu_hat.argmax())
    out = {
        'none': score(np.full((N, TEST), -1), best),
        'random': score(rng.integers(0, L, (N, TEST)), rng.integers(0, J, (N, TEST))),
        'shared': score(shared, best),
        'personalised': score(full(g_hat.argmax(1)), best),
        'oracle': score(full(g_true.argmax(1)), best),
    }
    out['recovery_r'] = np.nan if sigma == 0 else np.mean([np.corrcoef(g_hat[:, l], g_true[:, l])[0, 1] for l in range(L)])
    return out

def condition(name, value, reps=30):
    res = [run(s, **{**dict(sigma=0.5, T=24), **value}) for s in range(reps)]
    m = {k: np.mean([r[k] for r in res]) for k in res[0]}
    gain = np.array([100*(r['shared'] - r['personalised'])/r['shared'] for r in res])
    m.update(sweep=name, **{**dict(sigma=0.5, T=24, beta=8.0, pref_noise=0.0), **value},
             gain_pct=gain.mean(), gain_ci95=1.96*gain.std(ddof=1)/np.sqrt(reps))
    return m

rows = [condition('main', dict(sigma=s, T=T)) for s in (0, .25, .5, 1.0) for T in (12, 24, 48, 96)]
rows += [condition('choice_consistency', dict(beta=b)) for b in (4.0, 16.0)]
rows += [condition('preference_error', dict(pref_noise=e)) for e in (.05, .15)]
with open('results.csv', 'w', newline='') as f:
    wr = csv.DictWriter(f, fieldnames=['sweep','sigma','T','beta','pref_noise','none','random','shared','personalised','oracle','recovery_r','gain_pct','gain_ci95'])
    wr.writeheader(); wr.writerows([{k: (round(float(v), 4) if not isinstance(v, str) else v) for k, v in r.items()} for r in rows])

import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.figure(figsize=(7, 4.3))
for s in (0, .25, .5, 1.0):
    r = [x for x in rows if x['sweep'] == 'main' and x['sigma'] == s]
    plt.errorbar([x['T'] for x in r], [x['gain_pct'] for x in r], [x['gain_ci95'] for x in r], marker='o', capsize=3, label=f'SD = {s}')
plt.axhline(0, color='grey', lw=1); plt.xscale('log'); plt.xticks([12, 24, 48, 96], [12, 24, 48, 96])
plt.xlabel('Calibration choices per shopper'); plt.ylabel('Regret reduction vs shared rule (%)')
plt.title('SIMULATED shoppers: gain from personalised labels'); plt.legend(title='Differences between people')
plt.tight_layout(); plt.savefig('gain.png', dpi=160)

#!/usr/bin/env python3
"""
m8_df_iteration_checks.py
=========================
How the frozen-DF threshold depends on the
iteration's starting point, and what a single pass (Adams 2000) gives.

The production iteration (adams_df_boundfraction._bound_fraction_at) starts
from psi_b = psi_star, i.e. every star counted as bound, and removes the
unbound ones until F_b stops changing. F_b = 0 is always a fixed point of
that map, so a start from a small bound seed can only land on the same
branch or a lower one. Here the start is psi_b = s * psi_star with
s = 1, 0.5, 0.2, and "single pass" means one iteration from s = 1.

The body of bound_fraction_init is _bound_fraction_at with two changes: the
starting potential is scaled by s, and n_iter is a parameter.

Output: m8_df_iteration.csv (W0, variant, SFE_DF, worst_err)
"""
import sys
import numpy as np
sys.path.append('../01_king_sfe_analysis')
sys.path.append('../03_multi_profile_analysis')
sys.path.append('../04_adams_df_boundfraction')
import adams_df_boundfraction as A
from king_sfe_analysis import king_model

N_EPS = 8000


def bound_fraction_init(model, rho_g, s_init=1.0, n_iter=60, tol=1e-6):
    x, rho_s = model['x'], model['rho']
    psi_tot, _ = A.relative_potential(x, rho_s + rho_g)
    psi_star, M_s = A.relative_potential(x, rho_s)
    psi_t = psi_tot[-1] if np.isfinite(model.get('rt', np.inf)) else 0.0
    eps, f = A.eddington_f_analytic(model, rho_g, psi_t, n_eps=N_EPS)

    def df_density(psi_cap):
        eps_min = np.maximum(psi_t, psi_tot - psi_cap)
        E, PT, EM = eps[None, :], psi_tot[:, None], eps_min[:, None]
        w = np.where((E >= EM) & (E <= PT),
                     f[None, :] * np.sqrt(np.maximum(PT - E, 0.0)), 0.0)
        return 4.0 * np.pi * np.sqrt(2.0) * np.trapezoid(w, eps, axis=1)

    rho_check = df_density(np.full_like(x, np.inf))
    sel = (M_s > 0.01) & (M_s < 0.95)
    err = float(np.max(np.abs(rho_check - rho_s)[sel] / np.maximum(rho_s, 1e-12)[sel]))
    corr = np.clip(np.where(rho_check > 0, rho_s / np.maximum(rho_check, 1e-300), 0.0), 0, 2)

    psi_b = s_init * psi_star
    F_old = 1.0
    for _ in range(n_iter):
        rho_b = np.minimum(df_density(psi_b) * corr, rho_s)
        psi_b, M_b = A.relative_potential(x, rho_b)
        F = M_b[-1]
        if abs(F - F_old) < tol:
            break
        F_old = F
    return F, err


def threshold(model, s_init, n_iter, lo=0.003, hi=0.6, n_scan=9, n_bisect=9):
    def F_at(sfe):
        tsf = A.tsf_for_threshold(model, sfe, 'total')
        rho_g = A.analyze_generic(model, tsf)['rho_g']
        return bound_fraction_init(model, rho_g, s_init, n_iter)
    scan = np.geomspace(lo, hi, n_scan)
    ev = [F_at(s) for s in scan]
    Fs = np.array([e[0] for e in ev]); worst = max(e[1] for e in ev)
    br = [i for i in range(1, n_scan) if Fs[i - 1] < A.F_MIN <= Fs[i]]
    if not br:
        return np.nan, worst
    a, b = scan[br[-1] - 1], scan[br[-1]]
    for _ in range(n_bisect):
        m = np.sqrt(a * b); F, e = F_at(m); worst = max(worst, e)
        a, b = (m, b) if F < A.F_MIN else (a, m)
    return np.sqrt(a * b), worst


if __name__ == '__main__':
    rows = []
    variants = [('iterated, start all bound', 1.0, 60),
                ('iterated, start 0.5 psi_star', 0.5, 60),
                ('iterated, start 0.2 psi_star', 0.2, 60),
                ('single pass (Adams 2000)', 1.0, 1)]
    for W0 in (3.0, 6.0, 9.0, 13.0):
        m = king_model(W0)
        for lab, s, n in variants:
            sc, worst = threshold(m, s, n)
            rows.append([W0, lab, sc, worst])
            print(f'W0={W0:4.1f}  {lab:30s} SFE_DF={sc:.4f}  worst_err={worst:.3g}',
                  flush=True)
    np.savetxt('m8_df_iteration.csv', np.array(rows, dtype=object), fmt='%s',
               delimiter=', ', header='W0, variant, SFE_DF, worst_err', comments='')

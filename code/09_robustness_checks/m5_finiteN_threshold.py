#!/usr/bin/env python3
"""
m5_finiteN_threshold.py
=======================
Does the frozen-DF threshold move with N?

mc_finiteN_scaling.csv measured the survival probability p at ONE SFE per
W0, just below the converged threshold, and found p > 0.5 at N <= 3e3. That
already means the median crossing sits below the converged value at small N.
Here we measure p(SFE) on a grid at each N and locate the crossing p = 0.5,
so the shift is quantified rather than inferred.

Same realizations as mc_finiteN_scaling.py (150 seeds from rng(777)), same
survival cut F_b > 0.02. The crossing and its error come from a binomial
maximum-likelihood fit of a logistic in SFE.

Run with an agama 1.0.157 Python.
Output: m5_finiteN_pgrid.csv (W0, N, SFE, n_seeds, p, mean_Fb)
        m5_finiteN_threshold.csv (W0, N, SFE_50, err, width_10_90)
"""
import sys
import numpy as np
from scipy.optimize import minimize
sys.path.append('../01_king_sfe_analysis')
sys.path.append('../05_mc_bound_fraction_agama')
import agama
from mc_bound_fraction_agama import (build_model, bound_fraction_particles,
                                     tsf_for_sfe)

N_SEEDS = 150
F_MIN = 0.02
N_LIST = [1_000, 3_000, 10_000, 30_000, 100_000]
SFE_GRID = {3.0: np.round(np.linspace(0.255, 0.315, 13), 4),
            9.0: np.round(np.linspace(0.026, 0.056, 16), 4)}


def p_at(W0, sfe, seeds):
    pot_total, _, df, sfe_act = build_model(W0, tsf_for_sfe(W0, sfe))
    gm = agama.GalaxyModel(potential=pot_total, df=df)
    out = {}
    for N in N_LIST:
        Fs = []
        for s in seeds:
            agama.setRandomSeed(int(s)); np.random.seed(int(s))
            xv, _ = gm.sample(N)
            Fs.append(bound_fraction_particles(xv[:, :3], xv[:, 3:])[0])
        Fs = np.array(Fs)
        out[N] = (sfe_act, float(np.mean(Fs > F_MIN)), float(Fs.mean()))
    return out


def logistic_fit(s, k, n):
    """Binomial ML fit of p = 1/(1+exp(-(s-s50)/w)); returns s50, err, 10-90 width."""
    def nll(par):
        s50, lw = par
        p = 1 / (1 + np.exp(-(s - s50) / np.exp(lw)))
        p = np.clip(p, 1e-12, 1 - 1e-12)
        return -np.sum(k * np.log(p) + (n - k) * np.log(1 - p))
    i = np.argmin(np.abs(k / n - 0.5))
    res = minimize(nll, [s[i], np.log(0.003)], method='Nelder-Mead',
                   options=dict(xatol=1e-7, fatol=1e-9, maxiter=4000))
    s50, lw = res.x
    h = 1e-5 * max(abs(s50), 1e-3)
    d2 = (nll([s50 + h, lw]) - 2 * nll([s50, lw]) + nll([s50 - h, lw])) / h**2
    err = 1 / np.sqrt(d2) if d2 > 0 else np.nan
    return s50, err, 2 * np.log(9) * np.exp(lw)


def main():
    seeds = np.random.default_rng(777).integers(1_000_000, 99_999_999, size=N_SEEDS)
    grid_rows, thr_rows = [], []
    for W0, grid in SFE_GRID.items():
        per_N = {N: [] for N in N_LIST}
        for sfe in grid:
            for N, (sa, p, mF) in p_at(W0, sfe, seeds).items():
                per_N[N].append((sa, p))
                grid_rows.append([W0, N, sa, N_SEEDS, p, mF])
            print(f'W0={W0} SFE={sfe:.4f}: ' +
                  ' '.join(f'{N}:{per_N[N][-1][1]:.2f}' for N in N_LIST), flush=True)
            np.savetxt('m5_finiteN_pgrid.csv', np.array(grid_rows), fmt='%.6g',
                       delimiter=', ', header='W0, N, SFE, n_seeds, p_survive, mean_Fb',
                       comments='')
        for N in N_LIST:
            a = np.array(per_N[N])
            s50, err, wid = logistic_fit(a[:, 0], np.round(a[:, 1] * N_SEEDS), N_SEEDS)
            thr_rows.append([W0, N, s50, err, wid])
            print(f'  W0={W0} N={N:>6}: SFE_50={s50:.4f} +- {err:.4f}, '
                  f'10-90 width {wid:.4f}', flush=True)
    np.savetxt('m5_finiteN_threshold.csv', np.array(thr_rows), fmt='%.6g',
               delimiter=', ', header='W0, N, SFE_50, err, width_10_90', comments='')


if __name__ == '__main__':
    main()

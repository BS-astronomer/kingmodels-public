#!/usr/bin/env python3
"""
robustness_checks.py
====================
Cheap robustness checks behind Sects. 5 and 7 of the paper.
Virial criterion only; nothing here touches the frozen DF or the Monte Carlo.

M2  SFE_vir(W0) when eSFE_surv is not constant: (a) constant rescalings,
    (b) the eSFE_surv(W0) that would hold SFE_vir flat beyond its minimum,
    (c) a linear decline of eSFE_surv with W0.
M3  (a) eta(W0) for gas profiles unrelated to PP13 but cut at the stellar r_t;
    (b) gas envelope beyond r_t. A spherical shell outside every star exerts
    no force on the stars, so W_sg and the stellar velocities are unchanged:
    the envelope only adds mass to the SFE bookkeeping. With M_env a fixed
    multiple of the enclosed gas the argmin cannot move; we also try an r^-2
    envelope out to R_J = 20 r_h (lambda = 0.05).
M4  r_SF/r_t at the truncated threshold for eps_ff = 0.01, 0.05, 0.10.
m7  extremum locations of the segregation ratio and SFE_vir on a 0.05 grid.

Outputs: m2_esfe_sensitivity.csv, m3_gas_profiles.csv, m3_envelope.csv,
         m4_rsf_over_rt.csv, m7_fine_extrema.csv
"""

import sys
import numpy as np
from scipy.integrate import cumulative_trapezoid
from scipy.optimize import brentq

sys.path.append('../01_king_sfe_analysis')
sys.path.append('../02_king_sfe_mechanism')
sys.path.append('../03_multi_profile_analysis')
from king_sfe_analysis import (king_model, gas_density, analyze, critical_sfe,
                               tsf_for_sfe)
from king_sfe_mechanism import diagnostics_at_critical
from multi_profile_analysis import rho_sf

W_COARSE = np.round(np.arange(0.5, 20.001, 0.5), 2)
W_FINE = np.round(np.arange(7.5, 9.501, 0.05), 2)


def argmin_report(w, y):
    i = int(np.nanargmin(y))
    return w[i], y[i]


def eta_for(m, rho_g):
    x, rs, Ms = m['x'], m['rho'], m['M']
    Mg = cumulative_trapezoid(4 * np.pi * x**2 * rho_g, x, initial=0.0)
    Wss = np.trapezoid(4 * np.pi * rs * Ms * x, x)
    Wsg = np.trapezoid(4 * np.pi * rs * Mg * x, x)
    # Rounding can drop the grid point at r_t itself. Add the gas between the
    # last grid point and r_t, or eta jitters by ~1e-3 for a gas that does not
    # vanish at the edge, enough to move a flat minimum by one W0 step.
    M_gas = Mg[-1] + 4 * np.pi * m['rt']**2 * rho_g[-1] * (m['rt'] - x[-1])
    return Wsg / (M_gas * Wss)


def m2(models):
    print('M2: eSFE_surv sensitivity')
    rows = []
    for es in (0.15, 0.25, 1 / 3, 0.5):
        sc = np.array([critical_sfe(models[w], es) for w in W_COARSE])
        wmin, smin = argmin_report(W_COARSE, sc)
        print(f'  constant eSFE_surv={es:.3f}: min SFE_vir={smin:.4f} at W0={wmin}')
        rows += [['constant', es, w, s] for w, s in zip(W_COARSE, sc)]
    # (b) eSFE_surv(W0) that keeps SFE_vir at its eSFE=1/3 minimum
    sc3 = np.array([critical_sfe(models[w], 1 / 3) for w in W_COARSE])
    wmin, smin = argmin_report(W_COARSE, sc3)
    for w in W_COARSE[W_COARSE > wmin]:
        m = models[w]
        f = lambda es: critical_sfe(m, es) - smin
        es_flat = brentq(f, 0.05, 1 / 3)
        rows.append(['flat', es_flat, w, smin])
        if w in (10.0, 12.0, 13.5, 16.0, 20.0):
            print(f'  flat line: W0={w:5.1f} needs eSFE_surv={es_flat:.3f} '
                  f'({100 * (1 - 3 * es_flat):.0f} % below 1/3)')
    # (c) linear decline from 1/3 at W0=0.5 to (1-s)/3 at W0=20
    for s in (0.1, 0.2, 0.3, 0.4):
        es_w = (1 / 3) * (1 - s * (W_COARSE - 0.5) / 19.5)
        sc = np.array([critical_sfe(models[w], e) for w, e in zip(W_COARSE, es_w)])
        wmin2, smin2 = argmin_report(W_COARSE, sc)
        rising = sc[W_COARSE > wmin2].max() - smin2 if wmin2 < 20 else 0.0
        print(f'  linear decline {100 * s:.0f} % over W0=0.5-20: min at W0={wmin2}, '
              f'rise beyond min {rising:.4f}')
        rows += [[f'linear{s:.1f}', e, w, v] for w, e, v in zip(W_COARSE, es_w, sc)]
    np.savetxt('m2_esfe_sensitivity.csv', np.array(rows, dtype=object),
               fmt='%s', delimiter=', ', header='case, eSFE_surv, W0, SFE_vir',
               comments='')


def m3(models):
    print('M3: gas profiles cut at r_t')
    W = np.round(np.arange(5.0, 13.001, 0.1), 2)
    shapes = {}
    for w in W:
        m = king_model(w)
        x, rs, rt = m['x'], m['rho'], m['rt']
        rc = x[np.argmin(np.abs(rs - 0.5 * rs[0]))]   # half-central-density radius
        inside = (x <= rt * (1 + 1e-9)).astype(float)
        prof = {f'rho_star^{p:.2f}': np.clip(rs, 0, None)**p * inside
                for p in (0.4, 0.5, 2 / 3, 0.8)}
        prof['uniform'] = inside
        prof['cored r^-1'] = inside / (1 + x / rc)
        prof['cored r^-2'] = inside / (1 + (x / rc)**2)
        for k, g in prof.items():
            shapes.setdefault(k, []).append(eta_for(m, g))
    rows = []
    for k, v in shapes.items():
        v = np.array(v)
        wmin, emin = argmin_report(W, v)
        # with a fixed gas shape eta does not depend on the gas mass, so
        # SFE_vir = eta/(eta+2) exactly and shares the argmin
        print(f'  {k:16s} eta_min={emin:.3f} at W0={wmin}')
        rows.append([k, wmin, emin, emin / (emin + 2)])
    np.savetxt('m3_gas_profiles.csv', np.array(rows, dtype=object), fmt='%s',
               delimiter=', ', header='gas_profile, W0_at_eta_min, eta_min, SFE_vir_min',
               comments='')

    print('M3: gas envelope beyond r_t (r^-2 out to R_J = 20 r_h)')
    rows = []
    for w in W_COARSE:
        m = models[w]
        sc = critical_sfe(m, 1 / 3)
        tsf = tsf_for_sfe(m, sc)
        r = analyze(m, tsf)
        x, rt, rh = m['x'], m['rt'], m['rh']
        Mg_in = r['M_g'][-1]
        sh = (x >= rh) & (x <= rt)
        rho_bar = np.trapezoid(4 * np.pi * x[sh]**2 * r['rho_g'][sh], x[sh]) / \
            (4 * np.pi / 3 * (rt**3 - rh**3))
        R_J = 20.0 * rh
        M_env = 4 * np.pi * rho_bar * rt**2 * max(R_J - rt, 0.0)
        sfe_glob = 1.0 / (1.0 + Mg_in + M_env)
        rows.append([w, sc, Mg_in, M_env, sfe_glob])
    rows = np.array(rows)
    for col, lab in ((1, 'gas cut at r_t'), (4, 'with r^-2 envelope to R_J')):
        wmin, smin = argmin_report(rows[:, 0], rows[:, col])
        print(f'  {lab:26s}: min SFE={smin:.4f} at W0={wmin}')
    np.savetxt('m3_envelope.csv', rows, fmt='%.6f', delimiter=', ',
               header='W0, SFE_vir_cut, Mgas_inside_rt, Mgas_envelope, SFE_global_with_envelope',
               comments='')


def crit_trunc(model, eps, target=1 / 3):
    """Truncated virial threshold and r_SF/r_t at it, for one eps_ff."""
    x, rs, Ms = model['x'], model['rho'], model['M']

    def one(tsf):
        rho_g = gas_density(rs, tsf, eps_ff=eps)
        below = np.where(rho_g < rho_sf(tsf))[0]
        r_sf = np.inf
        if len(below):
            rho_g = rho_g.copy(); rho_g[below[0]:] = 0.0; r_sf = x[below[0]]
        Mg = 4 * np.pi * cumulative_trapezoid(rho_g * x**2, x, initial=0.0)
        if Mg[-1] <= 0:
            return np.nan, np.nan, np.nan
        Wss = np.trapezoid(rs * Ms * x, x); Wsg = np.trapezoid(rs * Mg * x, x)
        return Wss / (Wss + Wsg), 1 / (1 + Mg[-1]), min(r_sf, model['rt']) / model['rt']

    grid = np.logspace(-1.5, 7.5, 450)
    v = np.array([one(t) for t in grid])
    e, f, q = v[:, 0], v[:, 1], v[:, 2]
    idx = [i for i in range(1, len(e))
           if np.isfinite(e[i - 1]) and np.isfinite(e[i]) and e[i - 1] < target <= e[i]]
    if not idx:
        return np.nan, np.nan
    i = idx[-1]; a = (target - e[i - 1]) / max(e[i] - e[i - 1], 1e-12)
    return f[i - 1] + a * (f[i] - f[i - 1]), q[i - 1] + a * (q[i] - q[i - 1])


def m4(models):
    print('M4: r_SF/r_t at the truncated threshold')
    rows = []
    for w in W_COARSE:
        row = [w]
        for eps in (0.01, 0.05, 0.10):
            row += list(crit_trunc(models[w], eps))
        rows.append(row)
    rows = np.array(rows)
    for j, eps in enumerate((0.01, 0.05, 0.10)):
        s, q = rows[:, 1 + 2 * j], rows[:, 2 + 2 * j]
        wmin, smin = argmin_report(rows[:, 0], s)
        print(f'  eps_ff={eps:.2f}: min SFE_vir={smin:.4f} at W0={wmin}; '
              f'r_SF/r_t at W0=3,6,9,13.5: ' +
              ', '.join(f'{q[np.argmin(np.abs(rows[:, 0] - t))]:.3f}'
                        for t in (3, 6, 9, 13.5)) +
              f'; min r_SF/r_t={np.nanmin(q):.3f}')
    np.savetxt('m4_rsf_over_rt.csv', rows, fmt='%.6f', delimiter=', ',
               header='W0, SFE_trunc_eps0.01, rSF_rt_eps0.01, SFE_trunc_eps0.05, '
                      'rSF_rt_eps0.05, SFE_trunc_eps0.10, rSF_rt_eps0.10',
               comments='')


def m7():
    print('m7: extrema on a 0.05 grid')
    rows = []
    for w in W_FINE:
        d = diagnostics_at_critical(king_model(w))
        rows.append([w, d['sfe_crit'], d['eta'], d['rt_rh'], d['rh_ratio']])
    rows = np.array(rows)
    for col, lab, fn in ((1, 'SFE_vir min', np.argmin), (2, 'eta min', np.argmin),
                         (3, 'r_t/r_h max', np.argmax), (4, 'segregation max', np.argmax)):
        i = fn(rows[:, col])
        print(f'  {lab:16s} {rows[i, col]:.4f} at W0={rows[i, 0]:.2f}')
    np.savetxt('m7_fine_extrema.csv', rows, fmt='%.6f', delimiter=', ',
               header='W0, SFE_vir, eta, rt_over_rh, rh_gas_over_rh_star',
               comments='')


if __name__ == '__main__':
    models = {w: king_model(w) for w in W_COARSE}
    m2(models)
    m3(models)
    m4(models)
    m7()

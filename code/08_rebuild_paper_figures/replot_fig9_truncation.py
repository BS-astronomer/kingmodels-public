#!/usr/bin/env python3
"""
replot_fig9_truncation.py
=========================
Redraws fig9_truncation from stored CSVs, without rerunning stage 03.

  (a) ../03_multi_profile_analysis/truncation_summary.csv
      (W0, SFE_crit_notrunc, SFE_crit_trunc, rSF_over_rt; eps_ff = 0.01)
  (b) ../09_robustness_checks/m4_rsf_over_rt.csv
      (truncated thresholds at eps_ff = 0.01, 0.05, 0.10 on a 0.5 grid,
      computed with the t_SF scan extended to 10^7.5)

Same content as multi_profile_analysis.py's figure, with two layout
fixes: the panel (b) legend sits in one row above the curves, and the
panel (b) y-range leaves room so its top tick label does not touch
panel (a)'s bottom one.

Writes fig9_truncation.pdf/.png into ../../figures/.
"""
import os
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.interpolate import interp1d

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(HERE, '..', '03_multi_profile_analysis'))
from king_sfe_analysis import king_model      # noqa: E402

plt.rcParams.update({
    'font.size': 11, 'font.family': 'serif',
    'mathtext.fontset': 'dejavuserif',
    'axes.linewidth': 0.8, 'xtick.direction': 'in', 'ytick.direction': 'in',
    'xtick.top': True, 'ytick.right': True,
    'xtick.minor.visible': True, 'ytick.minor.visible': True,
    'legend.frameon': False, 'savefig.bbox': 'tight', 'savefig.dpi': 300,
})

rows = np.loadtxt(os.path.join(HERE, '..', '03_multi_profile_analysis',
                               'truncation_summary.csv'),
                  delimiter=',', skiprows=1)
m4 = np.loadtxt(os.path.join(HERE, '..', '09_robustness_checks',
                             'm4_rsf_over_rt.csv'),
                delimiter=',', skiprows=1)
c_vals = np.array([king_model(w)['c'] for w in rows[:, 0]])

fig, (ax, axe) = plt.subplots(2, 1, figsize=(5.0, 5.1), sharex=True,
                              gridspec_kw={'height_ratios': [1.0, 0.60]})
for wsc in (3.0, 6.0, 9.0):
    ax.axvline(wsc, color='0.85', lw=0.8, zorder=0)
ax.text(0.015, 0.05, '(a)', transform=ax.transAxes, fontsize=10)
l1, = ax.plot(rows[:, 0], rows[:, 1], color='k', lw=1.8,
              label='no truncation')
l2, = ax.plot(rows[:, 0], rows[:, 2], color='k', lw=1.8, ls='--',
              label=r'$t_{\rm ff}$ truncation')
ax.set(ylabel='virial SFE threshold', xlim=(0, 20.5))

secax = ax.secondary_xaxis('top')
cw = interp1d(rows[:, 0], c_vals, bounds_error=False, fill_value='extrapolate')
tick_w0 = [2, 5, 9, 13, 17]
secax.set_xticks(tick_w0)
secax.set_xticklabels([f'{float(cw(t)):.1f}' for t in tick_w0])
secax.set_xlabel(r'$c=\log_{10}(r_{\rm t}/r_{\rm c})$', fontsize=9)

axr = ax.twinx()
BLUE = '#2166ac'
l3, = axr.plot(rows[:, 0], rows[:, 3], color=BLUE, lw=1.6, ls='-.',
               label=r'$r_{\rm SF}/r_{\rm t}$')
axr.set_ylabel(r'$r_{\rm SF}/r_{\rm t}$ at threshold', color=BLUE)
axr.tick_params(axis='y', colors=BLUE)
axr.spines['right'].set_color(BLUE)
axr.set_ylim(0, 1.05)
axr.minorticks_on()
ax.legend(handles=[l1, l2, l3], fontsize=8.5, loc='center right')

# panel (b): eps_ff sensitivity
axe.plot(rows[:, 0], rows[:, 1], color='0.45', lw=1.4, ls=':',
         label='no truncation')
for k, (eps, col) in enumerate(((0.01, '#1b7837'), (0.05, '#e08214'),
                                (0.10, '#b2182b'))):
    axe.plot(m4[:, 0], m4[:, 1 + 2 * k], color=col, lw=1.6,
             label=fr'$\epsilon_{{\rm ff}}={eps:g}$')
axe.set(xlabel=r'King concentration $W_0$', ylabel='virial SFE threshold',
        xlim=(0, 20.5), ylim=(0.08, 0.40))
axe.set_yticks([0.1, 0.2, 0.3])
axe.text(0.015, 0.05, '(b)', transform=axe.transAxes, fontsize=10)
axe.legend(fontsize=7.5, loc='upper center', ncol=4, handlelength=1.5,
           columnspacing=1.0)

fig.tight_layout()
fig.subplots_adjust(hspace=0.0)
out = os.path.join(HERE, '..', '..', 'figures', 'fig9_truncation')
fig.savefig(out + '.pdf')
fig.savefig(out + '.png')
print('wrote', out + '.pdf/.png')

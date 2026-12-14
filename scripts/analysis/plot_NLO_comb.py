"""Plot positive-energy Weinberg eigenvalue magnitudes for NLO interactions.

For each partial-wave channel in ``pw_list``, this script creates a 4 x 4 panel
figure comparing 16 NLO contact-operator combinations. Each panel contains
curves for four regulator radii (``R0_vals``), using precomputed complex
Weinberg eigenvalues at the energies in ``pos_energies``.

The ``sign`` setting selects the attractive or repulsive eigenvalue branch.
The script plots the absolute value of each eigenvalue and draws a horizontal
reference at |eta| = 1, a useful threshold when assessing perturbativeness.

Inputs
------
Eigenvalue tables produced by the separate calculation workflow (for example,
``gen_NLO_comb.py``) at paths of the form::

    ../eigenvalues/NLO_comb/<sign>/R0_<R0>/NLO_<comb>/
        <sign_sh>_NLO_<comb>_R0_<R0>_<pw>.dat

The tables must contain complex-valued eigenvalues in the same order as the
``pos_energies`` array. Paths are relative to the working directory from which
this script is run, not to the location of this file.

Outputs
-------
One PNG for each selected partial-wave channel, named
``<sign_sh>_NLO_<pw>.png``, saved in the current working directory. Each figure
is also displayed interactively.

Notes
-----
- The 16 panel titles are taken from ``comb_labels`` in the same order as
  ``comb_names``.
- The y-axis is shared across panels and fixed to the interval [0, 4.85];
  larger magnitudes will be outside the visible range.
- This script only visualizes stored results; it does not calculate the
  Weinberg eigenvalues or generate the nuclear potentials.
"""

import numpy as np
import matplotlib.pyplot as plt

# Choose the interaction order, eigenvalue branch, and partial-wave channels.
order = 'NLO'
sign = 'repulsive'
#sign = 'attractive'
sign_sh = sign[:3]
pw_list = ['1s0', '3s1-3d1']#, '1p1', '3p0', '3p1']

# Energies (MeV) used when calculating the stored positive-energy eigenvalues.
# The first entry approximates zero energy.
pos_energies = np.array([1e-8, 25, 66, 100, 150, 200, 250, 300])
R0_vals = np.array([0.6, 0.7, 0.8, 0.9])
# Operator combinations: each one occupies one panel in the 4 x 4 figure.
comb_names = ['normal'
                , 'ksq', 'ksqtt', 'ksqss', 'ksqsstt'
                , 'ksq_ksqss', 'ksq_instead_qsqtt', 'ksq_instead_qsqss', 'ksq_instead_qsqsstt'
                , 'kten', 'ktentt', 'kten_ktentt', 'qten_kten', 'qtentt_ktentt'
                , 'nonlocal_locten', 'nonlocal_nonlocten']
# LaTeX-formatted panel titles, matched element-by-element to comb_names.
comb_labels = [
    r"$V_{\mathrm{local}}$",
    r"$V_{k^2}$",
    r"$V_{k^2\tau_{12}}$",
    r"$V_{k^2\sigma_{12}}$",
    r"$V_{k^2\sigma_{12}\tau_{12}}$",
    r"$V_{k^2,\;k^2\sigma_{12}}$",
    r"$V_{k^2\ \leftrightarrow q^2\tau_{12}}$",
    r"$V_{k^2\ \leftrightarrow q^2\sigma_{12}}$",
    r"$V_{k^2\ \leftrightarrow q^2\sigma_{12}\tau_{12}}$",
    r"$V_{S_{12}(k)}$",
    r"$V_{S_{12}(k)\tau_{12}}$",
    r"$V_{S_{12}(k),\;S_{12}(k)\tau_{12}}$",
    r"$V_{S_{12}(q),\;S_{12}(k)}$",
    r"$V_{S_{12}(q)\tau_{12},\;S_{12}(k)\tau_{12}}$",
    r"$V_{\mathrm{central\text{-}nonlocal}}$",
    r"$V_{\mathrm{fully\ nonlocal}}$"
]



# Create a separate comparison plot for each chosen partial-wave channel.
for pw in pw_list:
    print(f"Working on {pw}")
    fig, axes = plt.subplots(4, 4, figsize = (16, 10), sharey = True)
    ax = axes.ravel()

    # Plot each interaction in its own panel, overlaying the four R0 choices.
    for comb_ind, comb in enumerate(comb_names):
        for R0_ind, R0 in enumerate(R0_vals):

            # Load the complex eigenvalue curve computed for this configuration.
            eig = np.loadtxt(f"../eigenvalues/{order}_comb/{sign}/R0_{R0}/{order}_{comb}/{sign_sh}_{order}_{comb}_R0_{R0}_{pw}.dat", dtype = 'complex')

            # Plot the magnitude; the dashed line marks |eta| = 1.
            ax[comb_ind].plot(pos_energies, np.abs(eig), marker = 'o', ms = 3, linewidth = 1, label = f"R0 = {R0} fm")
            ax[comb_ind].axhline(1, ls = '--')
            ax[comb_ind].set_title(comb_labels[comb_ind], fontsize = 24)

    # Label only the outer axes to avoid duplicating labels in every panel.
    for i in range(4):
        axes[i, 0].set_ylabel(r"$|\eta_\nu(W)|$", fontsize = 15)

    for i in range(4):
        axes[-1, i].set_xlabel("Energy [MeV]", fontsize = 15)


    # Use one shared legend for all panels based on the R0 curves.
    handles, labels = ax[0].get_legend_handles_labels()

    fig.legend(
        handles, labels,
        loc='upper center',
        bbox_to_anchor=(0.5, 0.98),
        ncol=4,
        fontsize=12,
        frameon=True
    )

    # Reserve space for the legend, apply a common y-range, and save the plot.
    fig.tight_layout(rect=[0, 0, 1, 0.90])
    plt.setp(ax, ylim=(0, 4.85))
    plt.savefig(f"{sign_sh}_{order}_{pw}.png", dpi=300, bbox_inches="tight")
    plt.show()

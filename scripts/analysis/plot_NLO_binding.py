"""Plot NLO deuteron binding energies for different contact-operator combinations.

This script compares calculated deuteron binding energies as a function of the
coordinate-space regulator radius R0 for 16 interaction choices on a single plot.
The binding energies were obtained separately using the negative-energy
Weinberg-eigenvalue bound-state condition; this script only reads and plots the
saved results and does not calculate eigenvalues or generate potentials.

Input files
-----------
For each entry in ``comb_names``, the script expects a file at
``../eigenvalues/bind_en/NLO_comb/bind_en_NLO_{comb}.dat`` relative to the
current working directory. ``np.loadtxt(..., skiprows=1)`` reads the table,
where the first column contains R0 in fm and the second contains a positive
binding-energy magnitude in MeV. Missing files are reported and skipped.

Visualization
-------------
Each interaction is shown with a separate line style and marker. The plotted
energy is the negative of the stored binding-energy magnitude, and a horizontal
reference at -2.223 MeV indicates the approximate experimental deuteron energy.
The figure is displayed interactively; the original save command is commented
out, so no image is saved unless that command is enabled.

Notes
-----
All file paths are relative to the working directory rather than the location
of this script. The plot is constrained to the energy interval [-3.0, -1.8] MeV.
"""

import numpy as np
import matplotlib.pyplot as plt
import os

# Regulator radii used for the x-axis tick marks (fm).
R0_vals = np.array([0.6, 0.7, 0.8, 0.9])
# Interaction choices to compare, in the order they appear in the legend.
comb_names = [
    'normal',
    'ksq', 'ksqtt', 'ksqss', 'ksqsstt',
    'ksq_ksqss',
    'ksq_instead_qsqtt', 'ksq_instead_qsqss', 'ksq_instead_qsqsstt',
    'kten', 'ktentt', 'kten_ktentt', 'qten_kten', 'qtentt_ktentt',
    'nonlocal_locten', 'nonlocal_nonlocten'
]

# Human-readable, LaTeX-formatted descriptions for the legend.
labels = {
    'normal': 'local',
    'ksq': r'$k^2$',
    'ksqtt': r'$k^2\tau_{12}$',
    'ksqss': r'$k^2\sigma_{12}$',
    'ksqsstt': r'$k^2\sigma_{12}\tau_{12}$',
    'ksq_ksqss': r'$k^2,\ k^2\sigma_{12}$',
    'ksq_instead_qsqtt': r'$k^2 \leftrightarrow q^2\tau_{12}$',
    'ksq_instead_qsqss': r'$k^2 \leftrightarrow q^2\sigma_{12}$',
    'ksq_instead_qsqsstt': r'$k^2 \leftrightarrow q^2\sigma_{12}\tau_{12}$',
    'kten': r'$S_{12}(k)$',
    'ktentt': r'$S_{12}(k)\tau_{12}$',
    'kten_ktentt': r'$S_{12}(k),\ S_{12}(k)\tau_{12}$',
    'qten_kten': r'$S_{12}(q),\ S_{12}(k)$',
    'qtentt_ktentt': r'$S_{12}(q)\tau_{12},\ S_{12}(k)\tau_{12}$',
    'nonlocal_locten': 'central-nonlocal',
    'nonlocal_nonlocten': 'fully nonlocal'
}

# Distinct line styles and marker symbols help differentiate the curves.
linestyles = [
    '-', '--', '-.', ':',
    (0, (5, 2)),
    (0, (3, 1, 1, 1)),
    (0, (5, 1)),
    (0, (1, 1)),
    (0, (7, 2, 1, 2)),
    '-', '--', '-.', ':',
    (0, (5, 2)),
    (0, (3, 1, 1, 1)),
    (0, (7, 2, 1, 2))
]

markers = [
    'o', 's', '^', 'D',
    'v', '<', '>', 'p',
    'h', '*', 'x', '+',
    '1', '2', '3', '4'
]
# Plot all selected combinations on one set of axes.
fig, ax = plt.subplots(figsize=(8.5, 5))

for i, comb in enumerate(comb_names):

    # Input table of regulator radius and binding energy for this interaction.
    filepath = f"../eigenvalues/bind_en/NLO_comb/bind_en_NLO_{comb}.dat"

    # Skip combinations whose precomputed tables are unavailable.
    if not os.path.exists(filepath):
        print(f"Missing file: {filepath}")
        continue

    bind_energies = np.loadtxt(filepath, skiprows=1)

    # The input stores positive binding-energy magnitudes; plot negative energies.
    R0 = bind_energies[:, 0]
    bind_en = -bind_energies[:, 1]

    ax.plot(
        R0,
        bind_en,
        label=labels.get(comb, comb),
        linestyle=linestyles[i % len(linestyles)],
        marker=markers[i % len(markers)],
        markersize=4,
        linewidth=1.4
    )

# Experimental reference for the deuteron binding energy (negative-energy sign convention).
ax.axhline(-2.223, linestyle='--', linewidth=1.2, label='Experiment')

ax.set_xlabel(r'$R_0$ [fm]')
ax.set_ylabel(r'$E_b$ [MeV]')
ax.set_xticks(R0_vals)
ax.set_xticklabels([f"{x:.1f}" for x in R0_vals])

# Leave just enough room on the right for the legend
fig.subplots_adjust(right=0.72)

# Position the legend outside the plot to leave room for all 16 labels.
ax.legend(
    fontsize=8,
    loc='center left',
    bbox_to_anchor=(1.02, 0.5),
    borderaxespad=0.0,
    frameon=True
)
# Limit the displayed energy range.
ax.set_ylim(-3.0, -1.8)
#plt.savefig("../plots/bind_en_NLO_all_combinations.png")#, bbox_inches="tight")
plt.show()

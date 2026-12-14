# Investigating the Fierz-Rearrangement Freedom in Chiral Interactions

This repository contains Python code, numerical methods, and analysis tools I developed during my MSc research in nuclear theory at the University of Guelph.

The project investigates how the choice of contact-operator basis affects local chiral two-nucleon interactions, with particular emphasis on deuteron binding energies, Weinberg eigenvalues, and the sensitivity of these observables to fitted low-energy constants (LECs).

## Background

Chiral effective field theory (EFT) provides a systematic framework for describing nuclear interactions through a low-momentum expansion. The interactions contain long-range contributions associated with pion exchange and short-range contact interactions, whose strengths are determined by LECs fitted to scattering data.

The choice of contact operators is not unique. Different operator combinations can be related through Fierz rearrangements and, after antisymmetrization, describe equivalent interactions. However, the introduction of local regulators can break this equivalence. As a result, interactions constructed using different contact-operator bases can produce different predictions even when they are fitted to similar two-nucleon data.

This work examines how this operator-basis dependence appears at leading order (LO) and next-to-leading order (NLO), and how it affects both two-body observables and diagnostics of perturbativeness.

## Research Methods

### Weinberg Eigenvalues

I implemented numerical methods for calculating Weinberg eigenvalues of nuclear interactions in momentum space. These eigenvalues are obtained from the kernel of the Lippmann–Schwinger equation,

\[
G_0(E)V|\Psi_\nu\rangle = \eta_\nu(E)|\Psi_\nu\rangle,
\]

where \(G_0\) is the free propagator, \(V\) is the nuclear potential, and \(\eta_\nu\) is a Weinberg eigenvalue.

The magnitude of a Weinberg eigenvalue provides a diagnostic of the convergence of the Born series. In particular, eigenvalues with \(|\eta_\nu|\geq 1\) indicate that the corresponding contribution cannot be treated perturbatively through a convergent Born series.

The implementation uses Gauss–Legendre quadrature, interpolation of momentum-space potential matrices, and numerical matrix diagonalization. Positive-energy calculations include both uncoupled partial waves and the coupled \(^{3}S_1\)–\(^{3}D_1\) channel. Attractive and repulsive eigenvalue branches are analyzed for different operator combinations, regulator radii, and scattering energies.

### Deuteron Binding Energy

For the coupled \(^{3}S_1\)–\(^{3}D_1\) channel, I also used the negative-energy Weinberg eigenvalues to determine the deuteron binding energy.

A bound state occurs when an attractive Weinberg eigenvalue reaches unity:

\[
\eta_{\mathrm{att}}(E_b)=1.
\]

I compared the binding energies obtained for different LO and NLO contact-operator combinations across coordinate-space regulator radii \(R_0=0.6\)–\(0.9\) fm.

### Global Sensitivity Analysis

I performed a variance-based global sensitivity analysis to identify which fitted LECs contribute most strongly to changes in the calculated observables.

For each interaction, the LECs were varied independently within ±10% of their fitted values. I generated Sobol quasi-random samples and evaluated first-order (\(S_1\)) and total-order (\(S_T\)) sensitivity indices for:

- The deuteron binding energy.
- The magnitude of the attractive Weinberg eigenvalue.
- The magnitude of the repulsive Weinberg eigenvalue.

The first-order indices measure the direct contribution of individual LECs to the output variance, while the total-order indices also account for their interactions with other parameters. Comparing these indices across different operator combinations shows how the sensitivity patterns change with the chosen basis.

## Selected Results

### Deuteron Binding Energies

![NLO deuteron binding energies](results/binding_energy/bind_en_NLO_all_combinations.png)

*Deuteron binding energy for different NLO operator combinations as a function of regulator radius. The dashed horizontal line indicates the experimental value, approximately −2.223 MeV.*

At LO, the deuteron binding energy is largely insensitive to the contact-operator basis considered. At NLO, most combinations remain near the experimental value, although larger deviations appear for some combinations involving tensor operators.

The corresponding LO comparison is available in [`results/binding_energy/`](results/binding_energy/).

### Weinberg Eigenvalues

**Attractive eigenvalues — coupled \(^{3}S_1\)–\(^{3}D_1\) channel**

![NLO attractive Weinberg eigenvalues](results/weinberg_eigenvalues/att_NLO_3s1-3d1.png)

**Repulsive eigenvalues — coupled \(^{3}S_1\)–\(^{3}D_1\) channel**

![NLO repulsive Weinberg eigenvalues](results/weinberg_eigenvalues/rep_NLO_3s1-3d1.png)

*Magnitudes of the Weinberg eigenvalues for different NLO operator combinations and regulator radii. The dashed horizontal line at \(|\eta|=1\) marks the boundary associated with convergence of the Born series.*

The eigenvalue analysis shows that operator-basis dependence differs between attractive and repulsive branches. In particular, the repulsive eigenvalues generally exhibit stronger dependence on the choice of operator basis and regulator cutoff. Additional LO and NLO comparisons are available in [`results/weinberg_eigenvalues/`](results/weinberg_eigenvalues/).

### Sobol Sensitivity Analysis

![Repulsive eigenvalue Sobol sensitivities](results/sobol_plots/sobol_NLO_rep_R0_0.6_3s1-3d1.png)

*First-order and total-order Sobol sensitivities for the repulsive Weinberg eigenvalues across NLO operator combinations at \(R_0=0.6\) fm in the coupled \(^{3}S_1\)–\(^{3}D_1\) channel.*

The dominant LECs depend on both the operator basis and the observable being studied. In the sampled ±10% ranges, many interactions show nearly identical first-order and total-order sensitivities, suggesting that the variance is dominated by individual parameter effects rather than interactions between parameters. Other combinations show more noticeable interaction effects, particularly for the attractive eigenvalue branch.

Further Sobol figures and numerical tables are included in [`results/sobol_plots/`](results/sobol_plots/) and [`results/sobol_tables/`](results/sobol_tables/).

## Repository Structure

```text
.
├── src/
│   └── eigenvalues/
│       └── weinberg_eigval_calc.py
├── scripts/
│   ├── calculate_eigenvalues/
│   │   ├── gen_LO_comb.py
│   │   └── gen_NLO_comb.py
│   └── analysis/
│       ├── gen_LEC_samples.py
│       ├── gen_sobol.py
│       ├── plot_sobol.py
│       ├── plot_NLO_binding.py
│       └── plot_NLO_comb.py
├── results/
│   ├── binding_energy/
│   ├── weinberg_eigenvalues/
│   ├── sobol_plots/
│   └── sobol_tables/
├── requirements.txt
└── README.md
```

The `src/` directory contains the numerical routines for calculating Weinberg eigenvalues. The `scripts/` directory contains the programs used to run LO and NLO calculations, generate LEC samples, calculate Sobol indices, and visualize the results. Selected figures and sensitivity tables are provided in `results/`.

## Computational Tools

The analysis was developed in Python using:

- **NumPy** for numerical arrays, linear algebra, and quadrature grids.
- **SciPy** for interpolation, numerical optimization, and Sobol sampling.
- **Matplotlib** for scientific visualization.

The research calculations were carried out in a high-performance computing environment.

## Code and Data Availability

This repository is intended to showcase the numerical methods and analysis code developed during my research, rather than serve as a fully reproducible implementation of the complete nuclear-interaction workflow.

The nuclear potential-generation software is not included. Some scripts require precomputed momentum-space potential matrices, fitted LECs, or observable tables that are not distributed here. File paths in the scripts reflect the original research environment and may need to be adapted for other systems.

## Research Context

This work formed part of my MSc thesis, *Investigating the Fierz-Rearrangement Freedom in Chiral Interactions*, completed at the University of Guelph in August 2026.

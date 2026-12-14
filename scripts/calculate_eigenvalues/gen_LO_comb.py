"""Calculate Weinberg eigenvalues for selected LO contact-operator combinations.

This standalone analysis script reads previously generated momentum-space
nucleon-nucleon potential matrices and applies the routines in
``weinberg_eigval_calc``. It loops over five leading-order (LO) operator pairs,
six partial-wave entries, and regulator radii R0 = 0.6--0.9 fm.

For the coupled 3S1--3D1 channel (represented by ``pw == '3s1'``), the
3s1, 3d1 and e1 blocks are assembled into a coupled-channel matrix.
The script estimates the deuteron binding energy via a negative-energy
Weinberg eigenvalue calculation, then computes positive-energy attractive
and repulsive eigenvalues. Other partial-wave entries use the uncoupled
positive-energy routine.

Inputs
------
Potential matrices under ``../potentials/LO_comb/``. Each matrix is truncated
at N grid points per partial wave and multiplied by ``hbarc * pi / 2``.

Outputs
-------
Attractive and repulsive positive-energy Weinberg eigenvalues are written to
separate ``.dat`` files under ``../eigenvalues/LO_comb/``. The coupled-channel
binding energy and the eigenvalue at the estimated bound-state energy are
printed, but not saved by this script.

Notes
-----
- ``# Choose the chiral order, regulator radii, partial-wave entries, and LO
# pairs of contact operators to process.
order = 'LO'`` specifies the chiral order of the interactions examined.
- ``pot = 'n3lo_la'`` is a Los Alamos potential-file naming identifier, not
  the order used in this calculation.
- Energies in ``pos_energies`` are in MeV and regulator radii are in fm.
- Input files and destination directories must already exist. Relative paths
  are resolved from the current working directory.
- Potential-generation software is not part of this script.
"""

import weinberg_eigval_calc as wec
import numpy as np

# Constants and number of momentum points read from each input potential.
hbarc = 197.3269788
h2m = 41.47208
N = 30
# Positive-energy points in MeV; 1e-8 is used to approximate zero energy.
pos_energies = np.array([1e-8, 25, 66, 100, 150, 200, 250, 300])

order = 'LO'
R0_vals = np.array([0.6, 0.7, 0.8, 0.9])
pws = ['1s0', '3s1', '3d2', '1p1', '3p0', '3p1']
combo = ['1_ss', '1_tt', 'ss_tt', 'ss_sstt', 'tt_sstt']

# Potential filename identifier; independent of the LO order.
pot = "n3lo_la"

print(f"Generating eigenvalues for {order} combinations", flush = True)
for comb in combo:

    # Separate the pair label into the two LO operators for file naming.
    op1 = comb.split('_')[0]
    op2 = comb.split('_')[1]

    for pw in pws:

        for R0 in R0_vals:

            # The 3s1 entry is handled as the coupled 3S1--3D1 channel.
            if pw == '3s1':
               
                print(f"Working on {pw} R0 = {R0}", flush = True)

                # Read diagonal (3s1, 3d1) and mixing (e1) potential blocks.
                pot_3s1 = np.loadtxt(f"../potentials/{order}_comb/{order}_{op1}_{op2}/R0_{R0}/pot_{pot}_{order}_{op1}_{op2}_R0_{R0}_3s1.dat")[:N, :N] * hbarc * np.pi/2
                pot_3d1 = np.loadtxt(f"../potentials/{order}_comb/{order}_{op1}_{op2}/R0_{R0}/pot_{pot}_{order}_{op1}_{op2}_R0_{R0}_3d1.dat")[:N, :N] * hbarc * np.pi/2
                pot_e1 = np.loadtxt(f"../potentials/{order}_comb/{order}_{op1}_{op2}/R0_{R0}/pot_{pot}_{order}_{op1}_{op2}_R0_{R0}_e1.dat")[:N, :N] * hbarc * np.pi/2
                
                # Form the full 2N x 2N coupled-channel potential matrix.
                V_top = np.hstack((pot_3s1, pot_e1))
                V_bot = np.hstack((pot_e1.T, pot_3d1))
                V = np.vstack((V_top, V_bot))
                
                # Map Gauss--Legendre points and weights to [0, 10] fm^-1.
                mom, wei = np.polynomial.legendre.leggauss(N)
                k_vals = (mom + 1) * 5
                w_vals = wei * 5

                # Repeat momentum points and weights for the two channels.
                k_full = np.tile(k_vals, 2)
                w_full = np.tile(w_vals, 2)

                # Find the negative-energy location where the attractive
                # Weinberg eigenvalue approaches the bound-state condition 1.
                bind_en, eigval = wec.bind_en_eigval_neg(V, k_full, w_full)
                print(f"Binding Energy : {bind_en}. Eigval : {eigval}", flush = True)

                # Compute positive-energy eigenvalues for the coupled channel.
                att, rep = wec.eigval_pos_coupled(V, 10, 500, pos_energies)
                
                # Save attractive and repulsive spectra separately.
                np.savetxt(f"../eigenvalues/{order}_comb/attractive/{order}_{op1}_{op2}/R0_{R0}/att_{order}_{op1}_{op2}_R0_{R0}_3s1-3d1.dat", att)
                np.savetxt(f"../eigenvalues/{order}_comb/repulsive/{order}_{op1}_{op2}/R0_{R0}/rep_{order}_{op1}_{op2}_R0_{R0}_3s1-3d1.dat", rep)
                print("Done", flush = True)

            else:
                
                print(f"Working on {pw} R0 = {R0}", flush = True)

                # For uncoupled partial waves, load one potential block.
                V = np.loadtxt(f"../potentials/{order}_comb/{order}_{op1}_{op2}/R0_{R0}/pot_{pot}_{order}_{op1}_{op2}_R0_{R0}_{pw}.dat")[:N, :N] * hbarc * np.pi/2

                # Calculate positive-energy attractive/repulsive eigenvalues.
                att, rep = wec.eigval_pos_uncoupled(V, 10, 500, pos_energies)
                
                np.savetxt(f"../eigenvalues/{order}_comb/attractive/{order}_{op1}_{op2}/R0_{R0}/att_{order}_{op1}_{op2}_R0_{R0}_{pw}.dat", att)
                np.savetxt(f"../eigenvalues/{order}_comb/repulsive/{order}_{op1}_{op2}/R0_{R0}/rep_{order}_{op1}_{op2}_R0_{R0}_{pw}.dat", rep)
                
                print("Done", flush = True)



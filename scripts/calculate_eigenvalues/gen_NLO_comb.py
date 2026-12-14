"""Calculate Weinberg eigenvalues for selected NLO nuclear interactions.

This standalone analysis script loads precomputed momentum-space potential
matrices for selected operator combinations, partial-wave channels, and regulator
radii. It uses functions from ``weinberg_eigval_calc`` to compute attractive and
repulsive Weinberg eigenvalues at the energies in ``pos_energies``.

For the coupled 3S1–3D1 channel (selected by ``pw == '3s1'``), the script also
estimates the bound-state energy and the associated negative-energy eigenvalue.
Other listed channels are treated as uncoupled.

Inputs
------
Potential matrix files beneath ``../potentials/{order}_comb/``. Each is read as
an array, restricted to its first N rows and columns, and multiplied by
``hbarc * pi / 2``. For the coupled channel, separate 3s1, 3d1 and e1 blocks
are assembled into one matrix.

Outputs
-------
Complex-valued attractive and repulsive positive-energy eigenvalues are saved
to separate ``.dat`` files beneath ``../eigenvalues/{order}_comb/``. The
coupled-channel binding energy and corresponding eigenvalue are printed, but
not saved by this script.

Notes
-----
- ``order = 'NLO'`` specifies the chiral order in this analysis.
- ``pot = 'n3lo_la'`` is a Los Alamos potential-file identifier; it does not
  mean the calculation here is carried out at N3LO.
- Paths are relative to the process working directory, not the script file.
  The potential inputs, output directories, and importable eigenvalue module
  must already be available; the script does not create directories.
- This script consumes previously generated potentials and does not include
  any potential-generation implementation.
"""

import weinberg_eigval_calc as wec
import numpy as np

# Numerical constants and momentum-grid size for reading the potential files.
hbarc = 197.3269788
h2m = 41.47208
N = 30
# Positive-energy evaluation points, in MeV; 1e-8 approximates zero energy.
pos_energies = np.array([1e-8, 25, 66, 100, 150, 200, 250, 300])

# Select the chiral order, regulator radii (fm), and partial-wave channels.
order = 'NLO'
R0_vals = np.array([0.6, 0.7, 0.8, 0.9])
pws = ['1s0', '3s1', '3d2', '1p1', '3p0', '3p1']
comb_names = [
    'normal', 'ksq', 'ksq_ksqss', 'ksq_instead_qsqss',
    'ksqsstt', 'ksqtt', 'kten', 'kten_ktentt',
    'qten_kten', 'qtentt_ktentt', 'ksqss',
    'ksq_instead_qsqtt', 'ksq_instead_qsqsstt',
    'nonlocal_locten', 'nonlocal_nonlocten',
    'ktentt']

# Los Alamos potential filename identifier (separate from the NLO order).
pot = "n3lo_la"

print(f"Generating eigenvalues for {order} combinations", flush = True)
for comb in comb_names:
    print(f"Working on {comb}")
    for pw in pws:

        for R0 in R0_vals:

            # For 3s1, process the coupled 3S1–3D1 channel, including mixing.
            if pw == '3s1':
               
                print(f"Working on {pw} R0 = {R0}", flush = True)

                # Load the diagonal channel blocks and off-diagonal mixing block.
                pot_3s1 = np.loadtxt(f"../potentials/{order}_comb/R0_{R0}/{order}_{comb}/pot_{pot}_{order}_{comb}_R0_{R0}_3s1.dat")[:N, :N] * hbarc * np.pi/2
                pot_3d1 = np.loadtxt(f"../potentials/{order}_comb/R0_{R0}/{order}_{comb}/pot_{pot}_{order}_{comb}_R0_{R0}_3d1.dat")[:N, :N] * hbarc * np.pi/2
                pot_e1 = np.loadtxt(f"../potentials/{order}_comb/R0_{R0}/{order}_{comb}/pot_{pot}_{order}_{comb}_R0_{R0}_e1.dat")[:N, :N] * hbarc * np.pi/2
                
                # Assemble the 2N x 2N block potential matrix.
                V_top = np.hstack((pot_3s1, pot_e1))
                V_bot = np.hstack((pot_e1.T, pot_3d1))
                V = np.vstack((V_top, V_bot))
                
                # Gauss-Legendre grid and weights mapped from [-1, 1] to [0, 10] fm^-1.
                mom, wei = np.polynomial.legendre.leggauss(N)
                k_vals = (mom + 1) * 5
                w_vals = wei * 5

                k_full = np.tile(k_vals, 2)
                w_full = np.tile(w_vals, 2)

                # Estimate the bound-state energy by locating an eigenvalue near 1.
                bind_en, eigval = wec.bind_en_eigval_neg(V, k_full, w_full)
                print(f"Binding Energy : {bind_en}. Eigval : {eigval}", flush = True)

                # Calculate the coupled-channel positive-energy eigenvalues.
                att, rep = wec.eigval_pos_coupled(V, 10, 500, pos_energies)
                
                # Save the attractive and repulsive eigenvalues separately.
                np.savetxt(f"../eigenvalues/{order}_comb/attractive/R0_{R0}/{order}_{comb}/att_{order}_{comb}_R0_{R0}_3s1-3d1.dat", att)
                np.savetxt(f"../eigenvalues/{order}_comb/repulsive/R0_{R0}/{order}_{comb}/rep_{order}_{comb}_R0_{R0}_3s1-3d1.dat", rep)
                print("Done", flush = True)

            else:
                
                print(f"Working on {pw} R0 = {R0}", flush = True)

                # Load the single-channel potential and apply the same conversion.
                V = np.loadtxt(f"../potentials/{order}_comb/R0_{R0}/{order}_{comb}/pot_{pot}_{order}_{comb}_R0_{R0}_{pw}.dat")[:N, :N] * hbarc * np.pi/2

                # Evaluate the uncoupled positive-energy eigenvalues.
                att, rep = wec.eigval_pos_uncoupled(V, 10, 500, pos_energies)
                
                np.savetxt(f"../eigenvalues/{order}_comb/attractive/R0_{R0}/{order}_{comb}/att_{order}_{comb}_R0_{R0}_{pw}.dat", att)
                np.savetxt(f"../eigenvalues/{order}_comb/repulsive/R0_{R0}/{order}_{comb}/rep_{order}_{comb}_R0_{R0}_{pw}.dat", rep)
                
                print("Done", flush = True)


"""Compute first-order and total-order Sobol sensitivity indices for NLO interactions.

This script post-processes previously calculated nuclear observables for several
operator combinations in the 3S1-3D1 coupled channel. It does not generate
nuclear potentials or evaluate the observables itself.

For each interaction and observable, the script reads chunked outputs from the
A, B, and AB sampling matrices, combines and sorts rows by sample ID, and
computes first-order (S1) and total-order (ST) sensitivity estimates. It then
writes one table per interaction, containing indices for binding energy and
the attractive and repulsive Weinberg-eigenvalue observables.

Input files (relative to the directory from which the script is run)::

    ../potentials/GSA_NLO_{name}/observables/Y_A_NLO_{name}_chunk_*_R0_{R0}_{pw}.dat
    ../potentials/GSA_NLO_{name}/observables/Y_B_NLO_{name}_chunk_*_R0_{R0}_{pw}.dat
    ../potentials/GSA_NLO_{name}/observables/Y_AB_NLO_{name}_{op}_chunk_*_R0_{R0}_{pw}.dat

The input files are expected to contain a header row and numerical columns
with sample ID in column 0 and the three observables in columns 1, 2, and 3.

Output files::

    sobol_tables/sobol_{order}_{name}_R0_{R0}_{pw}.dat

Each output table lists the operator and S1/ST for binding energy, attractive
eigenvalue, and repulsive eigenvalue observables. The output directory must
already exist. The script assumes that sorting by sample ID correctly aligns
all A, B, and AB samples; it does not explicitly verify ID correspondence.
"""

import numpy as np
import glob

# Column positions of the observables in each saved results table.
obs_cols = [1, 2, 3]
obs_labels = [r"$E_b$", r"$|\eta_{\mathrm{att}}|$", r"$|\eta_{\mathrm{rep}}|$"]

# Interaction variants and the nine operators associated with each variant.
dataset = [
             {'name': 'normal',
              'ops': ['1', 'ss', 'qsq', 'qsqtt', 'qsqss', 'qsqsstt', 'qxk', 'qten', 'qtentt']},
             
             {'name': 'ksq',
              'ops': ['1', 'ss', 'ksq', 'qsqtt', 'qsqss', 'qsqsstt', 'qxk', 'qten', 'qtentt']},
             
             {'name': 'ksqtt',
              'ops': ['1', 'ss', 'qsq', 'ksqtt', 'qsqss', 'qsqsstt', 'qxk', 'qten', 'qtentt']},
             
             {'name': 'ksqss',
              'ops': ['1', 'ss', 'qsq', 'qsqtt', 'ksqss', 'qsqsstt', 'qxk', 'qten', 'qtentt']},

             {'name': 'ksqsstt',
              'ops': ['1', 'ss', 'qsq', 'qsqtt', 'qsqss', 'ksqsstt', 'qxk', 'qten', 'qtentt']},

             {'name': 'ksq_ksqss',
              'ops': ['1', 'ss' ,'ksq', 'qsqtt', 'ksqss', 'qsqsstt', 'qxk', 'qten', 'qtentt']},

             {'name': 'ksq_instead_qsqss', 
              'ops': ['1', 'ss', 'qsq', 'qsqtt', 'ksq', 'qsqsstt', 'qxk', 'qten', 'qtentt']},

             {'name': 'ksq_instead_qsqtt', 
              'ops': ['1', 'ss', 'qsq', 'ksq', 'qsqss', 'qsqsstt', 'qxk', 'qten', 'qtentt']},

             {'name': 'ksq_instead_qsqsstt',
              'ops': ['1', 'ss', 'qsq', 'qsqtt', 'qsqss', 'ksq', 'qxk', 'qten', 'qtentt']},

             {'name': 'kten',
              'ops': ['1', 'ss', 'qsq', 'qsqtt', 'qsqss', 'qsqsstt', 'qxk', 'kten', 'qtentt']},

             {'name': 'kten_ktentt',
              'ops': ['1', 'ss', 'qsq', 'qsqtt', 'qsqss', 'qsqsstt', 'qxk', 'kten', 'ktentt']},

             {'name': 'qten_kten',
              'ops': ['1', 'ss', 'qsq', 'qsqtt', 'qsqss', 'qsqsstt', 'qxk', 'qten', 'kten']},

             {'name': 'qtentt_ktentt',
              'ops': ['1', 'ss', 'qsq', 'qsqtt', 'qsqss', 'qsqsstt', 'qxk', 'qtentt', 'ktentt']},

             {'name': 'nonlocal_locten',
              'ops': ['1', 'ss', 'ksq', 'ksqtt', 'ksqss', 'ksqsstt', 'qxk', 'qten', 'qtentt']},

             {'name': 'nonlocal_nonlocten',
              'ops': ['1', 'ss', 'ksq', 'ksqtt', 'ksqss', 'ksqsstt', 'qxk', 'kten', 'ktentt']}
              
                ]
for entry in dataset:
    print(entry['name'])
    print(entry['ops'])

    name = entry['name']
    operators = entry['ops']

    # Directory containing the chunked observable calculations.
    base = f'../potentials/GSA_NLO_{name}/observables'

    order = 'NLO'
    pw = '3s1-3d1'
    R0 = 0.6
    # Sampling exponent: each base sample matrix contains 2**m rows.
    m = 14
    N = 2**m
    d = len(operators)




    def comb_chunks(pat, obs_col):
        """Load matching chunks and return sample IDs and an observable column.

        Parameters
        ----------
        pat : str
            Glob pattern matching chunked output files.
        obs_col : int
            Zero-based column index of the observable to extract.

        Returns
        -------
        sample_ids : numpy.ndarray
            Integer sample identifiers, sorted in ascending order.
        Y : numpy.ndarray
            Observable values in the same sorted order.

        Notes
        -----
        The first line of each file is skipped, and column 0 is assumed to
        contain sample identifiers. At least one matching file is required.
        """

        files = sorted(glob.glob(pat))

        data = np.vstack([np.loadtxt(f, skiprows = 1) for f in files])
        data = data[np.argsort(data[:, 0])]

        sample_ids = data[:, 0].astype(int)

        Y = data[:, obs_col]

        return sample_ids, Y



    # Collect S1 and ST arrays for each of the three observables.
    S1_all = []
    ST_all = []

    for obs, obs_label in zip(obs_cols, obs_labels):
        print(f"Working on {obs_label}")
        print(f"{base}/Y_A_NLO_{name}_chunk_*_R0_{R0}_{pw}.dat")
        id_A, Y_A = comb_chunks(f"{base}/Y_A_NLO_{name}_chunk_*_R0_{R0}_{pw}.dat", obs)
        id_B, Y_B = comb_chunks(f"{base}/Y_B_NLO_{name}_chunk_*_R0_{R0}_{pw}.dat", obs)

        # One AB observable vector per operator, with the same sample ordering.
        Y_AB = np.zeros((d, len(Y_A)))

        for j, op in enumerate(operators):

            id_AB, Y_AB[j] = comb_chunks(f"{base}/Y_AB_NLO_{name}_{op}_chunk_*_R0_{R0}_{pw}.dat", obs)

        print(f"Shape of Y_A = {np.shape(Y_A)}")
        print(f"Shape of Y_B = {np.shape(Y_B)}")
        print(f"Shape of Y_AB = {np.shape(Y_AB)}")

        # Estimate output variance from both base sample matrices (ddof=1).
        VarY = np.var(np.concatenate([Y_A, Y_B]), ddof = 1)

        S1 = np.zeros(d)
        ST = np.zeros(d)

        # First-order estimator: mean[Y_B * (Y_AB_j - Y_A)] / Var(Y).
        # Total-order estimator: mean[(Y_A - Y_AB_j)^2] / (2 * Var(Y)).
        for j in range(d):
            S1[j] = np.mean(Y_B * (Y_AB[j] - Y_A)) / VarY
            ST[j] = np.mean((Y_A - Y_AB[j])**2) / (2 * VarY)

        print("Mean =", np.mean(np.concatenate([Y_A, Y_B])))
        print("Variance =", VarY)
        print("Sum S1 =", np.sum(S1))
        print("Sum ST =", np.sum(ST))
        print()

        S1_all.append(S1)
        ST_all.append(ST)
        for op, s1, st in zip(operators, S1, ST):
            print(f"{op:10s}  S1 = {s1:.6f}   ST = {st:.6f}")

    S1_all = np.array(S1_all)
    ST_all = np.array(ST_all)

    # Arrange outputs by operator, with S1/ST columns for each observable.
    table = []
    for j, op in enumerate(operators):
        row = [op,
            S1_all[0, j], ST_all[0, j],
            S1_all[1, j], ST_all[1, j],
            S1_all[2, j], ST_all[2, j]]
        table.append(row)

    table = np.array(table, dtype=object)  
    header = "operator S1_bind ST_bind S1_att ST_att S1_rep ST_rep"
    np.savetxt(f"sobol_tables/sobol_{order}_{name}_R0_{R0}_{pw}.dat", table
                ,fmt=["%s", "%.10e", "%.10e", "%.10e", "%.10e", "%.10e", "%.10e"], header = header, comments = "")
    print("Saved")

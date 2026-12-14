"""Generate Sobol-sampled low-energy constants for sensitivity analysis.

This standalone script loads a reference set of NLO low-energy constants
(LECs) for a selected interaction and regulator radius, and constructs
sampling matrices A and B for subsequent global sensitivity analysis.
Each LEC is varied independently over a +/-10% interval around its
reference value. A scrambled 2*d-dimensional Sobol sequence is divided
into two d-dimensional sample matrices, each containing 2**m rows.

Inputs
------
A reference LEC vector is read from the absolute path specified below.
The input must contain one LEC per entry, in the same order as ``operators``.

Outputs
-------
Two whitespace-delimited .dat files containing a sample ID column followed
by the sampled LECs, written to the existing GSA_NLO_<name>/lecs/ directory.

Notes
-----
This script only samples LECs; it does not generate nuclear potentials or
calculate sensitivity indices. The input path and output directories reflect
the original HPC research workflow and need to exist for execution.
"""

import argparse
import numpy as np
from scipy.stats import qmc

# Interaction choice and regulator radius (fm), supplied at runtime.
parser = argparse.ArgumentParser(description="Generate Sobol samples of NLO LECs.")
parser.add_argument("--R0", type=float, required=True)
parser.add_argument("--name", type=str, required=True)
parser.add_argument("--operators", nargs="+", required=True)
args = parser.parse_args()

R0 = args.R0
name = args.name

# LEC labels, ordered to match the reference vector and saved columns.
# For example, a local interaction would be: [1, ss, 'qsq', 'qsqtt', 'qsqss', 'qsqsstt', 'qxk', 'qtentt', 'qtentt']

operators = args.operators

# Load the reference LEC vector for this choice of interaction.
lecs = np.loadtxt(f"/home/obada/projects/def-gezerlis/obada/chiral-eft-interactions/analysis/output/NLO_comb/R0_{R0}/NLO_{name}_R0_{R0}.dat")
print(f"/home/obada/projects/def-gezerlis/obada/chiral-eft-interactions/analysis/output/NLO_comb/R0_{R0}/NLO_{name}_R0_{R0}.dat")

# Sampling design: +/-10% around each LEC, with 2**m rows per matrix.
fac = 0.1
m = 14
N = 2**m
d = len(lecs)

# min/max keep bounds ordered even for negative reference LECs.
low = np.minimum(lecs * (1 - fac), lecs * (1 + fac))
high = np.maximum(lecs * (1 - fac), lecs * (1 + fac))

# Generate 2*d Sobol coordinates and split them into matrices A and B.
sampler = qmc.Sobol(d = 2 * d, scramble = True, seed = 123)
U = sampler.random_base2(m = m)

A_unit = U[:, :d]
B_unit = U[:, d:]

# Map the unit-cube samples onto the physical LEC ranges.
A = qmc.scale(A_unit, low, high)
B = qmc.scale(B_unit, low, high)

# Store operator names and a row identifier for later matching to observables.
header = "sample_id " + " ".join(operators)

A_table = np.column_stack([np.arange(N, dtype = int), A])
B_table = np.column_stack([np.arange(N, dtype = int), B])

# Write sample matrices; the destination folders must already exist.
np.savetxt(f"GSA_NLO_{name}/lecs/A_lecs_NLO_{name}_R0_{R0}.dat", A_table, header=header, comments="")
np.savetxt(f"GSA_NLO_{name}/lecs/B_lecs_NLO_{name}_R0_{R0}.dat", B_table, header=header, comments="")
print("Done")

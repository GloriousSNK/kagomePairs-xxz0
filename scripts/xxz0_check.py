# XXZ0: J(SxSx+SySy) - J/2 SzSz on the 12 site torus. should be frustration free,
# E0 = 8 * E0(triangle) in every Sz sector
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import numpy as np
from kagome_pairs import kagome, xxz_hamiltonian

tb = [(0,1), (1,2), (0,2)]
et = np.concatenate([np.linalg.eigvalsh(xxz_hamiltonian(3, tb, n, 1., -.5)) for n in range(4)])
e0t = et.min()
print(f"triangle E0 = {e0t:.4f}, deg {np.isclose(et, e0t).sum()}/8")

N, bonds, _ = kagome(2)
for nu in range(N+1):
    E = np.linalg.eigvalsh(xxz_hamiltonian(N, bonds, nu, 1., -.5))
    print(f"{nu:2d}  E0 = {E[0]:+.4f}  (8*tri = {8*e0t:+.4f})  deg = {np.isclose(E, E[0], atol=1e-9).sum()}")

# 12 site kagome torus, 2 pairs, no flux. low gaps (units of J=4t^2/|U|), full vs H2 vs H2+H3
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import numpy as np
from kagome_pairs import kagome, no_flux, full_hamiltonian, pair_hamiltonian

N, bonds, tris = kagome(2)
ph = no_flux(bonds)
nlev = 6

for U in [-40., -160., -640.]:
    J = 4/abs(U)
    ef = np.linalg.eigvalsh(full_hamiltonian(N, bonds, ph, 2, U)[0].toarray())[:nlev]
    e2 = np.linalg.eigvalsh(pair_hamiltonian(N, bonds, tris, ph, 2, U))[:nlev]
    e3 = np.linalg.eigvalsh(pair_hamiltonian(N, bonds, tris, ph, 2, U, third=True))[:nlev]
    print(f"U = {U}")
    for lab, e in [('full', ef), ('H2', e2), ('H2+H3', e3)]:
        print(f"  {lab:6s}", np.round((e - e[0])/J, 4))

import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import numpy as np
from kagome_pairs import kagome, two_site, no_flux, full_hamiltonian, xxz_hamiltonian


def test_cluster():
    N, bonds, tris = kagome(2)
    assert (N, len(bonds), len(tris)) == (12, 24, 8)


def test_pair_hopping():
    N, bonds, _ = two_site()
    U = -160.
    E = np.linalg.eigvalsh(full_hamiltonian(N, bonds, no_flux(bonds), 1, U)[0].toarray())
    assert abs((E[1]-E[0])/2*abs(U) - 2) < 1e-2


def test_xxz0_frustration_free():
    tb = [(0,1), (1,2), (0,2)]
    e0t = min(np.linalg.eigvalsh(xxz_hamiltonian(3, tb, n, 1., -.5)).min() for n in range(4))
    N, bonds, _ = kagome(2)
    for nu in range(N+1):
        assert abs(np.linalg.eigvalsh(xxz_hamiltonian(N, bonds, nu, 1., -.5))[0] - 8*e0t) < 1e-9

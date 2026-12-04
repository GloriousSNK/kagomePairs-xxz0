# sanity check: 2 sites, 1 up + 1 dn. pair hopping should be 2t^2/|U|
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import numpy as np
from kagome_pairs import two_site, no_flux, full_hamiltonian

t = 1.

# by hand first. basis: pair L, pair R, upL-dnR, dnL-upR
for U in [-10., -100.]:
    H = np.array([[U, 0, -t, -t],
                  [0, U, -t, -t],
                  [-t, -t, 0, 0],
                  [-t, -t, 0, 0]])
    E = np.linalg.eigvalsh(H)
    print(f"hand  U={U:6.1f}  E={np.round(E,4)}  gap={E[1]-E[0]:.4f}  (4t^2/|U| = {4/abs(U):.4f})")

print()
N, bonds, _ = two_site()
for U in [-20., -40., -80., -160.]:
    H, _ = full_hamiltonian(N, bonds, no_flux(bonds), 1, U)
    E = np.linalg.eigvalsh(H.toarray())
    print(f"ed    U={U:7.1f}  t_b|U| = {(E[1]-E[0])/2*abs(U):.4f}")

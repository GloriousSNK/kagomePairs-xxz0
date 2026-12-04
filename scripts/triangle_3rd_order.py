# single triangle w/ flux Phi. des Cloizeaux projection of the exact low states onto
# the paired subspace -> Heff. (Heff - H2)*U^2 should match the 3rd order terms
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import numpy as np
from scipy.linalg import sqrtm
from kagome_pairs import full_hamiltonian, pair_hamiltonian

N = 3
bonds = [(0,1), (0,2), (1,2)]
tris = [((0,1,2), 'up')]
U = -3200.   # big so 4th order is small

for Phi in [0, np.pi/4, np.pi/2]:
    ph = {}
    for x, y in [(1,0), (2,1), (0,2)]:
        ph[(x,y)] = Phi/3; ph[(y,x)] = -Phi/3

    for npair in (1, 2):
        H, P = full_hamiltonian(N, bonds, ph, npair, U)
        E, v = np.linalg.eigh(H.toarray())
        m = len(P)
        A = v[P][:, :m]
        S = A @ np.linalg.inv(sqrtm(A.conj().T @ A))
        Heff = S @ np.diag(E[:m]) @ S.conj().T - U*npair*np.eye(m)

        H2 = pair_hamiltonian(N, bonds, tris, ph, npair, U)
        H3 = pair_hamiltonian(N, bonds, tris, ph, npair, U, third=True) - H2
        ex = (Heff - H2)*U**2
        pr = H3*U**2
        # print(np.round(ex, 3))
        print(f"Phi={Phi/np.pi:.2f}pi np={npair}  diag {ex[0,0].real:+.4f} ({pr[0,0].real:+.4f})  "
              f"|hop| {abs(ex[0,1]):.4f} ({abs(pr[0,1]):.4f})  maxdiff {np.abs(ex-pr).max():.4f}")

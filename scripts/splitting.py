# main thing. tune pairs to XXZ0 (pi/2 flux per triangle so pair hops get -1, V = -1.5t^2/|U|)
# 2 pairs on 12 sites. H2 is exactly 8-fold degenerate -> see how full model / H3 split it
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import numpy as np
from kagome_pairs import kagome, uniform_flux, staggered_flux, full_hamiltonian, pair_hamiltonian

N, bonds, tris = kagome(2)
Us = [-40., -160., -640.]
if len(sys.argv) > 1:
    Us = [float(u) for u in sys.argv[1:]]

for name, ph in [('uniform', uniform_flux(tris)), ('staggered', staggered_flux(tris))]:
    print('=====', name, '=====')
    for U in Us:
        J = 4/abs(U)
        V = -1.5/abs(U)
        ef = np.linalg.eigvalsh(full_hamiltonian(N, bonds, ph, 2, U, V)[0].toarray())[:8]
        e2 = np.linalg.eigvalsh(pair_hamiltonian(N, bonds, tris, ph, 2, U, V))[:8]
        e3 = np.linalg.eigvalsh(pair_hamiltonian(N, bonds, tris, ph, 2, U, V, third=True))[:8]
        print(f"U = {U}")
        for lab, e in [('full', ef), ('H2', e2), ('H2+H3', e3)]:
            print(f"  {lab:6s}", np.round((e - e[0])/J, 4))
        # gap*|U| should be ~const if splitting ~ t^3/U^2
        # print('  gap*|U| =', (ef[1]-ef[0])/J*abs(U))

"""effective hard-core pair model, 2nd + 3rd order in t/U. also plain XXZ for comparison"""
import itertools
import numpy as np

from .ed import basis
from .lattice import loop_flux


def pair_hamiltonian(N, bonds, tris, ph, npair, U, V=0.0, third=False, t=1.0):
    tb = 2*t*t/abs(U)     # pair hopping
    c3 = t**3/U**2

    sts = basis(N, npair)
    lookup = {s: k for k, s in enumerate(sts)}
    H = np.zeros((len(sts), len(sts)), dtype=complex)

    for k, s in enumerate(sts):
        n = [(s >> i) & 1 for i in range(N)]

        # 2nd order. W = 2tb + 4V = 4t^2/|U| + 4V
        for i, j in bonds:
            H[k,k] += (2*tb + 4*V)*n[i]*n[j] - tb*(n[i] + n[j])
        for (a, b), p in ph.items():
            if n[b] and not n[a]:
                H[lookup[s ^ (1<<a) ^ (1<<b)], k] -= tb*np.exp(2j*p)

        if not third:
            continue

        # 3rd order triangle terms: ring (-4 c3 cos Phi) + correlated hop (-6 c3)
        for tri, _ in tris:
            Phi = loop_flux(ph, tri)
            na, nb, nc = [n[x] for x in tri]
            e1 = na + nb + nc
            e2 = na*nb + nb*nc + na*nc
            H[k,k] += -4*c3*np.cos(Phi)*(e1 - 3*e2 + 6*na*nb*nc)

            for a, b in itertools.permutations(tri, 2):
                if not n[b] or n[a]:
                    continue
                j = [x for x in tri if x != a and x != b][0]
                chi = ph[(a,j)] + ph[(j,b)] + ph[(a,b)]
                H[lookup[s ^ (1<<a) ^ (1<<b)], k] += -6*c3*np.exp(1j*chi)*(1 - 2*n[j])
    return H


def xxz_hamiltonian(N, bonds, n_up, Jxy, Jz):
    sts = basis(N, n_up)
    lookup = {s: k for k, s in enumerate(sts)}
    H = np.zeros((len(sts), len(sts)))
    for k, s in enumerate(sts):
        sz = [((s >> i) & 1) - .5 for i in range(N)]
        H[k,k] = Jz*sum(sz[i]*sz[j] for i,j in bonds)
        for i, j in bonds:
            if sz[i] != sz[j]:
                H[lookup[s ^ (1<<i) ^ (1<<j)], k] += Jxy/2
    return H

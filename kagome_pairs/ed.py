"""exact diag of the full hubbard model. states = bitstrings, up orbitals before down"""
import itertools
import numpy as np
import scipy.sparse as sp


def basis(N, n):
    return [sum(1 << i for i in c) for c in itertools.combinations(range(N), n)]


def _hop(N, n, ph, t=1.0):
    # single spin species
    sts = basis(N, n)
    lookup = {s: k for k, s in enumerate(sts)}
    rows, cols, vals = [], [], []
    for k, s in enumerate(sts):
        for (a, b), p in ph.items():       # c^dag_a c_b
            if not ((s >> b) & 1) or ((s >> a) & 1):
                continue
            lo, hi = min(a,b), max(a,b)
            mask = ((1 << hi) - 1) ^ ((1 << (lo+1)) - 1)
            sgn = (-1)**bin(s & mask).count('1')   # fermions strictly between a and b
            rows.append(lookup[s ^ (1<<a) ^ (1<<b)])
            cols.append(k)
            vals.append(-t*np.exp(1j*p)*sgn)
    occ = np.array([[(s >> i) & 1 for i in range(N)] for s in sts])
    return sp.csr_matrix((vals, (rows, cols)), shape=(len(sts), len(sts))), occ


def full_hamiltonian(N, bonds, ph, npair, U, V=0.0, t=1.0):
    """npair up + npair down electrons. returns (H, indices of fully paired states)"""
    h, occ = _hop(N, npair, ph, t)
    d = h.shape[0]

    nu = np.repeat(occ, d, axis=0)   # idx = up*d + dn
    nd = np.tile(occ, (d, 1))
    n = nu + nd

    diag = U*(nu*nd).sum(axis=1)
    if V != 0:
        diag = diag + V*sum(n[:,i]*n[:,j] for i,j in bonds)

    I = sp.identity(d)
    H = sp.kron(h, I) + sp.kron(I, h) + sp.diags(diag)
    # H = H + H.conj().T  # no, already hermitian
    return H.tocsr(), [k*d + k for k in range(d)]

import numpy as np

# convention: ph[(i,j)] = phase for hop j -> i, amplitude -t*exp(1j*ph[(i,j)])
# ph[(j,i)] = -ph[(i,j)]


def two_site():
    return 2, [(0, 1)], []


def kagome(L=2):
    # L x L torus, 3 sites/cell (A,B,C)
    # up tri = A,B,C same cell. down tri = A, B from cell to the left, C from cell below
    # everything ccw
    idx = lambda x, y, s: ((x % L)*L + (y % L))*3 + s

    bonds = set()
    tris = []
    for x in range(L):
        for y in range(L):
            A, B, C = idx(x,y,0), idx(x,y,1), idx(x,y,2)
            up = (A, B, C)
            dn = (A, idx(x-1, y, 1), idx(x, y-1, 2))

            for tri, kind in [(up,'up'), (dn,'down')]:
                tris.append((tri, kind))
                a,b,c = tri
                for i,j in [(a,b),(b,c),(c,a)]:
                    bonds.add(tuple(sorted((i,j))))
    return 3*L*L, sorted(bonds), tris


def no_flux(bonds):
    ph = {}
    for i, j in bonds:
        ph[(i,j)] = 0.
        ph[(j,i)] = 0.
    return ph


def _tri_flux(tris, flux_of):
    # put +-pi/2 on every bond -> any PAIR hop gets exp(2i*pi/2) = -1
    ph = {}
    for (a,b,c), kind in tris:
        f = flux_of(kind)
        if np.isclose(f, -np.pi/2):
            p = [np.pi/2]*3   # 3pi/2 = -pi/2
        elif np.isclose(f, np.pi/2):
            p = [np.pi/2, np.pi/2, -np.pi/2]
        else:
            raise ValueError("flux must be +-pi/2")
        # hops a->b, b->c, c->a
        for (x,y), pp in zip([(b,a),(c,b),(a,c)], p):
            ph[(x,y)] = pp
            ph[(y,x)] = -pp
    return ph


def uniform_flux(tris):
    # all triangles -pi/2 (hexagons get pi)
    return _tri_flux(tris, lambda k: -np.pi/2)


def staggered_flux(tris):
    # up +pi/2, down -pi/2, net zero
    return _tri_flux(tris, lambda k: np.pi/2 if k == 'up' else -np.pi/2)


def loop_flux(ph, loop):
    n = len(loop)
    return sum(ph[(loop[(k+1) % n], loop[k])] for k in range(n))

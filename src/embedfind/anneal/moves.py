"""Annealing moves and the symmetry group for phase A (any finite group of host automorphisms).

Free moves (grp None): flip, merge, split, swapp, repl, and GHZ3 moves g_make, g_break, g_type, g_swap, and (pmove) moving
a code qubit, with weights 3, 2, 2, 2, 3, 1, 1, 0.5, 1, 0.7.  With a group grp: labels constant on G-orbits outside the
released set N, Bell pairs map to Bell pairs, GHZ3 only inside N.
"""
import numpy as np

from .state import B, GX, GZ, O, P, S, copy_state

__all__ = ["Group", "is_sym", "propose", "random_sym_state"]


class Group:
    """finite group G of host automorphisms (closure of the generators); N = released qubits (G-invariant), where
    labels are free.  Outside N labels are constant on G-orbits, Bell pairs map to Bell pairs, no GHZ3."""

    def __init__(self, gens, n, N=()):
        idt = tuple(range(n))
        el = {idt}
        frontier = [idt]
        gens = [tuple(int(t) for t in g) for g in gens]
        while frontier:
            new = []
            for a in frontier:
                for g in gens:
                    b = tuple(g[i] for i in a)
                    if b not in el:
                        el.add(b)
                        new.append(b)
            frontier = new
        self.G = [np.array(e, int) for e in sorted(el)]
        self.n = n
        self.N = set(int(i) for i in N)
        self.orbit = []
        for i in range(n):
            self.orbit.append(sorted(set(int(g[i]) for g in self.G)))
        for i in self.N:
            assert all(j in self.N for j in self.orbit[i])

    def orb(self, i):
        return list(self.orbit[i])

    def pair_images(self, a, b):
        imgs = sorted(set((min(int(g[a]), int(g[b])), max(int(g[a]), int(g[b]))) for g in self.G))
        if any(x == y for x, y in imgs):
            return None
        qs = [i for p in imgs for i in p]
        if len(set(qs)) != len(qs):
            return None
        return imgs


def is_sym(st, grp):
    kind = st['kind']
    for i in range(len(kind)):
        if i in grp.N:
            continue
        if any(kind[j] != kind[i] for j in grp.orbit[i]):
            return False
        if kind[i] in (GZ, GX):
            return False
    ps = set(tuple(p) for p in st['pairs'])
    for a, b in ps:
        if (a in grp.N) != (b in grp.N):
            return False
        if a not in grp.N:
            im = grp.pair_images(a, b)
            if im is None or any(p not in ps for p in im):
                return False
    for _, t in st['ghz']:
        if any(i not in grp.N for i in t):
            return False
    return True


def propose(st, rng, grp=None, ghz=True, pmove=False, bell=True):
    """grp None: free moves (incl. GHZ3 and, if pmove, moving a copy qubit); grp given: G-equivariant moves outside grp.N,
    free moves inside grp.N (GHZ3 only inside N).  Generalises sc3_lib.propose from <h> to any finite group."""
    s = copy_state(st)
    kind, pairs = s['kind'], s['pairs']
    inN = (lambda i: True) if grp is None else (lambda i: i in grp.N)
    orb = (lambda i: [int(i)]) if grp is None else grp.orb
    img = (lambda a, b: [(min(a, b), max(a, b))]) if grp is None else grp.pair_images
    singles = [i for i, k in enumerate(kind) if k in (P, O)]
    moves = ['flip', 'merge', 'split', 'swapp', 'repl'] if bell else ['flip']
    wts = [3, 2, 2, 2, 3] if bell else [3]
    if ghz and bell:                         # GHZ3 triples are made from a Bell pair (g_make)
        moves += ['g_make', 'g_break', 'g_type', 'g_swap']
        wts += [1, 1, 0.5, 1]
    if pmove and grp is None:
        moves.append('place')
        wts.append(0.7)
    mv = rng.choice(moves, p=np.array(wts) / sum(wts))
    rk = lambda: P if rng.random() < 0.5 else O
    if mv == 'flip' and singles:
        i = int(singles[rng.integers(len(singles))])
        new = P if kind[i] == O else O
        for j in ([i] if inN(i) else orb(i)):
            kind[j] = new
    elif mv == 'merge' and len(singles) >= 2:
        a, b = (int(t) for t in rng.choice(singles, 2, replace=False))
        if inN(a) != inN(b):
            return None, mv
        if inN(a):
            kind[a] = kind[b] = B
            pairs.append((min(a, b), max(a, b)))
        else:
            im = img(a, b)
            if im is None or any(kind[x] not in (P, O) or kind[y] not in (P, O) for x, y in im):
                return None, mv
            for x, y in im:
                kind[x] = kind[y] = B
                pairs.append((x, y))
    elif mv == 'split' and pairs:
        a, b = pairs[rng.integers(len(pairs))]
        if inN(a):
            pairs.remove((a, b))
            kind[a], kind[b] = rk(), rk()
        else:
            for x, y in img(a, b):
                pairs.remove((x, y))
            if b in orb(a):
                ka = rk()
                for j in orb(a):
                    kind[j] = ka
            else:
                ka, kb = rk(), rk()
                for j in orb(a):
                    kind[j] = ka
                for j in orb(b):
                    kind[j] = kb
    elif mv == 'swapp' and len(pairs) >= 2:
        u, v = rng.choice(len(pairs), 2, replace=False)
        (a, b), (c, d) = pairs[u], pairs[v]
        flip = rng.random() < 0.5
        n1, n2 = ((a, c), (b, d)) if flip else ((a, d), (b, c))
        if inN(a) and inN(c):
            pairs[u] = (min(n1), max(n1))
            pairs[v] = (min(n2), max(n2))
        elif not inN(a) and not inN(c):
            old = img(a, b)
            if (min(c, d), max(c, d)) in old:
                return None, mv
            old2 = img(c, d)
            new1, new2 = img(*n1), img(*n2)
            if new1 is None or new2 is None:
                return None, mv
            for p in old + old2:
                pairs.remove(p)
            newp = sorted(set(new1 + new2))
            qs = [i for p in newp for i in p]
            if len(set(qs)) != len(qs) or set(qs) != set(i for p in old + old2 for i in p):
                return None, mv
            pairs.extend(newp)
        else:
            return None, mv
    elif mv == 'repl' and pairs and singles:
        u = int(rng.integers(len(pairs)))
        a, b = pairs[u]
        if rng.random() < 0.5:
            a, b = b, a                      # keep a, drop b
        k = int(singles[rng.integers(len(singles))])
        if inN(a) and inN(k):
            pairs[u] = (min(a, k), max(a, k))
            kind[b] = kind[k]
            kind[k] = B
        elif not inN(a) and not inN(k):
            if k in orb(a) or k in orb(b) or b in orb(a):
                return None, mv
            ob, ok_ = orb(b), orb(k)
            if len(ob) != len(ok_):
                return None, mv
            old = img(a, b)
            new = img(a, k)
            if new is None or len(new) != len(old):
                return None, mv
            for p in old:
                pairs.remove(p)
            kk = kind[k]
            for j in ob:
                kind[j] = kk
            for j in ok_:
                kind[j] = B
            pairs.extend(new)
        else:
            return None, mv
    elif mv == 'g_make':
        pN = [p for p in pairs if inN(p[0])]
        sN = [i for i in singles if inN(i)]
        if not pN or not sN:
            return None, mv
        a, b = pN[rng.integers(len(pN))]
        k = int(sN[rng.integers(len(sN))])
        pairs.remove((a, b))
        typ = 'Z' if rng.random() < 0.5 else 'X'
        for i in (a, b, k):
            kind[i] = GZ if typ == 'Z' else GX
        s['ghz'].append((typ, tuple(sorted((a, b, k)))))
    elif mv == 'g_break' and s['ghz']:
        typ, tri = s['ghz'].pop(rng.integers(len(s['ghz'])))
        tri = list(tri)
        rng.shuffle(tri)
        a, b, k = tri
        kind[a] = kind[b] = B
        pairs.append((min(a, b), max(a, b)))
        kind[k] = rk()
    elif mv == 'g_type' and s['ghz']:
        u = int(rng.integers(len(s['ghz'])))
        typ, tri = s['ghz'][u]
        typ = 'X' if typ == 'Z' else 'Z'
        for i in tri:
            kind[i] = GZ if typ == 'Z' else GX
        s['ghz'][u] = (typ, tri)
    elif mv == 'g_swap' and s['ghz']:
        sN = [i for i in singles if inN(i)]
        if not sN:
            return None, mv
        u = int(rng.integers(len(s['ghz'])))
        typ, tri = s['ghz'][u]
        tri = list(tri)
        drop = tri.pop(rng.integers(3))
        k = int(sN[rng.integers(len(sN))])
        kind[drop] = kind[k]
        kind[k] = GZ if typ == 'Z' else GX
        s['ghz'][u] = (typ, tuple(sorted(tri + [k])))
    elif mv == 'place' and singles:
        Sq = list(s['place'])
        a = Sq[rng.integers(len(Sq))]
        b = int(singles[rng.integers(len(singles))])
        pos = s['place'].pop(a)
        s['place'][b] = pos
        kind[a] = kind[b]
        kind[b] = S
    else:
        return None, mv
    return s, mv


def random_sym_state(n, place, grp, rng):
    kind = [None] * n
    for qb in place:
        kind[qb] = S
    for i in range(n):
        if kind[i] is not None:
            continue
        k = P if rng.random() < 0.5 else O
        for j in ([i] if (grp is None or i in grp.N) else grp.orb(i)):
            assert kind[j] is None
            kind[j] = k
    return dict(kind=kind, pairs=[], ghz=[], place=dict(place))

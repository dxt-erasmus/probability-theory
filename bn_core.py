"""
bn_core.py - the computations behind the Team 5 presentation.

Everything is computed exactly from the chest-clinic network:
  * the joint table (product of the 8 small tables),
  * conditional probabilities by adding rows of the joint table,
  * trails, colliders, open/blocked valves and d-separation (graph only, no numbers),
  * a direct numerical test of conditional independence (numbers only, no graph),
  * the moral graph of the ancestral set and ordinary separation in it.
"""

import itertools
import numpy as np

# ---------------------------------------------------------------------------
# The chest-clinic network
# ---------------------------------------------------------------------------
NODES = ["asia", "smoke", "tub", "lung", "bronc", "either", "xray", "dysp"]   # a topological order
PARENTS = {
    "asia": [], "smoke": [], "tub": ["asia"], "lung": ["smoke"], "bronc": ["smoke"],
    "either": ["tub", "lung"], "xray": ["either"], "dysp": ["bronc", "either"],
}
DESCRIPTION = {
    "asia": "visited Asia", "smoke": "smoker", "tub": "tuberculosis", "lung": "lung cancer",
    "bronc": "bronchitis", "either": "tuberculosis or lung cancer", "xray": "positive X-ray",
    "dysp": "shortness of breath",
}
CHILDREN = {v: [c for c in NODES if v in PARENTS[c]] for v in NODES}


def clinic_tables():
    """P(node = 1 | parents) for every combination of parent values (0 = no, 1 = yes)."""
    return {
        "asia": {(): 0.01},
        "smoke": {(): 0.5},
        "tub": {(0,): 0.01, (1,): 0.05},
        "lung": {(0,): 0.01, (1,): 0.10},
        "bronc": {(0,): 0.30, (1,): 0.60},
        "either": {(0, 0): 0.0, (0, 1): 1.0, (1, 0): 1.0, (1, 1): 1.0},
        "xray": {(0,): 0.05, (1,): 0.98},
        "dysp": {(0, 0): 0.10, (0, 1): 0.70, (1, 0): 0.80, (1, 1): 0.90},
    }


def random_tables(seed, keep_either_or=True):
    """Same arrows, random numbers in every table (each P(yes) uniform in [0.05, 0.95])."""
    rng = np.random.default_rng(seed)
    t = {}
    for v in NODES:
        t[v] = {}
        for pa in itertools.product((0, 1), repeat=len(PARENTS[v])):
            t[v][pa] = float(np.round(rng.uniform(0.05, 0.95), 3))
    if keep_either_or:
        t["either"] = clinic_tables()["either"]
    return t


def joint_table(tables):
    """Array of shape (2,)*8: entry [a,s,t,l,b,e,x,d] = product of one entry from each small table."""
    J = np.zeros((2,) * len(NODES))
    for vals in itertools.product((0, 1), repeat=len(NODES)):
        a = dict(zip(NODES, vals))
        p = 1.0
        for v in NODES:
            pyes = tables[v][tuple(a[u] for u in PARENTS[v])]
            p *= pyes if a[v] == 1 else 1 - pyes
        J[vals] = p
    return J


def prob(J, event):
    """P(event), event = {name: value}, by adding the rows of the joint table that agree with it."""
    idx = tuple(event.get(v, slice(None)) for v in NODES)
    return float(J[idx].sum())


def cond_prob(J, target, given):
    """P(target | given) or None if P(given) = 0."""
    pg = prob(J, given)
    if pg == 0:
        return None
    return prob(J, {**given, **target}) / pg


def ci_gap(J, a, b, C):
    """Largest |P(a,b|c) - P(a|c)P(b|c)| over all values (0 means a and b independent given C)."""
    worst = 0.0
    for cvals in itertools.product((0, 1), repeat=len(C)):
        c = dict(zip(C, cvals))
        pc = prob(J, c)
        if pc == 0:
            continue
        for x, y in itertools.product((0, 1), repeat=2):
            pab = prob(J, {**c, a: x, b: y}) / pc
            pa = prob(J, {**c, a: x}) / pc
            pb = prob(J, {**c, b: y}) / pc
            worst = max(worst, abs(pab - pa * pb))
    return worst


# ---------------------------------------------------------------------------
# Graph: descendants, ancestors, trails, valves, d-separation
# ---------------------------------------------------------------------------
def descendants(v):
    out, stack = set(), list(CHILDREN[v])
    while stack:
        w = stack.pop()
        if w not in out:
            out.add(w)
            stack.extend(CHILDREN[w])
    return out


def ancestral_set(S):
    """S together with all ancestors of S."""
    out, stack = set(), list(S)
    while stack:
        w = stack.pop()
        if w not in out:
            out.add(w)
            stack.extend(PARENTS[w])
    return out


def edge_between(u, v):
    """'->' if u -> v, '<-' if v -> u, None otherwise."""
    if u in PARENTS[v]:
        return "->"
    if v in PARENTS[u]:
        return "<-"
    return None


def all_trails(a, b):
    """Every route from a to b that ignores arrow directions and never revisits a vertex."""
    out = []

    def go(path):
        last = path[-1]
        if last == b:
            out.append(list(path))
            return
        for w in PARENTS[last] + CHILDREN[last]:
            if w not in path:
                go(path + [w])
    go([a])
    return out


def trail_text(trail):
    s = trail[0]
    for u, v in zip(trail, trail[1:]):
        s += f" {'→' if edge_between(u, v) == '->' else '←'} {v}"
    return s


def check_trail(trail, C):
    """For each interior vertex: its shape, whether its valve is open, and why.
    Returns (is_active, list of dicts)."""
    C = set(C)
    rows = []
    for i in range(1, len(trail) - 1):
        prev, v, nxt = trail[i - 1], trail[i], trail[i + 1]
        arrows_in = (edge_between(prev, v) == "->") + (edge_between(nxt, v) == "->")
        if arrows_in == 2:
            shape = "collider"
            obs_desc = sorted(descendants(v) & C)
            if v in C:
                is_open, why = True, f"{v} is observed"
            elif obs_desc:
                is_open, why = True, f"its descendant {', '.join(obs_desc)} is observed"
            else:
                is_open, why = False, "neither it nor any descendant is observed"
        else:
            shape = "chain" if arrows_in == 1 else "fork"
            if v in C:
                is_open, why = False, f"{v} is observed"
            else:
                is_open, why = True, f"{v} is not observed"
        rows.append({"vertex": v, "shape": shape, "arrows in": arrows_in, "open": is_open, "why": why})
    return all(r["open"] for r in rows), rows


def d_separated(a, b, C):
    """True iff every trail between a and b is blocked by C (definition, by enumerating trails)."""
    return all(not check_trail(t, C)[0] for t in all_trails(a, b))


# ---------------------------------------------------------------------------
# The proof objects: ancestral set, moral graph, separation, the split of the factors
# ---------------------------------------------------------------------------
def moral_graph(H):
    """Undirected edges of the moral graph of the subgraph on H (H ancestral).
    Returns (original_edges, married_edges) as sets of frozensets."""
    H = set(H)
    orig, married = set(), set()
    for v in H:
        for p in PARENTS[v]:
            if p in H:
                orig.add(frozenset((p, v)))
        ps = [p for p in PARENTS[v] if p in H]
        for p, q in itertools.combinations(ps, 2):
            if frozenset((p, q)) not in orig:
                married.add(frozenset((p, q)))
    married -= orig
    return orig, married


def reachable_avoiding(start, H, edges, C):
    """Vertices of H \\ C reachable from `start` by paths that avoid C."""
    nbr = {v: set() for v in H}
    for e in edges:
        u, v = tuple(e)
        nbr[u].add(v)
        nbr[v].add(u)
    seen, stack = set(), [s for s in start if s not in C]
    while stack:
        w = stack.pop()
        if w in seen:
            continue
        seen.add(w)
        stack.extend(x for x in nbr[w] if x not in C and x not in seen)
    return seen


def moral_path_avoiding(a, b, H, edges, C):
    """One path from a to b in the moral graph avoiding C (BFS), or None."""
    nbr = {v: set() for v in H}
    for e in edges:
        u, v = tuple(e)
        nbr[u].add(v)
        nbr[v].add(u)
    prev, queue = {a: None}, [a]
    while queue:
        w = queue.pop(0)
        if w == b:
            path = [b]
            while prev[path[-1]] is not None:
                path.append(prev[path[-1]])
            return path[::-1]
        for x in sorted(nbr[w]):
            if x not in prev and (x not in C or x == b):
                prev[x] = w
                queue.append(x)
    return None


def factor_names(H):
    """The small tables kept after summing out everything outside the ancestral set H."""
    def name(v):
        return f"P({v} | {', '.join(PARENTS[v])})" if PARENTS[v] else f"P({v})"
    return {v: name(v) for v in NODES if v in H}


# ---------------------------------------------------------------------------
# Small helper for the all-cases check
# ---------------------------------------------------------------------------
def all_cases(J, tol=1e-12):
    rows = []
    for a, b in itertools.combinations(NODES, 2):
        rest = [v for v in NODES if v not in (a, b)]
        for k in range(len(rest) + 1):
            for C in itertools.combinations(rest, k):
                sep = d_separated(a, b, C)
                gap = ci_gap(J, a, b, list(C))
                rows.append({"A": a, "B": b, "C (observed)": "{" + ", ".join(C) + "}", "|C|": k,
                             "graph says": "d-separated" if sep else "d-connected",
                             "numbers say": "independent" if gap <= tol else "dependent",
                             "largest gap": gap})
    return rows

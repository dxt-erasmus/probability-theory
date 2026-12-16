"""
Team 5 - Bayesian networks and probabilistic inference.
Interactive companion to the presentation: every number on the slides is computed here.

Run:  streamlit run app.py
"""

import itertools
import pandas as pd
import streamlit as st

import bn_core as bn

st.set_page_config(page_title="Team 5 · Bayesian networks", layout="wide")

# ---------------------------------------------------------------------------
# Sidebar: which numbers to put in the tables
# ---------------------------------------------------------------------------
st.sidebar.title("Numbers in the tables")
mode = st.sidebar.radio("Use", ["Chest-clinic numbers", "Random numbers (same arrows)"])
seed = 0
if mode.startswith("Random"):
    seed = st.sidebar.number_input("Random seed", 0, 10_000, 1, 1)
    keep_or = st.sidebar.checkbox("Keep 'either' = tub OR lung", value=True)
    tables = bn.random_tables(int(seed), keep_or)
else:
    tables = bn.clinic_tables()
useless_xray = st.sidebar.checkbox("Make the X-ray useless (same chance whatever 'either' is)", value=False,
                                   help="A coincidence in the numbers: the arrow either → xray stays, but carries no information.")
if useless_xray:
    tables = {**tables, "xray": {(0,): 0.3, (1,): 0.3}}
J = bn.joint_table(tables)
st.sidebar.caption(f"The joint table has {J.size} rows; they add up to {J.sum():.12f}.")


def dot_graph(observed=(), highlight=(), focus=(), married=(), undirected=False, nodes=None, edges=None):
    """Graphviz picture of the DAG (or of a moral graph when undirected=True)."""
    nodes = nodes or bn.NODES
    lines = ["digraph G {", 'rankdir=TB; bgcolor="transparent";',
             'node [shape=ellipse, style=filled, fillcolor=white, fontname="Helvetica", fontsize=12];',
             'edge [color="#5B6378"];']
    for v in nodes:
        attrs = []
        if v in observed:
            attrs.append('fillcolor="#D9DDE5"')
        if v in focus:
            attrs.append('penwidth=2.5, color="#2E5E8C"')
        lines.append(f'"{v}" [{", ".join(attrs)}];')
    hl = {frozenset(e) for e in highlight}
    if edges is None:
        edges = [(p, v) for v in nodes for p in bn.PARENTS[v] if p in nodes]
    for u, v in edges:
        style = []
        if frozenset((u, v)) in hl:
            style.append('color="#C1121F", penwidth=3')
        if undirected:
            style.append("dir=none")
        lines.append(f'"{u}" -> "{v}" [{", ".join(style)}];')
    for u, v in married:
        col = "#C1121F" if frozenset((u, v)) in hl else "#C1121F"
        lines.append(f'"{u}" -> "{v}" [dir=none, style=dashed, color="{col}", constraint=false];')
    lines.append("}")
    return "\n".join(lines)


def fmt(p):
    return "undefined (impossible condition)" if p is None else f"{p:.4f}"


st.title("Bayesian networks: d-separation and the global Markov property")
st.caption("Team 5 · Project 2.23 · everything below is computed exactly from the chest-clinic network")

tabs = st.tabs(["1 · The network", "2 · Chain, fork, collider", "3 · d-separation explorer",
                "4 · Check on all cases", "5 · Moral graph (the proof)", "6 · Any numbers?"])

# ---------------------------------------------------------------------------
# Tab 1: the network and its tables
# ---------------------------------------------------------------------------
with tabs[0]:
    c1, c2 = st.columns([1, 1.3])
    with c1:
        st.subheader("The graph")
        st.graphviz_chart(dot_graph())
        st.markdown("\n".join(f"- **{v}**: {bn.DESCRIPTION[v]}" for v in bn.NODES))
    with c2:
        st.subheader("One small table per variable")
        st.caption("Each row is one situation of the parents; the row gives P(no) and P(yes) and adds up to 1.")
        for v in bn.NODES:
            pa = bn.PARENTS[v]
            rows = []
            for vals, py in tables[v].items():
                label = "always" if not pa else ", ".join(f"{u}={x}" for u, x in zip(pa, vals))
                rows.append({"situation": label, f"P({v}=0)": round(1 - py, 4), f"P({v}=1)": round(py, 4)})
            st.markdown(f"**{v}**" + (f"  (parents: {', '.join(pa)})" if pa else "  (no parents)"))
            st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    st.subheader("The joint table: multiply one entry from each small table")
    rows = []
    for vals in itertools.product((0, 1), repeat=len(bn.NODES)):
        rows.append({**dict(zip(bn.NODES, vals)), "probability": J[vals]})
    df = pd.DataFrame(rows)
    st.dataframe(df, hide_index=True, width="stretch", height=300)
    st.write(f"Rows: **{len(df)}** · total probability: **{df['probability'].sum():.12f}**")
    st.markdown("**The small tables come back out.** Computed from the joint table by adding rows and dividing:")
    st.write(f"P(lung=1 | smoke=1) = {fmt(bn.cond_prob(J, {'lung': 1}, {'smoke': 1}))}  ·  "
             f"table entry: {tables['lung'][(1,)]:.4f}")
    st.write(f"P(xray=1 | either=1) = {fmt(bn.cond_prob(J, {'xray': 1}, {'either': 1}))}  ·  "
             f"table entry: {tables['xray'][(1,)]:.4f}")

# ---------------------------------------------------------------------------
# Tab 2: chain, fork, collider
# ---------------------------------------------------------------------------
with tabs[1]:
    st.subheader("Three building blocks: does information flow through the middle vertex?")
    blocks = {
        "Chain: asia → tub → either": ("asia", "tub", "either"),
        "Fork: bronc ← smoke → lung": ("lung", "smoke", "bronc"),
        "Collider: tub → either ← lung": ("tub", "either", "lung"),
        "Collider, descendant observed: tub → either ← lung, with xray": ("tub", "xray", "lung"),
    }
    choice = st.radio("Block", list(blocks), horizontal=False)
    x, m, y = blocks[choice]
    c1, c2 = st.columns([1, 1.4])
    with c1:
        sub = {"asia", "tub", "either", "lung", "smoke", "bronc", "xray"}
        st.graphviz_chart(dot_graph(observed=[m], focus=[x, y]))
    with c2:
        st.markdown(f"Question: does learning **{y}=1** change the probability of **{x}=1**?")
        p0, p1 = bn.cond_prob(J, {x: 1}, {}), bn.cond_prob(J, {x: 1}, {y: 1})
        q0, q1 = bn.cond_prob(J, {x: 1}, {m: 1}), bn.cond_prob(J, {x: 1}, {m: 1, y: 1})
        st.markdown("**Nothing observed**")
        st.write(f"P({x}=1) = {fmt(p0)}   ·   P({x}=1 | {y}=1) = {fmt(p1)}")
        dep0 = p1 is not None and abs(p0 - p1) > 1e-9
        st.markdown(":red[**dependent**]: information flows" if dep0 else ":green[**independent**]: nothing flows")
        st.markdown(f"**{m} observed (= 1)**")
        st.write(f"P({x}=1 | {m}=1) = {fmt(q0)}   ·   P({x}=1 | {m}=1, {y}=1) = {fmt(q1)}")
        dep1 = None not in (q0, q1) and abs(q0 - q1) > 1e-9
        st.markdown(":red[**dependent**]: information flows" if dep1 else ":green[**independent**]: nothing flows")
        st.info("Chain and fork: observing the middle closes the valve. Collider: observing the middle, "
                "or anything below it, opens the valve (explaining away).")

# ---------------------------------------------------------------------------
# Tab 3: d-separation explorer
# ---------------------------------------------------------------------------
with tabs[2]:
    st.subheader("Is A independent of B once we observe C? Ask the graph, then check with the numbers")
    c1, c2, c3 = st.columns([1, 1, 1.4])
    with c1:
        A = st.radio("A", bn.NODES, index=0, key="A")
    with c2:
        B = st.radio("B", [v for v in bn.NODES if v != A], index=0 if A != "smoke" else 1, key="B")
    with c3:
        st.markdown("**C: the observed variables**")
        C = [v for v in bn.NODES if v not in (A, B) and st.checkbox(v, key=f"C_{v}")]
    st.session_state["sel"] = (A, B, C)

    g1, g2 = st.columns([1, 1.5])
    trails = bn.all_trails(A, B)
    results = [(t, *bn.check_trail(t, C)) for t in trails]
    open_trails = [t for t, act, _ in results if act]
    with g1:
        hi = [(u, v) for t in open_trails for u, v in zip(t, t[1:])]
        st.graphviz_chart(dot_graph(observed=C, highlight=hi, focus=[A, B]))
        st.caption("Grey = observed (in C). Blue outline = A and B. Red edges = routes that are open.")
    with g2:
        st.markdown(f"**All routes between {A} and {B}** (ignore arrow directions, never revisit a vertex): {len(trails)}")
        for k, (t, active, rows) in enumerate(results, 1):
            left, right = st.columns([4, 1])
            with left:
                st.markdown(f"**Route {k}:** {bn.trail_text(t)}")
                if rows:
                    for r in rows:
                        tag = ":green[(o)]" if r["open"] else ":red[(b)]"
                        st.markdown(f"&nbsp;&nbsp;&nbsp;{tag} **{r['vertex']}**: {r['shape']} "
                                    f"({r['arrows in']} arrow{'s' if r['arrows in'] != 1 else ''} in): {r['why']}")
                else:
                    st.markdown("&nbsp;&nbsp;&nbsp;a single edge: nothing in between, always open")
            with right:
                st.markdown("### :green[(o)]" if active else "### :red[(b)]")
                st.caption("open" if active else "blocked")
        st.divider()
    sep = len(open_trails) == 0
    if sep:
        st.success(f"### d-separated\nEvery route between {A} and {B} is blocked by C = {{{', '.join(C)}}}.")
    else:
        st.error(f"### d-connected\n{len(open_trails)} route(s) between {A} and {B} are open given C = {{{', '.join(C)}}}.")

    with st.expander("Check with the numbers (computed from the joint table, ignoring the graph)", expanded=True):
        gap = bn.ci_gap(J, A, B, C)
        rows = []
        for cvals in itertools.product((0, 1), repeat=len(C)):
            cond = dict(zip(C, cvals))
            pc = bn.prob(J, cond)
            if pc == 0:
                continue
            rows.append({"observed values": ", ".join(f"{k}={v}" for k, v in cond.items()) or "(nothing)",
                         f"P({A}=1 | C)": bn.cond_prob(J, {A: 1}, cond),
                         f"P({A}=1 | C, {B}=0)": bn.cond_prob(J, {A: 1}, {**cond, B: 0}),
                         f"P({A}=1 | C, {B}=1)": bn.cond_prob(J, {A: 1}, {**cond, B: 1})})
        st.dataframe(pd.DataFrame(rows).round(4), hide_index=True, width="stretch")
        indep = gap <= 1e-12
        st.write(f"Largest difference |P(a,b | c) − P(a | c) P(b | c)| over all values: **{gap:.2e}**  →  "
                 f"**{'independent' if indep else 'dependent'}**")
        if sep and indep:
            st.markdown(":green[Graph says d-separated, numbers say independent: as the theorem guarantees.]")
        elif not sep and not indep:
            st.markdown("Graph allows dependence, and the numbers are dependent.")
        elif not sep and indep:
            st.markdown(":orange[Graph allows dependence, but these particular numbers happen to be independent: a coincidence.]")
        else:
            st.markdown(":red[This would contradict the theorem; it never happens.]")

# ---------------------------------------------------------------------------
# Tab 4: all cases
# ---------------------------------------------------------------------------
with tabs[3]:
    st.subheader("Every pair of variables, with every possible set of observed variables")
    st.caption("28 pairs × 2⁶ = 64 observed sets = 1 792 cases. For each: the graph rule (no numbers) and the "
               "direct numerical test (no graph).")
    if st.button("Run the check on all 1 792 cases", type="primary"):
        with st.spinner("Checking…"):
            st.session_state["all"] = pd.DataFrame(bn.all_cases(J))
            st.session_state["all_mode"] = (mode, seed, useless_xray)
    if "all" in st.session_state:
        df = st.session_state["all"]
        if st.session_state.get("all_mode") != (mode, seed, useless_xray):
            st.warning("The numbers in the sidebar changed since this run: press the button again.")
        sep = df[df["graph says"] == "d-separated"]
        con = df[df["graph says"] == "d-connected"]
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("cases", len(df))
        m2.metric("d-separated", len(sep), f"{(sep['numbers say'] == 'independent').sum()} independent")
        m3.metric("d-connected", len(con), f"{(con['numbers say'] == 'dependent').sum()} dependent")
        m4.metric("theorem violations", int((sep["numbers say"] == "dependent").sum()))
        st.dataframe(pd.crosstab(df["graph says"], df["numbers say"]), width="stretch")
        f1, f2 = st.columns(2)
        gfilter = f1.multiselect("graph says", ["d-separated", "d-connected"], ["d-separated", "d-connected"])
        nfilter = f2.multiselect("numbers say", ["independent", "dependent"], ["independent", "dependent"])
        view = df[df["graph says"].isin(gfilter) & df["numbers say"].isin(nfilter)]
        st.dataframe(view, hide_index=True, width="stretch", height=380,
                     column_config={"largest gap": st.column_config.NumberColumn(format="%.2e")})
        coinc = con[con["numbers say"] == "independent"]
        if len(coinc):
            st.markdown(f"**{len(coinc)} coincidences** (d-connected but independent). "
                        f"Do all of them observe both tub and lung? "
                        f"**{all(('tub' in c and 'lung' in c) for c in coinc['C (observed)'])}**")

# ---------------------------------------------------------------------------
# Tab 5: the moral graph and the proof
# ---------------------------------------------------------------------------
with tabs[4]:
    A, B, C = st.session_state.get("sel", ("asia", "dysp", ["either", "smoke"]))
    st.subheader(f"The proof, step by step, for A = {A}, B = {B}, C = {{{', '.join(C)}}}")
    st.caption("Change A, B and C in tab 3.")
    H = bn.ancestral_set([A, B, *C])
    orig, married = bn.moral_graph(H)
    edges = orig | married
    st.markdown(f"**Move 1 – keep the ancestral set** H = An(A ∪ B ∪ C) = {{{', '.join(v for v in bn.NODES if v in H)}}}. "
                f"Removed (not ancestors of anything we look at): {{{', '.join(v for v in bn.NODES if v not in H)}}}.")
    st.markdown("**Ancestral Lemma** – summing out the removed vertices just deletes their tables: "
                + " · ".join(bn.factor_names(H).values()))
    c1, c2 = st.columns([1, 1.3])
    path = bn.moral_path_avoiding(A, B, H, edges, set(C))
    with c1:
        st.markdown("**Move 2 – the moral graph** (dashed red = married parents)")
        ordered = [v for v in bn.NODES if v in H]
        und = [tuple(sorted(e, key=bn.NODES.index)) for e in orig]
        mar = [tuple(sorted(e, key=bn.NODES.index)) for e in married]
        hl = list(zip(path, path[1:])) if path else []
        st.graphviz_chart(dot_graph(observed=C, focus=[A, B], nodes=ordered, edges=und, married=mar,
                                    undirected=True, highlight=hl))
    with c2:
        st.markdown("**Family Lemma** – each table's variables form a complete set:")
        for v, name in bn.factor_names(H).items():
            fam = [v, *bn.PARENTS[v]]
            ok = all(frozenset(p) in edges for p in itertools.combinations(fam, 2))
            st.markdown(f"- {name}: {{{', '.join(fam)}}} {':green[complete]' if ok else ':red[not complete]'}")
        if path is None:
            At = bn.reachable_avoiding([A], H, edges, set(C))
            R = set(H) - At - set(C)
            st.success(f"**C separates {A} from {B} in the moral graph** (no path avoids C).")
            st.markdown(f"**Separation Lemma** – Ã (reachable from {A} avoiding C) = {{{', '.join(v for v in bn.NODES if v in At)}}}; "
                        f"R (the rest outside C) = {{{', '.join(v for v in bn.NODES if v in R)}}}.")
            f_side = [n for v, n in bn.factor_names(H).items() if set([v, *bn.PARENTS[v]]) <= At | set(C) and set([v, *bn.PARENTS[v]]) & At]
            g_side = [n for v, n in bn.factor_names(H).items() if n not in f_side]
            st.markdown(f"p(x_H) = [ {' · '.join(f_side) or '1'} ] × [ {' · '.join(g_side) or '1'} ]")
            st.markdown("The first bracket has no variable of R, the second none of Ã: by the factorization "
                        f"criterion, {A} is independent of {B} given C.")
        else:
            st.error(f"**Not separated:** the moral path {' – '.join(path)} avoids C.")
            walk = [path[0]]
            for u, v in zip(path, path[1:]):
                if bn.edge_between(u, v):
                    walk.append(v)
                else:
                    w = next(c for c in bn.NODES if c in H and u in bn.PARENTS[c] and v in bn.PARENTS[c])
                    walk += [w, v]
            st.markdown("**Key Lemma, step 1** – replace each married edge u – u′ by u → w ← u′ (w a common child):")
            st.markdown(f"walk in the DAG: {bn.trail_text(walk)}")
            st.markdown("Then remove bad colliders and shorten (Walk Lemma) to get an open route: "
                        f"{'there is one, see tab 3' if not bn.d_separated(A, B, C) else 'none'}.")

# ---------------------------------------------------------------------------
# Tab 6: any numbers
# ---------------------------------------------------------------------------
with tabs[5]:
    st.subheader("Same arrows, many random choices of numbers")
    st.markdown("The theorem says: **d-separated ⇒ independent, whatever the numbers in the tables**. "
                "Here we fill every table with random numbers many times and re-run all 1 792 cases each time.")
    n = st.slider("How many random choices of numbers", 1, 20, 5)
    keep = st.checkbox("Keep 'either' = tub OR lung in every choice", value=False, key="keep6")
    if st.button("Run", type="primary", key="run6"):
        out = []
        prog = st.progress(0.0)
        for s in range(n):
            Jr = bn.joint_table(bn.random_tables(1000 + s, keep))
            df = pd.DataFrame(bn.all_cases(Jr))
            sep = df["graph says"] == "d-separated"
            out.append({"choice": s + 1,
                        "d-separated cases": int(sep.sum()),
                        "…of which dependent (violations)": int((sep & (df["numbers say"] == "dependent")).sum()),
                        "d-connected cases": int((~sep).sum()),
                        "…of which independent (coincidences)": int((~sep & (df["numbers say"] == "independent")).sum())})
            prog.progress((s + 1) / n)
        st.dataframe(pd.DataFrame(out), hide_index=True, width="stretch")
        st.markdown("The **violations** column is always 0: that is the global Markov property. "
                    "With fully random numbers the coincidences disappear too; they come from special numbers "
                    "such as the exact OR in 'either' or a useless X-ray (try the sidebar options).")

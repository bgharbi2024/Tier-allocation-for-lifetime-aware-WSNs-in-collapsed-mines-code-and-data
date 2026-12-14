"""Revision experiments for "Tier allocation for lifetime-aware WSNs in collapsed mines".



Usage:  python revision_experiments.py <stage> [max_seconds]
Stages (all deterministic, resumable ones append to results_revision/<stage>.csv):
    abl      allocator ablations (single-node, equal, decay) + 48/480-call baselines
    pso      particle-swarm comparator                                        (Sec. 6.16)
    exact    exhaustive allocation vs greedy, N = 22, 26                      (Sec. 6.12)
    cov      coverage-aware lifetime + termination causes, N = 26, 34         (Sec. 6.13)
    sensing  sensitivity of coverage to the sensing range (needs `cov` first) (Sec. 6.13)
    corr2    second corridor (90 x 8 m, sink at y = 4)                        (Sec. 6.13)
    ctrl     contention-scope control (needs `cov` first)                     (Sec. 6.14)
    loc      (rho, q) grid of local-contention settings                       (Sec. 6.14)
    scope    planned vs observed tier populations                             (Fig. 9)
    noise    per-size placement-noise ratios with bootstrap CIs (needs `cov`) (Sec. 6.7)
    stats    effect sizes, non-inferiority, expected lifetime                 (Sec. 6.15)
    figs     regenerate Figs. 4, 6, 9 (needs `scope`)
Main-campaign CSVs are read from data/.
"""
import csv, itertools, os, pickle, sys, time

import numpy as np
import pandas as pd
import networkx as nx

import wsn_optimization_v4_7 as base
import wsn_contribution_v4_7 as w

DATA = 'data'

# ------------------------------------------------------------
# Contention scopes (R2.3).  Same code as w._route_energy_scoped, with
#   global       : kappa * N_nominal^q                      (v4.7)
#   global_alive : kappa * N_alive^q                       (population update only)
#   local        : kappa * (rho*m_i)^q, m_i from ALIVE graph (v4.7)
#   local_frozen : kappa * (rho*m_i)^q, m_i from the INITIAL graph (no update)
# ------------------------------------------------------------


def _route_energy_ext(G, alive, positions, cfg):
    N = len(positions)
    scope = getattr(cfg, 'collision_scope', 'global')
    if scope in ('global', 'local'):
        return w._route_energy_scoped(G, alive, positions, cfg)
    # reuse the v4.7 routing/energy code with zero collision, then add ours
    saved = cfg.collision_scope
    cfg.collision_scope = 'global'
    cf = cfg.collision_factor
    cfg.collision_factor = 0.0
    try:
        r = w._route_energy_scoped(G, alive, positions, cfg)
    finally:
        cfg.collision_scope, cfg.collision_factor = saved, cf
    if r is None:
        return None
    nodes = [i for i in range(N) if alive[i]]
    coll = np.zeros(N)
    if scope == 'global_alive':
        coll[nodes] = cf * (len(nodes) ** cfg.collision_exponent) * 1e-6
    elif scope == 'local_frozen':
        if '_frozen_m' not in G.graph:
            G.graph['_frozen_m'] = {i: 1 + sum(1 for j in G.neighbors(i) if j != N)
                                    for i in range(N)}
        m = G.graph['_frozen_m']
        for i in nodes:
            coll[i] = cf * (cfg.collision_density_scale * m[i]) ** cfg.collision_exponent * 1e-6
    else:
        raise ValueError(scope)
    r['energies'] = r['energies'] + coll
    r['E_coll'] = float(np.mean(coll[nodes])) if nodes else 0.0
    return r


def install_scopes():
    base._route_energy = _route_energy_ext


# ------------------------------------------------------------
# Allocators
# ------------------------------------------------------------
def alloc_single(N, H, cfg):
    """Greedy, single-node moves only (no prefix blocks)."""
    sizes, left = [1] * H, max(0, N - H)
    while left > 0:
        bm, bv = None, -1.0
        for t in range(H):
            trial = sizes.copy()
            trial[t] += 1
            v, _ = w.layered_model(trial, N, cfg)
            if v > bv + 1e-9:
                bm, bv = t, v
        sizes[bm] += 1
        left -= 1
    return sizes


def alloc_equal(N, H, cfg):
    s = [N // H] * H
    for i in range(N % H):
        s[i] += 1
    return s


def alloc_decay(N, H, cfg):
    """Simple non-uniform rule: extras proportional to a linear decay from the sink."""
    extra = N - H
    wts = np.arange(H, 0, -1, dtype=float)
    raw = extra * wts / wts.sum()
    s = np.floor(raw).astype(int)
    rem = extra - s.sum()
    for i in np.argsort(-(raw - s))[:rem]:
        s[i] += 1
    return [int(x) + 1 for x in s]


def alloc_exact(N, H, cfg, chunk=200000):
    """Exhaustive search of the layered model over all integer allocations
    (n_h >= 1, sum = N).  Vectorised closed form
        T_h = (E0/c_h) * (1 - (W_h/(c_h+W_h))**n_h).
    Tractable only for few extras (C(H+E-1, E) allocations)."""
    extra = N - H
    tx = cfg.p_round * cfg.packet_size * cfg.E_elec
    rx = cfg.p_round * cfg.packet_size * cfg.E_rx
    idle = cfg.E_idle * cfg.packet_size * 0.1
    best_v, best_s = -1.0, None
    combos = itertools.combinations_with_replacement(range(H), extra)
    while True:
        blk = list(itertools.islice(combos, chunk))
        if not blk:
            break
        idx = np.array(blk, dtype=np.int64).reshape(len(blk), extra)
        n = np.ones((len(blk), H))
        for k in range(extra):
            np.add.at(n, (np.arange(len(blk)), idx[:, k]), 1)
        suffix = np.cumsum(n[:, ::-1], axis=1)[:, ::-1]
        Ngt = np.concatenate([suffix[:, 1:], np.zeros((len(blk), 1))], axis=1)
        W = Ngt * (tx + rx)
        if getattr(cfg, 'collision_scope', 'global') == 'local':
            m = n.copy()
            m[:, 1:] += n[:, :-1]
            m[:, :-1] += n[:, 1:]
            coll = cfg.collision_factor * (cfg.collision_density_scale * m) ** cfg.collision_exponent * 1e-6
        else:
            coll = cfg.collision_factor * N ** cfg.collision_exponent * 1e-6
        c = idle + coll + tx
        T = (cfg.E0 / c) * (1.0 - (W / (c + W)) ** n)
        v = T.min(axis=1)
        j = int(np.argmax(v))
        if v[j] > best_v + 1e-9:
            best_v, best_s = float(v[j]), n[j].astype(int).tolist()
    return best_s


# ------------------------------------------------------------
# Tier design with a pluggable allocator (same H set, same draws, same scoring)
# ------------------------------------------------------------
def tier_design_alloc(N, cfg, plan, rng, alloc, margin=1.0, Hs=None):
    r = w.link_range(cfg) * margin
    n0 = w.n_chain_min(cfg, r)
    if Hs is None:
        Hs = list(range(n0, min(N, n0 + plan.tier_chain_extra) + 1)) or [N]
    best, bv, used = None, -1.0, 0
    for H in Hs:
        sizes = alloc(N, H, cfg)
        for _ in range(plan.tier_draws):
            p = w.tier_place(sizes, rng, cfg)
            v = w.score(p, cfg)
            used += 1
            if best is None or v > bv:
                best, bv = p, v
    return best, bv, used


# ------------------------------------------------------------
# Coverage-aware dynamic lifetime (R2.2)
# ------------------------------------------------------------
def lifetime_dynamic_cov(G, positions, cfg, gamma_stop=None):
    """Same loop as base.lifetime_dynamic, but coverage is re-checked on the
    ALIVE nodes after every death.  Returns (lifetime, cause) with cause in
    {'threshold','reach','coverage','coverage+reach'}.  gamma_stop defaults to
    cfg.coverage_target (the initial feasibility level)."""
    gamma_stop = cfg.coverage_target if gamma_stop is None else gamma_stop
    N = len(positions)
    k = max(1, int(np.ceil(cfg.death_ratio * N)))
    alive = np.ones(N, dtype=bool)
    rem = np.full(N, cfg.E0)
    t, n_dead = 0.0, 0
    while True:
        r = base._route_energy(G, alive, positions, cfg)
        cov_bad = base.coverage_ratio(positions[alive], cfg) < gamma_stop
        if r is None or cov_bad:
            cause = ('coverage+reach' if (r is None and cov_bad)
                     else 'reach' if r is None else 'coverage')
            return float(t), cause
        e = r['energies']
        idx = np.where(alive)[0]
        dt_all = rem[idx] / (e[idx] + 1e-18)
        j = int(np.argmin(dt_all))
        dt = dt_all[j]
        t += dt
        rem[idx] -= e[idx] * dt
        alive[idx[j]] = False
        n_dead += 1
        if n_dead >= k:
            return float(t), 'threshold'


# ------------------------------------------------------------
# PSO comparator (R2.5): same objective (w.score), same allowed region,
# same feasibility rule, same evaluation budget.
# ------------------------------------------------------------
def pso(N, cfg, n_evals, rng, swarm=40, w_in=0.72, c1=1.49, c2=1.49):
    lo = np.tile([0.0, 0.0, cfg.z_min], N)
    hi = np.tile([cfg.Lx, cfg.Ly, cfg.z_max], N)
    iters = max(1, n_evals // swarm)
    X = np.array([base.uniform_deployment(N, cfg, rng,
                  perturb=rng.uniform(0.3, cfg.seed_perturb_max)).reshape(-1)
                  for _ in range(swarm)])
    V = np.zeros_like(X)

    def fit(x):
        v = w.score(x.reshape(N, 3), cfg)
        return v  # -1 if infeasible
    F = np.array([fit(x) for x in X])
    used = swarm
    P, PF = X.copy(), F.copy()
    g = int(np.argmax(PF))
    G, GF = P[g].copy(), PF[g]
    for _ in range(iters - 1):
        r1, r2 = rng.random(X.shape), rng.random(X.shape)
        V = w_in * V + c1 * r1 * (P - X) + c2 * r2 * (G - X)
        X = np.clip(X + V, lo, hi)
        for i in range(swarm):
            f = fit(X[i])
            used += 1
            if f > PF[i]:
                P[i], PF[i] = X[i].copy(), f
                if f > GF:
                    G, GF = X[i].copy(), f
    return G.reshape(N, 3), GF, used


install_scopes()

OUT = 'results_revision'
os.makedirs(OUT, exist_ok=True)
SEEDS = tuple(range(42, 52))
NS = (22, 26, 30, 34, 40)
OFFS = {'TierSingle': 21, 'TierEqual': 22, 'TierDecay': 23, 'PSO': 24, 'TierExactH': 25, 'TierGreedyH': 26}


def make_cfg(scope='global', **kw):
    cfg = w.make_cfg()
    cfg.collision_scope = scope
    for k, v in kw.items():
        setattr(cfg, k, v)
    return cfg


def rng_for(method, N, seed):
    off = OFFS.get(method) or w.METHOD_OFFSET[method]
    return np.random.default_rng(seed * 1000 + off + N * 100000)


def finish(row, pos, cfg, extra=None):
    if pos is not None:
        lt, cov_ok, conn_ok, d = base.evaluate(pos, cfg, with_dynamic=True)
        if cov_ok and conn_ok:
            row.update(feasible=True, static=d['lifetime_static'],
                       dynamic=d['lifetime_dynamic'], coverage=d['coverage_ratio'])
    return row


def run_one(spec):
    method, N, seed, scope, budget, tag = spec
    cfg = make_cfg(scope)
    plan = w.Plan()
    row = dict(tag=tag, scope=scope, method=method, N=N, seed=seed, budget=budget,
               evals=np.nan, feasible=False, static=np.nan, dynamic=np.nan, coverage=np.nan)
    rng = rng_for(method, N, seed)
    pos = None
    if method == 'TierSingle':
        pos, _, ev = tier_design_alloc(N, cfg, plan, rng, alloc_single)
    elif method == 'TierEqual':
        pos, _, ev = tier_design_alloc(N, cfg, plan, rng, alloc_equal)
    elif method == 'TierDecay':
        pos, _, ev = tier_design_alloc(N, cfg, plan, rng, alloc_decay)
    elif method == 'PSO':
        pos, _, ev = pso(N, cfg, budget, rng)
    else:
        r, p = w.run_method(method, N, cfg, plan, seed, budget)
        row.update({k: r[k] for k in ('evals', 'feasible', 'static', 'dynamic', 'coverage')})
        return row
    row['evals'] = ev
    return finish(row, pos, cfg)


def specs(stage):
    S = []
    if stage == 'abl':
        for scope in ('global', 'local'):
            for N in NS:
                for s in SEEDS:
                    for m in ('TierSingle', 'TierEqual', 'TierDecay'):
                        S.append((m, N, s, scope, 4800, 'abl'))
                    for m in ('RandSearch', 'HC', 'Struct+HC'):
                        S.append((m, N, s, scope, 48, 'b48'))
        for scope in ('global', 'local'):
            for N in (26, 34):
                for s in SEEDS[:5]:
                    for m in ('RandSearch', 'HC', 'Struct+HC'):
                        S.append((m, N, s, scope, 480, 'b480'))
    if stage == 'pso':
        for N in (26, 34):
            for s in SEEDS[:5]:
                S.append(('PSO', N, s, 'global', 4800, 'pso'))
        for N in (26, 34):
            for s in SEEDS[:5]:
                S.append(('PSO', N, s, 'global', 480, 'pso480'))
    return S


def key(r):
    return (r['tag'], r['scope'], r['method'], int(r['N']), int(r['seed']), int(r['budget']))


def stage_runner(stage, maxsec):
    path = f'{OUT}/{stage}.csv'
    done = set()
    if os.path.exists(path):
        with open(path) as fh:
            done = {key(r) for r in csv.DictReader(fh)}
    todo = [s for s in specs(stage) if (s[5], s[3], s[0], s[1], s[2], s[4]) not in done]
    print(f'{stage}: {len(done)} done, {len(todo)} to do')
    t0 = time.time()
    new = not os.path.exists(path)
    n = 0
    with open(path, 'a', newline='') as fh:
        wr = None
        for sp in todo:
            if time.time() - t0 > maxsec:
                break
            row = run_one(sp)
            if wr is None:
                wr = csv.DictWriter(fh, fieldnames=list(row.keys()))
                if new:
                    wr.writeheader()
            wr.writerow(row)
            fh.flush()
            n += 1
    print(f'ran {n} in {time.time() - t0:.0f}s; remaining {len(todo) - n}')




# ============================================================
# Stages (ported from the individual scripts used for the revision)
# ============================================================
def _csv_done(path, keyf):
    if not os.path.exists(path):
        return set()
    with open(path) as fh:
        return {keyf(x) for x in csv.DictReader(fh)}


def _append(path, rows_iter, maxsec, keyf, specs_, runf, fields=None):
    done = _csv_done(path, keyf)
    todo = [s_ for s_ in specs_ if s_[0] not in done]
    new = not os.path.exists(path)
    t0, n, wr = time.time(), 0, None
    with open(path, 'a', newline='') as fh:
        for key_, args in todo:
            if time.time() - t0 > maxsec:
                break
            out = runf(*args)
            if wr is None:
                wr = csv.DictWriter(fh, fieldnames=fields or list(out.keys()))
                if new:
                    wr.writeheader()
            wr.writerow(out); fh.flush(); n += 1
    print(f'ran {n}, remaining {len(todo) - n}')


def stage_exact():
    plan, rows = w.Plan(), []
    for scope in ('global', 'local'):
        cfg = make_cfg(scope)
        for N in (22, 26):
            n0 = w.n_chain_min(cfg, w.link_range(cfg))
            Hs = list(range(n0, min(N, n0 + 5) + 1))
            cache = {}
            for H in Hs:
                g = w.tier_allocate(N, H, cfg); e = alloc_exact(N, H, cfg); cache[H] = e
                vg, ve = w.layered_model(g, N, cfg)[0], w.layered_model(e, N, cfg)[0]
                rows.append(dict(kind='model', scope=scope, N=N, H=H, greedy=vg, exact=ve,
                                 gap_pct=100 * (ve - vg) / ve, greedy_alloc=g, exact_alloc=e))
            for s_ in SEEDS:
                out = {}
                for nm, al in (('greedy', w.tier_allocate), ('exact', lambda N_, H_, c_: cache[H_])):
                    pos, _, _ = tier_design_alloc(N, cfg, plan, rng_for('TierExactH', N, s_), al)
                    out[nm] = finish(dict(feasible=False, dynamic=np.nan, static=np.nan, coverage=np.nan), pos, cfg)['dynamic']
                rows.append(dict(kind='sim', scope=scope, N=N, seed=s_, greedy=out['greedy'], exact=out['exact']))
    d = pd.DataFrame(rows); d.to_csv(f'{OUT}/exact.csv', index=False)
    print(d[d.kind == 'model'][['scope', 'N', 'H', 'greedy', 'exact', 'gap_pct']].round(3).to_string())


LAY = f'{OUT}/cov_layouts.pkl'   # cache of regenerated layouts (not committed; rebuilt by `cov`)


def stage_cov(maxsec):
    path = f'{OUT}/cov.csv'
    L = pickle.load(open(LAY, 'rb')) if os.path.exists(LAY) else {}
    cheap, heavy = ('Uniform', 'Tier', 'TierR', 'TierT'), ('RandSearch', 'HC', 'Struct+HC', 'Tier+HC')
    S = [((sc, m, N, s_), (sc, m, N, s_)) for sc in ('global', 'local') for N in (26, 34)
         for m in cheap + heavy for s_ in SEEDS[:(10 if m in cheap else 5)]]

    def run1(sc, m, N, s_):
        cfg = make_cfg(sc)
        if (sc, m, N, s_) not in L:
            row, pos = w.run_method(m, N, cfg, w.Plan(), s_, 4800)
            L[(sc, m, N, s_)] = pos if row['feasible'] else None
        pos = L[(sc, m, N, s_)]
        out = dict(scope=sc, method=m, N=N, seed=s_, feasible=pos is not None, orig=np.nan, cov90=np.nan,
                   cause90='', cov80=np.nan, cause80='', cov0=np.nan)
        if pos is not None:
            G = base.build_graph_with_sink(pos, cfg)
            out['orig'] = base.lifetime_dynamic(G, pos, cfg)
            out['cov90'], out['cause90'] = lifetime_dynamic_cov(G, pos, cfg, 0.90)
            out['cov80'], out['cause80'] = lifetime_dynamic_cov(G, pos, cfg, 0.80)
            out['cov0'] = base.coverage_ratio(pos, cfg)
        return out
    _append(path, None, maxsec, lambda x: (x['scope'], x['method'], int(x['N']), int(x['seed'])), S, run1)
    pickle.dump(L, open(LAY, 'wb'))


def stage_sensing():
    L = pickle.load(open(LAY, 'rb')); rows = []
    for (sc, m, N, s_), pos in L.items():
        if sc != 'global' or pos is None or m not in ('Uniform', 'Tier', 'Struct+HC', 'TierR'):
            continue
        G = base.build_graph_with_sink(pos, make_cfg('global'))
        for rs in (10.0, 7.0, 5.0):
            c = make_cfg('global'); c.sensing_range = rs
            lt, ca = lifetime_dynamic_cov(G, pos, c, 0.9)
            rows.append(dict(method=m, sensing_range=rs, cov0=base.coverage_ratio(pos, c), life=lt, cause=ca))
    d = pd.DataFrame(rows); d.to_csv(f'{OUT}/sensing.csv', index=False)
    print(d.groupby(['sensing_range', 'method']).agg(cov0=('cov0', 'mean'), life=('life', 'mean')).round(2))


def stage_corr2(maxsec):
    def cfgB(scope):
        c = make_cfg(scope); c.Lx, c.Ly = 90.0, 8.0; c.sink_position = np.array([0.0, 4.0, 1.5]); return c
    cheap, heavy = ('Uniform', 'Tier'), ('Struct+HC', 'Tier+HC')
    S = [((sc, m, N, s_), (sc, m, N, s_)) for sc in ('global', 'local') for N in (16, 20, 24)
         for m in cheap + heavy for s_ in SEEDS[:(10 if m in cheap else 5)]]

    def run1(sc, m, N, s_):
        row, _ = w.run_method(m, N, cfgB(sc), w.Plan(), s_, 4800)
        return dict(corridor='B', scope=sc, method=m, N=N, seed=s_, feasible=row['feasible'],
                    dynamic=row['dynamic'], static=row['static'], tier1=row['tier1'], n_tiers=row['n_tiers'])
    _append(f'{OUT}/corr2.csv', None, maxsec, lambda x: (x['scope'], x['method'], int(x['N']), int(x['seed'])), S, run1)


def stage_loc(maxsec):
    grid = [(4, 1), (4, 2), (4, 2.5), (8, 1), (8, 2.5), (16, 1), (16, 2), (16, 2.5)]
    S = [((float(rho), float(q), m, N, s_), (rho, q, m, N, s_)) for (rho, q) in grid for N in (26, 34)
         for s_ in SEEDS[:5] for m in ('Uniform', 'Tier', 'Struct+HC')]

    def run1(rho, q, m, N, s_):
        cfg = make_cfg('local'); cfg.collision_density_scale = float(rho); cfg.collision_exponent = float(q)
        row, _ = w.run_method(m, N, cfg, w.Plan(), s_, 4800)
        return dict(rho=rho, q=q, method=m, N=N, seed=s_, feasible=row['feasible'], dynamic=row['dynamic'])
    _append(f'{OUT}/loc_grid.csv', None, maxsec,
            lambda x: (float(x['rho']), float(x['q']), x['method'], int(x['N']), int(x['seed'])), S, run1)


def stage_ctrl():
    L = pickle.load(open(LAY, 'rb')); rows = []
    for (src, m, N, s_), pos in L.items():
        if pos is None or m not in ('Uniform', 'Tier', 'Struct+HC', 'Tier+HC', 'TierR'):
            continue
        for sc in ('global', 'global_alive', 'local_frozen', 'local'):
            cfg = make_cfg(sc); G = base.build_graph_with_sink(pos, cfg)
            rows.append(dict(src=src, method=m, N=N, seed=s_, eval_scope=sc, life=base.lifetime_dynamic(G, pos, cfg)))
    d = pd.DataFrame(rows); d.to_csv(f'{OUT}/ctrl.csv', index=False)
    print(d.groupby(['src', 'N', 'method', 'eval_scope']).life.mean().unstack().round(0))


def stage_scope():
    plan, rows = w.Plan(), []
    for scope in ('global', 'local'):
        cfg = make_cfg(scope)
        for N in plan.scope_N:
            for s_ in plan.seeds:
                rng = np.random.default_rng(s_ * 1000 + w.METHOD_OFFSET['Tier'] + N * 100000)
                n0 = w.n_chain_min(cfg, w.link_range(cfg))
                best, bv, bs = None, -1, None
                for H in range(n0, min(N, n0 + plan.tier_chain_extra) + 1):
                    sizes = w.tier_allocate(N, H, cfg)
                    for _ in range(plan.tier_draws):
                        p = w.tier_place(sizes, rng, cfg); v = w.score(p, cfg)
                        if best is None or v > bv:
                            best, bv, bs = p, v, sizes
                _, _, _, dd = base.evaluate(best, cfg, with_dynamic=True)
                obs = w.tier_sizes_from_graph(dd['G'], N)
                rows.append(dict(scope=scope, N=N, seed=s_, dyn=dd['lifetime_dynamic'], H_planned=len(bs),
                                 planned=str(bs), n1_planned=bs[0], observed=str(obs), n1_obs=obs[0], H_obs=len(obs)))
    d = pd.DataFrame(rows); d.to_csv(f'{OUT}/scope_planned_vs_observed.csv', index=False)
    print(d.groupby(['scope', 'N']).agg(dyn=('dyn', 'mean'), n1_planned=('n1_planned', 'mean'), n1_obs=('n1_obs', 'mean')).round(2))


def stage_noise():
    L = pickle.load(open(LAY, 'rb')); cfg = make_cfg('global')
    rng = np.random.default_rng(2024); rows = []
    for N in (26, 34):
        for m in ('Uniform', 'Tier', 'TierR', 'TierT'):
            lays = [L[('global', m, N, s_)] for s_ in SEEDS if L.get(('global', m, N, s_)) is not None]
            for sg in (0.5, 1.0):
                for i, p in enumerate(lays):
                    v = [w.dyn_value(w.perturb(p, sg, rng, cfg), cfg) for _ in range(20)]
                    rows.append(dict(N=N, method=m, sigma=sg, layout=i,
                                     exp=float(np.mean([x if np.isfinite(x) else 0 for x in v])),
                                     feas=float(np.mean(np.isfinite(v)))))
    d = pd.DataFrame(rows); d.to_csv(f'{OUT}/noise_perlayout.csv', index=False)
    b = np.random.default_rng(1)
    def boot(a, u, B=5000):
        x = a[b.integers(0, len(a), (B, len(a)))].mean(1) / u[b.integers(0, len(u), (B, len(u)))].mean(1)
        return np.percentile(x, [2.5, 97.5])
    out = []
    for sg in (0.5, 1.0):
        for m in ('Tier', 'TierR', 'TierT'):
            for N in (26, 34, 'pooled'):
                sel = lambda mm: d[(d.method == mm) & (d.sigma == sg) & ((d.N == N) if N != 'pooled' else True)].exp.values
                a, u = sel(m), sel('Uniform'); lo, hi = boot(a, u)
                out.append(dict(sigma=sg, method=m, N=N, ratio=a.mean() / u.mean(), lo=lo, hi=hi))
    print(pd.DataFrame(out).round(2).to_string(index=False))


def stage_stats():
    from scipy.stats import mannwhitneyu
    rng = np.random.default_rng(7)
    def boot_ratio(a, b, B=10000):
        ia, ib = rng.integers(0, len(a), (B, len(a))), rng.integers(0, len(b), (B, len(b)))
        return np.percentile(a[ia].mean(1) / b[ib].mean(1), [2.5, 5, 95, 97.5])
    def holm(p):
        p = np.array(p); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0
        for k, i in enumerate(o):
            run = max(run, (m - k) * p[i]); adj[i] = min(1, run)
        return adj
    out = []
    for scope in ('global', 'local'):
        d = pd.read_csv(f'{DATA}/runs_{scope}.csv')
        for bl in ('Uniform', 'RandSearch', 'HC', 'Struct+HC', 'GA'):
            ps, rows = [], []
            for N in NS:
                t, b = d[(d.method == 'Tier') & (d.N == N)], d[(d.method == bl) & (d.N == N)]
                tf, bf = t[t.feasible].dynamic.values, b[b.feasible].dynamic.values
                te, be = np.where(t.feasible, t.dynamic, 0.0), np.where(b.feasible, b.dynamic, 0.0)
                lo2, lo1, _, hi2 = boot_ratio(tf, bf)
                p = mannwhitneyu(tf, bf, alternative='greater').pvalue; ps.append(p)
                rows.append(dict(scope=scope, baseline=bl, N=N, ratio=tf.mean() / bf.mean(), ci_lo=lo2, ci_hi=hi2,
                                 lb95_onesided=lo1, exp_ratio_incl_fail=te.mean() / be.mean(), feas_B=b.feasible.mean(),
                                 noninf10=bool(lo1 > 0.90), p_raw=p))
            for r_, a in zip(rows, holm(ps)):
                r_['p_holm'] = a
            out += rows
    o = pd.DataFrame(out); o.to_csv(f'{OUT}/stats.csv', index=False)
    print(o[o.baseline == 'Struct+HC'][['scope', 'N', 'ratio', 'ci_lo', 'ci_hi', 'noninf10']].round(3).to_string(index=False))


def stage_figs():
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    os.makedirs('figures', exist_ok=True); COL = w.METHOD_COLORS
    g = pd.read_csv(f'{DATA}/runs_global.csv'); g = g[g.feasible]
    methods = ['Uniform', 'RandSearch', 'HC', 'Struct+HC', 'Tier', 'TierR', 'TierT', 'Tier+HC', 'GA']
    fig, ax = plt.subplots(1, 2, figsize=(13, 5))
    for m in methods:
        d = g[(g.method == m) & (g.pred > 0)]
        ax[0].scatter(d.pred, d.dynamic, s=28, alpha=.7, color=COL[m], label=m)
    lim = [0, max(g.pred.max(), g.dynamic.max()) * 1.05]; ax[0].plot(lim, lim, 'k--', lw=1)
    ax[0].set_xlabel('Layered-model estimate T(n), Eq. (19) [rounds]')
    ax[0].set_ylabel('Dynamic lifetime measured in the graph simulator [rounds]')
    ax[0].set_title('(a) Graph-simulator lifetime vs layered-model estimate'); ax[0].grid(alpha=.3); ax[0].legend(fontsize=8)
    ax[1].boxplot([(g[(g.method == m) & (g.pred > 0)].dynamic / g[(g.method == m) & (g.pred > 0)].pred).values for m in methods])
    ax[1].set_xticks(range(1, len(methods) + 1)); ax[1].set_xticklabels(methods, rotation=30); ax[1].axhline(1, color='k', lw=1)
    ax[1].set_ylabel('Graph-simulator lifetime / layered-model estimate'); ax[1].grid(alpha=.3, axis='y')
    ax[1].set_title('(b) Model fidelity by method (1.0 = exact), global model')
    fig.tight_layout(); fig.savefig('figures/fig4_model.png', dpi=300, bbox_inches='tight'); plt.close(fig)
    s = pd.read_csv(f'{DATA}/robust_scenarios.csv')
    order = ['R_phase=0', 'R=0.3', 'R=0.8', 'f=300MHz', 'f=600MHz', 'routing=balanced', 'collision LOCAL',
             'collision q=1,k=0.5', 'collision q=2.5,k=2', 'Pt-3dB']
    lab = {k: k for k in order}
    lab['collision LOCAL'] = 'collision LOCAL\n(switched after global\noptimisation)'
    lab['f=600MHz'] = 'f=600MHz\n(no feasible layout,\nall methods)'
    ms = ['Tier', 'TierR', 'TierT']; x = np.arange(len(order)); wd = 0.8 / len(ms)
    fig, ax = plt.subplots(1, 2, figsize=(15, 5.2))
    for i, m in enumerate(ms):
        ys = [np.nanmean(s[(s.scenario == n) & (s.method == m)].gain_vs_uniform.values) if
              s[(s.scenario == n) & (s.method == m)].gain_vs_uniform.notna().any() else 0 for n in order]
        ax[0].bar(x + i * wd, ys, wd, color=COL[m], label=m)
    ax[0].axhline(1, color='k', lw=1); ax[0].set_ylabel('Expected lifetime / Uniform (same scenario)')
    ax[0].set_title('(a) Ratio to Uniform (mean of N=26, 34)')
    for i, m in enumerate(['Uniform'] + ms):
        ax[1].bar(x + i * 0.2, [s[(s.scenario == n) & (s.method == m)].expected.mean() for n in order], 0.2, color=COL[m], label=m)
    ax[1].set_ylabel('Expected absolute lifetime [rounds]'); ax[1].set_title('(b) Absolute expected lifetime (failed layouts count as 0)')
    for a, off in ((ax[0], wd), (ax[1], 0.3)):
        a.set_xticks(x + off); a.set_xticklabels([lab[n] for n in order], rotation=40, ha='right', fontsize=7)
        a.grid(alpha=.3, axis='y'); a.legend(fontsize=8)
    fig.tight_layout(); fig.savefig('figures/fig6_robust_scenarios.png', dpi=300, bbox_inches='tight'); plt.close(fig)
    sp = pd.read_csv(f'{OUT}/scope_planned_vs_observed.csv')
    fig, ax = plt.subplots(1, 3, figsize=(17, 4.8))
    for sc, c in (('global', 'tab:red'), ('local', 'tab:blue')):
        d = sp[sp.scope == sc].groupby('N').dyn.mean(); ax[0].plot(d.index, d.values, 'o-', color=c, label=f'{sc} collision')
        o = sp[sp.scope == sc].groupby('N').n1_obs.agg(['mean', 'std']).fillna(0)
        ax[1].errorbar(o.index, o['mean'], yerr=o['std'], fmt='s-', color=c, capsize=3,
                       label=f'{sc}: observed hop-count tier 1 (mean ± SD over layouts)')
        cfg = make_cfg(sc); n0 = w.n_chain_min(cfg, w.link_range(cfg))
        ax[1].plot(list(o.index), [w.tier_allocate(N, n0, cfg)[0] for N in o.index], 'k' if sc == 'global' else 'gray',
                   ls=':', marker='o', mfc='none', label=f'{sc}: planned n$_1$ at nominal H={n0}')
    ax[0].set_xlabel('N'); ax[0].set_ylabel('Dynamic lifetime of Tier design [rounds]'); ax[0].set_title('(a) Lifetime vs N'); ax[0].legend()
    ax[1].set_xlabel('N'); ax[1].set_ylabel('Nodes in the first tier (linked to sink)'); ax[1].set_title('(b) First-tier population')
    ax[1].set_ylim(0, 11); ax[1].legend(fontsize=6.5, loc='upper left')
    cfgG = make_cfg('global'); n0 = w.n_chain_min(cfgG, w.link_range(cfgG))
    for i, (sc, c) in enumerate((('global', 'tab:red'), ('local', 'tab:blue'))):
        sz = w.tier_allocate(40, n0, make_cfg(sc)); ax[2].bar(np.arange(1, len(sz) + 1) + i * 0.4, sz, 0.4, color=c, label=f'{sc} collision (sum={sum(sz)})')
    ax[2].set_xticks(np.arange(1, n0 + 1)); ax[2].set_xlabel('Hop tier (1 = linked to sink)'); ax[2].set_ylabel('Nodes allocated, N=40')
    ax[2].set_title(f'(c) Planned allocation, all H={n0} tiers'); ax[2].legend()
    for a in ax: a.grid(alpha=.3)
    fig.tight_layout(); fig.savefig('figures/fig9_collision_scope.png', dpi=300, bbox_inches='tight'); plt.close(fig)


if __name__ == '__main__':
    stage = sys.argv[1]
    maxsec = float(sys.argv[2]) if len(sys.argv) > 2 else 250
    if stage in ('abl', 'pso'):
        stage_runner(stage, maxsec)
    elif stage in ('cov', 'corr2', 'loc'):
        {'cov': stage_cov, 'corr2': stage_corr2, 'loc': stage_loc}[stage](maxsec)
    else:
        {'exact': stage_exact, 'sensing': stage_sensing, 'ctrl': stage_ctrl, 'scope': stage_scope,
         'noise': stage_noise, 'stats': stage_stats, 'figs': stage_figs}[stage]()

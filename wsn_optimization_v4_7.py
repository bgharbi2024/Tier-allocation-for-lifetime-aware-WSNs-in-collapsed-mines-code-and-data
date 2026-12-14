
import copy
import os
import numpy as np
import csv
import networkx as nx
from scipy.spatial.distance import cdist
from scipy.stats import mannwhitneyu, ttest_ind, t as t_dist
from pymoo.core.problem import ElementwiseProblem
from pymoo.core.sampling import Sampling
from pymoo.core.callback import Callback
from pymoo.algorithms.soo.nonconvex.ga import GA
from pymoo.operators.sampling.rnd import FloatRandomSampling
from pymoo.operators.crossover.sbx import SBX
from pymoo.operators.mutation.pm import PM
from pymoo.optimize import minimize
from pymoo.termination import get_termination
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa

OUTPUT_DIR = "results_v4_0"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Global convergence history (reset per N)
CONV_HISTORY = {}


# ------------------------------------------------------------
# Configuration
# ------------------------------------------------------------
class Config:
    # Zone
    Lx, Ly, Lz = 120.0, 10.0, 3.0
    z_min, z_max = 0.5, 2.5

    # Radio / path loss
    freq = 433e6
    Pt_dBm = 15.0
    sensitivity_dBm = -105.0
    eps_r_collapsed = 5.61 - 1j * 0.54

    # Reflection
    R_reflection = 0.55
    R_phase = np.pi

    # Energy
    E0 = 5.0
    E_elec = 50e-9
    E_amp = 8e-11
    packet_size = 2000
    death_ratio = 0.25
    alpha_path = 2.5
    E_rx = 50e-9
    E_idle = 1e-9
    collision_factor = 1.0
    collision_exponent = 2.0
    p_round = 1.0

    # Constraints
    k_coverage = 1
    sensing_range = 10.0
    coverage_target = 0.90
    coverage_grid_x = 60
    coverage_grid_y = 9

    sink_position = np.array([0.0, 5.0, 1.5])

    # Lifetime used as objective
    objective_lifetime = 'static'

    # GA
    pop_size = 60
    n_gen = 80
    seed_fraction = 0.5
    seed_perturb_max = 1.5

    # v4.0: budget multiplier for all methods
    budget_factor = 1.0

    # Statistics
    ga_seeds = tuple(range(42, 62))
    n_random_trials = 20
    n_uniform_trials = 20
    baseline_seed_base = 1000

    @property
    def n_runs(self):
        return len(self.ga_seeds)

    @property
    def effective_n_gen(self):
        return int(round(self.n_gen * self.budget_factor))

    @property
    def total_evaluations(self):
        return self.pop_size * self.effective_n_gen


def _cfg(cfg):
    return Config() if cfg is None else cfg


# ------------------------------------------------------------
# Path loss
# ------------------------------------------------------------
def complex_gamma(eps_r, freq):
    omega = 2 * np.pi * freq
    eps0 = 8.854e-12
    mu = 4e-7 * np.pi
    tan_d = abs(eps_r.imag) / eps_r.real
    k = omega * np.sqrt(mu * eps0 * eps_r.real / 2)
    root = np.sqrt(1 + tan_d ** 2)
    return k * np.sqrt(root - 1) + 1j * k * np.sqrt(root + 1)


def path_loss_3path_vec(p1, p2, cfg):
    d_min = 0.5
    p1 = np.asarray(p1, float)
    p2 = np.asarray(p2, float)
    diff = p1 - p2
    d_h = np.maximum(np.linalg.norm(diff[..., :2], axis=-1), d_min)
    d_dir = np.maximum(np.linalg.norm(diff, axis=-1), d_min)

    gamma = complex_gamma(cfg.eps_r_collapsed, cfg.freq)
    lam = 2 * np.pi / np.imag(gamma)

    z_t, z_r, h = p1[..., 2], p2[..., 2], cfg.Lz
    r_roof = np.sqrt(d_h ** 2 + (2 * h - z_t - z_r) ** 2)
    r_floor = np.sqrt(d_h ** 2 + (z_t + z_r) ** 2)

    R = cfg.R_reflection * np.exp(1j * cfg.R_phase)
    total = (np.exp(-gamma * d_dir) / d_dir
             + R * np.exp(-gamma * r_roof) / r_roof
             + R * np.exp(-gamma * r_floor) / r_floor)
    pr = np.abs(lam / (4 * np.pi) * total) ** 2
    return np.where(pr <= 1e-20, 180.0, -10 * np.log10(np.maximum(pr, 1e-20)))


def path_loss_3path(p1, p2, cfg=None):
    return float(path_loss_3path_vec(p1, p2, _cfg(cfg)))


# ------------------------------------------------------------
# Coverage
# ------------------------------------------------------------
_GRID_CACHE = {}


def _coverage_points(cfg, n_x, n_y):
    key = (cfg.Lx, cfg.Ly, n_x, n_y)
    if key not in _GRID_CACHE:
        xs = np.linspace(2, cfg.Lx - 2, n_x)
        ys = np.linspace(1.0, cfg.Ly - 1.0, n_y)
        _GRID_CACHE[key] = np.array([[x, y, 1.5] for x in xs for y in ys])
    return _GRID_CACHE[key]


def coverage_ratio(positions, cfg, n_x=None, n_y=None):
    pts = _coverage_points(cfg, n_x or cfg.coverage_grid_x,
                           n_y or cfg.coverage_grid_y)
    d = cdist(pts, positions)
    return float(np.mean(np.sum(d <= cfg.sensing_range, axis=1) >= cfg.k_coverage))


# ------------------------------------------------------------
# Graph and routing
# ------------------------------------------------------------
def build_graph_with_sink(positions, cfg=None):
    cfg = _cfg(cfg)
    N = len(positions)
    P = np.vstack([positions, cfg.sink_position])
    pl = path_loss_3path_vec(P[:, None, :], P[None, :, :], cfg)
    link = (cfg.Pt_dBm - pl) >= cfg.sensitivity_dBm
    dist = np.linalg.norm(P[:, None, :] - P[None, :, :], axis=-1)

    G = nx.Graph()
    G.add_nodes_from(range(N + 1))
    iu, ju = np.triu_indices(N + 1, k=1)
    mask = link[iu, ju]
    short = 0
    for i, j in zip(iu[mask], ju[mask]):
        G.add_edge(int(i), int(j), distance=float(dist[i, j]))
        if dist[i, j] < 0.5:
            short += 1
    G.graph['short_links'] = short
    return G


def _hop_dominant_weight(u, v, data):
    return 1e6 + data['distance']


def _route_energy(G, alive, positions, cfg):
    N = len(positions)
    nodes = [i for i in range(N) if alive[i]]
    H = G.subgraph(nodes + [N])
    if len(nx.node_connected_component(H, N)) != len(nodes) + 1:
        return None

    sink_paths = nx.single_source_dijkstra_path(H, N, weight=_hop_dominant_weight)
    paths = {i: sink_paths[i][::-1] for i in nodes}

    forward_load = np.zeros(N)
    for i in nodes:
        for node in paths[i][1:-1]:
            forward_load[node] += 1

    E_tx = np.zeros(N)
    E_rx = np.zeros(N)
    for i in nodes:
        nxt = paths[i][1]
        tgt = cfg.sink_position if nxt == N else positions[nxt]
        d_next = np.linalg.norm(positions[i] - tgt)
        n_tx = 1 + forward_load[i]
        E_tx[i] = n_tx * cfg.packet_size * (cfg.E_elec + cfg.E_amp * d_next ** cfg.alpha_path)
        E_rx[i] = forward_load[i] * cfg.packet_size * cfg.E_rx

    E_idle = cfg.E_idle * cfg.packet_size * 0.1
    E_coll = cfg.collision_factor * (N ** cfg.collision_exponent) * 1e-6
    energies = cfg.p_round * (E_tx + E_rx) + E_idle + E_coll
    return {'paths': paths, 'forward_load': forward_load,
            'E_tx': E_tx, 'E_rx': E_rx, 'E_idle': E_idle,
            'E_coll': E_coll, 'energies': energies}


def lifetime_dynamic(G, positions, cfg):
    N = len(positions)
    k = max(1, int(np.ceil(cfg.death_ratio * N)))
    alive = np.ones(N, dtype=bool)
    rem = np.full(N, cfg.E0)
    t, n_dead = 0.0, 0
    while True:
        r = _route_energy(G, alive, positions, cfg)
        if r is None:
            return float(t)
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
            return float(t)


# ------------------------------------------------------------
# Network analysis
# ------------------------------------------------------------
def analyze_network(positions, cfg=None, need_diameter=False,
                    grid_x=None, grid_y=None, with_dynamic=False):
    cfg = _cfg(cfg)
    positions = np.asarray(positions, float)
    N = len(positions)

    cov = coverage_ratio(positions, cfg, grid_x, grid_y)
    G = build_graph_with_sink(positions, cfg)
    comp = nx.node_connected_component(G, N)
    n_unreach = (N + 1) - len(comp)

    res = {
        'N': N, 'coverage_ratio': cov,
        'cov_ok': cov >= cfg.coverage_target,
        'n_unreachable': n_unreach,
        'conn_ok': n_unreach == 0,
        'cov_violation': cfg.coverage_target - cov,
        'conn_violation': n_unreach / N,
        'lifetime': 0.0, 'G': G,
        'short_links': G.graph['short_links'],
        'positions': positions,
    }
    if n_unreach > 0:
        return res

    r = _route_energy(G, np.ones(N, dtype=bool), positions, cfg)
    paths, forward_load, energies = r['paths'], r['forward_load'], r['energies']

    rounds = cfg.E0 / (energies + 1e-18)
    k = max(1, int(np.ceil(cfg.death_ratio * N)))
    lifetime_static = float(np.sort(rounds)[k - 1])

    dead = set(np.argsort(rounds)[:k].tolist())
    n_orphaned = sum(1 for i in range(N)
                     if i not in dead and any(n in dead for n in paths[i][1:-1]))

    hops = [len(paths[i]) - 1 for i in range(N)]
    d_hops = [d['distance'] for u, v, d in G.edges(data=True) if u < N and v < N]

    res.update({
        'lifetime': lifetime_static,
        'lifetime_static': lifetime_static,
        'n_orphaned_at_lifetime': n_orphaned,
        'paths': paths, 'forward_load': forward_load,
        'E_tx': r['E_tx'], 'E_rx': r['E_rx'],
        'E_idle': r['E_idle'], 'E_coll': r['E_coll'],
        'energies': energies,
        'energies_mean': float(np.mean(energies)),
        'avg_hops_to_sink': float(np.mean(hops)),
        'max_load': float(forward_load.max()),
        'mean_load': float(forward_load.mean()),
        'd_hop_mean': float(np.mean(d_hops)) if d_hops else cfg.sensing_range,
    })

    if with_dynamic or cfg.objective_lifetime == 'dynamic':
        dyn = lifetime_dynamic(G, positions, cfg)
        res['lifetime_dynamic'] = dyn
        if cfg.objective_lifetime == 'dynamic':
            res['lifetime'] = dyn

    if need_diameter:
        res['diameter'] = nx.diameter(G)
    return res


def evaluate(positions, cfg=None, strict=False, coverage_grid_x=None,
             coverage_grid_y=None, need_diameter=False, with_dynamic=False):
    cfg = _cfg(cfg)
    if len(positions) < 2:
        return 0.0, False, False, {}
    a = analyze_network(positions, cfg, need_diameter, coverage_grid_x,
                        coverage_grid_y, with_dynamic)
    feasible = a['cov_ok'] and a['conn_ok']
    return (a['lifetime'] if feasible else 0.0), a['cov_ok'], a['conn_ok'], a


# ------------------------------------------------------------
# Fixed-N problem + sampling + tracker
# ------------------------------------------------------------
class WSNFixedN(ElementwiseProblem):
    def __init__(self, N, cfg=None, coverage_grid_x=None, coverage_grid_y=None):
        cfg = _cfg(cfg)
        self.N = N
        self.cfg = cfg
        self.coverage_grid_x = coverage_grid_x
        self.coverage_grid_y = coverage_grid_y
        xl = np.tile([0.0, 0.0, cfg.z_min], N)
        xu = np.tile([cfg.Lx, cfg.Ly, cfg.z_max], N)
        super().__init__(n_var=N * 3, n_obj=1, n_ieq_constr=2, xl=xl, xu=xu)

    def _decode(self, x):
        return np.asarray(x).reshape(self.N, 3)

    def _evaluate(self, x, out, *args, **kwargs):
        a = analyze_network(self._decode(x), self.cfg,
                            grid_x=self.coverage_grid_x,
                            grid_y=self.coverage_grid_y)
        feasible = a['cov_ok'] and a['conn_ok']
        out["F"] = [-(a['lifetime'] if feasible else 0.0)]
        out["G"] = [a['cov_violation'], a['conn_violation']]


class SeededSampling(Sampling):
    def __init__(self, cfg, seed=None):
        super().__init__()
        self.cfg = cfg
        self.seed = seed

    def _do(self, problem, n_samples, **kwargs):
        cfg, N = self.cfg, problem.N
        X = np.random.uniform(problem.xl, problem.xu, size=(n_samples, problem.n_var))
        n_seed = int(round(cfg.seed_fraction * n_samples))
        rng = (np.random.default_rng(self.seed) if self.seed is not None
               else np.random.default_rng(np.random.randint(0, 2 ** 31 - 1)))
        for k in range(n_seed):
            pos = uniform_deployment(N, cfg, rng,
                                     perturb=rng.uniform(0.3, cfg.seed_perturb_max))
            X[k] = np.clip(pos.reshape(-1), problem.xl, problem.xu)
        return X


class ConvergenceTracker(Callback):
    """Records best-so-far objective value per generation."""
    def __init__(self):
        super().__init__()
        self.history = []

    def notify(self, algorithm):
        F = algorithm.pop.get("F")
        if F is not None and len(F) > 0:
            self.history.append(float(np.min(F)))
        else:
            self.history.append(np.nan)


# ------------------------------------------------------------
# Stats helpers
# ------------------------------------------------------------
def finite(x):
    a = np.asarray(x, float)
    return a[np.isfinite(a)]


def summarize(values):
    f = finite(values)
    if len(f) == 0:
        return float('nan'), float('nan'), 0
    std = float(np.std(f, ddof=1)) if len(f) > 1 else 0.0
    return float(np.mean(f)), std, len(f)


def mean_max(values):
    f = finite(values)
    return (float(np.mean(f)), float(np.max(f))) if len(f) else (np.nan, np.nan)


def feasibility_rate(values):
    a = np.asarray(values, float)
    return float(np.mean(np.isfinite(a))) if len(a) else 0.0


# ------------------------------------------------------------
# Optimization
# ------------------------------------------------------------
def optimize_for_N(N, cfg=None, seeds=None,
                   coverage_grid_x=None, coverage_grid_y=None):
    cfg = _cfg(cfg)
    if seeds is None:
        seeds = cfg.ga_seeds

    lifetimes, positions_list = [], []
    aux = {'dynamic': [], 'orphans': [], 'objective': []}
    best_pos, best_lt, best_diag = None, -np.inf, {}

    n_gen_eff = cfg.effective_n_gen

    def _fail():
        lifetimes.append(np.nan)
        positions_list.append(None)
        aux['dynamic'].append(np.nan)
        aux['orphans'].append(np.nan)
        aux['objective'].append(np.nan)

    for seed in seeds:
        problem = WSNFixedN(N, cfg, coverage_grid_x, coverage_grid_y)
        algorithm = GA(
            pop_size=cfg.pop_size,
            sampling=(SeededSampling(cfg, seed) if cfg.seed_fraction > 0
                      else FloatRandomSampling()),
            crossover=SBX(prob=0.9, eta=15),
            mutation=PM(eta=20),
            eliminate_duplicates=True,
        )
        tracker = ConvergenceTracker()
        res = minimize(problem, algorithm,
                       get_termination("n_gen", n_gen_eff),
                       seed=seed, verbose=False, callback=tracker)

        # Store tracker history per (N, seed)
        CONV_HISTORY.setdefault(N, []).append(tracker.history)

        if res.X is None or res.F is None or len(res.F) == 0:
            _fail()
            continue

        pos_i = problem._decode(np.asarray(res.X).reshape(-1))
        lt, cov_ok, conn_ok, diag = evaluate(
            pos_i, cfg, coverage_grid_x=coverage_grid_x,
            coverage_grid_y=coverage_grid_y,
            need_diameter=True, with_dynamic=True)

        if not (cov_ok and conn_ok):
            _fail()
            continue

        lifetimes.append(diag['lifetime_static'])
        aux['objective'].append(lt)
        positions_list.append(pos_i)
        aux['dynamic'].append(diag['lifetime_dynamic'])
        aux['orphans'].append(diag['n_orphaned_at_lifetime'])
        if lt > best_lt:
            best_lt, best_pos, best_diag = lt, pos_i, diag

    mean, std, _ = summarize(lifetimes)
    return mean, std, best_pos, lifetimes, best_diag, positions_list, aux


def seeding_ablation(N, cfg=None, n_seeds=5):
    cfg = _cfg(cfg)
    seeds = cfg.ga_seeds[:n_seeds]
    print("\n" + "=" * 70 + f"\nSEEDING ABLATION (N={N}, {len(seeds)} seeds)\n" + "=" * 70)
    out = {}
    for frac in (0.0, cfg.seed_fraction):
        c = copy.deepcopy(cfg)
        c.seed_fraction = frac
        _, _, _, lts, _, _, aux_ = optimize_for_N(N, c, seeds=seeds)
        m, s, _ = summarize(aux_['objective'])
        out[frac] = (m, s, feasibility_rate(lts))
        print(f"  seed_fraction={frac:.2f}: {m:9.1f} +- {s:.1f}  "
              f"(feasible {out[frac][2]:.0%})")
    return out


# ------------------------------------------------------------
# Equal-budget baselines
# ------------------------------------------------------------
def equal_budget_search(N, cfg=None, seeds=None):
    """Best-of-n random search, n = pop_size * effective_n_gen."""
    cfg = _cfg(cfg)
    seeds = cfg.ga_seeds if seeds is None else seeds
    n_evals = cfg.total_evaluations
    stat, dyn = [], []
    for seed in seeds:
        rng = np.random.default_rng(seed + 10_000)
        best, best_obj = None, -np.inf
        for _ in range(n_evals):
            pos = uniform_deployment(N, cfg, rng,
                                     perturb=rng.uniform(0.3, cfg.seed_perturb_max))
            a = analyze_network(pos, cfg)
            if a['cov_ok'] and a['conn_ok'] and a['lifetime'] > best_obj:
                best_obj, best = a['lifetime'], pos
        if best is None:
            stat.append(np.nan)
            dyn.append(np.nan)
            continue
        d = analyze_network(best, cfg, with_dynamic=True)
        stat.append(d['lifetime_static'])
        dyn.append(d['lifetime_dynamic'])
    return stat, dyn


def local_search(N, cfg=None, seeds=None, n_evals=None):
    """(1+1) hill-climber, n_evals = pop_size * effective_n_gen."""
    cfg = _cfg(cfg)
    seeds = cfg.ga_seeds if seeds is None else seeds
    n_evals = n_evals or cfg.total_evaluations

    def score(p):
        a = analyze_network(p, cfg)
        return a['lifetime'] if (a['cov_ok'] and a['conn_ok']) else -1.0

    stat, dyn = [], []
    for seed in seeds:
        rng = np.random.default_rng(seed + 20_000)
        pos = uniform_deployment(N, cfg, rng,
                                 perturb=rng.uniform(0.3, cfg.seed_perturb_max))
        cur = score(pos)
        for _ in range(n_evals - 1):
            q = pos.copy()
            idx = rng.choice(N, size=int(rng.integers(1, 4)), replace=False)
            q[idx] += rng.normal(0, rng.choice([0.5, 2.0, 5.0]), size=(len(idx), 3))
            q[:, 0] = np.clip(q[:, 0], 0, cfg.Lx)
            q[:, 1] = np.clip(q[:, 1], 0, cfg.Ly)
            q[:, 2] = np.clip(q[:, 2], cfg.z_min, cfg.z_max)
            v = score(q)
            if v >= cur:
                pos, cur = q, v
        if cur < 0:
            stat.append(np.nan)
            dyn.append(np.nan)
            continue
        d = analyze_network(pos, cfg, with_dynamic=True)
        stat.append(d['lifetime_static'])
        dyn.append(d['lifetime_dynamic'])
    return stat, dyn


def hybrid_ga_hc(N, cfg=None, seeds=None):
    """Hybrid: run HC first, then seed GA with its result (split budget)."""
    cfg = _cfg(cfg)
    seeds = cfg.ga_seeds if seeds is None else seeds
    hc_budget = cfg.total_evaluations // 2

    # Run HC
    hc_stat, hc_dyn = local_search(N, cfg, seeds=seeds, n_evals=hc_budget)

    # Then GA with the remaining budget
    cfg_ga = copy.deepcopy(cfg)
    cfg_ga.budget_factor = cfg.budget_factor / 2
    ga_stat, ga_dyn = [], []
    for seed in seeds:
        problem = WSNFixedN(N, cfg_ga)
        algorithm = GA(
            pop_size=cfg_ga.pop_size,
            sampling=SeededSampling(cfg_ga),
            crossover=SBX(prob=0.9, eta=15),
            mutation=PM(eta=20),
            eliminate_duplicates=True,
        )
        res = minimize(problem, algorithm,
                       get_termination("n_gen", cfg_ga.effective_n_gen),
                       seed=seed, verbose=False)
        if res.X is None or res.F is None or len(res.F) == 0:
            ga_stat.append(np.nan)
            ga_dyn.append(np.nan)
            continue
        pos = problem._decode(np.asarray(res.X).reshape(-1))
        a = analyze_network(pos, cfg, with_dynamic=True)
        if not (a['cov_ok'] and a['conn_ok']):
            ga_stat.append(np.nan)
            ga_dyn.append(np.nan)
            continue
        ga_stat.append(a['lifetime_static'])
        ga_dyn.append(a['lifetime_dynamic'])

    best_stat = [np.nanmax([hc_stat[i], ga_stat[i]]) for i in range(len(seeds))]
    best_dyn = [np.nanmax([hc_dyn[i], ga_dyn[i]]) for i in range(len(seeds))]
    return best_stat, best_dyn


# ------------------------------------------------------------
# Baselines
# ------------------------------------------------------------
def random_deployment(N, cfg=None, rng=None):
    cfg = _cfg(cfg)
    rng = rng or np.random.default_rng()
    return np.column_stack([
        rng.uniform(0, cfg.Lx, N),
        rng.uniform(0, cfg.Ly, N),
        rng.uniform(cfg.z_min, cfg.z_max, N),
    ])


def uniform_deployment(N, cfg=None, rng=None, perturb=0.3):
    cfg = _cfg(cfg)
    rng = rng or np.random.default_rng()
    xs = np.linspace(cfg.Lx / (N + 1), cfg.Lx * N / (N + 1), N)
    xs = np.clip(xs + rng.uniform(-perturb, perturb, N), 0, cfg.Lx)
    ys = rng.uniform(2, cfg.Ly - 2, N)
    zs = rng.uniform(cfg.z_min, cfg.z_max, N)
    return np.column_stack([xs, ys, zs])


def _grid_positions(N, n_cols, cfg):
    n_rows = int(np.ceil(N / n_cols))
    xs = np.linspace(cfg.Lx / (2 * n_cols), cfg.Lx - cfg.Lx / (2 * n_cols), n_cols)
    xs[0] = min(xs[0], 8.0)
    ys = np.linspace(cfg.Ly / (2 * n_rows), cfg.Ly - cfg.Ly / (2 * n_rows), n_rows)
    pts = [[xs[i], ys[j], 1.5] for i in range(n_cols) for j in range(n_rows)]
    return np.array(pts[:N])


def grid_deployment(N, cfg=None):
    cfg = _cfg(cfg)
    best_positions, best_lifetime = None, -np.inf
    for n_cols in range(2, min(N, 10) + 1):
        positions = _grid_positions(N, n_cols, cfg)
        lt, cov_ok, conn_ok, _ = evaluate(positions, cfg)
        if cov_ok and conn_ok and lt > best_lifetime:
            best_lifetime, best_positions = lt, positions
    return best_positions


def baseline_lifetime(N, cfg=None, deployment_type='random', n_trials=20,
                      seed_base=None, coverage_grid_x=None, coverage_grid_y=None):
    cfg = _cfg(cfg)
    if seed_base is None:
        seed_base = cfg.baseline_seed_base

    def _one(pos):
        if pos is None:
            return np.nan, np.nan, np.nan
        lt, cov_ok, conn_ok, d = evaluate(
            pos, cfg, coverage_grid_x=coverage_grid_x,
            coverage_grid_y=coverage_grid_y, with_dynamic=True)
        if not (cov_ok and conn_ok):
            return np.nan, np.nan, np.nan
        return d['lifetime_static'], d['lifetime_dynamic'], d['n_orphaned_at_lifetime']

    if deployment_type == 'grid':
        lt, dyn, orph = _one(grid_deployment(N, cfg))
        return lt, 0.0, [lt], {'dynamic': [dyn], 'orphans': [orph]}

    lts, dyns, orphs = [], [], []
    for trial in range(n_trials):
        rng = np.random.default_rng(seed_base + N * 100 + trial)
        if deployment_type == 'random':
            pos = random_deployment(N, cfg, rng)
        elif deployment_type == 'uniform':
            pos = uniform_deployment(N, cfg, rng)
        else:
            raise ValueError(f"Unknown: {deployment_type}")
        lt, dyn, orph = _one(pos)
        lts.append(lt)
        dyns.append(dyn)
        orphs.append(orph)

    mean, std, _ = summarize(lts)
    return mean, std, lts, {'dynamic': dyns, 'orphans': orphs}


# ------------------------------------------------------------
# Structure quantification
# ------------------------------------------------------------
def quantify_structure(positions, cfg=None, central_fraction=0.5):
    cfg = _cfg(cfg)
    N = len(positions)
    half_width = cfg.Lx * central_fraction / 2
    central = np.sum(np.abs(positions[:, 0] - cfg.Lx / 2) < half_width)
    G = build_graph_with_sink(positions, cfg)
    return {
        'N': N,
        'central_fraction': central / N,
        'peripheral_fraction': (N - central) / N,
        'x_std': float(np.std(positions[:, 0])),
        'y_std': float(np.std(positions[:, 1])),
        'z_std': float(np.std(positions[:, 2])),
        'avg_degree': 2 * G.number_of_edges() / (N + 1),
        'sink_degree': G.degree(N),
    }


# ------------------------------------------------------------
# Statistical tests
# ------------------------------------------------------------
def statistical_tests(x_runs, y_runs):
    x, y = finite(x_runs), finite(y_runs)
    if len(x) < 5 or len(y) < 5:
        return None
    try:
        return float(mannwhitneyu(x, y, alternative='greater')[1])
    except Exception as e:
        print(f"    Warning: Mann-Whitney failed: {e}")
        return None


def holm_correction(pvals):
    items = sorted(((k, p) for k, p in pvals.items() if p is not None),
                   key=lambda kv: kv[1])
    m = len(items)
    adj, running = {}, 0.0
    for rank, (k, p) in enumerate(items):
        running = max(running, min(1.0, (m - rank) * p))
        adj[k] = running
    return {k: adj.get(k) for k in pvals}


def descriptive_stats(x):
    x = finite(x)
    if len(x) == 0:
        nan = float('nan')
        return dict(mean=nan, std=nan, median=nan, iqr=nan,
                    ci95_lo=nan, ci95_hi=nan, n=0)
    mean = float(np.mean(x))
    std = float(np.std(x, ddof=1)) if len(x) > 1 else 0.0
    q1, q3 = np.percentile(x, [25, 75])
    if len(x) > 1:
        se = std / np.sqrt(len(x))
        tc = t_dist.ppf(0.975, df=len(x) - 1)
        lo, hi = mean - tc * se, mean + tc * se
    else:
        lo = hi = mean
    return dict(mean=mean, std=std, median=float(np.median(x)),
                iqr=float(q3 - q1), ci95_lo=lo, ci95_hi=hi, n=len(x))


def tost_equivalence(x, y, margin=0.05):
    x, y = finite(x), finite(y)
    if len(x) < 2 or len(y) < 2:
        raise ValueError("TOST needs >= 2 feasible runs in each group")
    delta = margin * max(np.mean(x), np.mean(y))
    _, p1 = ttest_ind(x, y - delta, alternative='greater', equal_var=False)
    _, p2 = ttest_ind(x, y + delta, alternative='less', equal_var=False)
    return float(max(p1, p2))


def sig_stars(p):
    if p is None:
        return "-"
    return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "ns"


# ------------------------------------------------------------
# Energy breakdown
# ------------------------------------------------------------
def energy_breakdown(positions, cfg=None):
    cfg = _cfg(cfg)
    a = analyze_network(positions, cfg)
    if not a['conn_ok']:
        return None
    E_tx, E_rx = float(np.mean(a['E_tx'])), float(np.mean(a['E_rx']))
    E_coll, E_idle = float(a['E_coll']), float(a['E_idle'])
    total = E_tx + E_rx + E_idle + E_coll
    return {'E_tx': E_tx, 'E_rx': E_rx, 'E_idle': E_idle, 'E_coll': E_coll,
            'E_total': total,
            'coll_fraction': E_coll / total if total > 0 else 0}


# ============================================================
# FIGURES
# ============================================================
def _save(name, save):
    if save:
        plt.savefig(f"{OUTPUT_DIR}/{name}.png", dpi=300, bbox_inches='tight')
        plt.savefig(f"{OUTPUT_DIR}/{name}.pdf", bbox_inches='tight')


def plot_convergence(conv_history, N_list, save=True):
    if not conv_history:
        print("  (no convergence data to plot)")
        return
    Ns_with = sorted([N for N in N_list if N in conv_history])
    if not Ns_with:
        return
    fig, axes = plt.subplots(1, len(Ns_with), figsize=(5 * len(Ns_with), 4))
    axes = np.atleast_1d(axes)
    for ax, N in zip(axes, Ns_with):
        hist_list = conv_history[N]
        for h in hist_list:
            if len(h) > 0:
                ax.plot(-np.array(h), alpha=0.35, linewidth=1, color='tab:blue')
        arrs = [np.array(h) for h in hist_list if len(h) > 0]
        if arrs:
            min_len = min(len(a) for a in arrs)
            mean_hist = np.mean([a[:min_len] for a in arrs], axis=0)
            ax.plot(-mean_hist, 'k-', linewidth=2, label='Mean')
        ax.set_xlabel('Generation')
        ax.set_ylabel('Best objective (dynamic lifetime)')
        ax.set_title(f'N = {N}')
        ax.grid(True, alpha=0.3)
        ax.legend()
    plt.tight_layout()
    _save("fig13_convergence", save)
    plt.show()


def plot_lifetime_vs_N(results_ga, results_random, results_uniform,
                       results_grid, cfg=None, save=True):
    cfg = _cfg(cfg)
    Ns = sorted(results_ga)
    has = lambda d: np.any(np.isfinite([d[n][0] for n in Ns]))
    plt.figure(figsize=(11, 5))
    plt.errorbar(Ns, [results_ga[n][0] for n in Ns],
                 yerr=[results_ga[n][1] for n in Ns], fmt='o-', color='tab:blue',
                 linewidth=2, markersize=8, capsize=4,
                 label=f'GA ({cfg.n_runs} runs, feasible only)')
    if has(results_random):
        plt.errorbar(Ns, [results_random[n][0] for n in Ns],
                     yerr=[results_random[n][1] for n in Ns], fmt='s--', color='gray',
                     capsize=4, alpha=0.8, label=f'Random ({cfg.n_random_trials})')
    plt.errorbar(Ns, [results_uniform[n][0] for n in Ns],
                 yerr=[results_uniform[n][1] for n in Ns], fmt='^--',
                 color='tab:green', capsize=4, alpha=0.8,
                 label=f'Uniform ({cfg.n_uniform_trials}, feasible only)')
    if has(results_grid):
        plt.plot(Ns, [results_grid[n][0] for n in Ns], 'd--', color='tab:purple',
                 linewidth=2, markersize=8, label='Grid (deterministic)')
    plt.xlabel("Number of nodes (N)", fontsize=12)
    plt.ylabel("Static lifetime (rounds)", fontsize=12)
    plt.title(f"Static lifetime vs N - v4.0 (budget x{cfg.budget_factor})", fontsize=13)
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    _save("fig1_lifetime_vs_N", save)
    plt.show()


def plot_feasibility(feas, save=True):
    Ns = sorted(feas)
    methods = ['ga', 'random', 'uniform', 'grid']
    labels = ['GA', 'Random', 'Uniform', 'Grid']
    colors = ['tab:blue', 'gray', 'tab:green', 'tab:purple']
    plt.figure(figsize=(10, 5))
    width, x = 0.2, np.arange(len(Ns))
    for i, (m, lbl, c) in enumerate(zip(methods, labels, colors)):
        plt.bar(x + i * width, [feas[n][m] * 100 for n in Ns], width,
                label=lbl, color=c, alpha=0.8)
    plt.xticks(x + 1.5 * width, Ns)
    plt.xlabel("Number of nodes N", fontsize=12)
    plt.ylabel("Feasibility rate (%)", fontsize=12)
    plt.title("Feasibility rate by method and N", fontsize=13)
    plt.ylim(0, 118)
    plt.legend(ncol=4, loc='upper center')
    plt.grid(True, alpha=0.3, axis='y')
    plt.tight_layout()
    _save("fig2_feasibility", save)
    plt.show()


def plot_energy_breakdown(positions_dict, cfg=None, save=True):
    cfg = _cfg(cfg)
    Ns = sorted(positions_dict)
    keys = ['E_tx', 'E_rx', 'E_coll', 'E_total']
    vals = {k: [] for k in keys}
    for N in Ns:
        pos = positions_dict[N]
        eb = energy_breakdown(pos, cfg) if pos is not None else None
        for k in keys:
            vals[k].append(eb[k] * 1e6 if eb else np.nan)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    ax = axes[0]
    ax.plot(Ns, vals['E_tx'], 'o-', color='tab:blue', label=r'$E_{tx}$', linewidth=2)
    ax.plot(Ns, vals['E_rx'], 's-', color='tab:orange', label=r'$E_{rx}$', linewidth=2)
    ax.plot(Ns, vals['E_coll'], '^-', color='tab:green', label=r'$E_{coll}$', linewidth=2)
    ax.plot(Ns, vals['E_total'], 'd-', color='tab:red', label=r'$E_{total}$', linewidth=2.5)
    ax.set_xlabel('Number of nodes $N$', fontsize=12)
    ax.set_ylabel(r'Energy per round ($\mu$J)', fontsize=12)
    ax.set_title('(a) Energy components vs $N$', fontsize=13)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=10)

    ax = axes[1]
    coll = [c / t * 100 if np.isfinite(t) and t > 0 else np.nan
            for c, t in zip(vals['E_coll'], vals['E_total'])]
    ax.plot(Ns, coll, 'o-', color='tab:red', linewidth=2.5, markersize=8)
    ax.axhline(50, color='gray', linestyle='--', alpha=0.5)
    ax.set_xlabel('Number of nodes $N$', fontsize=12)
    ax.set_ylabel('Collision fraction (%)', fontsize=12)
    ax.set_title('(b) Collision energy fraction', fontsize=13)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    _save("fig3_energy", save)
    plt.show()


def plot_orphan_analysis(orph_ga, orph_uni, save=True):
    Ns = sorted(orph_ga)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    ax = axes[0]
    ax.plot(Ns, [orph_ga[n][0] / n * 100 for n in Ns], 'o-', color='tab:blue',
            linewidth=2.5, markersize=8, label='GA')
    ax.plot(Ns, [orph_uni[n][0] / n * 100 for n in Ns], '^--', color='tab:green',
            linewidth=2, markersize=8, label='Uniform')
    ax.set_xlabel('Number of nodes $N$')
    ax.set_ylabel('Mean orphaned survivors (% of N)')
    ax.set_title('(a) Survivors routed through a dead relay')
    ax.set_ylim(0, 100)
    ax.grid(True, alpha=0.3)
    ax.legend()

    ax = axes[1]
    x, w = np.arange(len(Ns)), 0.38
    ax.bar(x - w / 2, [orph_ga[n][1] for n in Ns], w, color='tab:blue', alpha=0.8, label='GA')
    ax.bar(x + w / 2, [orph_uni[n][1] for n in Ns], w, color='tab:green', alpha=0.8, label='Uniform')
    ax.set_xticks(x)
    ax.set_xticklabels(Ns)
    ax.set_xlabel('Number of nodes $N$')
    ax.set_ylabel('Max orphaned survivors (count)')
    ax.set_title('(b) Worst case over feasible runs')
    ax.grid(True, alpha=0.3, axis='y')
    ax.legend()
    plt.tight_layout()
    _save("fig4_orphans", save)
    plt.show()


def plot_static_vs_dynamic(ga_static, ga_dyn, uni_static, uni_dyn, save=True):
    Ns = sorted(ga_static)
    plt.figure(figsize=(11, 5))
    plt.errorbar(Ns, [ga_static[n][0] for n in Ns], yerr=[ga_static[n][1] for n in Ns],
                 fmt='o-', color='tab:blue', capsize=4, label='GA - static')
    plt.errorbar(Ns, [ga_dyn[n][0] for n in Ns], yerr=[ga_dyn[n][1] for n in Ns],
                 fmt='o--', color='tab:cyan', capsize=4, label='GA - dynamic')
    plt.errorbar(Ns, [uni_static[n][0] for n in Ns], yerr=[uni_static[n][1] for n in Ns],
                 fmt='^-', color='tab:green', capsize=4, label='Uniform - static')
    plt.errorbar(Ns, [uni_dyn[n][0] for n in Ns], yerr=[uni_dyn[n][1] for n in Ns],
                 fmt='^--', color='olive', capsize=4, label='Uniform - dynamic')
    plt.xlabel('Number of nodes $N$', fontsize=12)
    plt.ylabel('Lifetime (rounds)', fontsize=12)
    plt.title('Static vs dynamic (rerouting) lifetime', fontsize=13)
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    _save("fig5_static_vs_dynamic", save)
    plt.show()


def plot_structure_evolution(diag_dict, save=True):
    Ns = sorted(diag_dict)
    get = lambda k: [diag_dict.get(N, {}).get(k, np.nan) for N in Ns]
    fig, axes = plt.subplots(1, 4, figsize=(20, 4.5))
    specs = [('central_fraction', 'o-', 'tab:blue', 'Central fraction',
              '(a) Central region fraction'),
             ('x_std', 's-', 'tab:orange', 'Std of X positions (m)',
              '(b) Spatial dispersion in X'),
             ('avg_degree', '^-', 'tab:green', 'Average degree',
              '(c) Average node degree'),
             ('sink_degree', 'v-', 'tab:red', 'Nodes linked to sink',
              '(d) Sink neighbourhood size')]
    for ax, (k, fmt, col, yl, ttl) in zip(axes, specs):
        ax.plot(Ns, get(k), fmt, color=col, linewidth=2, markersize=7)
        ax.set_xlabel('Number of nodes $N$')
        ax.set_ylabel(yl)
        ax.set_title(ttl)
        ax.grid(True, alpha=0.3)
    plt.tight_layout()
    _save("fig6_structure", save)
    plt.show()


def plot_descriptive_stats(opt_runs_dict, save=True):
    Ns = sorted(opt_runs_dict)
    st = [descriptive_stats(opt_runs_dict[n]) for n in Ns]
    means = [s['mean'] for s in st]
    yerr = [[m - s['ci95_lo'] for m, s in zip(means, st)],
            [s['ci95_hi'] - m for m, s in zip(means, st)]]
    plt.figure(figsize=(10, 5))
    plt.errorbar(Ns, means, yerr=yerr, fmt='o-', color='tab:blue',
                 linewidth=2, markersize=8, capsize=5)
    plt.xlabel('Number of nodes $N$', fontsize=12)
    plt.ylabel('Static lifetime (rounds)', fontsize=12)
    plt.title('GA lifetime with 95% confidence intervals (feasible runs)', fontsize=13)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    _save("fig7_ci", save)
    plt.show()


def plot_deployment_3d(positions_dict, results_ga, Ns_to_show, cfg=None, save=True):
    cfg = _cfg(cfg)
    Ns_to_show = [N for N in Ns_to_show if positions_dict.get(N) is not None]
    if not Ns_to_show:
        print("  (no feasible GA layouts to draw)")
        return
    n = len(Ns_to_show)
    fig = plt.figure(figsize=(5 * n, 4.5))
    for i, N in enumerate(Ns_to_show):
        ax = fig.add_subplot(1, n, i + 1, projection='3d')
        pos = positions_dict[N]
        ax.scatter(pos[:, 0], pos[:, 1], pos[:, 2], s=55, c='tab:blue',
                   edgecolors='k', depthshade=True)
        Lx, Ly, Lz = cfg.Lx, cfg.Ly, cfg.Lz
        for z in [0, Lz]:
            ax.plot([0, Lx, Lx, 0, 0], [0, 0, Ly, Ly, 0], [z] * 5,
                    'k-', alpha=0.2, linewidth=0.7)
        for x, y in [(0, 0), (Lx, 0), (Lx, Ly), (0, Ly)]:
            ax.plot([x, x], [y, y], [0, Lz], 'k-', alpha=0.2, linewidth=0.7)
        ax.scatter(*cfg.sink_position, s=200, c='red', marker='*',
                   edgecolors='k', label='Sink')
        ax.set_xlim(0, Lx)
        ax.set_ylim(0, Ly)
        ax.set_zlim(0, Lz)
        ax.set_xlabel('X (m)', fontsize=9)
        ax.set_ylabel('Y (m)', fontsize=9)
        ax.set_zlabel('Z (m)', fontsize=9)
        ax.set_title(f'N = {N}  (LT ≈ {results_ga[N][0]:.0f})', fontsize=11)
        ax.view_init(elev=20, azim=-60)
    plt.tight_layout()
    _save("fig8_deployments_3D", save)
    plt.show()


def plot_collision_sensitivity(results, N_list, q_values, kappa_values, save=True):
    fig, axes = plt.subplots(1, len(q_values), figsize=(4.5 * len(q_values), 4.5))
    axes = np.atleast_1d(axes)
    for ax, q in zip(axes, q_values):
        for kappa in kappa_values:
            if (q, kappa) in results:
                ax.plot(N_list, results[(q, kappa)], 'o-', label=f'κ={kappa}',
                        linewidth=2, markersize=6)
        ax.set_xlabel('Number of nodes $N$', fontsize=11)
        ax.set_ylabel('Lifetime (rounds)', fontsize=11)
        ax.set_title(f'q = {q}', fontsize=12)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=9)
    plt.suptitle('Collision sensitivity', fontsize=13, y=1.02)
    plt.tight_layout()
    _save("fig9_collision_sensitivity", save)
    plt.show()


def _line_plot(xs, series, labels, xlabel, title, fname, save=True):
    plt.figure(figsize=(9, 5))
    for ys, lab in zip(series, labels):
        plt.plot(xs, ys, 'o-', label=lab, linewidth=2, markersize=7)
    plt.xlabel(xlabel, fontsize=12)
    plt.ylabel('Lifetime (rounds)', fontsize=12)
    plt.title(title, fontsize=13)
    plt.grid(True, alpha=0.3)
    plt.legend(fontsize=10)
    plt.tight_layout()
    _save(fname, save)
    plt.show()


def plot_frequency_sensitivity(results, N_list, freq_values, save=True):
    keys = [f for f in freq_values if f in results]
    _line_plot(N_list, [results[f] for f in keys], [f'{f / 1e6:.0f} MHz' for f in keys],
               'Number of nodes $N$', 'Frequency sensitivity',
               "fig10_frequency_sensitivity", save)


def plot_grid_sensitivity(results, N_list, grid_sizes, save=True):
    keys = [g for g in grid_sizes if g in results]
    _line_plot(N_list, [results[g] for g in keys], [f'grid_x={g}' for g in keys],
               'Number of nodes $N$', 'Coverage grid sensitivity',
               "fig11_grid_sensitivity", save)


def plot_reflection_sensitivity(results, N_list, R_values, save=True):
    keys = [r for r in R_values if r in results]
    _line_plot(N_list, [results[r] for r in keys], [f'R={r}' for r in keys],
               'Number of nodes $N$', 'Reflection coefficient sensitivity',
               "fig12_reflection_sensitivity", save)


# ============================================================
# TABLES (LaTeX)
# ============================================================
def _write_table(name, lines, save):
    text = "\n".join(lines)
    if save:
        with open(f"{OUTPUT_DIR}/{name}.tex", "w") as f:
            f.write(text)
    return text


def _pm(m, s):
    return f"${m:.1f} \\pm {s:.1f}$" if np.isfinite(m) else "---"


def table_main_results(res_ga, res_rand, res_uni, res_grid, feas, save=True):
    lines = [r"\begin{table}[htbp]", r"\centering",
             r"\caption{Static lifetime (rounds), mean $\pm$ std over feasible runs; feasibility rate in parentheses.}",
             r"\label{tab:main}", r"\begin{tabular}{c c c c c}", r"\toprule",
             r"$N$ & GA & Random & Uniform & Grid \\", r"\midrule"]
    for N in sorted(res_ga):
        g = res_grid[N][0]
        gs = f"${g:.1f}$" if np.isfinite(g) else "---"
        lines.append(
            f"{N} & {_pm(*res_ga[N])} ({feas[N]['ga']:.0%}) & "
            f"{_pm(*res_rand[N])} ({feas[N]['random']:.0%}) & "
            f"{_pm(*res_uni[N])} ({feas[N]['uniform']:.0%}) & "
            f"{gs} ({feas[N]['grid']:.0%}) \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return _write_table("table1_main", lines, save)


def table_descriptive(opt_runs_dict, save=True):
    lines = [r"\begin{table}[htbp]", r"\centering",
             r"\caption{GA static-lifetime statistics over feasible runs.}",
             r"\label{tab:descriptive}", r"\begin{tabular}{c c c c c c}", r"\toprule",
             r"$N$ & $n$ & Mean & Median & IQR & 95\% CI \\", r"\midrule"]
    for N in sorted(opt_runs_dict):
        s = descriptive_stats(opt_runs_dict[N])
        if s['n'] > 0:
            lines.append(f"{N} & {s['n']} & ${s['mean']:.1f}$ & ${s['median']:.1f}$ & "
                         f"${s['iqr']:.1f}$ & $[{s['ci95_lo']:.1f}, {s['ci95_hi']:.1f}]$ \\\\")
        else:
            lines.append(f"{N} & 0 & --- & --- & --- & --- \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return _write_table("table2_descriptive", lines, save)


def table_mann_whitney(raw_s, adj_s, raw_d, adj_d, save=True):
    f = lambda p: f"${p:.2e}$" if p is not None else "---"
    s = lambda p: "---" if p is None else ("ns" if p >= 0.05 else
        "$***$" if p < 0.001 else "$**$" if p < 0.01 else "$*$")
    lines = [r"\begin{table}[htbp]", r"\centering",
             r"\caption{One-sided Mann-Whitney U, GA $>$ Uniform (feasible runs; Holm-corrected within each family).}",
             r"\label{tab:mwu}", r"\begin{tabular}{c c c c c c}", r"\toprule",
             r"$N$ & $p$ static & $p_{Holm}$ static & Sig. & $p_{Holm}$ dynamic & Sig. \\",
             r"\midrule"]
    for N in sorted(raw_s):
        lines.append(f"{N} & {f(raw_s[N])} & {f(adj_s[N])} & {s(adj_s[N])} & "
                     f"{f(adj_d[N])} & {s(adj_d[N])} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return _write_table("table3_mwu", lines, save)


def table_energy(positions_dict, cfg=None, save=True):
    cfg = _cfg(cfg)
    lines = [r"\begin{table}[htbp]", r"\centering",
             r"\caption{Energy breakdown of the best GA deployment (mean per node per round).}",
             r"\label{tab:energy}", r"\begin{tabular}{c c c c c c}", r"\toprule",
             r"$N$ & $E_{tx}$ ($\mu$J) & $E_{rx}$ ($\mu$J) & $E_{coll}$ ($\mu$J) & $E_{total}$ ($\mu$J) & Coll.\ (\%) \\",
             r"\midrule"]
    for N in sorted(positions_dict):
        eb = energy_breakdown(positions_dict[N], cfg) if positions_dict[N] is not None else None
        if eb:
            lines.append(f"{N} & ${eb['E_tx'] * 1e6:.1f}$ & ${eb['E_rx'] * 1e6:.1f}$ & "
                         f"${eb['E_coll'] * 1e6:.1f}$ & ${eb['E_total'] * 1e6:.1f}$ & "
                         f"${eb['coll_fraction'] * 100:.1f}$ \\\\")
        else:
            lines.append(f"{N} & --- & --- & --- & --- & --- \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return _write_table("table4_energy", lines, save)


def table_structure(diag_dict, save=True):
    lines = [r"\begin{table}[htbp]", r"\centering",
             r"\caption{Spatial structure of the best GA deployment.}",
             r"\label{tab:structure}", r"\begin{tabular}{c c c c c c}", r"\toprule",
             r"$N$ & Central (\%) & Std X (m) & Std Y (m) & Avg.\ degree & Sink nbrs \\", r"\midrule"]
    for N in sorted(diag_dict):
        d = diag_dict[N]
        cf = d.get('central_fraction', np.nan)
        if np.isfinite(cf):
            lines.append(f"{N} & ${cf * 100:.1f}$ & ${d['x_std']:.2f}$ & "
                         f"${d['y_std']:.2f}$ & ${d['avg_degree']:.2f}$ & {d['sink_degree']} \\\\")
        else:
            lines.append(f"{N} & --- & --- & --- & --- & --- \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return _write_table("table5_structure", lines, save)


def table_feasibility(feas, save=True):
    lines = [r"\begin{table}[htbp]", r"\centering",
             r"\caption{Feasibility rate (\%) by method and $N$.}",
             r"\label{tab:feas}", r"\begin{tabular}{c c c c c}", r"\toprule",
             r"$N$ & GA & Random & Uniform & Grid \\", r"\midrule"]
    for N in sorted(feas):
        f = feas[N]
        lines.append(f"{N} & {f['ga'] * 100:.0f} & {f['random'] * 100:.0f} & "
                     f"{f['uniform'] * 100:.0f} & {f['grid'] * 100:.0f} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return _write_table("table6_feasibility", lines, save)


def table_static_dynamic(ga_s, ga_d, uni_s, uni_d, orph_ga, orph_uni, save=True):
    lines = [r"\begin{table}[htbp]", r"\centering",
             r"\caption{Static vs dynamic (rerouting) lifetime, and mean number of orphaned survivors at the static lifetime.}",
             r"\label{tab:dynamic}", r"\begin{tabular}{c c c c c c c}", r"\toprule",
             r"$N$ & GA static & GA dynamic & Unif.\ static & Unif.\ dynamic & Orph.\ GA & Orph.\ Unif. \\",
             r"\midrule"]
    fo = lambda v: f"${v:.1f}$" if np.isfinite(v) else "---"
    for N in sorted(ga_s):
        lines.append(f"{N} & {_pm(*ga_s[N])} & {_pm(*ga_d[N])} & {_pm(*uni_s[N])} & "
                     f"{_pm(*uni_d[N])} & {fo(orph_ga[N][0])} & {fo(orph_uni[N][0])} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return _write_table("table7_static_dynamic", lines, save)


# ============================================================
# Sensitivity experiments
# ============================================================
SENS_SEEDS = (42, 43, 44)


def _sens(N, cfg, **kw):
    """Mean OBJECTIVE lifetime (static or dynamic, per cfg) over feasible runs."""
    out = optimize_for_N(N, cfg, seeds=SENS_SEEDS, **kw)
    return summarize(out[6]['objective'])[0]


def collision_sensitivity(N_list, q_values=(1.0, 1.5, 2.0, 2.5),
                          kappa_values=(0.5, 1.0, 2.0), cfg=None):
    cfg = _cfg(cfg)
    print("\n" + "=" * 70 + "\nCOLLISION SENSITIVITY\n" + "=" * 70)
    results = {}
    for q in q_values:
        for kappa in kappa_values:
            c = copy.deepcopy(cfg)
            c.collision_exponent, c.collision_factor = q, kappa
            lts = [_sens(N, c) for N in N_list]
            results[(q, kappa)] = lts
            print(f"  q={q}, k={kappa}: {[f'{x:.0f}' for x in lts]}")
    return results


def frequency_sensitivity(N_list, freq_values=(300e6, 433e6, 600e6), cfg=None):
    cfg = _cfg(cfg)
    print("\n" + "=" * 70 + "\nFREQUENCY SENSITIVITY\n" + "=" * 70)
    results = {}
    for f in freq_values:
        c = copy.deepcopy(cfg)
        c.freq = f
        lts = [_sens(N, c) for N in N_list]
        results[f] = lts
        print(f"  f={f / 1e6:.0f} MHz: {[f'{x:.0f}' for x in lts]}")
    return results


def coverage_grid_sensitivity(N_list, grid_sizes=(30, 60, 120), cfg=None):
    cfg = _cfg(cfg)
    print("\n" + "=" * 70 + "\nCOVERAGE GRID SENSITIVITY\n" + "=" * 70)
    results = {}
    for gs in grid_sizes:
        lts = [_sens(N, cfg, coverage_grid_x=gs,
                     coverage_grid_y=max(3, gs // 6)) for N in N_list]
        results[gs] = lts
        print(f"  grid_x={gs}: {[f'{x:.0f}' for x in lts]}")
    return results


def reflection_sensitivity(N_list, R_values=(0.3, 0.55, 0.8), cfg=None):
    cfg = _cfg(cfg)
    print("\n" + "=" * 70 + "\nREFLECTION SENSITIVITY\n" + "=" * 70)
    results = {}
    for R in R_values:
        c = copy.deepcopy(cfg)
        c.R_reflection = R
        lts = [_sens(N, c) for N in N_list]
        results[R] = lts
        print(f"  R={R}: {[f'{x:.0f}' for x in lts]}")
    return results


# ============================================================
# Feasibility check
# ============================================================
def check_feasibility(cfg=None):
    cfg = _cfg(cfg)
    sink = cfg.sink_position
    ok = [d for d in np.arange(0.5, 60, 0.25)
          if cfg.Pt_dBm - path_loss_3path(
              np.array([sink[0] + d, sink[1], sink[2]]), sink, cfg)
          >= cfg.sensitivity_dBm]
    r = max(ok) if ok else 0.0
    n_min = int(np.ceil((cfg.Lx - 2) / r)) if r > 0 else None
    print(f"Max link range ~ {r:.2f} m  ->  min N for straight chain: {n_min}")
    return r, n_min


# ============================================================
# Campaign
# ============================================================
def run_campaign(N_list=None, cfg=None, run_sensitivity=True, run_ablation=False,
                 run_equal_budget=True, run_hybrid=False):
    cfg = _cfg(cfg)
    if N_list is None:
        N_list = [18, 22, 26, 30, 34, 40]

    res_ga, res_rand, res_uni, res_grid = {}, {}, {}, {}
    res_ga_dyn, res_uni_dyn = {}, {}
    orph_ga, orph_uni = {}, {}
    positions_dict, diag_dict, feas = {}, {}, {}
    opt_runs, rand_runs, uni_runs = {}, {}, {}
    aux_ga, aux_uni = {}, {}
    rs, ls, hyb = {}, {}, {}

    print("=" * 70)
    print(f"Starting v4.0 campaign | GA seeds: {len(cfg.ga_seeds)} | N: {N_list}")
    print(f"GA objective: {cfg.objective_lifetime} lifetime | "
          f"seed_fraction: {cfg.seed_fraction}")
    print(f"Budget: pop {cfg.pop_size} x gen {cfg.effective_n_gen} "
          f"(budget_factor={cfg.budget_factor}) = "
          f"{cfg.total_evaluations} evaluations per run")
    with open(f"{OUTPUT_DIR}/config.txt", "w") as fh:
        for k in sorted(dir(cfg)):
            if not k.startswith('_') and not callable(getattr(cfg, k)):
                fh.write(f"{k} = {getattr(cfg, k)}\n")
    print("=" * 70)

    for N in N_list:
        print(f"\nOptimizing N = {N:2d} ...")

        m, s, pos, ga_runs, diag, _, a_ga = optimize_for_N(N, cfg)
        res_ga[N] = (m, s)
        positions_dict[N] = pos
        opt_runs[N] = ga_runs
        aux_ga[N] = a_ga
        if pos is not None:
            diag.update(quantify_structure(pos, cfg))
        diag_dict[N] = diag

        r_m, r_s, r_runs, _ = baseline_lifetime(N, cfg, 'random', cfg.n_random_trials)
        res_rand[N] = (r_m, r_s)
        rand_runs[N] = r_runs

        u_m, u_s, u_runs, a_uni = baseline_lifetime(N, cfg, 'uniform', cfg.n_uniform_trials)
        res_uni[N] = (u_m, u_s)
        uni_runs[N] = u_runs
        aux_uni[N] = a_uni

        g_m, _, g_runs, _ = baseline_lifetime(N, cfg, 'grid', n_trials=1)
        res_grid[N] = (g_m, 0.0)

        res_ga_dyn[N] = summarize(a_ga['dynamic'])[:2]
        res_uni_dyn[N] = summarize(a_uni['dynamic'])[:2]
        orph_ga[N] = mean_max(a_ga['orphans'])
        orph_uni[N] = mean_max(a_uni['orphans'])

        feas[N] = {'ga': feasibility_rate(ga_runs), 'random': feasibility_rate(r_runs),
                   'uniform': feasibility_rate(u_runs), 'grid': feasibility_rate(g_runs)}

        print(f"    GA:      static {m:9.1f} +- {s:.1f} | dynamic {res_ga_dyn[N][0]:9.1f}"
              f"  (feasible {feas[N]['ga']:.0%})")
        print(f"    Random:  static {r_m:9.1f} +- {r_s:.1f}  (feasible {feas[N]['random']:.0%})")
        print(f"    Uniform: static {u_m:9.1f} +- {u_s:.1f} | dynamic {res_uni_dyn[N][0]:9.1f}"
              f"  (feasible {feas[N]['uniform']:.0%})")
        print(f"    Grid:    static {g_m:9.1f}  (feasible {feas[N]['grid']:.0%})")
        print(f"    Orphaned survivors (mean, max): GA {orph_ga[N][0]:.1f}/{orph_ga[N][1]:.0f}"
              f" | Uniform {orph_uni[N][0]:.1f}/{orph_uni[N][1]:.0f}  (of N={N})")

    # ---------- Console summaries ----------
    print("\n" + "=" * 70 + "\nRESULTS SUMMARY (static, feasible runs)\n" + "=" * 70)
    print(f"{'N':>4}  {'GA':>18}  {'Random':>14}  {'Uniform':>16}  {'Grid':>9}")
    for N in sorted(res_ga):
        print(f"{N:>4}  {res_ga[N][0]:>9.1f}+-{res_ga[N][1]:<7.1f} "
              f"{res_rand[N][0]:>8.1f}+-{res_rand[N][1]:<4.1f} "
              f"{res_uni[N][0]:>8.1f}+-{res_uni[N][1]:<6.1f} {res_grid[N][0]:>9.1f}")

    print("\n" + "=" * 70 + "\nGA DESCRIPTIVE STATISTICS (feasible runs)\n" + "=" * 70)
    print(f"{'N':>4}  {'n':>3}  {'mean':>8}  {'median':>8}  {'IQR':>8}  {'95% CI':>20}")
    for N in sorted(opt_runs):
        d = descriptive_stats(opt_runs[N])
        print(f"{N:>4}  {d['n']:>3}  {d['mean']:>8.1f}  {d['median']:>8.1f}  {d['iqr']:>8.1f}  "
              f"[{d['ci95_lo']:>7.1f}, {d['ci95_hi']:>7.1f}]")

    # ---------- Mann-Whitney ----------
    raw_s = {n: statistical_tests(opt_runs[n], uni_runs[n]) for n in sorted(res_ga)}
    adj_s = holm_correction(raw_s)
    raw_d = {n: statistical_tests(aux_ga[n]['dynamic'], aux_uni[n]['dynamic'])
             for n in sorted(res_ga)}
    adj_d = holm_correction(raw_d)

    print("\n" + "=" * 70 + "\nGA vs UNIFORM - Mann-Whitney U (Holm-corrected)\n" + "=" * 70)
    fmt = lambda p: f"{p:.2e}" if p is not None else "N/A"
    for n in sorted(raw_s):
        print(f"N={n:>3}  static: {fmt(raw_s[n]):>11} {fmt(adj_s[n]):>11} "
              f"{sig_stars(adj_s[n]):>4} | dynamic: {fmt(raw_d[n]):>11} "
              f"{fmt(adj_d[n]):>11} {sig_stars(adj_d[n]):>4}")

    # ---------- Equal-budget RS ----------
    if run_equal_budget:
        print("\n" + "=" * 70 + "\nGA vs EQUAL-BUDGET RANDOM SEARCH (dynamic)\n" + "=" * 70)
        print(f"{'N':>4}  {'RS mean+-std':>18}  {'GA mean+-std':>18}  {'p (GA>RS)':>11}")
        for N in N_list:
            rs[N] = equal_budget_search(N, cfg)
            rm, rsd, _ = summarize(rs[N][1])
            p = statistical_tests(aux_ga[N]['dynamic'], rs[N][1])
            print(f"{N:>4}  {rm:>9.1f}+-{rsd:<7.1f}  "
                  f"{res_ga_dyn[N][0]:>9.1f}+-{res_ga_dyn[N][1]:<7.1f}  "
                  f"{('%.2e' % p) if p is not None else 'N/A':>11}")

        print("\n" + "=" * 70 + "\nGA vs EQUAL-BUDGET HILL-CLIMBING (dynamic)\n" + "=" * 70)
        print(f"{'N':>4}  {'HC mean+-std':>18}  {'GA mean+-std':>18}  {'p GA>HC':>10}  {'p HC>GA':>10}")
        for N in N_list:
            ls[N] = local_search(N, cfg)
            hm, hs, _ = summarize(ls[N][1])
            p1 = statistical_tests(aux_ga[N]['dynamic'], ls[N][1])
            p2 = statistical_tests(ls[N][1], aux_ga[N]['dynamic'])
            f = lambda p: ('%.2e' % p) if p is not None else 'N/A'
            print(f"{N:>4}  {hm:>9.1f}+-{hs:<7.1f}  "
                  f"{res_ga_dyn[N][0]:>9.1f}+-{res_ga_dyn[N][1]:<7.1f}  "
                  f"{f(p1):>10}  {f(p2):>10}")

    # ---------- Hybrid GA+HC ----------
    if run_hybrid:
        print("\n" + "=" * 70 + "\nHYBRID GA+HC (dynamic)\n" + "=" * 70)
        print(f"{'N':>4}  {'Hybrid mean+-std':>20}  {'GA mean+-std':>18}  {'HC mean+-std':>18}")
        for N in N_list:
            hyb[N] = hybrid_ga_hc(N, cfg)
            hm, hs, _ = summarize(hyb[N][1])
            hc_m, hc_s, _ = summarize(ls[N][1]) if N in ls else (np.nan, np.nan, 0)
            print(f"{N:>4}  {hm:>10.1f}+-{hs:<8.1f}  "
                  f"{res_ga_dyn[N][0]:>9.1f}+-{res_ga_dyn[N][1]:<7.1f}  "
                  f"{hc_m:>10.1f}+-{hc_s:<7.1f}")

    # ---------- TOST ----------
    valid = {N: v[0] for N, v in res_ga_dyn.items() if np.isfinite(v[0])}
    tost_lines = []
    if valid:
        N_opt = max(valid, key=valid.get)
        Ns_sorted = sorted(res_ga)
        idx = Ns_sorted.index(N_opt)
        neigh = ([Ns_sorted[idx - 1]] if idx > 0 else []) + \
                ([Ns_sorted[idx + 1]] if idx < len(Ns_sorted) - 1 else [])
        print("\n" + "=" * 70 + f"\nTOST (+-5%) dynamic: N={N_opt} vs neighbours\n" + "=" * 70)
        for n2 in neigh:
            try:
                p = tost_equivalence(aux_ga[N_opt]['dynamic'], aux_ga[n2]['dynamic'])
                msg = (f"N={N_opt} vs N={n2}: TOST p={p:.4f} -> "
                       + ("equivalent within 5%" if p < 0.05 else "no equivalence"))
            except Exception as e:
                msg = f"N={N_opt} vs N={n2}: TOST not possible ({e})"
            print("  " + msg)
            tost_lines.append(msg)
        with open(f"{OUTPUT_DIR}/tost.txt", "w") as fh:
            fh.write("\n".join(tost_lines))

    # ---------- Figures ----------
    print("\n" + "=" * 70 + "\nGENERATING FIGURES\n" + "=" * 70)
    plot_lifetime_vs_N(res_ga, res_rand, res_uni, res_grid, cfg)
    plot_feasibility(feas)
    plot_energy_breakdown(positions_dict, cfg)
    plot_orphan_analysis(orph_ga, orph_uni)
    plot_static_vs_dynamic(res_ga, res_ga_dyn, res_uni, res_uni_dyn)
    plot_structure_evolution(diag_dict)
    plot_descriptive_stats(opt_runs)
    plot_deployment_3d(positions_dict, res_ga,
                       Ns_to_show=[N for N in [18, 26, 34] if N in positions_dict], cfg=cfg)
    plot_convergence(CONV_HISTORY, N_list)

    # ---------- Tables ----------
    print("\n" + "=" * 70 + "\nGENERATING TABLES\n" + "=" * 70)
    table_main_results(res_ga, res_rand, res_uni, res_grid, feas)
    table_descriptive(opt_runs)
    table_mann_whitney(raw_s, adj_s, raw_d, adj_d)
    table_energy(positions_dict, cfg)
    table_structure(diag_dict)
    table_feasibility(feas)
    table_static_dynamic(res_ga, res_ga_dyn, res_uni, res_uni_dyn, orph_ga, orph_uni)

    # ---------- CSV ----------
    rows = []
    for N in sorted(res_ga):
        d = descriptive_stats(opt_runs[N])
        rows.append({
            'N': N,
            'GA_static_mean': res_ga[N][0], 'GA_static_std': res_ga[N][1],
            'GA_static_median': d['median'],
            'GA_CI_lo': d['ci95_lo'], 'GA_CI_hi': d['ci95_hi'], 'GA_n_feasible': d['n'],
            'GA_dynamic_mean': res_ga_dyn[N][0], 'GA_dynamic_std': res_ga_dyn[N][1],
            'Uniform_static_mean': res_uni[N][0], 'Uniform_static_std': res_uni[N][1],
            'Uniform_dynamic_mean': res_uni_dyn[N][0], 'Uniform_dynamic_std': res_uni_dyn[N][1],
            'Random_static_mean': res_rand[N][0], 'Grid_static': res_grid[N][0],
            'RS_dynamic_mean': (summarize(rs[N][1])[0] if N in rs else np.nan),
            'HC_dynamic_mean': (summarize(ls[N][1])[0] if N in ls else np.nan),
            'Hybrid_dynamic_mean': (summarize(hyb[N][1])[0] if N in hyb else np.nan),
            'GA_orphans_mean': orph_ga[N][0], 'GA_orphans_max': orph_ga[N][1],
            'Uniform_orphans_mean': orph_uni[N][0], 'Uniform_orphans_max': orph_uni[N][1],
            'GA_feasibility': feas[N]['ga'], 'Random_feasibility': feas[N]['random'],
            'Uniform_feasibility': feas[N]['uniform'], 'Grid_feasibility': feas[N]['grid'],
            'p_static_raw': raw_s[N], 'p_static_holm': adj_s[N],
            'p_dynamic_raw': raw_d[N], 'p_dynamic_holm': adj_d[N],
        })
    if rows:
        with open(f"{OUTPUT_DIR}/results.csv", "w", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

    # ---------- Executive summary ----------
    print("\n" + "=" * 70 + "\nEXECUTIVE SUMMARY\n" + "=" * 70)
    if valid:
        print(f"Highest GA dynamic lifetime at N = {N_opt} ({valid[N_opt]:.1f} rounds).")
        seq = [valid[N] for N in sorted(valid)]
        if all(a >= b for a, b in zip(seq, seq[1:])):
            print("NOTE: GA dynamic lifetime falls monotonically with N.")
        else:
            print("NOTE: GA dynamic lifetime is NON-monotonic in N. Check convergence "
                  "(fig13) and sink-neighbourhood size (fig6d).")
    print(f"GA budget: pop {cfg.pop_size} x gen {cfg.effective_n_gen} "
          f"= {cfg.total_evaluations} evaluations per run")

    if run_ablation:
        seeding_ablation(max(N_list), cfg)

    if run_sensitivity:
        print("\n" + "=" * 70 + "\nRUNNING SENSITIVITY EXPERIMENTS\n" + "=" * 70)
        coll = collision_sensitivity(N_list, cfg=cfg)
        freq = frequency_sensitivity(N_list, cfg=cfg)
        grid = coverage_grid_sensitivity(N_list, cfg=cfg)
        refl = reflection_sensitivity(N_list, cfg=cfg)
        plot_collision_sensitivity(coll, N_list, (1.0, 1.5, 2.0, 2.5), (0.5, 1.0, 2.0))
        plot_frequency_sensitivity(freq, N_list, (300e6, 433e6, 600e6))
        plot_grid_sensitivity(grid, N_list, (30, 60, 120))
        plot_reflection_sensitivity(refl, N_list, (0.3, 0.55, 0.8))

    print(f"\nAll outputs saved to: {OUTPUT_DIR}/")
    return dict(results_ga=res_ga, results_random=res_rand, results_uniform=res_uni,
                results_grid=res_grid, results_ga_dynamic=res_ga_dyn,
                results_uniform_dynamic=res_uni_dyn, positions=positions_dict,
                diag=diag_dict, feasibility=feas, orphans_ga=orph_ga,
                orphans_uniform=orph_uni,
                local_search=ls, equal_budget_rs=rs, hybrid=hyb)


# ============================================================
# Main
# ============================================================
if __name__ == "__main__":
    # --------------------------------------------------------
    # PHASE 1: pilot at N=26 with budget_factor=6, HC+RS+Hybrid
    # --------------------------------------------------------
    cfg_pilot = Config()
    cfg_pilot.pop_size = 60
    cfg_pilot.n_gen = 80
    cfg_pilot.budget_factor = 6.0              # 60 x 480 = 28,800 evals
    cfg_pilot.ga_seeds = tuple(range(42, 52))  # 10 seeds
    cfg_pilot.seed_fraction = 0.5
    cfg_pilot.objective_lifetime = 'dynamic'

    check_feasibility(cfg_pilot)

    print("\n" + "#" * 70)
    print("# PHASE 1: PILOT at N=26 (budget_factor=6, HC+RS+Hybrid enabled)")
    print("#" * 70)
    pilot = run_campaign(
        N_list=[26],
        cfg=cfg_pilot,
        run_sensitivity=False,
        run_ablation=False,
        run_equal_budget=True,
        run_hybrid=True,
    )

    
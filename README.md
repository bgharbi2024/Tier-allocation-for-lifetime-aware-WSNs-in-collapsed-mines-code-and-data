# Tier allocation for lifetime-aware WSNs in collapsed mines — code and data

Code and per-seed results for the paper *Tier Allocation for Lifetime-Aware WSNs in Collapsed Mines: A Low-Cost Initializer and Its Model-Dependent Limits*.

## Files
| File | Purpose |
|---|---|
| `wsn_optimization_v4_7.py` | Simulator: configuration defaults, channel/graph, routing, static and dynamic lifetime, coverage, GA |
| `wsn_contribution_v4_7.py` | Layered model, greedy tier allocation (Tier, TierR, TierT, Tier+HC), baselines (Uniform, RandSearch, HC, Struct+HC), main campaigns, tables and figures |
| `revision_experiments.py` | Ablations, exhaustive allocation, coverage-aware lifetime, second corridor, contention controls, PSO, statistics, Figs. 4/6/9 |
| `data/` | Per-seed results of the main campaigns (`runs_global.csv`, `runs_local.csv`: method × N × seed with `evals`, `feasible`, `static`, `dynamic`, …) and the robustness/budget-curve files |
| `results_revision/` | Outputs of `revision_experiments.py` |
| `figures/` | Regenerated Figs. 4, 6 and 9 |

## Setup
```
pip install -r requirements.txt        # Python 3.10+; a single core is enough
```
Everything is deterministic: seeds 42–51, one RNG stream per method (`default_rng(seed*1000 + method_offset + N*100000)`).
Check: `run_method('Tier', 22, cfg, Plan(), 42, 4800)` with `collision_scope='local'` gives dynamic lifetime 1429.668… (equal to the row in `data/runs_local.csv`).

## Main campaigns (hours; use `--jobs=<cores>`)
```
python wsn_contribution_v4_7.py full --scope=global --jobs=4   # -> results_v4_7_global/ (Tables 2–3, Figs. 1–5)
python wsn_contribution_v4_7.py full --scope=local  --jobs=4   # -> results_v4_7_local/  (Tables 4–5)
python wsn_contribution_v4_7.py quick                          # minutes, smoke test
python wsn_contribution_v4_7.py post --from=results_v4_7_global   # rebuild tables/figures from saved CSVs
```
`runs_main.csv` of these folders is the file stored in `data/` as `runs_global.csv` / `runs_local.csv`.

## Revision experiments (seconds to minutes each; resumable ones accept a time limit in seconds)
```
python revision_experiments.py abl 3000      # allocator ablations + 48/480-call baselines  (Table 8)
python revision_experiments.py exact         # exhaustive vs greedy allocation, N=22,26     (Sec. 6.12)
python revision_experiments.py cov 3000      # coverage re-check, termination causes        (Sec. 6.13)
python revision_experiments.py sensing       # sensing-range sensitivity (needs cov)
python revision_experiments.py corr2 3000    # second corridor                              (Table 9)
python revision_experiments.py ctrl          # contention-scope control (needs cov)         (Table 10)
python revision_experiments.py loc 3000      # (rho, q) grid                                (Table 12)
python revision_experiments.py pso 3000      # PSO comparator                               (Sec. 6.16)
python revision_experiments.py scope         # planned vs observed tiers                    (Fig. 9)
python revision_experiments.py noise         # per-size noise ratios (needs cov)            (Sec. 6.7)
python revision_experiments.py stats         # effect sizes, non-inferiority                (Table 11)
python revision_experiments.py figs          # Figs. 4, 6, 9 -> figures/
```
`results_revision/cov_layouts.pkl` caches layouts regenerated from the seeds; delete it together with `cov.csv` to rebuild.

## Key simulator settings
Corridor 120 × 10 × 3 m; sink (0, 5, 1.5) m; coverage grid 60 × 9 points at z = 1.5 m (x 2–118 m, y 1–9 m); E_elec = E_rx = 50 nJ/bit; idle = 1 nJ/bit × 2000 bit × 0.1 per round; routing weight 1e6 + distance (minimum hop, then distance); local contention m_i = 1 + alive neighbours (includes the node itself), recomputed after every death; global contention uses the nominal N; dynamic lifetime ends at the death of ⌈0.25 N⌉ nodes or when an alive node loses its path to the sink.

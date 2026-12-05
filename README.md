# Quanta · SIH26137

**Quantum-inspired vehicle routing under dynamic traffic — research prototype**

[SIH 2026 problem statement SIH26137](https://sih2026.vuce.in/ps/SIH26137) · [SIH 2026 PS list](https://www.sih.gov.in/sih2026PS)

Quanta is a constrained vehicle-routing testbed built around one independent
route evaluator. It implements canonical and adaptive **quantum-behaved
particle swarm optimization (QPSO)**, a matched classical **PSO**, an
**ALNS** reference, and a small **certified MILP** baseline. The repository is
deliberately explicit about what each experiment proves: the only certified
optimum is a five-customer instance, and the committed QPSO-versus-PSO
comparisons are low-budget and directional.

QPSO here is a **classical CPU algorithm** with a quantum-inspired sampling
rule. It is not quantum hardware and does not demonstrate a quantum advantage.

## Research question

> Under a fixed evaluator, fixed initial population, and fixed evaluation
> budget, does a quantum-inspired particle update improve route quality over a
> classical PSO — and how do both compare with an independent ALNS and an exact
> reference?

The answer in this repository is intentionally mixed. The five-job instance
verifies correctness. The 20- and 30-customer comparisons do **not** establish
QPSO superiority.

## Verified results

### Certified reference

The five-customer, two-vehicle fixture was solved by HiGHS MILP with a
requested MIP gap of `1e-9`:

| Check | Value |
|---|---:|
| Solver status | `optimal` |
| Objective / lower bound | **1575.0 / 1575.0** |
| Evaluator objective after decoding | **1575.0** |
| Route | `V1: J1,J2`; `V2: J3,J4,J5` |
| Solver time | 0.0655 s |
| Exhaustive cross-check | 175 feasible plans out of 3,840; best **1575.0** |

The exhaustive check labels the two vehicle groups in the opposite order
(`V1: J3,J4,J5`; `V2: J1,J2`). With a symmetric fleet this is the same
partition and the same objective. The MILP is restricted to five customers; it
is a correctness anchor, not a city-scale solver.

### Heuristic comparisons

All values below are **best-feasible** results. No optimality certificate is
implied except where the five-job reference is explicitly named.

| Comparison | Protocol | Verified result | Reading |
|---|---|---|---|
| 5-job ALNS | 10 seeds, 2,000 evaluations, 5 s cap | Mean **1575.0**, SD 0.0, 100% exact-reference hit, 0.246 s mean | Heuristic reaches the certified reference on this small instance |
| 5-job QPSO vs ALNS | 3 seeds, 2,000 evaluations, 5 s cap | Both **1575.0** every seed; QPSO **3.355 s** vs ALNS **0.160 s** mean | Quality ties; QPSO pays decoder/repair overhead here |
| 20-customer canonical QPSO vs matched PSO | 10 seeds, 20 particles, 100 evaluations | QPSO **38,575.02** vs PSO **38,457.73**; mean Δ **+117.29** (QPSO worse by 0.305%); QPSO/PSO/ties **3/5/2** | No QPSO advantage shown |
| Multi-scale canonical QPSO vs matched PSO | 15 pairs per scale, 20 particles, 100 evaluations | 10c: mean Δ **+122.06**, median **0**; 20c: **+43.95**, median **0**; 30c: **−819.09**, median **−65.35**, QPSO/PSO/ties **8/2/5** | Directional and scale-dependent; not a significance result |

The controlled QPSO/PSO comparisons use **canonical QPSO** — fixed
\(\alpha=0.75\), uniform mean-best, canonical attractor, no recovery — not the
full adaptive variant used by the demo. No committed artifact benchmarks the
full adaptive configuration against PSO at the same scale.

### What is not claimed

- **No quantum advantage.** QPSO is a classical CPU metaheuristic.
- **No city-scale optimality.** The only certified optimum is the five-job fixture.
- **No universal QPSO superiority.** The 20-customer mean favours PSO slightly;
  the 30-customer median favours QPSO, but the paired sample is small.
- **No statistical significance.** The paired samples are 10 seeds (R2) and 15
  pairs per scale (R3); many pairs tie, and no significance-test output is
  committed. The repository's own test script warns about low power below ~20
  non-tied pairs.
- **No full-adaptive-at-scale result.** Adaptive mechanisms are implemented and
  registered as ablations, but not benchmarked at scale.
- **No production forecaster or PPO claim.** The forecast layer is a causal,
  versioned interface with mixed pilot evidence; PPO scope control is
  scaffolded and is not serving a live policy.
- **No general ALNS optimality.** The 20-customer ALNS result has no certified
  optimum and no optimality gap.

These boundaries are part of the result, not a disclaimer bolted on at the end.

## Architecture

![Quanta research pipeline](docs/figures/workflow.png)

The shared contract is the key design decision:

- **QPSO and matched PSO** share the same `2n` continuous-key decoder and
  bounded feasibility repair. Only the particle update rule differs.
- **ALNS** operates on discrete fixed-fleet routes with destroy/repair
  operators, but every candidate is scored by the same `RouteEvaluator`.
- The **MILP** uses stop-level snapshot arcs and is certified only for the
  five-job fixture.
- The **independent validator** rechecks the best plan with a separate
  Dijkstra implementation; it is not a second wrapper around the evaluator.

The research stack is exposed through a FastAPI service and a React control
room. SUMO replay and the optional HERE live-traffic overlay are integrations,
not hidden assumptions: without SUMO or a HERE key, the platform labels the
fallback instead of fabricating data.

## Quick start

Python 3.12 is the captured environment; the core research path also runs on
newer Python versions.

```bash
git clone https://github.com/meharkp7/Quanta-SIH26137.git
cd Quanta-SIH26137
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
python -m app.server
```

Open **http://127.0.0.1:8765**.

The React control room is optional:

```bash
cd frontend
npm install
npm run dev
```

The development proxy forwards `/api` to `http://127.0.0.1:8765`.

Run the test suite:

```bash
python -m pytest -q -m "not sumo"
```

`pytest` collects 811 tests. Tests marked `sumo` require a local Eclipse SUMO
installation; the non-SUMO selection is the portable default.

## Reproduce the evidence

```bash
# Certified five-job MILP. Rewrites its artifact with a new elapsed time.
python -m src.optim.milp_snapshot

# Five-job ALNS, 10 seeds.
python experiments/step9/run_alns.py \
  --evaluations 2000 --time-limit 5 --seeds 1 2 3 4 5 6 7 8 9 10

# Twenty-customer ALNS. No certified optimum exists for this instance.
python experiments/step9/run_alns_20_customer.py \
  --evaluations 2000 --time-limit 5 --seeds 1 2 3 4 5 6 7 8 9 10

# Matched-budget QPSO vs ALNS on the five-job fixture.
python -m src.optim.qpso_vs_alns --seeds 1 2 3 --max-evaluations 2000

# Canonical QPSO vs matched PSO on the five-job fixture.
python -m src.optim.run_step8_research \
  --particles 20 --evaluations 100 --seeds 0 1 2 3 4 5 6 7 8 9

# Regenerate the documentation figures from committed artifacts.
python docs/figures/make_figures.py
```

The committed R2 and R3 artifacts are the evidence of record. Their original
campaign runners have path drift and are not one-command reproducible from the
current tree; [`docs/BASELINES_AND_BENCHMARKS.md`](docs/BASELINES_AND_BENCHMARKS.md#11-reproduction-status)
records the exact failure modes rather than hiding them.

## Repository layout

```
app/                 FastAPI server, API routes, static dispatcher
src/contracts/       Shared schemas: scenario, route, forecast, decisions
src/data/            Road-graph and CVRP generators
src/routing/         Paths, evaluator, validator, 2n encoder, repair
src/optim/           QPSO, PSO, ALNS, MILP, experiment harness
src/platform/        Service facade used by the API and UI
src/runtime/         Observe → forecast baseline → solve → validate loop
src/sim/             SUMO export, TraCI, replay
src/learning/        Forecaster and PPO prototypes
docs/                Methodology, baselines, figures, original README
fixtures/            Hand-checked five-job instance
frontend/            React control room
```

## Documentation

| Document | Contents |
|---|---|
| [`docs/QPSO.md`](docs/QPSO.md) | QPSO equations, adaptive mechanisms, canonical-vs-adaptive distinction, matched PSO, ablation catalogue |
| [`docs/BASELINES_AND_BENCHMARKS.md`](docs/BASELINES_AND_BENCHMARKS.md) | MILP and ALNS formulations, benchmark protocol, evidence hierarchy, artifact map, reproduction caveats |
| [`docs/routing_snapshot_model.md`](docs/routing_snapshot_model.md) | Formal routing model, constraints, and objective |
| [`docs/step14_results.md`](docs/step14_results.md) | Forecast pilot and calibration results, with a provenance note |
| [`docs/README_FULL.md`](docs/README_FULL.md) | Original README, preserved verbatim |
| [`plan.md`](plan.md) | Long-form implementation plan |
| [`src/README.md`](src/README.md) | Source map and module boundaries |

## Figures

| Figure | What it shows |
|---|---|
| [`workflow.png`](docs/figures/workflow.png) | End-to-end pipeline and evidence boundaries |
| [`qpso_vs_pso.png`](docs/figures/qpso_vs_pso.png) | Paired QPSO/PSO differences at 20 customers and across 10/20/30-customer scales |
| [`qpso_vs_alns_5job.png`](docs/figures/qpso_vs_alns_5job.png) | Five-job quality tie and wall-clock comparison |
| [`evaluation_scaling.png`](docs/figures/evaluation_scaling.png) | Evaluation-cost scaling and projected compute |

Figures are generated by [`docs/figures/make_figures.py`](docs/figures/make_figures.py),
which reads the committed JSON/CSV artifacts and asserts the headline values
before plotting.

## Status

This is a research and engineering prototype, not a deployed dispatch system.
The five-job fixture is the only instance with a certificate of optimality.
The larger-instance results are directional evidence for the stated protocols,
not evidence of convergence, scalability, or statistical significance.

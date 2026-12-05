# Baselines and verified benchmarks

This document records what was run, what the artifacts contain, and which
claims the evidence does or does not support. It is intentionally stricter
than a results highlight reel.

The research question is not “is QPSO quantum?” It is:

> Under a fixed evaluator, fixed initial population, and fixed evaluation
> budget, does a quantum-inspired particle update improve route quality over a
> classical PSO, and how do both compare with an independent ALNS and a small
> exact reference?

## 1. Evidence hierarchy

The repository uses four different kinds of evidence. They must not be mixed.

| Evidence | Meaning |
|---|---|
| **Certified optimum** | An exact solver proved optimality within the declared tolerance, and the resulting route was rechecked by `RouteEvaluator`. |
| **Exact reference** | A small instance was solved by exhaustive enumeration or MILP for correctness. It is not a scalability result. |
| **Best feasible heuristic result** | The best feasible objective found by QPSO, PSO, or ALNS. No optimality certificate is implied. |
| **Single-candidate probe** | A timing/feasibility measurement of one candidate evaluation, not the outcome of full optimization. |

A zero gap against the five-job reference means “matched the certified
reference on this instance.” It never means that the heuristic is generally
optimal.

## 2. Shared evaluation contract

All solver comparisons in this document use the following controls where
applicable:

- the same `Scenario` contract, directed graph, requests, fleet, and time
  windows;
- the same `RouteEvaluator` objective and feasibility semantics;
- the same Step 7 decoder/repair path for QPSO and matched PSO;
- fresh evaluator state for every run so accounting cannot leak between runs;
- the same initial population for paired QPSO/PSO runs;
- an explicit evaluator-call budget, with the initial population counted;
- report the best feasible objective, feasibility, evaluations, runtime, and
  validator agreement.

The objective for the five-job reference is

$$
J = 1.0D + 1.0T + 1.0W + 0.0P
$$

where \(D\) is distance (m), \(T\) is travel time (s), \(W\) is waiting time
(s), and \(P\) is service time. The units are mixed by design; values are
reported in evaluator units. Service time is excluded by the reference
configuration.

## 3. The five-job reference instance

Fixture: [`fixtures/step3/base/scenario.json`](../fixtures/step3/base/scenario.json)

| Property | Value |
|---|---:|
| Customers | 5 |
| Vehicles | 2 |
| Depot | one common depot |
| Reference objective | 1575.0 |
| Distance component | 1400 m |
| Travel-time component | 140 s |
| Waiting-time component | 35 s |
| Service time (excluded) | 55 s |
| Certified MILP route | `V1: J1,J2`; `V2: J3,J4,J5` |
| MILP status | `optimal` |
| MILP objective / lower bound | 1575.0 / 1575.0 |
| Requested MIP gap | `1e-9` |
| Solver time | 0.0655 s |
| Evaluator objective after decode | 1575.0 |
| Independent validator | feasible; all requests served |

The MILP route and exhaustive-enumeration route label the two vehicle groups
in the opposite order (`V1: J3,J4,J5`; `V2: J1,J2`). With a symmetric fleet
this is the same partition and the same evaluator objective. The enumeration
check found 175 feasible plans out of 3,840 candidates, all at objective
1575.0.

Evidence:

- [`artifacts/step9_research/five_job_milp_reference.json`](../artifacts/step9_research/five_job_milp_reference.json)
- [`artifacts/step9_research/five_job_enumeration_check.json`](../artifacts/step9_research/five_job_enumeration_check.json)
- [`artifacts/step9_research/five_job_exhaustive_reference.json`](../artifacts/step9_research/five_job_exhaustive_reference.json)

## 4. MILP baseline

### 4.1 Model

The exact reference is a snapshot CVRPTW MILP implemented with
SciPy/HiGHS in [`src/optim/milp_snapshot.py`](../src/optim/milp_snapshot.py).
It is deliberately restricted to the five-job fixture and two vehicles.

The stop-level snapshot contains 30 directed arcs, built by the project’s
`DirectedPathBuilder`. Each arc carries the travel time and distance of the
actual directed physical path between two stops.

**Variables**

- \(x_{a,k}\in\{0,1\}\): vehicle \(k\) uses stop arc \(a\);
- \(y_{i,k}\in\{0,1\}\): customer \(i\) is assigned to vehicle \(k\);
- \(z_k\in\{0,1\}\): vehicle \(k\) is active;
- \(t_{i,k}\ge 0\): service-start time at customer \(i\);
- \(w_{i,k}\ge 0\): waiting time before service;
- \(u_{i,k}\in\mathbb{Z}\): MTZ visit-order variable.

**Constraints**

1. every customer is assigned to exactly one vehicle;
2. depot outflow/inflow equals vehicle activation;
3. every assigned customer has one incoming and one outgoing arc for its
   vehicle, with flow conservation at every customer;
4. vehicle capacity is not exceeded;
5. service start respects release time and the customer’s time window;
6. unassigned customer state variables are fixed to zero;
7. MTZ constraints eliminate customer-only subtours;
8. time propagation includes service duration and arc travel time;
9. waiting is a lower-bounded non-negative variable.

**Objective**

\[
\min \sum_{a,k} \left(d_a + \tau_a\right)x_{a,k}
     + \sum_{i,k} w_{i,k}.
\]

Service time is excluded because the reference `RouteEvaluationConfig` uses
`service_time_weight=0.0`.

### 4.2 Certification rule

A solve is labelled certified only if:

1. HiGHS reports `optimal`;
2. the relative gap is within the requested `1e-9` tolerance;
3. the decoded route contains every customer exactly once;
4. `RouteEvaluator` reports feasible; and
5. the evaluator objective agrees with the solver objective within `1e-8`.

The committed artifact satisfies all five conditions at objective 1575.0. The
model is not a city-scale exact solver and is not used for the 20- or
30-customer comparisons.

### 4.3 Why the exact result matters

The five-job instance provides a correctness anchor for the shared evaluator
and for the heuristic implementations. Reaching 1575.0 is useful evidence that
QPSO, ALNS, and the validators agree on a non-trivial legal plan. It is not
evidence that QPSO will outperform PSO on larger instances.

## 5. ALNS baseline

### 5.1 Method

The independent ALNS reference is in
[`src/optim/references.py`](../src/optim/references.py). It uses the same
`RouteEvaluator` as the other solvers, with a fixed fleet and discrete route
sequences.

**Destroy operators**

- `random_removal`: remove a random set of customers;
- `worst_removal`: estimate each customer’s removal impact with the evaluator,
  then remove the most expensive customers;
- `related_removal`: remove customers close to a sampled seed in the current
  route order.

**Repair operators**

- `greedy_insertion`: insert each removed customer at the best feasible
  position;
- `regret_insertion`: choose the customer with the largest gap between its best
  and second-best insertion alternatives.

**Adaptive operator selection**

- operator weights are updated every 25 iterations with reaction factor 0.20;
- removal fraction is sampled from 10–40% of the customers;
- initial temperature 1.0 and cooling 0.995;
- worse feasible candidates can be accepted with probability
  \(\exp(-\Delta/T)\). Because \(\Delta\) is measured on the raw evaluator
  objective and \(T\) starts at 1.0, this acceptance rule is effectively
  inactive for large deteriorations; the search behaves close to
  hill-climbing with restarts from destroy/repair.
- the primary budget is 2,000 evaluator calls, with a 5 s soft wall-clock
  safety limit.

The ALNS does not receive a feasibility certificate from the MILP. Its
`best_feasible_objective` is a heuristic result even when it happens to equal
the reference.

### 5.2 Five-job ALNS

Ten seeds, 2,000 evaluations, 5 s limit:

| Metric | Value |
|---|---:|
| Runs | 10 |
| Mean best feasible objective | 1575.0 |
| SD | 0.0 |
| Exact-reference hit rate | 1.0 |
| Feasible rate | 1.0 |
| Mean solver time | 0.2463 s |
| Mean evaluations | 2,000 |

Evidence:

- [`artifacts/step9_research/alns_five_job/summary.json`](../artifacts/step9_research/alns_five_job/summary.json)
- [`artifacts/step9_research/alns_five_job/runs.csv`](../artifacts/step9_research/alns_five_job/runs.csv)

### 5.3 Twenty-customer ALNS

The 20-customer runner uses the same generated scenario family as the Step 8
R2 study (20 customers, 4 vehicles, scenario seed 26157). The artifact records
213 nodes and 695 edges. Ten seeds were run with a 2,000-evaluation / 5 s
budget.

| Metric | Value |
|---|---:|
| Runs | 10 |
| Mean best feasible objective | 36,254.81 |
| SD | 1,199.61 |
| Minimum | 34,121.83 |
| Maximum | 37,996.43 |
| Feasible rate | 1.0 |
| Complete rate | 1.0 |
| Mean evaluations | 1,255.6 |
| Mean iterations | 5.3 |
| Mean runtime | 6.03 s |
| Runtime SD | 0.65 s |

Important qualifications:

- There is **no certified 20-customer optimum** in this repository. The
  summary explicitly reports no optimality gap. The numbers above are
  best-feasible values, not gaps.
- The mean runtime exceeds the nominal 5 s limit because the time check occurs
  between ALNS iterations; one iteration can contain many evaluator calls.
  The 5 s value is a soft safety bound, not a hard per-evaluation deadline.
- The ALNS may use fewer than 2,000 evaluations when the time limit is reached.

Evidence:

- [`artifacts/step9_research/alns_20_customer/summary.json`](../artifacts/step9_research/alns_20_customer/summary.json)
- [`artifacts/step9_research/alns_20_customer/protocol.json`](../artifacts/step9_research/alns_20_customer/protocol.json)

## 6. QPSO versus matched PSO

### 6.1 R2: one 20-customer scenario, ten seeds

Protocol:

- canonical QPSO versus matched classical PSO;
- 20 customers, 4 vehicles;
- population 20;
- 100 evaluator calls (four post-initialization iterations);
- 10 optimizer seeds;
- identical diversified feasible initial population for both algorithms;
- shared evaluator, decoder, and repair;
- fresh evaluator stack per run.

Result:

| Algorithm | Mean best objective | SD (population) | Minimum | Maximum | Feasible rate |
|---|---:|---:|---:|---:|---:|
| Canonical QPSO | 38,575.02 | 744.60 | 37,332.08 | 39,515.74 | 1.0 |
| Matched PSO | 38,457.73 | 1,188.05 | 35,802.02 | 39,515.74 | 1.0 |

Paired outcome:

| Metric | Value |
|---|---:|
| Mean QPSO − PSO | +117.29 (QPSO worse) |
| Mean relative difference | +0.305% |
| Median QPSO − PSO | +47.80 |
| QPSO wins / PSO wins / ties | 3 / 5 / 2 |

**Interpretation:** PSO’s mean is slightly lower, but the seed-to-seed spread
is much larger than the mean difference and the outcome is mixed. This is not
evidence that PSO is superior. It is evidence that canonical QPSO has no
demonstrated advantage on this 20-customer, 100-evaluation comparison.

Evidence:

- [`artifacts/step8_research/r2_qpso_vs_pso/summary.json`](../artifacts/step8_research/r2_qpso_vs_pso/summary.json)
- [`artifacts/step8_research/r2_qpso_vs_pso/runs.csv`](../artifacts/step8_research/r2_qpso_vs_pso/runs.csv)

![Canonical QPSO versus matched PSO: 20-customer paired runs and multi-scale outcomes](figures/qpso_vs_pso.png)

### 6.2 R3: three scales, five scenarios per scale

Protocol:

- canonical QPSO versus matched PSO;
- customer counts 10, 20, 30;
- five independently generated scenarios per scale;
- three optimizer seeds per scenario;
- 15 paired runs per scale, 45 total;
- population 20, 100 evaluator calls;
- same initial population per pair, same evaluator/repair, no QPSO-specific
  tuning toward the expected result.

Result (`QPSO − PSO`; negative means QPSO is better):

| Customers | Pairs | Mean Δ | Median Δ | SD Δ (sample) | QPSO wins | PSO wins | Ties | QPSO feasible | PSO feasible |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 10 | 15 | +122.06 | 0.00 | 1,027.97 | 3 | 2 | 10 | 1.0 | 1.0 |
| 20 | 15 | +43.95 | 0.00 | 881.49 | 3 | 5 | 7 | 1.0 | 1.0 |
| 30 | 15 | −819.09 | −65.35 | 1,772.34 | 8 | 2 | 5 | 1.0 | 1.0 |

**Interpretation:** the 10- and 20-customer medians are exactly zero. At 30
customers the median favours QPSO by 65.35 evaluator units and QPSO wins 8 of
15 pairs, but the mean is dominated by larger losses on a few pairs and the
sample is small. This is directional evidence, not a significance result. No
p-value is reported; the repository’s paired-test script
([`experiments/step9/significance_test_qpso_vs_pso.py`](../experiments/step9/significance_test_qpso_vs_pso.py))
has no committed output artifact, and its own comments warn about low power
with many tied pairs.

Evidence:

- [`artifacts/step8_research/r3_multi_instance/scale_summary.json`](../artifacts/step8_research/r3_multi_instance/scale_summary.json)
- [`artifacts/step8_research/r3_multi_instance/paired_runs.csv`](../artifacts/step8_research/r3_multi_instance/paired_runs.csv)
- [`artifacts/step8_research/r3_multi_instance/protocol.json`](../artifacts/step8_research/r3_multi_instance/protocol.json)

## 7. QPSO versus ALNS on the five-job instance

This is a matched-budget quality and runtime check, not a full algorithm-family
comparison.

| Control | Value |
|---|---|
| Seeds | 1, 2, 3 |
| Objective | distance + travel time + waiting, same evaluator |
| Evaluation budget | 2,000 per run |
| Wall-clock safety limit | 5 s |
| QPSO population | 10 |
| Decoding | QPSO uses the shared Step 7 decoder; ALNS uses discrete routes |
| Validation | independent Dijkstra validator plus evaluator recheck |

| Seed | QPSO best | QPSO gap | QPSO wall | ALNS best | ALNS gap | ALNS wall |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1575.0 | 0.0 | 2.618 s | 1575.0 | 0.0 | 0.158 s |
| 2 | 1575.0 | 0.0 | 2.940 s | 1575.0 | 0.0 | 0.158 s |
| 3 | 1575.0 | 0.0 | 4.509 s | 1575.0 | 0.0 | 0.165 s |
| **Mean** | **1575.0** | **0.0** | **3.355 s** | **1575.0** | **0.0** | **0.160 s** |

All six validator verdicts agree and all six runs are feasible. Both methods
match the certified five-job optimum on every seed. In this Python harness,
ALNS is about 20.9× faster in mean wall time on this tiny instance.

That runtime difference is **not** a general algorithmic ranking. ALNS is
evaluating direct discrete route mutations, while QPSO is decoding and
repairing continuous keys. The 5-job problem is also small enough that the
quality ceiling is easy to reach. The honest headline is: *on this instance,
quality ties; ALNS has far lower wall-clock overhead in this implementation.*

Evidence:

- [`artifacts/step9_research/qpso_vs_alns_5job.json`](../artifacts/step9_research/qpso_vs_alns_5job.json)
- [`artifacts/step9_research/evaluation_report.md`](../artifacts/step9_research/evaluation_report.md)

![Five-job quality and runtime comparison](figures/qpso_vs_alns_5job.png)

## 8. Evaluation-cost scaling

The scaling probe in
[`experiments/step8/benchmark_step8_evaluation_scaling.py`](../experiments/step8/benchmark_step8_evaluation_scaling.py)
measures the real decode + repair + `RouteEvaluator` path for one deterministic
candidate at each size. It is not a QPSO convergence experiment.

| Customers | Vehicles | Mean evaluation time | Single-probe feasible | Projected 20 particles × 100 evaluations |
|---:|---:|---:|---:|---:|
| 5 | 1 | 0.0772 s | 1.0 | 0.043 h |
| 10 | 2 | 0.5442 s | 1.0 | 0.302 h |
| 20 | 4 | 2.1616 s | 0.0 | 1.201 h |
| 40 | 7 | 5.1150 s | 0.0 | 2.842 h |

The 20- and 40-customer values are **not** full-solver feasible rates. They
show that the particular deterministic probe candidate remained infeasible
after bounded repair. Do not compare these zeros with the solver feasible rates
in the benchmark tables.

The useful engineering conclusion is that evaluation cost grows fast enough
that a 20-particle, 100-evaluation run is already a multi-minute job at 20
customers and a multi-hour job at 40 customers in this implementation. That is
why the committed QPSO/PSO research evidence uses small budgets and why ALNS
has a wall-clock advantage on the five-job fixture.

Evidence:

- [`artifacts/step8_research/evaluation_scaling/evaluation_scaling.csv`](../artifacts/step8_research/evaluation_scaling/evaluation_scaling.csv)

![Evaluation cost versus customer count](figures/evaluation_scaling.png)

## 9. Forecast layer: provenance and open result

The forecast-aware routing extension is not part of the headline QPSO/PSO
benchmark. Its calibration record is **mixed and not fully reproducible from
committed artifacts**:

| Source | Split | Nominal | Actual | Labels | Provenance |
|---|---|---:|---:|---:|---|
| `docs/step14_results.md` | validation | 80% | 80.7% | 540 | historical six-episode pilot; source artifact not committed |
| | held-out test | 80% | 52.1% | 747 | same |
| `artifacts/step14/forecast_cost_demo.json` | validation | 80% | 80.0% | 147,360 | recomputed from a 250-episode pilot; that corpus is no longer in the repository |
| | map-disjoint test | 80% | 76.4% | 147,666 | same |
| local `artifacts/forecaster_v2` (gitignored) | validation | 80% | 80.0% | 362k–380k | 3-epoch run on the v2 corpus; not committed |
| | test | 80% | 78.2–78.4% | 388k–394k | same |

The 52.1% and 76.4% figures are **not two measurements of the same
experiment**. They come from different pilots and different splits, and neither
has a committed raw-label artifact behind it. The local v2 run is also outside
the repository because `artifacts/forecaster_*/` is intentionally ignored.

The historical Step 14 report records a neural pilot that underperformed its
temporal baseline. The local v2 artifact has different MAE values on a
different corpus, so the two are not directly comparable. No forecast-accuracy
or interval-coverage number is used as a headline claim in this repository.
Treat the forecast layer as a causal, versioned interface with an open
model-quality question, not as a validated forecaster.

## 10. What the evidence does not show

- **No quantum advantage.** QPSO is a classical CPU algorithm with a
  quantum-inspired sampling rule.
- **No city-scale optimality.** The only certified optimum is the five-job
  fixture.
- **No universal QPSO superiority.** At 20 customers under the committed
  protocol, canonical QPSO did not beat matched PSO on average; at 30 customers
  the median direction favoured QPSO, but not significantly.
- **No full-adaptive-at-scale result.** The committed R2/R3 comparisons use
  canonical QPSO, not the full adaptive configuration used by the demo.
- **No statistical significance claim.** The paired samples are small (10
  seeds in R2; 15 pairs per scale in R3), many pairs tie, and the significance
  runner has no stored output in the repository.
- **No general ALNS optimality.** The 20-customer ALNS result has no certified
  optimum and no optimality gap.
- **No hard 5 s ALNS guarantee.** The observed mean runtime exceeds 5 s; the
  limit is checked between iterations.

These limits are part of the result, not a footnote to hide.

## 11. Reproduction status

The commands below are checked against the repository. Some older research
runners have drift; that is recorded rather than papered over.

### Works from the repository root

```bash
# Five-job exact MILP (rewrites its artifact and records new elapsed time)
python -m src.optim.milp_snapshot

# Five-job ALNS, 10 seeds
python experiments/step9/run_alns.py --evaluations 2000 --time-limit 5 \
  --seeds 1 2 3 4 5 6 7 8 9 10

# 20-customer ALNS
python experiments/step9/run_alns_20_customer.py --evaluations 2000 \
  --time-limit 5 --seeds 1 2 3 4 5 6 7 8 9 10

# Matched-budget QPSO vs ALNS on the five-job fixture
python -m src.optim.qpso_vs_alns --seeds 1 2 3 --max-evaluations 2000

# Canonical QPSO vs matched PSO on the five-job fixture
python -m src.optim.run_step8_research \
  --particles 20 --evaluations 100 --seeds 0 1 2 3 4 5 6 7 8 9

# Mechanism smoke test (not a scale benchmark)
python -m src.optim.run_step8_research \
  --conditions canonical adaptive_alpha local_attractor weighted_mbest \
               recovery full_adaptive \
  --particles 20 --evaluations 100 --seeds 0 1 2 3 4 5 6 7 8 9
```

The evaluation-scaling runner needs the repository on `PYTHONPATH` when
executed as a file, and accepts an output directory:

```bash
PYTHONPATH=. python experiments/step8/benchmark_step8_evaluation_scaling.py \
  --sizes 5 10 20 40 --repeats 3 \
  --output artifacts/step8_research/evaluation_scaling
```

### Archived campaign runners

The committed R2/R3 artifacts are the evidence of record. The checked-in
`experiments/step8/run_r2_qpso_vs_pso.py` and
`experiments/step8/run_r3_multi_instance.py` are not one-command reproducible
from the repository root:

- they import `src` without inserting the repository root;
- the R3 runner imports `run_step8_r2_experiment`, which is not present in the
  current tree;
- the R2 runner resolves its artifact root relative to the script directory,
  not the repository root.

Repairing those runners is a code change, outside the scope of this
documentation branch. Do not treat a fresh run as an exact reproduction of the
committed R2/R3 timings without first fixing and validating the runner path
contract.

### Tests

```bash
python -m pytest -q -m "not sumo"
```

`pytest` collects 811 tests. The `-m "not sumo"` selection deselects tests
marked `sumo`, which require a local Eclipse SUMO installation. The environment
captured in [`docs/environment.json`](environment.json) is Python 3.12.7 on
Windows 11 with SUMO 1.27.1; the repository also runs under the local Python
3.14 environment used for this documentation audit, but that is not a
substitute for a pinned reproduction environment.

## 12. Artifact map

| Artifact | Contents |
|---|---|
| `artifacts/step9_research/five_job_milp_reference.json` | certified MILP solve, route, lower bound, evaluator recheck |
| `artifacts/step9_research/five_job_enumeration_check.json` | exhaustive five-job cross-check |
| `artifacts/step9_research/alns_five_job/summary.json` | 10-seed ALNS summary |
| `artifacts/step9_research/alns_20_customer/summary.json` | 10-seed 20-customer ALNS, no certified optimum |
| `artifacts/step9_research/qpso_vs_alns_5job.json` | matched-budget QPSO/ALNS runs and validator verdicts |
| `artifacts/step8_research/r2_qpso_vs_pso/summary.json` | 20-customer QPSO/PSO summary |
| `artifacts/step8_research/r3_multi_instance/scale_summary.json` | multi-scale paired results |
| `artifacts/step8_research/evaluation_scaling/evaluation_scaling.csv` | evaluation-time probe |
| `docs/step14_results.md` | forecast calibration and neural-baseline negative result |

# QPSO: formulation, implementation, and matched PSO baseline

> **Scope.** “Quantum-inspired” describes the update rule. It does **not**
> mean that this repository runs on quantum hardware or establishes a quantum
> advantage. Every result below was produced by a classical CPU implementation
> of quantum-behaved particle swarm optimization (QPSO).

This document describes the QPSO implementation in
[`src/optim/qpso.py`](../src/optim/qpso.py), the adaptive mechanisms in
[`src/optim/qpso_mechanisms.py`](../src/optim/qpso_mechanisms.py), and the
matched classical PSO baseline in [`src/optim/pso.py`](../src/optim/pso.py).
Benchmark results and their evidentiary limits are in
[`BASELINES_AND_BENCHMARKS.md`](BASELINES_AND_BENCHMARKS.md).

## 1. What is being optimized

The benchmark problem is a capacitated vehicle-routing problem with time
windows (CVRPTW) on a directed road graph. A candidate plan assigns every
customer to one vehicle exactly once and orders the customers within each
vehicle. The route evaluator then maps each logical stop-to-stop transition to
a directed physical path and checks capacity, time windows, release times,
connectivity, and completeness.

The scalar objective in the five-job reference experiments is

$$
J = 1.0\,D + 1.0\,T + 1.0\,W + 0.0\,P_{\mathrm{svc}},
$$

where \(D\) is distance in metres, \(T\) is travel time in seconds, \(W\) is
waiting time in seconds, and \(P_{\mathrm{svc}}\) is service time. The
coefficients come from `RouteEvaluationConfig` and include the same snapshot
costs as the MILP reference. Because the coefficients are unit weights over
quantities with different units, the result is reported as an **evaluator
unit**, not as seconds or metres alone.

## 2. Search representation: a 2n-dimensional random key

QPSO itself is domain-agnostic. Routing enters through the Step 7
encoder/decoder in [`src/routing/route_encoding.py`](../src/routing/route_encoding.py).

For \(n\) customers and \(K\) vehicles, a particle is a vector

$$
x = (a_1,\ldots,a_n,\; o_1,\ldots,o_n) \in [0,1]^{2n}.
$$

- The first \(n\) **assignment keys** \(a_i\) choose a vehicle. The unit
  interval is divided into \(K\) equal fleet bins; key values outside
  \([0,1]\) are clipped. The right boundary belongs to the final vehicle.
- The last \(n\) **order keys** \(o_i\) order customers within their assigned
  vehicle. Lower keys are serviced earlier. Ties are resolved by customer ID
  and the customer’s position in the scenario.
- The decoder returns a complete `RoutePlan`. A bounded repair pass then
  applies customer-relocation moves to reduce evaluator violations. If repair
  changes the route, the engine stores canonical keys for the repaired plan so
  that the reported fitness is never attributed to stale coordinates.

This representation keeps the optimizer in a fixed-dimensional continuous
space while allowing the evaluator to remain the single source of truth for
route feasibility.

## 3. Canonical QPSO update

Let \(S\) be the population size and \(P_{p,d}\) the personal best of particle
\(p\) in dimension \(d\). Let \(B_d\) be the best personal best in the swarm
(the global best). The mean-best point is

$$
m_d = \frac{1}{S}\sum_{p=1}^{S} P_{p,d}.
$$

For each particle and dimension, the local attractor is

$$
C_{p,d} = \phi_{p,d} P_{p,d}
        + (1-\phi_{p,d}) B_d,
\qquad \phi_{p,d} \sim \mathcal{U}(0,1),
$$

and the canonical QPSO position update is

$$
X'_{p,d} = C_{p,d}
          \pm \alpha \left| m_d - X_{p,d} \right|
          \ln\!\left(\frac{1}{u_{p,d}}\right),
\qquad u_{p,d} \sim \mathcal{U}(0,1).
$$

The sign is chosen independently with probability \(1/2\), and \(\alpha\) is
the contraction–expansion coefficient. The implementation samples
\(\phi_{p,d}\), \(u_{p,d}\), and the sign from the optimizer-owned seeded
random generator; it clips the result to the configured bounds.

The repository’s **canonical** condition uses

$$
\alpha = 0.75,\qquad
m_d = \text{uniform mean of personal bests},\qquad
\text{no recovery}.
$$

This is the condition used in the controlled QPSO-versus-PSO comparisons
below. It is deliberately separated from the adaptive mechanisms.

### 3.1 Selection is feasibility-first

All particles are compared with the same rule:

1. a feasible result dominates an infeasible result;
2. between two results with the same feasibility status, lower fitness wins;
3. a difference within the configured tolerance is a tie.

The rule is implemented once in
[`src/optim/common.py`](../src/optim/common.py) and shared by QPSO and PSO. It
prevents an infeasible solution with a small numerical penalty from displacing
a feasible plan.

### 3.2 Budget accounting

The initial population consumes part of the evaluation budget. QPSO stops when
the exact evaluator-call budget is consumed; it does not silently exceed it.
For a population of 20 and a budget of 100, the run has four post-initialization
iterations. That is enough for a controlled smoke comparison, not for a claim
about long-run convergence at scale.

## 4. Adaptive mechanisms used by the demo

`AdaptiveQPSOConfig` exposes four independently switchable mechanisms. The
default configuration used by the web demo is the **full adaptive** variant;
the canonical benchmark condition disables all four.

| Mechanism | Canonical | Full adaptive |
|---|---|---|
| \(\alpha\) | fixed \(0.75\) | adaptive, clipped to \([0.45,0.95]\) |
| Mean best | uniform arithmetic mean | fitness-weighted exponential mean |
| Local attractor | \(\phi P + (1-\phi)B\) | \(0.45P + 0.35B + 0.20m\) |
| Recovery | none | stochastic burst after stagnation |

### 4.1 Adaptive contraction–expansion coefficient

Let \(d_{\mathrm{coord}}\) and \(d_{\mathrm{route}}\) be the normalized
coordinate diversity and route-signature diversity of the swarm. Define

$$
d = \tfrac{1}{2}(d_{\mathrm{coord}} + d_{\mathrm{route}}),
\qquad
s = \min\!\left(1,\frac{\text{stagnation}}{\tau}\right),
\qquad
p = \operatorname{clip}(\text{progress},0,1),
$$

where \(\tau\) is the stagnation patience. The blended signal and coefficient are

$$
r = 0.45p + 0.30d + 0.25(1-s),
$$

$$
\alpha = \operatorname{clip}\!\left(
\alpha_{\max} - r(\alpha_{\max}-\alpha_{\min})
+ \mathbf{1}_{s>0.5}\,0.25(\alpha_{\max}-\alpha_{\min})s,\;
\alpha_{\min},\alpha_{\max}
\right).
$$

Progress is set to 1 when an infeasible incumbent becomes feasible, otherwise
to the relative fitness improvement, capped at 1. A stalled swarm therefore
receives a bounded increase in exploratory pressure rather than a hard reset.

### 4.2 Blended attractor

The adaptive variant replaces the two-point attractor with

$$
C_d = 0.45P_d + 0.35B_d + 0.20m_d.
$$

The three weights are validated to be non-negative and sum to one. The
canonical condition ignores these weights and uses the standard two-point
attractor.

### 4.3 Fitness-weighted mean best

For personal-best fitness values \(f_p\), let \(f_{\min}=\min_p f_p\) and
\(f_{\max}=\max_p f_p\). When the fitness span is non-zero,

$$
w_p = \exp\!\left(-\frac{f_p-f_{\min}}{f_{\max}-f_{\min}}\right),
\qquad
m_d = \frac{\sum_p w_p P_{p,d}}{\sum_p w_p}.
$$

Better personal bests receive larger weight. If all personal-best fitnesses
are equal, the implementation falls back to the uniform arithmetic mean.

### 4.4 Stagnation recovery

Recovery becomes eligible when the stagnation counter reaches the configured
patience. With probability \(0.10\), the candidate receives a coordinate-wise
perturbation,

$$
X_{\mathrm{rec},d}
= X_d
+ \xi_d\,(m_d-X_d)
+ \eta_d,
\qquad
\xi_d \sim \mathcal{U}(-0.25s_r,\,0.25s_r),
\quad
\eta_d \sim \mathcal{N}(0,s_r^2),
$$

where \(s_r = 0.35\,(u-l)\) is the recovery scale times the search range. The
result is clipped to the same bounds. This is an exploration heuristic, not a
guarantee of improvement.

### 4.5 Default parameters

| Parameter | Value |
|---|---:|
| \(\alpha_{\max}\) / \(\alpha_{\min}\) | 0.95 / 0.45 |
| progress / diversity / stagnation weights | 0.45 / 0.30 / 0.25 |
| attractor weights \(P/B/m\) | 0.45 / 0.35 / 0.20 |
| recovery probability | 0.10 |
| recovery scale | 0.35 |
| canonical \(\alpha\) | 0.75 |

## 5. Classical PSO baseline

The matched baseline in [`src/optim/pso.py`](../src/optim/pso.py) is a
global-best PSO with an inertia schedule:

$$
v'_{p,d} = w(t)v_{p,d}
+ c_1 r_{1,p,d}(P_{p,d}-X_{p,d})
+ c_2 r_{2,p,d}(B_d-X_{p,d}),
\qquad
X'_{p,d}=X_{p,d}+v'_{p,d}.
$$

The baseline uses

- \(w(t)\) decreasing linearly from 0.90 to 0.40;
- \(c_1=c_2=1.49618\);
- independent \(r_1,r_2\sim\mathcal{U}(0,1)\) per coordinate;
- a velocity clamp at 20% of the search range;
- the same feasibility-first selection rule.

QPSO has no velocity or inertia term. Its movement is sampled from the
logarithmic distribution around the local attractor, and the mean-best point
couples every particle to the swarm’s personal-best distribution. PSO moves by
accumulated velocity toward personal and global bests. The two searches
therefore have different exploration geometry even when their budgets and
inputs are identical.

## 6. What is matched in the comparisons

The Step 8 comparison protocol deliberately matches:

| Control | QPSO | Matched PSO |
|---|---|---|
| Initial population | same per paired seed | same per paired seed |
| Population size | shared | shared |
| Evaluation budget | shared | shared |
| Seed | shared | shared |
| Bounds / encoding | shared 2n keys | shared 2n keys |
| Decoder and repair | shared Step 7 path | shared Step 7 path |
| Fitness and feasibility | shared evaluator | shared evaluator |
| Main difference | QPSO update | PSO velocity update |

R2 and R3 use **canonical QPSO**, not the full adaptive configuration. The
Step 8 R2/R3 artifacts therefore test the canonical update against PSO. No
committed artifact in this repository benchmarks full-adaptive QPSO against PSO
at the same scale. That is an open experiment, not a result.

## 7. Ablation variants

[`src/optim/qpso_variants.py`](../src/optim/qpso_variants.py) registers the
following conditions for controlled mechanism experiments:

| Variant | Adaptive α | Blended attractor | Weighted mbest | Recovery |
|---|---:|---:|---:|---:|
| `canonical` | no | no | no | no |
| `adaptive_alpha` | yes | no | no | no |
| `local_attractor` | no | yes | no | no |
| `weighted_mbest` | no | no | yes | no |
| `recovery` | no | no | no | yes |
| `adaptive_alpha_local_attractor` | yes | yes | no | no |
| `adaptive_alpha_weighted_mbest` | yes | no | yes | no |
| `adaptive_alpha_local_attractor_mbest` | yes | yes | yes | no |
| `full_adaptive` | yes | yes | yes | yes |

The suite runner is

```bash
python -m src.optim.run_step8_research \
  --conditions canonical adaptive_alpha local_attractor weighted_mbest \
               recovery full_adaptive \
  --particles 20 --evaluations 100 --seeds 0 1 2 3 4 5 6 7 8 9
```

This command is useful for a small-fixture mechanism smoke test. The
repository does **not** contain a committed aggregate ablation table, so this
document does not claim which mechanism improves performance. The registered
variants are implementation-ready; measuring them at scale is a separate
experiment.

## 8. Computational properties and honest limits

- QPSO is a **CPU metaheuristic**. The “quantum” part is the stochastic update
  distribution, not a physical qubit model.
- A QPSO evaluation includes decoding, bounded repair, and route evaluation.
  This is substantially more work per candidate than evaluating a discrete ALNS
  route in the same Python harness.
- The 20-customer QPSO-versus-PSO evidence uses 100 evaluations and four
  post-initialization iterations. It should not be extrapolated to long runs.
- The 5-job instance is small enough to enumerate (3,840 candidate plans). It is
  a correctness reference, not evidence that QPSO scales.
- No statistical significance is claimed for any QPSO-versus-PSO comparison in
  this repository. See the benchmark document for the exact sample sizes and
  mixed outcomes.

## 9. Source map

| Concern | File |
|---|---|
| Adaptive config and main loop | [`src/optim/qpso.py`](../src/optim/qpso.py) |
| α, attractor, mbest, recovery math | [`src/optim/qpso_mechanisms.py`](../src/optim/qpso_mechanisms.py) |
| Ablation variants | [`src/optim/qpso_variants.py`](../src/optim/qpso_variants.py) |
| Matched classical PSO | [`src/optim/pso.py`](../src/optim/pso.py) |
| Shared feasibility-first comparison | [`src/optim/common.py`](../src/optim/common.py) |
| Random-key decoder and repair | [`src/routing/route_encoding.py`](../src/routing/route_encoding.py) |
| Controlled experiment runner | [`src/optim/experiments.py`](../src/optim/experiments.py) |
| Independent validator | [`src/routing/validator.py`](../src/routing/validator.py) |

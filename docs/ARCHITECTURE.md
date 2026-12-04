# Architecture

Reference detail for libhmm's header layering, v4 template design, SIMD
dispatch strategy, distribution fit-quality tiers, model selection, and I/O
formats. AGENTS.md carries the guardrails (batch-API exception contract, FP
contraction and reproducibility, threading); this doc carries the orientation and reasoning
behind them.

![libhmm header layering](architecture-layers.svg)

Adjacency is the relationship: each band rests on the one below it. The
model headers sit between layers 3 and 4 because calculators and trainers
take a `BasicHmm<Obs>`; the orange column is used across layers, not stacked
in them.

### Header layer model (`include/libhmm/`)

Dependencies flow strictly downward:

| Layer | Path | Contents |
|-------|------|----------|
| 0 | `platform/` | SIMD CPU detection (`simd_platform.h`) |
| 1 | `math/` | Constants (`constants.h`), Bessel, digamma/polygamma (`psi_functions.h`), weighted stats |
| 2 | `linalg/` | `BasicMatrix<T>`, `BasicVector<T>`, `BasicMatrix3D<T>`; `linalg_types.h` defines `Matrix`, `Vector`, `ObservationList`, etc. |
| 3 | `distributions/` | `BasicEmissionDistribution<Obs>` abstract base (in `basic_emission_distribution.h`); 16 concrete distributions; `distribution_traits.h`, `emission_concepts.h` |
| 4a | `calculators/` | `ForwardBackwardCalculator`, `ViterbiCalculator` |
| 4b | `training/` | `BaumWelchTrainer`, `MapBaumWelchTrainer`, `ViterbiTrainer`; `BasicSegmentalKMeansTrainer<Obs>` with aliases `SegmentalKMeansTrainer` (scalar) and `SegmentalKMeansTrainerMV` (MV) |
| — | `io/` | JSON (`hmm_json.h`, recommended), legacy XML, `FileIOManager` |
| — | `performance/` | `TranscendentalKernels` (FB recurrence), `fb_recurrence_policy.h`, `simd_double_ops.h` (runtime-dispatch distribution batch kernels) |
| — | `detail/` | Internal: `simd_math_helpers.h` (shared SIMD math helpers) and `trig_cleanroom_data.inc` (its trig constants) — not installed; `log_utils.h` (shared log-space utilities for the calculators/trainers) — installed, since public headers include it |

Top-level headers sit between layers 3 and 4: `basic_hmm.h` (the
`BasicHmm<Obs>` model itself), `hmm.h` (`Hmm`/`HmmMV` aliases, clone/sample
helpers), and `topology.h` (structural transition masks —
`initialize_topology`/`enforce_topology` over `BasicHmm`, #46).
`libhmm.h` is the single umbrella include.

### v4 template parameterization

`BasicHmm<Obs>` and `BasicEmissionDistribution<Obs>` are the new v4 base types:

- `using Hmm = BasicHmm<double>` — scalar HMM (v3 API preserved)
- `using HmmMV = BasicHmm<ObservationVectorView>` — multivariate HMM (v4 addition); `ObservationVectorView = std::span<const double>`; emission slots start null and must be set explicitly
- `using EmissionDistribution = BasicEmissionDistribution<double>`

`Hmm` is non-copyable but movable. Default construction creates a 4-state model with `GaussianDistribution` emissions on the scalar path.

### SIMD strategy

SIMD compile flags (`LIBHMM_BEST_SIMD_FLAGS` = `-march=native` on GCC/Clang, CPU-probed `/arch:AVX512|AVX2|AVX` on MSVC) are applied **per-TU** to `LIBHMM_SIMD_SOURCES`—not globally—so non-SIMD code compiles at the platform baseline ISA. Since #58 (v4.4.0), that list holds only the distribution batch-override TUs: the FB calculators, BW/MAP trainers, and `transcendental_kernels.cpp` compile at baseline and reach their SIMD kernels through the dispatch table, so `LIBHMM_PORTABLE` costs them nothing.

There are two tiers of SIMD implementation:

- **Tier 2 (explicit intrinsics, runtime-dispatched)**: 11 of 16 scalar distributions route `getBatchLogProbabilities` through the `DoubleVecOps` dispatch table (`performance/simd_double_ops.h`). The table is built once at startup via CPUID and caches function pointers into 5 per-ISA TUs (`simd_double_ops_{scalar,sse2,avx2,avx512,neon}.cpp`), each compiled with a targeted flag rather than `-march=native`. The 5 remaining scalar distributions (Discrete, Poisson, Binomial, NegativeBinomial, Uniform) are tier-1 only. `ForwardBackwardCalculator` and `BaumWelchTrainer` reach their recurrence/accumulation kernels through the same table: `TranscendentalKernels` is a thin facade whose six kernels live per-ISA in the `simd_double_ops_*.cpp` TUs (#58), using the shared helpers in `detail/simd_math_helpers.h`.
- **Tier 1 (compiler auto-vectorization)**: Five scalar distributions remain tier-1 by design. Four of the five are blocked on **gather**, not on any missing transcendental:
    - **Poisson, Binomial**: the observation is an integer count, so the log-factorial terms are a **table lookup** (`math/log_factorial.h`, exact to k = 18, tabulated to k = 1023), not a transcendental call. Binomial never calls `lgamma` at all — `logBinomialCoefficient` is three lookups. The blocker is therefore the **gather** to index by k, the same one as Discrete below, and libstats settled empirically (its #33) that x86 hardware gather is too expensive to pay for; table kernels are a NEON technique, not an x86 one.
    - **NegativeBinomial**: genuinely needs a vectorized `lgamma`, and is the only one of the three that does. `log Γ(k + r)` has a continuous `r` so it cannot be tabulated, while `log k!` already is and `log Γ(r)` is a per-parameter constant — one `lgamma` per element. This is the single concrete case for a vectorized-lgamma dependency (e.g. corvus); size any such proposal against one distribution, not three.
    - **Discrete**: per-element integer floor + range check and table lookup by symbol index. Vectorizable in principle via AVX2 gather, but complex index arithmetic and no performance data justifying the effort.
    - **Uniform**: the entire batch evaluates to a single constant (log(1/(b−a))) inside bounds or −∞ outside. Already ~2 instructions per element; SIMD buys nothing.
  MV distributions (`DiagonalGaussian`, `FullCovGaussian`, `IndependentComponents`) call `getLogProbability(row_view(obs, t))` per timestep rather than a batch interface and are not in `LIBHMM_SIMD_SOURCES`.

`getBatchLogProbabilities(std::span<const double> obs, std::span<double> out)` is the SIMD interface: calculators call it once per state per `compute()` and consume a flat row-major buffer of log-emission values. Since v4.4.1 (#86) the precondition `out.size() >= obs.size()` is enforced: every concrete override and the CRTP fallback call `checkBatchSpans()` and throw `std::invalid_argument` on a short out span. The `DoubleVecOps` raw-pointer layer below it remains unchecked by design.

`detail/simd_math_helpers.h` is the single source of truth for vectorized log/exp/cos/sin/log1p helpers shared by the per-ISA distribution kernels and `TranscendentalKernels`. log/exp are SLEEF-derived (< 1 ULP). cos/sin are the clean-room quadrant-reduction kernel (#74, constants from `scripts/gen_trig_cleanroom_table.py`): faithfully rounded (max 1 ULP, mean ~0.03) for |x| ≤ 2²³, per-lane scalar libm fixup beyond, gated per tier against checked-in mpmath references in `tests/performance/test_trig_ulp_gates.cpp`. Tiny `log1p` inputs use a polynomial path for accuracy; general inputs reuse the shared vector log helper. The `log1p_batch` table entry is add-then-log with no small-|x| path — that is its documented contract (`simd_double_ops.h`; #77 closed 2026-08-19 with no in-library consumer found), and `log1p_inplace` is the entry that carries the polynomial path.

For the batch-API exception contract, the FP-contraction rule, and the
threading/parallelism contract, see the `## Architecture` section in
AGENTS.md — those are guardrails, kept there.

### Distribution fit quality

The weighted `fit(data, weights)` method is the Baum-Welch M-step. Fit quality varies by distribution:

- **Tier A — exact weighted MLE/EM**: Gaussian, Exponential, Poisson, Discrete, LogNormal, Pareto,
  Rayleigh, VonMises, Binomial, ChiSquared (Newton MLE), Gamma, Weibull, NegativeBinomial,
  Beta, StudentT (Newton/ECME)
- **Tier C — MOM (defensible in EM context)**: Uniform (fixed-range; MOM is exact for uniform support)

Priority M-step improvements are documented in `docs/GOLD_STANDARD_CHECKLIST.md`.

All `fit(data, weights)` implementations guard against near-zero weight by preserving current parameters (not calling `reset()`):
```cpp
if (sumW < precision::ZERO || std::isnan(sumW)) return;
```
`reset()` is called only for genuinely degenerate *data*. The three MV fits use the same guard (a subnormal `sumW` used to pass `<= 0.0` and overflow `1/sumW`). Known drift, tracked as an issue: LogNormal and Student-t normalise by the *total* weight while skipping out-of-support points, which deflates the fitted moments when such points carry weight.

### Model selection

`count_free_parameters(hmm)`, `compute_aic()`, `compute_bic()`, `compute_aicc()`, and `evaluate_model()` are declared in `include/libhmm/training/model_selection.h`.

### I/O

JSON is the recommended format—exact IEEE 754 round-trip, no external dependencies. Scalar: `save_json`/`load_json`. MV: `save_json_mv`/`load_json_mv` (v4 schema with `obs_type: "multivariate"`). Legacy XML (`XMLFileReader`/`XMLFileWriter`) is scalar-only and deprecated; retained for reading existing `.xml` files. Reference HMM files live in `samples/`.

### FP contraction audit (issue #70)

Moved here from AGENTS.md on 2026-09-07: this is the derivation behind the
one-line claim there, consulted when revisiting the decision rather than in
every session. The rule that governs *new* code — if you add a compensated
sequence it stops being safe — deliberately stays in AGENTS.md, because it
has to fire at the moment someone introduces one.

**FP contraction, and what libhmm does not promise** (issue #70). The build sets no `-ffp-contract` flag, so every TU takes its compiler's default — GCC `fast`, AppleClang `on`, MSVC/clang-cl `precise` (off). That is safe: the trig kernels (#74) carry compensated/EFT-style sequences — the (r, rlo) reduction recovers each subtraction's rounding error, and the cos core keeps 1 − u/2 as an exact head+tail pair — but every product feeding them is exact by construction (n·p_k under the 30-bit split; u·0.5 is power-of-two scaling), so fusing an exact product changes nothing and no proof depends on an intermediate rounding. Elsewhere there is no Kahan/Neumaier, no TwoSum/Fast2Sum, no `fma(a,b,-a*b)` residual trick to protect: `logSumExp` is the plain `max + log1p(exp(Δ))` form and the FB/BW reductions are plain accumulations. The `ln2_hi`/`ln2_lo` Cody-Waite splits in `log_pd`/`exp_pd` look like the hazard but are not — they compensate a *constant's* representation error, not an *operation's* rounding. Every deliberate fusion in these kernels is already an explicit `_mm*_fmadd_pd`/`fnmadd` intrinsic: fusion requested, never inferred.

**No bit-reproducibility claim.** libhmm claims none for likelihoods or trained parameters across compilers, platforms, or machines, and cannot: the tier dispatch itself prevents it. `TranscendentalKernels::sum_exp_sum2_minus_max` and its siblings accumulate into 8-, 4-, or 2-wide partial sums depending on which tier CPUID selects, so the summation tree and its rounding change with the CPU the binary runs on, at fixed compiler and fixed flags. `-ffp-contract=off` would therefore buy nothing here (unlike corvus, which needs it for its double-double primitives) while costing FMA in accumulations where fusion is accuracy-positive.

### Threading: how the current model was reached

Moved here from AGENTS.md on 2026-09-07. The *contract* — no production
threading, caller-level parallelism, what is and is not safe on a shared
instance — stays in AGENTS.md; this is the history behind it.

Threading is **not used** in the production path — a deliberate, settled decision since the Phase 4 refactor replaced the Plan-A `WorkStealingPool`-based hierarchy with per-distribution batch SIMD (Plan B). `ThreadPool` was subsequently moved out of the library entirely, from `libhmm/platform/thread_pool.h` into `tools/thread_pool.h`, since no production code (calculators, trainers, distributions, HMM core) ever instantiated it; today it is consumed only by two diagnostic tools in `tools/`. Reaffirmed 2026-08-19 when deciding issue #48 (parallel E-step accumulation): #48 moved to v4.5.0 gated on a measurement spike, and the supported model is **caller-level parallelism** — concurrent training of distinct model instances is a documented, TSan-tested contract (`basic_hmm.h` thread-safety Doxygen, `tests/test_concurrent_training.cpp`). Const evaluation on a shared instance is also safe (mutex-serialised double-checked cache fill in `distribution_base.h`); mutation is not.

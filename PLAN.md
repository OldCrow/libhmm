# libhmm — Plan / Status

## Decided [DERIVED]
- **Peer rule [user, 2026-11-02]:** libhmm depends on no other fleet
  library except corvus (the leaf), so never on libstats. The #106 spike
  stays corvus-only. libstats distributions could reach libhmm only
  through an optional bridge. Record: standards
  `records/FLEET-DESIGN.md` §2
  (https://github.com/OldCrow/standards/blob/main/records/FLEET-DESIGN.md),
  which also carries the [OPEN] proposals that affect v5.0.0: a
  log-likelihood-matrix inference core, the Emission concept, and the
  random-generator vocabulary.
- v4 template parameterization (`BasicHmm<Obs>`, `BasicEmissionDistribution<Obs>`)
  preserves the v3 scalar API via type aliases; multivariate support was added
  without breaking existing consumers.
- Two-tier SIMD strategy: 11/16 distributions runtime-dispatched via
  `DoubleVecOps`; 5 remain tier-1 by design (lgamma dependency, gather
  complexity, or trivial cost — see AGENTS.md Architecture for the
  per-distribution rationale).
- JSON is the recommended I/O format going forward; XML is deprecated,
  scalar-only, retained for reading existing files only.
- Threading is not used in the production path — this is a deliberate,
  settled decision, not an oversight. The Phase 4 refactor (v3.0.0-alpha)
  replaced a Plan-A four-level hierarchy (`WorkStealingPool`-based
  parallelism) with Plan B (per-distribution batch SIMD). `ThreadPool` was
  later moved out of the library entirely and into `tools/`, since no
  production code ever instantiated it — only two diagnostic tools
  (`analyze_overhead`, `debug_parallel`) use it, to measure thread-pool
  overhead empirically. **Reaffirmed 2026-08-19 when deciding #48**: the
  issue moved to v4.5.0, gated on a measurement spike (E-step share of
  train(), sequence-count crossover, comparison against restart-level
  parallelism). The supported model is caller-level parallelism —
  concurrent training of DISTINCT model instances is a documented,
  TSan-tested contract (basic_hmm.h Doxygen, test_concurrent_training.cpp);
  const evaluation on a shared instance is also safe (mutex-serialised
  double-checked cache fill, distribution_base.h); mutation is not. The
  corrected acceptance criteria and the prefix-sum-offset buffer design for
  any future implementation are recorded on the issue.
- Special functions (regularized incomplete gamma/beta, inverse erf) are
  implemented from public-domain references only — Abramowitz & Stegun, NIST
  DLMF, Lentz (1976), Winitzki (2008) — never Numerical Recipes, whose code is
  proprietary and non-redistributable. Keeps the distributed tree MIT-clean
  (`src/distributions/distribution_base.cpp`). Residual "Numerical Recipes"
  strings in `CHANGELOG.md` and `benchmarks/docs/` describe the external
  LAMP_HMM comparator only, not libhmm code, and are intentionally left as-is.
- [2026-09-28] Project skills live once, in `.claude/skills/`;
  `.agents/skills` is a tracked relative symlink to it, so agents that read
  that path (e.g. for adversarial review) get the same files. Edit only
  `.claude/skills/`. On Windows the symlink needs Developer Mode and
  `core.symlinks=true`, or git writes it as a text file [OPEN: check on
  Zen 4].
- **CI and tooling [2026-11-11]** (rules and incidents: CI House Style §1,
  §6, §8).
  - Runner labels all float on `*-latest`.
  - The canary runs weekly (Saturday 03:15 UTC); a `canary-report` job opens
    a "Canary failed" issue, or comments on the open one (#148).
    Saturday because macOS runners are least contended then; GitHub starts
    scheduled runs hours late.
  - A change to lint-tool pins only skips the build matrix (`changes` job).
  - The `precommit` job runs every hook on all files, not on changed
    files, on Python 3.12 (#151). Checking changed files only is how the
    cmake-format crash on Python 3.15 stayed hidden until #149 touched
    CMake, and how 9 of 10 CMake files drifted out of style.
  - gersemi replaces cmake-format (cmakelang 0.6.13, unmaintained);
    settings in `.gersemirc`. clang-format hook is v23.1.5, which formats
    the tree identically to v19.1.7.
  - The CMake reformat is squashed into `dea1645` (#151) and listed in
    `.git-blame-ignore-revs`. That file's entries are now full commit
    IDs: git rejects the whole file on an abbreviated one, so the two
    older entries had never taken effect.
  - `reviewdog/action-actionlint` stays at v1.83.0 or newer (#152); older
    versions fail intermittently with a 404 that is not a lint finding.
  - Dependabot updates the hook revs (`pre-commit` ecosystem).

## GitHub Synchronization [DERIVED]
Last reconciled against live GitHub state: 2026-10-12 (defect-hunt filing:
#112–#138 created and placed on milestones #7/#5/#8; #94/#99/#101 moved
#5→#8; milestones #7 and #8 created — see GitHub Milestones).
- GitHub is the collaborator-facing source for issues and milestones; this
  PLAN.md is the agent-facing durable project state. Keep both in sync.
- When creating, closing, reopening, retitling, or moving a GitHub issue or
  milestone, update this section in the same change set or note why it could
  not be updated.
- Reconcile this section against live GitHub state when either is true:
  (a) the task at hand involves reading the backlog to decide what to work
  on next, or creating/closing/retitling/moving an issue or milestone, or
  (b) more than 7 days have passed since the "Last reconciled" date above.
  Skip the check for tasks that don't touch the backlog or this file at
  all — a per-session or per-task refresh regardless of relevance is
  wasted effort in one direction and a rubber stamp in the other. Update
  the "Last reconciled" date whenever this section is actually re-checked,
  whether or not anything had drifted.
- Convention: open (actionable) milestones/issues are fully itemized here;
  closed/historical ones are summarized as counts only, since their content
  is immutable and retrievable on demand via `gh` — no need to keep it
  loaded in every session's context.

## GitHub Milestones [DERIVED]
Renumbered 2026-08-16 for the v4.3.0 release, on libstats' rule: a milestone
title names the version its work actually ships in, and no shipped work gets
relabelled with a version it did not ship in. The release contents went into a
NEW closed milestone (#3); the two feature milestones each moved up one minor
version. Milestone NUMBERS did not change, only titles — #1 is now v4.4.0.

- v4.3.0 — Numerical Correctness & Build Contract (CLOSED, #3): 0 open / 6
  closed — #63, #70, #72, #73, #75, #76. Shipped 2026-08-16.
- v4.4.0 — Training & Core Usability (CLOSED, #1): 0 open / 8 closed —
  #43, #44, #45, #46, #58, #74, #78, #80. Shipped 2026-08-19. #48 moved to
  v4.5.0 at release (see the Decided section's threading entry); #77 closed
  in the release commit via doc correction (zero consumers found). Per-issue
  design/outcome detail: the In Progress section below and each issue's
  closing comment.
- **Order of release (revised 2026-10-12 [user]): v4.4.1 (SHIPPED 2026-08-26)
  → v4.4.2 — Safety & contract patch (#7) → Fit accuracy & kernel hygiene
  patch (#5, corvus-independent, version at ship) → [corvus adoption spike →
  Post-corvus kernel patch (#8)] → v4.5.0 → (v5.0.0 unscheduled).**
  The 2026-10-12 defect hunt (docs/DEFECT_HUNT_2026-10-12.md) filed 27
  issues; splitting #5 into a corvus-independent patch and a post-corvus
  patch lets the crash cluster and the fit fixes ship without waiting on the
  spike, while the items that close against corvus (gammap, Bessel Tier 2,
  exp_pd, kTrigDMax, the Binomial lgamma path) wait with it.
  Reordered 2026-08-28 [user]: the second patch follows the corvus
  adoption spike because a go-decision closes #99 and the kTrigDMax half
  of #101 against corvus's elementary family (corvus #32) — so its old
  "v4.4.2" name was semver-unsafe and the milestone is renamed
  version-neutral ("Fit accuracy & kernel hygiene patch"; version
  assigned at ship; a spike no-go ships it earlier and untrimmed). The
  2026-08-21 rationale stands for the split itself: the second patch's
  items change fitted values in the last bits and #94 needs a benchmark
  pass first, so they must not gate the safety patch. Source-breaking
  items are parked on a named major.
- **corvus release for the spike [user, 2026-10-20]: libhmm adopts, and
  its adoption spike (#106) tests, the SAME corvus release libstats
  adopts.** That is corvus v1.2.0 since corvus split its next release:
  v1.1.0 ships correctness only, and the throughput work (#42 lever 1 and
  the rest) moved to v1.2.0. The spike's go/no-go is judged on v1.2.0.
  **[2026-11-27] The release is now corvus v1.2.1** (signed tag on corvus
  `77bd92b`): libstats v3.0.0 pins v1.2.1 [user], so by the rule above
  the spike tests v1.2.1. It is a patch on v1.2.0 with no result, bound
  or API change; a one-value call through a span no longer waits on the
  call before it (large on Zen 4 under Windows, a few percent
  elsewhere). Source: corvus `PLAN.md` and its release notes.
  **[2026-12-24] The release is now corvus v1.3.0** (signed tag on corvus
  `76dfd0d`). libstats v3.0.0 pins v1.3.0 [user, 2026-12-21], so by the rule
  above the spike (#106) tests v1.3.0. No result or bound moves from v1.2.1.
  What it changes for the spike:

  - **Scalar calls exist for all 27 functions.** #106 says corvus has no
    scalar form; that is out of date. The cold sites in Layer C can call
    `corvus::digamma(x)` directly, with no span of one. The bits and the cost
    are the same. NegativeBinomial's per-element `lgamma` still belongs in a
    batch.
  - **Write `corvus::erf(x)` in full,** and name the form when passing a
    function: every name now has an array form and a single-value form.
  - **Compiler floors rise.** corvus stops at configure below AppleClang 15,
    GCC 13, Clang 17 or MSVC 19.38. libhmm accepts AppleClang 14, GCC 12,
    Clang 14 and MSVC 19.30, so a go means raising libhmm's floors, or losing
    those compilers when corvus is on. Add it to the go/no-go.
  - **Flush-to-zero no longer changes corvus's results** on x86, or on AArch64
    with GCC or Clang. libhmm's own kernels are not covered.

  Source: corvus's release notes and `PLAN.md`; nothing here is measured in
  libhmm.

  #106's runbook pin (FetchContent `v1.0.0`) is the paper-half sizing,
  not the release under test. Fleet record: standards
  `records/CORVUS-ADOPTION-WORKPLAN.md`.
- v4.4.1 — Correctness patch (CLOSED, #4): 0 open / 10 closed — #81, #83,
  #84, #85, #86, #87, #88, #89, #90, #91. Shipped 2026-08-26 (PR #102, all
  nine CI legs green; exit criteria met). Session record: the v4.4.1
  Milestone Record section below.
- Fit accuracy & kernel hygiene patch (open, #5; renamed from "v4.4.2"
  2026-08-28 — ships after the corvus adoption spike, version assigned at
  ship; re-scoped 2026-10-12 to the corvus-INDEPENDENT accuracy patch,
  following v4.4.2): 15 open / 0 closed. Hunt additions: #118, #126, #129,
  #131–#138 (fit, sampler, moment, CDF-tail, posterior-drift and
  edge-contract fixes; map in docs/DEFECT_HUNT_2026-10-12.md).
  - #92 OPEN — Student-t centred scale step (both overloads).
  - #100 OPEN — LogNormal/Student-t effective-weight denominators; gammap
    series tolerance.
  - #93 OPEN — delete the NEON non-AArch64 `#else` block. Confirmed
    2026-08-23 on the M1: the block (simd_double_ops_neon.cpp:607-808) is
    unreachable in every CMake configuration — SimdDispatch.cmake adds the
    TU only on aarch64/arm64, and the preprocessed TU contains no line
    markers from it; deletion is safe.
  - #108 OPEN (filed 2026-09-19) — adopt line coverage, measured
    correctly from the start: libhmm has none, and libstats#152 shows the
    four ways to get it wrong (excluded tests, third-party denominator,
    unreachable per-tier SIMD TUs, silently ignored capture errors). Port
    the configuration after libstats#152 settles lcov-vs-gcovr. CI-only,
    independent of the corvus spike. Fleet coverage scope [user]:
    libstats + libhmm only.
  Exit: per-tier accuracy tests for #92/#100; every hunt fix lands with a
  guard shown failing first.
- v4.4.2 — Safety & contract patch (open, #7, created 2026-10-12): 14 open /
  0 closed — #112 (MAP-BW static_cast crash), #113 (fit weights size),
  #114 (SegKM empty lists), #115 (clone/copy cache race), #116 (Binomial
  O(n) table — the n cap and JSON bound half; lgamma half is #8), #117
  (moved-from crash), #125 (VonMises sampler hang), #119 (JSON positional
  keys), #120 (validation parity), #121 (subnormal round trip), #122
  (non-finite obs in SegKM/kmeans_init; topology after train), #123 (legacy
  I/O minor), #124 (dispatch mutant, traits test, timing labels), #139 (the #88 cast guard
  survives mutation on x86 as its commit predicted — verify on the AArch64
  leg or make it ISA-independent). Exit:
  nine CI legs green with the new guards; no number-changing fit fixes here.
- Post-corvus kernel patch (open, #8, created 2026-10-12; sequenced after
  the spike, version at ship): 7 open / 0 closed — #99 (`exp_pd` edge
  contract), #103 (erfinv beyond erf saturation; hunt added errors up to
  0.0093 near y=1 — corvus ships an audited erfinv), #94 (`LIBHMM_SIMD_SOURCES` trim AFTER its benchmark pass; the
  #93 dead-block deletion stays on #5), #101 (review backlog incl. the
  kTrigDMax duplicate), #127 (gammap near x≈a), #128 (NegBin/Poisson CDFs),
  #130 (Bessel Tier 2, digamma/trigamma). A spike go closes most against
  corvus; a no-go fixes them in place. Exit: #94 benchmark delta recorded
  here.
- v4.5.0 — Algorithm Coverage (open, #2): 6 open / 0 closed.
  - #47 OPEN — feat: GMMDistribution — Gaussian Mixture Model emission for multimodal states.
  - #48 OPEN — perf: parallel E-step accumulation (moved from v4.4.0
    2026-08-19; gated on a measurement spike — see Decided section).
  - #51 OPEN — feat: online/streaming forward calculator — incremental α update for real-time inference.
  - #52 OPEN — feat: N-best Viterbi decoding — return top-k most probable state paths.
  - #97 OPEN — `sample()` → `validateInitialized()` (additive); the
    `sample_mv` rename half moved to v5.0.0.
  - #96 OPEN — third configure branch for non-x86/non-AArch64 (additive).
  - Milestone description updated 2026-08-28 to include #48/#96/#97
    (was flagged [OPEN] here since 2026-08-26).
- v5.0.0 — API (open, #6, unscheduled): 2 open / 0 closed.
  - #95 OPEN — `train()` semantics (`step()`/`train()` split or callback);
    topology guidance depends on it.
  - #98 OPEN — `FileIOManager` trim to the two used functions.
  - plus the `sample_mv` → camelCase rename from #97. Coordinate the
    pylibhmm pin when this opens.

## GitHub Issues Without Milestone [DERIVED]
- Open issues without milestone:
  - #50 OPEN — feat: Hidden Semi-Markov Model (HSMM) with explicit duration distributions.
  - #53 OPEN — feat: Input-Output HMM (IOHMM) — covariate-conditioned transition probabilities.
  - #106 OPEN — corvus adoption spike (the gate for milestone #8, so it
    carries no milestone itself). #103 moved to #8 on 2026-10-12.
  - #150 OPEN — quality: Windows ARM64 (MSVC) is untested; target
    detection reads the build host (filed 2026-11-11 out of #149). With no
    toolchain file `CMAKE_SYSTEM_PROCESSOR` names the host, so an x64→ARM64
    cross build selects the x86 kernels and fails loudly. Asks first
    whether the target is supported at all. Native verification is
    possible on the Windows 11 ARM VM (Parallels on the M1, about half the
    M1's CPU and RAM) and, in CI, on the hosted `windows-11-arm` runner
    (standard tier; 4 cores / 16 GB for public repos, VS 2026 image —
    confirmed against GitHub docs 2026-11-11; CMake and the MSVC ARM64
    components on the image are unconfirmed). Bring it up on the VM first.
    Same family as #96.
  - (The 2026-08-21 review issues #81, #83–#101 are all milestoned — see
    GitHub Milestones above.)
  - #77 CLOSED 2026-08-19 — resolved via option (b), doc correction, in the
    v4.4.0 release commit. Call-site audit found ZERO consumers of the
    log1p_batch table entry (StudentT/Beta inline their own log1p;
    log1p_inplace has its own entry by #58 design), so the 5-tier kernel
    upgrade (option a) is deferred until a consumer needs small-|x| relative
    accuracy — reopen or refile if one appears.
- Closed issues without milestone: 20 as of 2026-07-18. Note #63/#70/#72/#73/
  #75/#76 were moved ONTO the new v4.3.0 milestone at release, so they are no
  longer in this section; their detail lives in Numerical Defect Triage below.
  Fetch the full closed-unmilestoned list via `gh issue list --state closed
  --json number,title,milestone -q '.[] | select(.milestone == null)'` if ever
  needed.

## v4.4.1 Milestone Record [DERIVED]
### Shipped 2026-08-26 (developed on dev/v4.4.1, merged via PR #102)
Ten defensive-review fixes, three parallel worktree sub-agents (distributions
/ I/O / SIMD-platform, disjoint file sets), coordinator QA before push.
Red-before-green demonstrated for every regression test where reachable;
recorded exceptions: #86 (pre-fix run IS heap corruption — reproduced as
STATUS_HEAP_CORRUPTION), #89's 200000-states case (320 GB commit; reasoned),
#88 on x86 (UB invisible — CVTTSD2SI's INT_MIN coincidentally routes to the
reject path; the macOS/AArch64 CI leg is the discriminating run and passed),
#83 contract asserts (pass on any conforming host; the mask-value guard was
shown red under a one-bit perturbation instead).
Durable findings beyond the issue texts:
- #87's issue-text repro was non-discriminating (`checked_size` already
  rejected it); the landed discriminator is
  `JsonReader.ReadDoubleDoesNotReadPastViewBounds`.
- #81's pre-fix red reproduced only on the SSE2 tier under MSVC/Zen 4 —
  AVX2/AVX-512 codegen happened to preserve the sign there; fix applied to
  all four tiers per spec, NEON validated by the macOS leg.
- #86's guard also replaced the Release-no-op `assert` in the CRTP default
  (distribution_base.h): all 16 concrete overrides + fallback now throw.
- #88's fix additionally covered `DiscreteDistribution::setProbability`
  (same pattern, same class), and NegBin `fit()` now keeps k as double
  throughout; Poisson CDF gained a castless normal-approximation branch for
  k > INT_MAX.
- One CI iteration: missing `<cstring>` for `std::memcpy` in a new test —
  MSVC/AppleClang provide it transitively, libstdc++ does not, so all four
  Linux legs failed one compile. Countermeasure used before the re-push and
  worth repeating: `g++ -fsyntax-only` over every changed TU with the local
  mingw g++ (libstdc++) catches this class on this Windows machine.
- check_cxx_compiler_flag with a space-separated two-flag string verified
  empirically to work under g++ (with a bogus-flag control) before trusting
  the #83 CMake probe change.

## v4.4.0 Milestone Record [DERIVED]
### Shipped 2026-08-19 (developed on dev/v4.4.0, merged to main at release)
- **#58 and #74 are COMPLETE on dev/v4.4.0** (2026-08-18). Full
  design/decomposition record: this section's text at
  commit cd1b141 (git history); outcome detail in Numerical Defect Triage
  below. Sub-agent decomposition ran T0-T4 (design/verify here, three Sonnet
  implementation agents); two agent errors caught by verification: the NEON
  relocation landed in the non-AArch64 #else stub section (masked on every
  x86 leg, broke every macOS link), and a corvus AGENTS.md rule ("MSVC caps
  at AVX2") leaked into a brief — countermeasures recorded in session memory.
- **#45 COMPLETE on dev/v4.4.0** (2026-08-19). Both pre-implementation design
  points settled as recorded here:
  - "Randomise emissions from prior" → **random-subsample refit**. No prior
    machinery exists and a per-family randomise() virtual was out of scope.
    Scalar restarts refit each state via the existing unweighted fit() on a
    small random subsample (with replacement, m = clamp(pool/(4N), 2, 32)) of
    the pooled observations — small samples carry the variance that makes
    starts diverse; large subsamples would fit every state to near-identical
    pooled statistics. MV restarts run kmeans_init() with fresh k-means++
    seeding, per the issue. π/A keep their cloned values (first E-step
    re-estimates them once emissions differ).
  - 90%-of-seeds acceptance → **made structural, not statistical**. Restart 0
    trains from the caller's current parameters unrandomised, so
    fit_best_of_n ≥ single run holds by construction (the single run IS one
    of the candidates). The acceptance test asserts that deterministic
    invariant on every platform; the separate multimodal-recovery test uses
    10σ-separated modes from a symmetric-emissions trap (a fixed point plain
    EM cannot leave) with margins wide enough for any conforming RNG stream.
  - Per-restart exceptions discard that restart; rethrown only if all fail.
    Restarts serial; parallel execution deferred to #47's ThreadPool work.
- **#46 topology COMPLETE** (d951172). **#48 decided 2026-08-19**: moved to
  v4.5.0; b026b16 documents and TSan-tests the thread-safety contract
  instead (see the Decided section's threading entry).
- Milestone emptied, dev/v4.4.0 merged to main, v4.4.0 released at 831997c.
  Record closed.

## Numerical Defect Triage (2026-08-16) [DERIVED]
**#72, #73, #75 and #76 are FIXED and pushed** (84bc997, 5274c6d, 819f4d8).
CI green on all 9 jobs at 819f4d8, with both tiers exercised: the Linux legs
run Tier 1 (the installed-consumer check reports it), macOS runs Tier 2.

#74 remains open; that is a scope call recorded below, not neglect.

Three accuracy defects were found by carrying libstats' closed
`spike/corvus-bessel` findings across to this repo, rather than by running a
spike here. libhmm's `math/bessel.h` and libstats' `core/bessel.h` share a
design — the same two-tier `LIBHMM_HAS_CXX17_BESSEL` / A&S split, the same
`x > 700` asymptotic — so libstats' measurements transferred directly and were
then re-confirmed here against mpmath at dps 60 and against real
`std::cyl_bessel_i`.

All three are **independent of the corvus adoption question**: they are
in-repo defects in code libhmm owns, and adopting corvus would close none of
them outright (#73 in particular cancels regardless of how accurate the
Bessel ratio is — the defect is the formulation).

- **#72 / #73 — DONE 2026-08-16.** #72 was a two-term extension of the
  asymptotic bracket (≤ 0.79 ULP over x ∈ [700, 20000]). #73 had a hard-bug
  half (NaN above κ = 713.99, reachable through `fit()` on concentrated
  angles, since `kappa_from_r_bar` returns 1e6 for R̄ ≥ 1) and a conditioning
  half, both closed by `detail::one_minus_bessel_ratio` — a tier-independent
  series above κ = 30 (≤ 2 ULP) and the direct form below it (≤ 52 ULP).
  **The residual bound is the direct branch, and it is not improvable in
  place**: 52 ULP is the 2κ amplification acting on correctly-rounded inputs,
  and the series diverges below κ ≈ 25, so nothing sits between them. Record
  that before anyone re-opens it looking for a tighter crossover.
- **#76 — DONE 2026-08-16.** Tier 1 forwarded straight
  to `std::cyl_bessel_i`, whose domain is x ≥ 0. The implementations disagree
  outside it: libstdc++ throws `std::domain_error`, MSVC's STL returns the
  even/odd continuation that Tier 2 also implements. Because the wrappers are
  `noexcept`, the libstdc++ throw reaches `std::terminate` — an abort a
  consumer cannot catch. Fix normalizes the sign in the Tier 1 wrappers so
  both tiers hold one domain. Verified under libstdc++ (mingw g++ 15, the same
  standard library as the failing CI legs) and MSVC 47/47 locally.
  **This was the #75 fix doing its job**: the `I₀(-2) == I₀(2)` assertion has
  been in the suite all along and states the intended contract; it simply
  never exercised Tier 1. It turned `main` red for one commit, which is the
  correct outcome and not a reason to soften the guard. Expect more of this
  shape — defects that were always there and are only now reachable by a test.
  The follow-up sweep folded into the #74 pass (done 2026-08-18): the C++17
  special-math family — the only `std::` math functions that throw — appears
  ONLY in `math/bessel.h`, and every call site there is |x|-normalized by
  this fix; overflow (κ > ~713) returns inf without throwing and the #73
  ratio/log-split paths avoid it anyway. No other `noexcept` wrapper in the
  repo fronts a throwing `std::` function.
- **#75 — DONE 2026-08-16. Found while writing #72's tests, and it is why #72
  survived.** `LIBHMM_HAS_CXX17_BESSEL` was `PRIVATE` to `hmm_objects`, so no
  test TU had ever compiled Tier 1 — the existing `BesselFunctions.*` tests
  exercised the A&S fallback on every platform, which is why their tolerances
  are 1e-4…1e-7. It was also an ODR violation and it reached installed
  consumers. Now a generated `libhmm/config.h`; the convention is recorded in
  AGENTS.md CMake standard, since it applies to any future configure-time fact
  a public header branches on.
  **The durable lesson is about the guard, not the fix**: a one-sided
  assertion ("Tier 2 is within 1.6e-7") passes on a Tier 1 build too, so it
  cannot detect the regression. Both guards decide independently, via
  `__cpp_lib_math_special_functions`, whether the compiler has the C++17
  special math functions and require libhmm to agree — and the test was
  confirmed to fail against the pre-fix build before being trusted.
  Scope note: `LIBHMM_HAS_CXX17_BESSEL` was the *only* compile definition in
  the entire build, so the "audit whether other PRIVATE definitions leak into
  public headers" half of the issue is closed rather than deferred.
- **#74 — DONE 2026-08-18 on dev/v4.4.0, jointly with #58.** The oracle/
  ULP-gate prerequisite was built rather than deferred: self-checking mpmath
  generators (scripts/gen_trig_cleanroom_table.py, gen_trig_ulp_vectors.py),
  checked-in correctly-rounded references (5000 points + specials, incl. a
  near-k·π/2 stress walk), and per-tier gates calling the per-ISA batch
  symbols directly (tests/performance/test_trig_ulp_gates.cpp). The kernel is
  libstats' clean-room quadrant-reduction cos ported to all four tiers, plus
  sin_pd/sin_batch from the quadrant table. Measured (Zen 4, MSVC): max 1 ULP
  / mean ~0.03 ULP on scalar, SSE2, AVX2, AVX-512 — the max-1 points are
  near-midpoint cases (≥ 0.40 ULP from the nearest double, so not exact
  ties) that the platform libm also misses by exactly 1 (verified
  against mpmath), i.e. the kernel is faithfully rounded. NEON measured
  NATIVELY 2026-08-23 (Mac Mini M1, AppleClang 21, Release): max 1 ULP /
  mean 0.028 (cos) and 0.028 (sin) on the 5000-point set, dispatched
  results bit-identical to the NEON tier, specials within budget —
  same envelope as the Zen 4 tiers; full suite 51/51 on that run.
  Old kernel was ~2e-10 absolute (~9×10⁵ ULP). Gate-can-fail verified: a
  one-bit coefficient perturbation drives the gate to ~98 ULP and red.
  VonMisesDistribution.BatchMatchesScalar tightened 1e-9 → 1e-12.

## Known Gaps [OPEN]
- Distribution fit-quality improvements: see docs/GOLD_STANDARD_CHECKLIST.md
  for the prioritized list (this file doesn't duplicate it; confirmed
  2026-07-14 that its scope is narrowly fit-quality/interface-completeness
  tracking only, with no broader project task-tracking that should move
  here instead).
- clang-tidy CI job (advisory, non-blocking, `continue-on-error: true`)
  per the #62 decision; the build-integration option is
  `LIBHMM_ENABLE_CLANG_TIDY` (`OFF` by default) after the Phase 3A option
  rename. Six checks were
  disabled in `.clang-tidy` as architecturally mismatched with libhmm's
  design (pragma-once convention, intentional SIMD intrinsics/pointer
  arithmetic, the v4 template+virtual pattern, a false-positive move-ctor
  idiom); see AGENTS.md CI/Validation for the full rationale.
  **#63 CLOSED 2026-08-16** — 69 `[[nodiscard]]` attributes across the three
  linalg headers, and the cluster is now gone.
  **The "~1344 residual warnings" figure was an artefact and is retired.**
  `run-clang-tidy` re-reports each header diagnostic once per including TU, so
  one flagged line in a widely-included header shows up 20+ times; the private
  `BasicMatrix3D::index()` helper alone accounted for 23 of them. Counting
  unique `file:line:col + check` tuples, the real residual is **86 sites**,
  led by `modernize-use-auto` (16) and `modernize-concat-nested-namespaces`
  (9) — all mechanical, none architectural. Always de-duplicate before
  quoting a count from that job.
  That changes the #62 decision materially: promoting clang-tidy to blocking
  was deferred on an apparent scale problem that does not exist. 86 mechanical
  sites is a tractable target, so it is now a scheduling question. Worth
  reopening #62's assessment rather than waiting on "a few noise-free
  cycles".
- JOSS submission deferred (2026-07-19): JOSS rejected the paper for
  insufficient open-source/research uptake of libhmm (newer scope
  requirement), with an explicit invitation to resubmit once the library
  is in use in open-source or research projects. PR #20 closed without
  merging. The `joss-paper` branch was replaced by the tag
  `archive/joss-paper` (ff58330) on 2026-11-11. Published arXiv paper:
  arXiv:2605.29208 (v2, 2026-06-13), source tagged `arxiv-v2` at the same
  commit. Resubmission checklist when uptake exists: recreate the branch
  (`git switch -c joss-paper archive/joss-paper`; JOSS accepts submission
  from a named branch), merge `main` into it, refresh benchmarks, figures
  and version references, gather citation/usage evidence (CITATION.cff on
  `main` supports this), open new PR + JOSS submission.
- AGENTS.md context trim, complete.
  Raised by the 2026-09-07 fleet-wide AGENTS.md audit (durable vs
  on-demand context). AGENTS.md is imported eagerly by CLAUDE.md, so all
  of it is paid in every session in this repo; docs/ costs nothing until
  read. Sizes measured, line numbers current as of that date.
  - [DONE 2026-09-07] AGENTS.md:142-148 — the FP-contraction audit (#70) and
    the threading history (Plan A -> Plan B, `ThreadPool` moved to `tools/`,
    #48 deferred) moved to `docs/ARCHITECTURE.md`. Actual saving 1,283 B, not
    the ~3,100 B estimated: reading the block showed roughly a third of it is
    normative rather than derivation, and that part deliberately stayed —
    the no-bit-reproducibility contract, the rule that adding a compensated
    sequence voids the audit (it has to fire at the moment someone writes one),
    and the threading contract for callers. Only the derivations moved. The
    estimate had treated the whole block as movable; take future byte counts
    from this audit as upper bounds.
  - [DONE 2026-09-07] `### Tool prerequisites` — the clang-format /
    cmake-format / pre-commit / cppcheck / mpmath install commands moved to
    `docs/CROSS_PLATFORM.md`, not `docs/STYLE_GUIDE.md` as first suggested:
    they are per-OS setup, which is what CROSS_PLATFORM covers and where the
    reading map already routes build setup. 575 B moved, 459 B net.
  - [DECLINED 2026-09-07] `### CMake standard`. Re-read: it is already a
    three-line pointer to `docs/CROSS_PLATFORM.md` with a topic list in
    parentheses; trimming that parenthetical would save ~80 B and make the
    pointer less useful. The rest of the section is the config-header rule,
    which stays — see below.
  - [DECLINED 2026-09-07] consolidating the config-header rule into
    CMAKE-HOUSE-STYLE.md. It is stated near-verbatim here and in
    libstats/AGENTS.md, and §7 of the standard already carries the fleet rule
    — but both local copies add repo-specific substance (here: why a PRIVATE
    definition is an ODR violation, that `LIBHMM_HAS_CXX17_BESSEL` is the only
    such fact, that `consumer_example` asserts the installed tier two-sidedly)
    and it is a short, high-consequence rule that #97 already violated once in
    libstats. Unlike the wheel contract, this one earns its duplication.

## Cross-Repo Dependencies [OPEN]
pylibhmm consumes this repo via `FetchContent` against a pinned release
tag, with a local-source-tree override for side-by-side development.

**The pin value is deliberately not restated here.** `GIT_TAG` in
`pylibhmm/CMakeLists.txt` is the single source of truth; a copy in this
repo has no way to notice when it goes wrong, and a previous copy here
did exactly that (asserted a one-release lag that did not exist, and
prescribed a bump that had already happened). Read the pin from that
file — never from this one.

The invariant this repo owns: before cutting a new release or making a
breaking API change, check pylibhmm's pin and coordinate the bump.
Option renames count as breaking for this purpose (pylibhmm stopped
force-setting libhmm options at its v4.3.0 bump, but a rename still
changes what a consumer may pass). Staleness of the pin itself is
checked mechanically by pylibhmm's weekly CI canary (its issue #15),
not by prose in either repo.

[OPEN] **Whether libhmm adopts corvus as a dependency is undecided**, and the
decision is tracked in `corvus/PLAN.md`, not here — same rule as the pylibhmm
pin. State as of 2026-08-16, recorded so a session does not re-derive it:

- corvus is at v0.5.0 with a core/generator/test freeze; only machine-blocked
  legs (Kaby, M1 quiet bench) stand before v1.0.0. Nothing here gates on it.
- **libstats has already settled adoption as intent**, on the strength of the
  wider special-function surface rather than any single family. Its spike
  established the mechanism cross-repo: clang-cl-built corvus links into an
  MSVC consumer, the dispatch tier follows the compiler that builds corvus's
  TUs (not the delivery mechanism), and AVX2 vs AVX3_ZEN4 corvus produce
  byte-identical output. A libhmm spike would not need to re-answer any of it.
- **The libhmm case is different from libstats' and stronger.** libstats'
  spike targeted eight cold scalar Bessel call sites — an accuracy win, not a
  throughput one, and explicitly not enough to justify a dependency on its
  own. libhmm's case is `lgamma`, and it is ONE distribution, not three:
  AGENTS.md Architecture (corrected 2026-08-16) records that Poisson and
  Binomial are blocked on the table-lookup gather, not on lgamma; only
  NegativeBinomial genuinely needs a vectorized `log Γ(k + r)`. So the
  throughput case is one distribution moving from a scalar loop into the
  per-state, per-`compute()` batch path — size any adoption proposal
  against that, plus the accuracy surface below. corvus ships exactly that
  kernel, audited per tier, MIT, portable via Highway.
- **The two-dispatch question is SETTLED by #58 (shipped in v4.4.0).**
  libhmm dispatches through its own CPUID-built `DoubleVecOps`
  function-pointer table across five per-ISA TUs; corvus brings Highway's
  own runtime dispatch. Since #58 the FB/BW/transcendental path also runs
  through the table, so corvus would slot behind `DoubleVecOps` table
  entries like every other kernel, with Highway's dispatch internal to
  corvus's TUs. A spike does not need to reopen this.
- Secondary surface, beyond lgamma: digamma/trigamma (`psi_functions.h`,
  ~2e-14), incomplete gamma/beta and erfinv (`distribution_base.cpp`), and
  i0/i1 — all four are in corvus's audited set.

**Paper half of the spike DONE 2026-09-17 (away from the fleet) — #106
carries the full record; this is the state.** Inventory of all 22
`DoubleVecOps` kernels by how they consume a transcendental: 6 are
span-shaped drop-ins (`log/exp/cos/sin/log1p_batch`, `log1p_inplace`),
10 distribution kernels use `log_pd`/`cos_pd`/`exp_pd` IN-REGISTER inside
the per-lane polynomial (1 temporary to stage, 2 for weibull and beta),
3 reductions use `exp_pd` inside logsumexp. corvus has no register-level
entry point by design, so **no go retires `simd_math_helpers.h`
wholesale** — at most it shrinks to `exp_pd` for the three reductions,
and the trig tables retire only if `vonmises_batch` is staged. Every
scalar special-function site is cold except `NegativeBinomial`'s
per-element `std::lgamma(k + r)` — the single throughput case, as the
2026-08-16 note said. Adoption is three independently decidable layers
(A drop-ins, B staged kernels per measurement, C special functions), with
pre-registered per-tier criteria: GO = NegBin ≥ 2× via corvus lgamma on
≥ 2 tiers ∧ all gates pass unchanged ∧ pylibhmm chain builds; PARTIAL =
accuracy-only adoption; NO-GO otherwise. Honest limits recorded: #99
closes only for `exp_batch` (its named site `accumulate_exp_sum2_bias`
keeps `exp_pd`); the kTrigDMax half of #101 closes only with staged
vonmises. New hypothesis H2 for the fleet: vectorized `lgamma(k+1)` may
beat the `log_factorial` gather on x86, promoting Poisson/Binomial too.
Dependency cost is the libstats record verbatim; pylibhmm's Windows wheel
job fits (9 + ~11 min of 30). Fleet-half runbook on #106.

## Local Machine State [DERIVED]
2026-11-11, fourth fleet machine, no libhmm run yet: MacBook Pro 9,1
(i7-3820QM Ivy Bridge: AVX, no AVX2, no FMA), Linux Mint 22.3, glibc
2.39, GCC 13.3 and clang 17/18 installed. Source: corvus #101 and corvus
`PLAN.md`. This entry was written on the Zen 4 box from a source read;
nothing below was built or run on the machine. It does not block #106 or
the corvus v1.2.0 pin.

Read from source [DERIVED]:
- The runtime kernel TUs are SSE2, AVX2, AVX-512, NEON and scalar
  (`src/performance/`). There is no AVX1 kernel, and
  `simd_double_ops_avx2.cpp` is built `-mavx2 -mfma`.
- GCC/Clang builds pass `-march=native` unless `LIBHMM_PORTABLE` is set
  (`cmake/SimdDispatch.cmake`).
- corvus dispatches its 128-bit `SSE4` target on this CPU and takes the
  non-FMA Dekker path there (corvus #101).

Inferred, verify on the Linux machine [OPEN]:
- That this CPU dispatches the 2-wide SSE2 kernels. Confirm with
  `simd_inspection` (compile time and runtime) before recording any
  result.
- That `-march=native` here yields AVX without FMA across the library,
  making this the first fleet build with no fused accumulations.
  AGENTS.md states fusion is accuracy-positive in those sums and claims
  no bit-reproducibility, so the tolerance-based tests are expected to
  pass, not shown to. Run ctest and the #74 ULP gates natively and
  record the counts and the max/mean ULP as the entries below do.
- That the #106 spike is lane-neutral here: libhmm SSE2 and corvus SSE4
  are both 2-wide, so the comparison would isolate kernel cost from lane
  count. An optional extra data point for the spike, not a requirement.
- That a local GCC/clang build catches the Linux-only compile failures
  that so far surface in CI (AGENTS.md records one that failed all four
  Linux legs). Plausible; first use will show it.
- [OPEN] Add the machine to the fleet tables once the first native run
  is recorded.

2026-09-28, Mac Mini M1 (macOS 27.0.1 Golden Gate, AppleClang 21.0.0
clang-2100.3.34.2, Xcode/CLT 27.0, CMake 4.4.3): the M1 moved from Tahoe
during travel [user]; entries below 2026-09-28 are Tahoe records. NEON
baseline re-established on the new OS at f262b16 (v4.4.1 + deps): fresh
`build-m1-gg/` Release build warning-clean, `simd_inspection` reports
NEON (2 lanes) at compile time and runtime, ctest 51/51. #74 NEON ULP
gates 15/15: max 1 ULP, mean 0.0276 (cos) / 0.0280 (sin), dispatched
bit-identical to NEON — unchanged from Tahoe. Platform libm scalar path
max 1 ULP, mean 0.0286 / 0.0282: no libm drift across the OS upgrade.
Built against the CLT 27.0 SDK via a stale `SDKROOT` export, since
removed (chezmoi `20ca30d`); Xcode's SDK is the same 27.0.

2026-08-27, Mac Mini M1 (macOS Tahoe, AppleClang 21): v4.4.1 verified
natively — synced to origin/main at 30b1a7b, fresh Release build (build/
wiped across the release boundary) warning-clean,
`build/tools/simd_inspection` reports NEON at compile time and runtime
(2 lanes), 6/6 smoke; ctest 51/51 including the new v4.4.1 tests
(test_simd_platform 19/19 with the #83 contract asserts,
test_transcendental_kernels). #74 NEON ULP gates: max 1 ULP, mean
0.0276 (cos) / 0.0280 (sin) on the 5000-point set, dispatched results
bit-identical to the NEON tier, specials within budget — same envelope
as the 2026-08-23 run. Fleet-wide v4.4.1 native verification is now
complete (Kaby Lake below, Zen 4 at release).

2026-08-27, Kaby Lake MBP (i7-7820HQ, AppleClang, Ventura): v4.4.1
verified natively — synced to origin/main at e0a059b (tag v4.4.1), clean
Release rebuild warning-clean (the incremental build across the pull hit
undefined GTest symbols at link; a fresh `build/` resolved it — expect to
wipe the build dir when pulling across a release boundary),
`build/tools/simd_inspection` reports LIBHMM_HAS_AVX2 (4 lanes, no
AVX-512), CPUID tier AVX2, 6/6 smoke; ctest 51/51 including the #74 ULP
gates on the scalar/SSE2/AVX2 tiers. The stale
`claude/jolly-lichterman-43f87b` worktree noted on 2026-08-22 is gone.

Prior check 2026-08-22 (same machine, v4.4.0): same tier and results.

Confirmed 2026-07-14: `main` fully in sync with `origin/main` (clean,
no ahead/behind). `joss-paper` branch (PR #20 closed 2026-07-19 after
JOSS deferral — see Known Gaps; branch retained for resubmission) matches
`origin/joss-paper` exactly. A local-only stash on `joss-paper`
containing only regenerated LaTeX build artifacts (`.aux`, `.blg`,
`.fdb_latexmk`, `.fls`, `.pdf` — no `.tex` source changes) was dropped
as safe-to-discard output. 8 stale local branches left over from
squash-merged PRs (#30, #31, #33, #34, #57, #59, #60, #61) were deleted
locally — confirmed merged via `gh pr list` before deletion, not
unmerged work.

Confirmed 2026-08-23 (Mac Mini M1, macOS Tahoe): fresh clone validated
natively — Release build warning-clean, ctest 51/51 including the #74
NEON ULP gates (see the #74 entry). Build-system fixes landed the same
day: relocatable pkg-config prefix and the macOS `-undefined
dynamic_lookup` removal (CHANGELOG [Unreleased]); the latter closes the
standards-repo ledger investigation — the flag masked zero flat-namespace
symbols and forced ld64's legacy LC_DYLD_INFO format instead of chained
fixups.

Confirmed 2026-08-22: `origin/dev/v4.4.0` is fully merged
(`origin/main..origin/dev/v4.4.0` is empty; v4.4.0 released at 831997c)
and is being deleted 2026-08-22. `joss-paper` was retained then
and archived as a tag on 2026-11-11 (see Known Gaps).

## Build-Stack Standardization (2026-07-23) [DERIVED]
Cross-repo effort tracked in the fleet standards repo:
[record](https://github.com/OldCrow/standards/blob/main/records/BUILD-STANDARDIZATION-PLAN.md),
[house style](https://github.com/OldCrow/standards/blob/main/CMAKE-HOUSE-STYLE.md).
Phases 0-3A complete,
CI-green, no library API/behavior change: `66a7568` (install-export repair —
`install(TARGETS ... EXPORT)`, GNUInstallDirs, `AnyNewerVersion` ->
`SameMajorVersion`), `610cdf4` (GNUInstallDirs + pkg-config + kebab
`libhmm-config.cmake` + consumer-example CI smoke test), `5445a0a`
(CMakePresets.json schema 6, CMake minimum 3.25, AGENTS.md CMake-standard
section), `8b0b6f7` (`LIBHMM_*`-prefixed options with one-release
deprecation shim, target-scope includes/warnings, `LIBHMM_WERROR`,
`BUILD_SHARED_LIBS` removed — coordinated with pylibhmm `7a06b42`). CHANGELOG.md
`[Unreleased]` section and AGENTS.md CMake-standard section updated to match.

## Defensive Review 2026-08-21 [DERIVED]
Between-milestone review of v4.4.0 (four lenses — metrics, architecture,
numerical, type/input safety — each adversarially verified; 58 findings, 1
refuted). Full ledger in the session artifact; issues carry the detail.
- **Landed at HEAD (no library behaviour change except two guards):** doc and
  contract corrections across AGENTS.md/README/STYLE_GUIDE/libhmm.h/
  simd_double_ops.h (tier vocabulary, CI leg count, `simd_inspection`
  runtime-tier block, exp/trig/reduce contracts, Windows toolchain text made
  version-generic); `detail/simd_math_helpers.h` + `.inc` excluded from
  install (they need `-mfma`/`-mavx512dq` that `LIBHMM_HAS_AVX*` do not
  imply; `detail/log_utils.h` stays installed — public headers include it);
  two MV headers no longer include `io/json_utils.h`; `fit_best_of_n` is
  `[[nodiscard]]` and discards a NaN-log-likelihood restart instead of
  installing it (guard + test); the three MV weighted fits use the scalar
  near-zero-weight idiom (a subnormal `sumW` used to overflow `1/sumW`; guard
  + tests); trig ULP-gate specials lead with ±inf/NaN so the 4/8-wide tiers
  run them in-vector (generator + regenerated `.inc`).
- **Ranking for triage (reachability × consequence):** #86 (OOB write, one
  public call), #87 (OOB read on the recommended input path), #84 (von Mises
  fit returns NaN at ~2° dispersion — ordinary data), #85 (SSE2-only, wrong
  finite log of subnormals), #83 (SIGILL on AVX512F-without-DQ hosts), then
  #90/#91 (the JSON loader admits NaN into StudentT μ and pi/trans — the
  concrete trigger for the `fit_best_of_n` NaN case). Milestoned 2026-08-21:
  v4.4.1 (safety/validation), v4.4.2 (number-changing fixes), v4.5.0
  (additive), v5.0.0 (source-breaking) — see GitHub Milestones.
- Corrections to this file's own record: the #73 entry's "closed since
  kappa_from_r_bar returns 1e6 for R̄ ≥ 1" covered the R̄ = 1 short-circuit
  only — the Newton loop below it still forms I₁/I₀ (#84); the corvus case
  is one distribution (NegativeBinomial), not three (Cross-Repo section
  corrected); the #74 "hard-to-round ties" are near-midpoints (≥ 0.40 ULP).
- Verified sound, recorded so nobody re-reviews them: the #74 exact-product
  lemma and the AGENTS.md FP-contraction argument hold against the code; the
  dispatch table is single-init with all 22 entries per tier; the thread-
  safety contract matches `distribution_base.h`; FB handles all-−inf rows
  before any Δ; `enforce_topology` cannot divide by zero; `sample()` avoids
  `std::discrete_distribution` UB by construction; `log_factorial.h` bounds
  are correct; the JSON loader's size caps are correct (its value checks are
  #91).

## Defect Hunt 2026-10-12 [DERIVED]
Run on the Kaby Lake Mac (AVX2 tier only) at 58695c3 with the fleet skill
`numerical-defect-hunt`, six parallel subagents (T1–T11 incl. T5 FP-contraction A/B,
T6 mutation, T7 TSan, T8 structural scan). ~17.6k raw hits → ~70 distinct
confirmed defects, 14 headline probes re-run by the orchestrator; all
pre-existing; no library edits, nothing committed, no issues filed yet.
Durable report with the issue map: `docs/DEFECT_HUNT_2026-10-12.md`
(uncommitted as of writing). Probe sources stay in the `../libhmm-hunt`
worktree (untracked) until the guard work consumes them.
Headline (section A/B of the report): MAP-BW SIGSEGV on Poisson/Binomial/
NegBin emissions (isDiscrete() → static_cast to DiscreteDistribution);
fit(data, weights) never checks weights.size() (SEGV/OOB in all 16, the #86
class one layer up); SegmentalKMeans SEGV on all-empty lists; VonMises
sampler hangs at κ∈[1e-9,1e-8]; clone()/copy racing a cold cache fill
crashes (documented const-safety contract violated); FB posteriors drift
~T²·ε (1.2e-5 at T=1e6); CDF family defects (gammap at x≈a, NegBin CDF,
Poisson normal-approx switch, lower tails flushed to 0); Bessel Tier 2
exceeds its header bounds on macOS; scalar from_json ignores key names;
Beta sampler returns exact 0.5 / −inf-scoring draws at small shapes;
Binomial O(n) table is a DoS from JSON. Clean: FP-contraction A/B,
concurrent distinct-instance training, logP vs enumeration, BW monotone,
stale-cache scan, #86 holds. Not covered: SSE2/AVX-512/NEON tiers, GCC/MSVC.
Issues #112–#138 filed 2026-10-12 (one per fix unit) and split across three
milestones the same day [user]: v4.4.2 — Safety & contract patch (#7),
the corvus-independent #5, and Post-corvus kernel patch (#8); map in the
GitHub Milestones section. Next: land the v4.4.2 CI guards listed under "Guard placement" — every fix
with a guard shown to fail first. T6 mutant table (final): 13 of 16 killed; m88 and m83 survived as their
commits predicted on this ISA (#139 tracks m88); m72 is untestable on libc++.
IndependentComponents has no sumW-guard test (noted on #124).

## Next Steps
- **Release carrying the target-architecture SIMD fix — unblocks pylibhmm's
  macOS wheels [OPEN].** The fix is on `main`, unreleased: PR #149, merged
  2026-11-11 as `d531a5e`, makes CMake select SIMD by target architecture
  (`cmake/TargetProcessor.cmake`) and adds a macOS x86_64 cross-build CI
  leg, which failed on the unfixed CMake and passes with the fix (51/51
  under Rosetta). CHANGELOG carries it under `[Unreleased]`. v4.4.1 lacks
  the fix, so pylibhmm still builds x86_64 wheels on `macos-15-intel`, the
  last Intel image GitHub hosts (pin and exit condition: pylibhmm
  `wheels.yml`, its PR 48; failing trial: pylibhmm Actions run
  43053531058). No release or tag is cut for this alone. Once a release
  contains it, pylibhmm bumps its `GIT_TAG` and replaces its two macOS
  wheel jobs with one `macos-latest` job
  (`CIBW_ARCHS_MACOS="x86_64 arm64"`).
  Left open by #149: Windows ARM64 under MSVC (#150). The pre-commit CI job pin to Python 3.14
  is gone: cmake-format was replaced by gersemi, job runs on 3.12.
- **corvus v1.3.0 released 2026-12-24 — the spike's release [OPEN].**
  Signed tag `v1.3.0` on corvus `76dfd0d`; release notes on corvus's
  GitHub release. It is the release the adoption spike (#106) judges its
  go/no-go on (Decided, 2026-10-20) and the one libstats adopts. Next
  libhmm session on the spike: pin `v1.3.0` instead of #106's sizing pin
  `v1.0.0` (standards workplan task 7). Every corvus function has a
  scalar overload, so taking `&corvus::gamma_p` needs the signature named. A
  go closes #99 and the kTrigDMax half of #101 against corvus #32.
- ~~v4.4.1 — Correctness patch~~ **SHIPPED 2026-08-26** (see Milestone
  Record). pylibhmm followed through 2026-08-27: pin bump CI green and
  pylibhmm 0.11.1 released on the v4.4.1 pin (CI, wheels, lint all green).
  Nothing further owed from this repo.
- **v4.4.2 — Safety & contract patch (#7) is the next work FROM THIS REPO**
  (2026-10-12): the crash cluster first, each fix with a fail-first guard.
  Then the Fit accuracy & kernel hygiene patch (#5), now corvus-independent.
  The Post-corvus kernel patch (#8) carries what was formerly sequenced after
  the corvus adoption spike
  (cross-project order 2026-08-28): a go closes #99 and the kTrigDMax
  half of #101 against corvus #32 and the patch ships trimmed; a no-go
  ships it earlier, untrimmed. When it runs: #94 requires its benchmark
  pass BEFORE the `LIBHMM_SIMD_SOURCES` trim, and the exit criteria want
  per-tier accuracy tests for #92/#100.
- ~~Bump pylibhmm's `GIT_TAG` to v4.4.0~~ **DONE 2026-08-22** — pylibhmm
  0.11.0 released on the v4.4.0 pin; its pin-currency canary is green.
  Re-bump at v4.4.1.
- The corvus adoption spike: **paper half DONE 2026-09-17 (#106)**;
  the fleet half — the measurements that apply the pre-registered
  criteria — is the next session on this repo when the fleet is
  available (runbook on the issue: branch `spike/corvus-libhmm`,
  `LIBHMM_USE_CORVUS` OFF by default, Layer A + NegBin + the pareto and
  vonmises staging probes, quiet-bench per tier). Correction to the
  earlier wording here: a go does NOT "replace the
  `detail/simd_math_helpers.h` surface" — the helper header survives for
  the three logsumexp reductions in every outcome; see Cross-Repo
  Dependencies. Two-dispatch remains SETTLED by #58.
- **Return from travel 2026-09-28 — the fleet is available again.**
  Cross-repo task order and machine needs:
  [CORVUS-ADOPTION-WORKPLAN.md](https://github.com/OldCrow/standards/blob/main/records/CORVUS-ADOPTION-WORKPLAN.md).
  This repo's share: re-establish the M1 baseline on macOS 27 first
  (Local Machine State), then the spike fleet half (#106). Timing runs
  for the spike and for the libstats post-swap sweep both need quiet
  machines — schedule them on different days per machine. Open
  dependabot PR #109 (actionlint 1.76.3) is CI-green.

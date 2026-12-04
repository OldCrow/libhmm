# AGENTS.md

This file provides project-scoped guidance to AI agents and contributors working in this repository.

## Project Overview

C++20 Hidden Markov Model library. Zero external dependencies (C++20 standard library only). GTest is fetched via `FetchContent` only for the test suite. Produces both a shared (`hmm`) and static (`hmm_static`) library from a single OBJECT target.

`main` is the stable v4 branch. `using Hmm = BasicHmm<double>` and `using EmissionDistribution = BasicEmissionDistribution<double>` preserve v3 source compatibility; users consuming only the v3 API can build from `main` unchanged.

## Session Start

Fleet-wide session-start steps (architecture check, build-path selection):
[Session Start](https://github.com/OldCrow/standards/blob/main/SESSION-START.md).

On first use on a new machine, build with the `release` preset and verify the detected SIMD tier (`docs/CROSS_PLATFORM.md`).

## Agent Workflow

- Before pushing C++ changes from a Windows/MSVC machine, sweep every
  changed TU with the local mingw `g++ -std=c++20 -fsyntax-only -I include
  -I build/include -I build/_deps/googletest-src/googletest/include -I src`.
  MSVC and AppleClang provide transitive standard-library includes that
  libstdc++ does not, so a TU can compile clean on both and fail every
  Linux CI leg; this one-minute sweep catches the class before a CI round-trip.

## Build Commands

Presets (`release`, `debug`, `rel-with-debug`) and build options:
`docs/CROSS_PLATFORM.md`.

- `LIBHMM_PORTABLE` swaps `-march=native` for a portable baseline ISA; it is for distributable wheels, so leave it `OFF` for local builds.
- Take performance numbers from `release` or `rel-with-debug`; the two share optimization flags, and `rel-with-debug` only adds symbols for profilers.

### CMake standard

Deviations from [CMake House Style](https://github.com/OldCrow/standards/blob/main/CMAKE-HOUSE-STYLE.md): `docs/CROSS_PLATFORM.md`.

**A configure-time fact that a PUBLIC header branches on goes in the
generated `libhmm/config.h`, never in `target_compile_definitions`.** A
`PRIVATE` definition reaches the library's own TUs and nothing else, so test
TUs and installed consumers compile a *different* body for the same
`inline` function — an ODR violation that hides real defects, because no
test compiles the shipped branch. Mechanism and current facts: `docs/CROSS_PLATFORM.md`.

## Test Commands

Targets (`check`, `check_timing`, single binaries) and `ctest` invocations: `docs/CROSS_PLATFORM.md` (Tests). Tests labelled `known_broken` (pre-existing failures) or `benchmark` (on-demand only) are excluded from CI via `-LE "known_broken|benchmark"`.

## Platform-Specific Notes

Compiler prerequisites and per-OS setup: `docs/CROSS_PLATFORM.md`. Windows MSVC activation and Smart App Control:
[Windows Toolchain](https://github.com/OldCrow/standards/blob/main/WINDOWS-TOOLCHAIN.md).

## Architecture

Headers layer strictly downward: `platform/` (0) → `math/` (1) → `linalg/` (2)
→ `distributions/` (3) → `calculators/`/`training/` (4). `io/`, `performance/`,
`detail/` sit alongside, not in the numbered stack. Layer table, v4 template
aliases, SIMD dispatch tiers and per-distribution rationale, fit-quality tiers,
model selection, and I/O formats: `docs/ARCHITECTURE.md`.

`getBatchLogProbabilities(std::span<const double> obs, std::span<double> out)` is the SIMD interface. The precondition `out.size() >= obs.size()` is enforced: every concrete override and the CRTP fallback call `checkBatchSpans()` and throw `std::invalid_argument` on a short out span. The `DoubleVecOps` raw-pointer layer below it stays unchecked by design.

**FP contraction.** The build sets no `-ffp-contract` flag, so every TU takes its compiler's default. The SIMD kernels were audited safe under #70 (kernel-by-kernel in `docs/ARCHITECTURE.md`).

**libhmm claims no bit-reproducibility of likelihoods or trained parameters across compilers, platforms, or machines, and cannot** — the CPUID tier dispatch changes the summation tree with the CPU the binary runs on. `-ffp-contract=off` would therefore buy nothing here while costing FMA in accumulations where fusion is accuracy-positive.

**If you add a compensated sequence, it stops being safe.** Anything whose correctness rests on an intermediate rounding happening exactly as written must be contraction-proofed at the point of introduction — either spell every fusion explicitly, or scope `-ffp-contract=off` to that source file. Do not assume the audit above still holds after such a change.

Threading is **not used** in the production path — a deliberate, settled decision. The supported model is **caller-level parallelism**: concurrent training of distinct model instances is a documented, TSan-tested contract. Const evaluation on a shared instance is also safe (mutex-serialised double-checked cache fill in `distribution_base.h`); mutation is not. History and the #48 decision: `docs/ARCHITECTURE.md`.

## Coding Conventions

`docs/STYLE_GUIDE.md` holds the full guide. Pre-commit hooks and `.clang-format` enforce formatting; install the hooks with `python -m pre_commit install`. Tool install commands: `docs/CROSS_PLATFORM.md`.

## Common Development Tasks

### Adding a new distribution

Full checklist (template file, `fit()` guard, CMake registration, tests):
use the `add-hmm-distribution` skill.

## CI / Validation

Fleet-wide workflow rules (runner budget, bounded parallelism, ISA hazards on
hosted runners, action pinning):
[CI House Style](https://github.com/OldCrow/standards/blob/main/CI-HOUSE-STYLE.md).

A push to a `dev/*` branch does NOT run CI; open the PR to get the matrix. Job list and triggers: `docs/CROSS_PLATFORM.md` (CI Matrix).

The `clang-tidy` CI job is **advisory (non-blocking)**. `run-clang-tidy` re-reports every header diagnostic once per including TU, so a single flagged line in a widely-included header can appear 20+ times — count unique `file:line:col + check` tuples before drawing conclusions from it. Current counts and promoting it to blocking are tracked in PLAN.md.

`main` requires verified signatures and no status check: read the PR's CI
run, then merge by hand (auto-merge and rebase-merge are disabled). A PR
that carries a commit listed in `.git-blame-ignore-revs` needs
`gh pr merge --merge`; a squash rewrites its SHA. Documentation-only pushes to `main` start no CI run
(`paths-ignore`).

## Reading map — load on demand, not preemptively
- Orienting on layering, v4 templates, SIMD dispatch tiers, fit quality,
  model selection, or I/O formats → `docs/ARCHITECTURE.md`. Its band
  diagram (`docs/architecture-layers.svg`) is VISUAL REFERENCE ONLY: it
  restates the Architecture section above and adds no constraint. Update
  it when a header directory is added, removed, or changes layer; file
  names in it are illustrative, not an inventory.
- Build options, presets, test targets, CI job list, cross-platform setup,
  per-OS troubleshooting, tool install commands, or the CMake-standard
  deviations in full → `docs/CROSS_PLATFORM.md`.
- Working with `LIBHMM_*` experimental/feature flags → `docs/EXPERIMENTAL_FLAGS.md`.
- Planning or prioritizing performance work → `docs/Future_Performance_Work.md`.
- Adding or auditing a distribution's `fit()` quality → `docs/GOLD_STANDARD_CHECKLIST.md`.
- Naming, formatting, or other code-style questions → `docs/STYLE_GUIDE.md`.
- Toolchain minimums and pull-request requirements → `CONTRIBUTING.md`.
- Finding a numerical method here that belongs in corvus →
  [NUMERICAL-KERNEL-PROMOTION.md](https://github.com/OldCrow/standards/blob/main/NUMERICAL-KERNEL-PROMOTION.md).
- What each repo document is for, and how they cross-reference →
  [DOC-CONVENTIONS.md](https://github.com/OldCrow/standards/blob/main/DOC-CONVENTIONS.md).
- Session state, in-progress work, open questions → `PLAN.md`.

## Open Items
See PLAN.md for current status, in-progress work, and open questions.
Distribution fit-quality roadmap specifically lives in
docs/GOLD_STANDARD_CHECKLIST.md — PLAN.md points to it rather than
duplicating it.

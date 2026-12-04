# Cross-Platform Build Guide

libhmm builds and tests on Windows (MSVC), macOS (AppleClang), Linux (GCC), and Linux (Clang).
All four platforms are verified by CI on every push.

## Requirements

- **C++20** compiler: GCC 12+, Clang 14+, Apple Clang 14+ (Xcode 14, macOS 13+), MSVC 2022 (17.x) or later
- **CMake 3.25+**
- **Zero external dependencies** at runtime — GTest is fetched automatically via FetchContent (no vcpkg on Windows)

Per-platform prerequisites:
- **macOS:** Xcode Command Line Tools (`xcode-select --install`) provide AppleClang; full Xcode is not required for the library build. macOS 13 (Ventura) is the minimum in v4; for macOS 12 and earlier use v3.8.0 or fork (see MIGRATION.md).
- **Linux:** GCC >= 12 (`apt install g++-12`) or Clang >= 14 (`apt install clang-14`); CMake >= 3.25 (`apt install cmake` or cmake.org).
- **Windows:** toolchain floor, install routes, and per-version install paths: [WINDOWS-TOOLCHAIN.md §1](https://github.com/OldCrow/standards/blob/main/WINDOWS-TOOLCHAIN.md#1-one-time-setup).

## Platforms

### Windows (MSVC)

CMake selects the newest installed Visual Studio; pin one with e.g.
`-G "Visual Studio 17 2022"` if several are installed.

```powershell
cmake -B build -A x64
cmake --build build --config Release --parallel 4
ctest --test-dir build -C Release --parallel 4
```

Notes:
- Do NOT call `vcvars64.bat` before cmake; the VS generator handles it
- Before pushing C++ changes from a Windows/MSVC machine, sweep every changed
  TU with the local mingw `g++ -std=c++20 -fsyntax-only -I include
  -I build/include -I build/_deps/googletest-src/googletest/include -I src`.
  MSVC and AppleClang provide transitive standard-library includes that
  libstdc++ does not (v4.4.1: `<cstring>` for `std::memcpy` compiled clean on
  MSVC and macOS and failed all four Linux CI legs); the sweep catches the
  class in about a minute, before a CI round-trip.
- SIMD: `check_cxx_source_runs` selects `/arch:AVX512`, `/arch:AVX2`, or `/arch:AVX` by running a test binary to verify CPU support — prevents ILLEGAL INSTRUCTION crashes on cloud VMs that accept the flag but can't execute it

### macOS (AppleClang)

```bash
cmake -B build
cmake --build build --config Release
ctest --test-dir build
```

Notes:
- Homebrew prefix: `/opt/homebrew` (Apple Silicon) or `/usr/local` (Intel)
- The target architecture is `CMAKE_OSX_ARCHITECTURES` when it names one
  architecture, otherwise the build host's (`cmake/TargetProcessor.cmake`).
  The Homebrew prefix and the SIMD source set follow the target, not the host.
- SIMD: `-march=native` — selects NEON on AArch64, AVX/AVX2 on Intel Macs
- Cross-architecture build (x86_64 on Apple Silicon, or the reverse):
  `-DCMAKE_OSX_ARCHITECTURES=x86_64`. `-march=native` describes the build
  machine, so a cross build takes the portable baseline (`-msse2` or
  `-march=armv8-a`) whether or not `LIBHMM_PORTABLE` is set; the
  runtime-dispatched per-ISA kernels are built as usual.
- Universal builds (`CMAKE_OSX_ARCHITECTURES="x86_64;arm64"`) fail at
  configure: SIMD sources and flags are selected once per build tree. Build
  one tree per architecture and join the libraries with `lipo`.

### Linux (GCC)

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel 4
ctest --test-dir build
```

Notes:
- Math library (`-lm`) linked explicitly on Linux
- SIMD: `-march=native` — same as macOS

## Configuration Summary

When cmake runs, the SIMD configuration is reported:

```
-- SIMD support — AVX-512: 1  AVX2: 1  AVX: 1        (Windows, Ryzen 7)
-- SIMD optimization: /arch:AVX512 (CPU verified)

-- SIMD compiler support — NEON: ON (AArch64 baseline) (macOS Apple Silicon)
-- SIMD optimization: -march=native (AArch64/NEON)

-- SIMD support — AVX-512: 0  AVX2: 1  AVX: 1         (macOS Intel)
-- SIMD optimization: -march=native
```

After the first build on a new machine, verify the detected SIMD tier with
`./build/tools/simd_inspection` (needs `LIBHMM_BUILD_TOOLS=ON`).

## Build Options

```bash
cmake -DLIBHMM_BUILD_EXAMPLES=OFF ..    # Skip examples
cmake -DLIBHMM_BUILD_TESTS=OFF ..       # Skip tests
cmake -DLIBHMM_BUILD_TOOLS=OFF ..       # Skip tools
```

`LIBHMM_BUILD_EXAMPLES`, `LIBHMM_BUILD_TESTS`, and `LIBHMM_BUILD_TOOLS` default
to `${PROJECT_IS_TOP_LEVEL}` (`ON` at top level). Others:

| Option | Default | Effect |
|---|---|---|
| `LIBHMM_BUILD_BENCHMARKS` | `OFF` | Build benchmarks |
| `LIBHMM_ENABLE_CLANG_TIDY` | `OFF` | Runs clang-tidy in the normal build via the `CXX_CLANG_TIDY` target property; enable locally with `cmake --preset release -DLIBHMM_ENABLE_CLANG_TIDY=ON`. The CI `clang-tidy` job does not use it |
| `LIBHMM_WERROR` | `OFF` | `-Werror`/`/WX` |
| `LIBHMM_PORTABLE` | `OFF` | Swaps `-march=native` for a portable baseline ISA on `LIBHMM_SIMD_SOURCES`; for distributable wheels, leave `OFF` for local builds |

The unprefixed names (`BUILD_EXAMPLES`, `BUILD_TESTS`, `BUILD_TOOLS`,
`BUILD_BENCHMARKS`, `ENABLE_CLANG_TIDY`) were retired in v4.3.0 and are no
longer honoured; the v4.2.x mapping shim is gone. Passing one while libhmm is
the top-level project warns that it is ignored. As a subproject libhmm does
not react to them, since an unprefixed `BUILD_TESTS` belongs to the
superproject and that collision is what the rename ended.
`ENABLE_STATIC_ANALYSIS`/`ENABLE_CPPCHECK` were deleted outright (never
consumed).

Both `hmm` (shared) and `hmm_static` (static) always build from one OBJECT
target — there is no `BUILD_SHARED_LIBS` toggle to suppress the shared
library.

## Tests

```bash
# Run all tests (mirrors CI)
ctest --test-dir build -C Release --output-on-failure

# Parallel correctness suite; excludes known_broken and benchmark labels
cmake --build build --target check

# One test executable, or a GTest filter within a binary
cmake --build build --target test_gaussian_distribution
./build/tests/test_gaussian_distribution
./build/tests/test_distributions --gtest_filter="*Discrete*"

# Serial run (timing-sensitive tests)
cmake --build build --target check_timing
```

The `known_broken` label marks pre-existing failures and `benchmark` marks
on-demand-only tests; CI excludes both with `-LE "known_broken|benchmark"`.

## Library Output

Both shared and static libraries are produced in every build. Sources compile once into an
OBJECT library and link into both targets — no double compilation overhead.

| Platform | Files produced | Notes |
|---|---|---|
| macOS | `libhmm.dylib`, `libhmm.a` | Shared: `@rpath`; static: archive |
| Linux | `libhmm.so`, `libhmm.a` | Shared: `$ORIGIN` RPATH; static: archive |
| Windows | `hmm.dll`, `hmm.lib`, `hmm_static.lib` | `hmm.lib` = DLL import lib; `hmm_static.lib` = static archive |

## CI Matrix

See `.github/workflows/ci.yml`. CI runs on pushes to `main`, PRs targeting
`main`, `workflow_dispatch`, and a weekly cron; a push to a `dev/*` branch does
not run CI (open the PR to get the matrix).

Five build-matrix jobs: Linux/GCC, Linux/Clang, macOS/AppleClang, macOS x86_64
cross-build (`CMAKE_OSX_ARCHITECTURES=x86_64` on the Apple Silicon runner, suite
run under Rosetta; guards that CMake selects SIMD by target architecture, which
pylibhmm's wheel build depends on), and Windows/MSVC (`windows-latest`, whichever
VS the runner image ships). Additional ubuntu jobs: ThreadSanitizer,
AddressSanitizer, pre-commit, cppcheck, and clang-tidy (ten legs in total). Tests
run with `-LE "known_broken|benchmark"`.

The `clang-tidy` job runs `run-clang-tidy` against `compile_commands.json` as a
single analysis pass and is advisory (`continue-on-error: true`). Six checks are
disabled in `.clang-tidy` (see that file for the rationale). Current counts and
promotion to blocking: PLAN.md.

Local lint commands (the pre-commit hooks and the cppcheck suppressions live in
`.pre-commit-config.yaml` and the `lint` job of `ci.yml`): enable the hooks with
`python -m pre_commit install`; format with `clang-format --style=file -i <file>`
and `gersemi -i CMakeLists.txt` (settings in `.gersemirc`).

## CMake Standard

Full rules: [CMake House Style](https://github.com/OldCrow/standards/blob/main/CMAKE-HOUSE-STYLE.md)
in the fleet standards repo; this section is self-sufficient for this repo. Deviations from that
standard, current as of Phase 3A (target-first + option rename):
- Target-first scoping and `LIBHMM_`-prefixed options are landed: includes
  and warning flags are applied via `target_include_directories`/
  `target_compile_options` on `hmm_objects` (and per-target on tests/tools/
  examples), gated on `PROJECT_IS_TOP_LEVEL`; component-toggle options
  default `${PROJECT_IS_TOP_LEVEL}`. `LIBHMM_WERROR` (default `OFF`) is the
  `-Werror`/`/WX` vehicle, enabled by CI.
- `BUILD_SHARED_LIBS` is removed (both `hmm`/`hmm_static` always build from
  one OBJECT target — there was never a real toggle to preserve).
- Install contract already conforms: GNUInstallDirs, `libhmm-targets` export
  (namespace `libhmm::`), kebab `libhmm-config.cmake`, `SameMajorVersion`.
- Presets (`CMakePresets.json`, schema 6, min CMake 3.25): `release` →
  `build/`, `debug` → `build-debug/`, `rel-with-debug` →
  `build-relwithdebinfo/`. No project-specific extras. `rel-with-debug` uses
  Release's optimization flags and adds only debug symbols, so its performance
  numbers equal Release's; use it when a profiler needs symbols.
- **A configure-time fact that a PUBLIC header branches on goes in the
  generated `libhmm/config.h`, never in `target_compile_definitions`.** House
  rule from [CMake House Style](https://github.com/OldCrow/standards/blob/main/CMAKE-HOUSE-STYLE.md).
  Template `cmake/libhmm_config.h.in` → `${CMAKE_BINARY_DIR}/include/libhmm/
  config.h`, installed beside the hand-written headers. A `PRIVATE`
  definition reaches the library's own TUs and nothing else, so test TUs and
  installed consumers compile a *different* body for the same `inline`
  function — an ODR violation, and one that hides real defects because no
  test ever compiles the shipped branch. A header also covers pkg-config and
  plain-include-path consumers, which a target property cannot reach.
  `LIBHMM_HAS_CXX17_BESSEL` is currently the only such fact; add new ones to
  the same header. `consumer_example/main.cpp` asserts the installed tier
  two-sidedly, so a regression fails CI rather than going quiet.

## Tooling prerequisites

Moved here from AGENTS.md on 2026-09-07: one-time install commands, needed
when setting a machine up rather than in every session.

The linting and pre-commit tools must be installed before use:
- **clang-format**: part of LLVM (`brew install llvm`, `apt install clang-format`, `choco install llvm`)
- **gersemi**: `pip install gersemi`
- **pre-commit**: `pip install pre-commit`
- **cppcheck**: OS-package-managed (`brew install cppcheck`, `apt install cppcheck`, `choco install cppcheck`)
- **mpmath** (`pip install mpmath`): only for regenerating the checked-in trig tables/references with `scripts/gen_trig_cleanroom_table.py` and `scripts/gen_trig_ulp_vectors.py`; not needed to build or test

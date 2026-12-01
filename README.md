# anc-fxlms

[![CI](https://github.com/perc123/anc-fxlms/actions/workflows/ci.yml/badge.svg)](https://github.com/perc123/anc-fxlms/actions/workflows/ci.yml)

A reproducible Active Noise Cancellation (ANC) DSP portfolio project, progressing from a fixed offline FIR controller through adaptive LMS/FxLMS algorithms to a real-time C++ implementation.

## Overview

The project models a single-channel feedforward ANC system: a reference microphone picks up the incoming noise, a controller generates an anti-noise signal, a loudspeaker drives the secondary path, and an error microphone measures the residual. All components are implemented as linear time-invariant FIR models, making results fully reproducible.

```text
reference ──► Controller ──► secondary path ──► anti-noise ──►┐
                                                               + ──► residual (error mic)
                              primary path  ──► primary noise ─┘
```

## Project status

| Area | Status |
| ---- | ------ |
| Fixed FIR baseline and LMS (steps 1-2) | Done |
| FxLMS with causality and phase-error sweeps (step 3) | Done |
| Sensor-noise model and revised results | Done |
| Controller benchmark (step 4) | Done |
| C++ port: safety limits, block interface, real-time optimisation, parity and golden tests | Done |
| Secondary-path measurement and live audio ANC (`realtime/`) | Next (placeholders only) |

## Project structure

```text
anc/                  Core DSP library
  plant.py            ANCPlant: primary and secondary path FIR models
  controllers.py      FixedFIRController (offline least-squares design),
                      LMSController, FxLMSController
  signals.py          Tone mixture, white noise and band-limited noise
  adaptive.py         run_lms(): direct-error LMS loop
  fxlms.py            run_fxlms(): batch FxLMS loop with divergence checks
  streaming.py        StreamingFxLMS: per-sample reference for the C++ port,
                      with fault latching and safety limits
  measurement.py      Error-microphone noise model and true-vs-measured
                      attenuation (floor_report)
  golden.py           Frozen golden test vectors (python -m anc.golden --write)
  simulate.py         run(): fixed-controller simulation loop
  metrics.py          rms(), attenuation_db()
  convergence.py      analyze_convergence(): block RMS, steady-state
                      attenuation, convergence time
  types.py            Shared FloatArray type alias

experiments/          Experiment scripts (each reads a YAML config)
  step1_fixed_baseline.py     Offline FIR controller (least-squares)
  step2_lms.py                Online LMS adaptive controller
  step2_lms_step_size_sweep.py  LMS step-size sweep (several SNR configs)
  step2_lms_unstable.py       LMS beyond the stability limit
  step2_signal_variants.py    LMS on single tone, multi-tone, white and
                              band-limited noise
  step3_fxlms_mismatch.py     FxLMS with secondary-path mismatch
  step3_causality_sweep.py    FxLMS versus causality margin (primary delay
                              minus secondary delay)
  step3_phase_error_sweep.py  FxLMS versus secondary-path phase error
                              (estimated-delay sweep at one tone)
  step4_benchmark.py          Comparative benchmark across controllers
  bench_python_streaming.py   Timing of the Python streaming reference
  plotting.py                 Shared plotting helpers
  post1_clip.py, post2_clip.py, post4_clip.py
                              Animated clips for write-ups (need ffmpeg;
                              post2_clip.py also needs SciPy:
                              `pip install -e ".[clips]"`)

configs/              YAML configuration files (one per experiment run)
tests/                pytest suite (Python, C++ CLI and C++ parity)
  golden/             Frozen golden vectors shared by Python and C++ tests
cpp/                  C++ port of the FxLMS controller + S_hat filter (CMake)
  include/, src/      anc::FxLMS, anc::History (mirrored history buffer)
                      and anc::ScopedFlushDenormals
  tools/anc_cli.cpp   Command-line driver used by the parity tests
  tests/              C++ unit tests and golden-vector runner
  bench/              bench_fxlms: ns/sample, safety overhead and
                      block-time percentiles
docs/                 algorithm_specification.md, results.md, figures/
app/                  JUCE application for the rig (separate CMake project,
                      JUCE as a git submodule, AGPLv3)
realtime/             Placeholders for secondary-path measurement and live
                      ANC (empty files, not implemented yet)
.github/workflows/    CI: build the C++ port, run CTest and pytest
results/              Generated outputs (gitignored)
```

## Installation

Requires Python 3.11–3.13. The C++ port additionally needs CMake 3.16+ and
a C++17 compiler.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
```

## Running experiments

Each experiment reads a YAML config and writes results to `results/` and
figures to `docs/figures/`. Experiments with a `--config` option (all except
step 1, the unstable-LMS run and the clips) accept an alternative file, for
example `configs/step2_lms_step_size_sweep_snr60.yaml`.

```bash
python -m experiments.step1_fixed_baseline
python -m experiments.step2_lms
python -m experiments.step2_lms_step_size_sweep
python -m experiments.step2_lms_unstable
python -m experiments.step2_signal_variants
python -m experiments.step3_fxlms_mismatch
python -m experiments.step3_causality_sweep
python -m experiments.step3_phase_error_sweep
python -m experiments.step4_benchmark
```

## Conventions

The ANC controllers (`FixedFIRController`, `FxLMSController`, the streaming
reference and the C++ port) share one sign convention. The error (residual)
is the sum of the unwanted noise and the anti-noise,

```text
e[n] = d[n] + y'[n]        w <- w - mu * e[n] * x[n]      (x' for FxLMS)
```

so a converged filter produces the *negative* of the unwanted signal.

`run_lms` is the exception. It is a direct-error system-identification
experiment with `e[n] = d[n] - y[n]` and `w <- w + mu * e[n] * x[n]`, so its
weights converge to the path that generates d[n] (+P, not -P). See the
[specification appendix](docs/algorithm_specification.md#appendix-direct-error-lms-not-ported).

## Key results

All results use a 2 kHz sample rate and a 4-second mixture of 80, 120 and
160 Hz tones plus white noise (std 0.03), a 32-tap controller, and a 0.5 s
transient excluded from the evaluation. Step 4 is the mean over seeds 42-46
on a held-out test signal.

| Step | Method | Attenuation |
| ---- | ------ | ----------- |
| 1 | Fixed FIR, offline least squares | 24.5 dB |
| 2 | LMS, direct error (no secondary path) | 15.4 dB |
| 3 | FxLMS, mismatched S_hat | 18.8 dB |
| 4 | Fixed FIR (benchmark) | 24.43 +/- 0.11 dB |
| 4 | FxLMS, matched S_hat | 18.98 +/- 0.04 dB |
| 4 | FxLMS, mismatched S_hat | 18.79 +/- 0.04 dB |

The Step 2 figure is not comparable to the others: it has no secondary path.
These are measured with the modelled 60 dB error-sensor noise; the noise-free
simulations reported values up to 255 dB that no real sensor could show.

Headline findings (details, tables and limitations in
[docs/results.md](docs/results.md)):

1. **Causality decides whether cancellation is possible.** With a negative
   margin (primary delay minus secondary delay) attenuation is about 0 dB; from
   margin 0 upward the true attenuation is about 72-73 dB.
2. **The stability boundary is a phase condition.** FxLMS converged for S_hat
   phase errors up to +/-67.5 degrees and diverged from +/-90 degrees, with or
   without sensor noise.
3. **A 60 dB sensor sets the measurable ceiling.** Measured attenuation
   saturates near 59.6 dB while the true residual is about 73 dB below the
   disturbance, so measured values are floor-limited.
4. **The best LMS step size depends on the sensor.** mu = 0.10 noise-free,
   0.05 at 60 dB SNR and 0.02 at 40 dB; the divergence boundary also moves down
   with noise.
5. **The C++ port is cheap.** At L = 32 it runs in about 13 ns/sample, 0.06%
   of one sample period at 48 kHz.

The mismatch in Step 3 costs only about 0.2 dB, and the fixed FIR beats FxLMS
because it is a one-shot least-squares fit rather than a small-step-size
tracker.

## C++ port

`cpp/` ports only the controller and the S_hat filter. The plant model stays
in Python as part of the test setup.

The interface is `float FxLMS::process(float x, float e)`, in the
audio-callback order: x[n] and e[n] arrive together and e[n] only reflects
outputs up to y[n-1]. Each call (1) pushes x[n] and x'[n] into the histories,
(2) updates the weights with e[n] against the history ending at x'[n], and
(3) returns y[n]. `anc/streaming.py` is the Python reference with exactly that
order. The order matters: updating before pushing x'[n] pairs e[n] with
x'[n-1] and shifts the stability window of the phase-error sweep by one
sample of S_hat delay. The batch `run_fxlms` computes y[n], then e[n], then
updates in the same step, so its y[n] uses weights one update older; it has the
same stability window, and `tests/test_streaming_phase_sweep.py` checks that
the streaming path reproduces it.

**Interface.** `process_block(x, e, y, n)` is defined as n consecutive
`process()` calls and is bit-identical to them.

**Safety.** The controller latches on the first fault (non-finite input, error
above `max_abs_error`, non-finite or oversized weights, non-finite output) and
returns 0 until `reset()`. Both limits are optional and disabled by default.
The update is validated before it is applied, so a rejected update leaves the
weights unchanged. Python and C++ use the same fault names. See
[docs/algorithm_specification.md](docs/algorithm_specification.md), section 8.1.

**Real time.** `process()` and `process_block()` never allocate and never
throw. Use one `ScopedFlushDenormals` guard per callback so subnormal values
cannot slow the loop down (on x86 the penalty was 5.7x in a stress test); it
is a no-op on unsupported platforms:

```cpp
void audio_callback(const float* x, const float* e, float* y, std::size_t n) {
    anc::ScopedFlushDenormals no_denormals;   // once per callback
    controller.process_block(x, e, y, n);
}
```

**Precision.** The C++ port uses float32; its dot products use eight
interleaved partial sums, so results differ from the float64 Python reference
at the 1e-7 level (see Golden vectors and parity, and specification section 7).

### Build and test

```bash
cmake -S cpp -B cpp/build && cmake --build cpp/build
ctest --test-dir cpp/build --output-on-failure   # C++ unit + golden tests
pytest tests/test_cpp_parity.py tests/test_cli.py
```

### Command-line driver

`anc_cli` runs the C++ controller open loop over an `x,e` CSV file (an
optional `x,e` header line is skipped):

```bash
cpp/build/anc_cli --input tests/golden/short_debug/input.csv \
    --output-y y.csv --output-weights w.csv \
    --length 4 --mu 0.05 --shat 0.7,0.2 --delay 1 \
    [--max-abs-error E] [--max-weight-norm W]
```

It prints `fault=<name> fault_sample=<n> samples=<n>`. Exit codes: 0 ok,
1 runtime error, 2 usage error, 3 controller fault (outputs are still
written).

### Benchmark

`cpp/build/bench_fxlms` (build in Release mode) reports, for filter lengths
8 to 256, the median ns/sample of the protected controller, the cost of the
safety checks against an unprotected loop, the real-time load at 48 kHz, and
the p99 and maximum time of a 64-sample block. Results and the optimisation
history are in [docs/results.md](docs/results.md#c-performance).

### Golden vectors and parity

The parity test is open loop. Python simulates the loop once and records x
and e as golden vectors under `tests/golden/` (three cases: `short_debug`,
`tone_mixture`, `tone_mixture_snr40`). Both implementations consume those
same sequences, so float32 differences cannot compound through the feedback
path. The tests compare y[n] and the final weights. The tolerance is stored
with each case and derived from running the Python reference in float32: the
C++ error against float64 must stay within 3x of that float32-vs-float64
drift, with an absolute floor of 1e-7. The C++ golden runner
(`anc_golden_tests`) checks the same files without Python. The files are the
contract: regenerate them only deliberately, with
`python -m anc.golden --write`.

## Real-time app (JUCE)

`app/` is a separate JUCE application (ANC Rig) for the physical rig: it opens
the audio interface, shows input peak levels for the error microphone and the
loopback channel, and plays a safety-limited test tone on a chosen output with
a stop button. The audio callback is lock-free and talks to the GUI only
through atomics. It does not run the controller yet; secondary-path
measurement and live ANC are the next steps (see Project status). `cpp/` and
CI never need JUCE.

```bash
git submodule update --init app/JUCE      # once, after cloning
cmake -S app -B app/build
cmake --build app/build --config Release
```

Licence: the core (`anc/`, `cpp/`, `experiments/`, docs) is MIT. `app/` is
AGPLv3 because it uses JUCE under the AGPLv3.

## Tests

```bash
pytest                                           # Python, C++ CLI and parity
ctest --test-dir cpp/build --output-on-failure   # C++ unit and golden tests
```

The pytest suite includes the C++ parity and CLI tests, which build `anc_cli`
with CMake in a temporary directory and are skipped when `cmake` is not
installed. CI runs both suites.

## Experiment steps

| Step | Controller | Config |
| ---- | ---------- | ------ |
| 1 | Fixed FIR (offline least-squares) | `configs/step1_fixed.yaml` |
| 2 | Online LMS | `configs/step2_lms.yaml` |
| 3 | FxLMS with secondary-path mismatch | `configs/step3_fxlms_mismatch.yaml` |
| 3 | FxLMS causality sweep | `configs/step3_causality_sweep.yaml` |
| 3 | FxLMS phase-error sweep | `configs/step3_phase_error_sweep.yaml` |
| 4 | Benchmark | `configs/benchmark.yaml` |

Additional configs: `step2_lms_step_size_sweep*.yaml` (coarse and refined
step-size sweeps, plus `_snr40` and `_snr60` variants), the `_snr60` variants of
the causality and phase-error sweeps, `step2_lms_unstable.yaml` and
`step2_signal_variants.yaml`.

## Further reading

- [docs/algorithm_specification.md](docs/algorithm_specification.md): the FxLMS definition shared by Python and C++
- [docs/results.md](docs/results.md): measurement-floor model and sweep findings

## Dependencies

| Package | Version |
| ------- | ------- |
| numpy | 2.2.6 |
| matplotlib | 3.10.3 |
| PyYAML | 6.0.2 |
| SciPy (`clips` extra) | >=1.15, only for `experiments/post2_clip.py` |
| pytest (dev) | 8.4.1 |

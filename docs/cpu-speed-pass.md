# CPU backend speed pass (2026-12-07)

The model computes the same numbers as before, bit for bit: after 20 steps all 72 float fields of the patch
state are identical with and without these changes. Only how the compiled kernels run changed.

## Changes

| Item | Change | Where |
| --- | --- | --- |
| `pd_renorm_apply` without fibers | Its warp exchange shares the x-neighbour's cell scale, and a lane whose neighbour is not in its warp evaluates the scale itself. That is the same exact per-lane fallback as `pd_flux_limit` / `pd_limit_fluxes`, so it is now listed in `_LANE_SAFE` and runs as a plain launch instead of as fibers. 27 -> 3.4 ms a call. It was the most expensive kernel on the CPU. | `cpu/kernels.py` `_LANE_SAFE` |
| Kernel inlined into the thread loop | Plain launches copy the kernel's arguments into locals once per block, then call the kernel inlined (`[[clang::always_inline]]`) for every thread. Before, every thread unpacked the arguments again and made an indirect call. About 4 %. | `cpu/runtime/cuda_cpu.h` `__cc_sig::load` / `run`, `__cc_blocks` |
| `static thread_local` built-ins | `threadIdx`, `blockIdx`, `blockDim` and `gridDim` are internal to each module, so the compiler reaches them directly instead of through a TLS wrapper call. 5-10 %. | `cpu/runtime/cuda_cpu.h` |
| Fast diffusion on the CPU | `fastdiff.enable` no longer skips the CPU backend. The CPU kernels are compiled without FMA contraction (`-ffp-contract=off`), so the two-pass kernels give gpuwm's numbers to the bit there. On CUDA they still differ in the last bits. It replaces `wrf_smag_hd_w` / `_u` / `_v`. | `fastdiff.enable` |

`TRANSLATOR` is now "4", so kernels cached with the old fiber flags are compiled again.

## Measured

Measured in Idealized, whose CPU backend and gpuwm are the same as OARHT's. The CPU backend targets Windows. It was measured on a 4-core Xeon (2.1 GHz) through a temporary Linux build of
the kernel runtime (asm fibers instead of Win32 fibers, `-fPIC -fvisibility=hidden` so the shared objects behave
like DLLs). That port is not part of the repository. Settings: 5 km grid, 40 levels, Milbrandt-Yau 2-moment, one
storm, warm-up steps excluded, median step.

| Domain | Before | After | Speed-up |
| --- | ---: | ---: | ---: |
| 150 km (32 x 32 x 40) | 705 ms/step | 292 ms/step | 2.4x |
| 400 km (80 x 80 x 40) | 2316 ms/step | 1249 ms/step | 1.85x |

On the 150 km domain 96 % of a step is kernel time. NumPy work and launch overhead (~24 us a launch) are ~1 %.

## Looked at and not done

- SIMD across threads (one kernel call computing 8 threads at once): the heavy kernels branch per point
  (microphysics, the PD limiter), so it needs an ISPC-style vectorizing translator, not compiler flags.

Tests: `tests/test_fast_diffusion.py` now runs on the CPU too and checks that the two passes are bit-identical to
gpuwm's kernels there.

# GPAP on MGI

[GPAP](https://github.com/yogevshalmon/gpap) is a GPU library for mining entailed clauses: it
probes many sets of literals at once with unit propagation on the GPU and reports the ones that
conflict. It also shortens given clauses (vivification). This branch runs GPAP's engine on
mallob's GPU layer, MGI, so that GPAP's GPU work goes through the same `mgi::DeferredAPI` as the
rest of mallob.

**Status.** GPAP's engine runs on MGI, in assert and release builds. On every formula we compared
(7 instances and a small known-answer formula), it finds exactly the clauses it finds on its own
OpenCL plug, and vivifies clauses to the same result under each of its rules. No mallob job calls
it yet: `AlgoGPAP` ([src/app/sat/job/algo_gpap.hpp](../src/app/sat/job/algo_gpap.hpp)) is the
place, and it is still empty.

## How it fits

```
mallob process
 └─ mgi::DeferredAPI (OpenCL)
     ├─ mallob's own MGI kernels
     └─ MgiGpu  ←  GPAP engine (probing, clause mining, vivification)
```

GPAP reaches the GPU through one small interface, `gpap::Gpu` (GPAP's `<gpap/gpu_api.hpp>`):
allocate, copy, read back, run a kernel, report memory. GPAP ships a CUDA and an OpenCL
implementation of it. `MgiGpu` ([src/app/sat/gpap/mgi_gpu.hpp](../src/app/sat/gpap/mgi_gpu.hpp))
is a third one, on MGI: it loads GPAP's OpenCL kernels (`bcp.cl`) with MGI's kernel loader and
runs them as MGI tasks, by GPAP's launch rules (`<gpap/opencl_launch.hpp>`). It reports its
memory budget as a grant (`GpuMemory::GRANT`), less what it holds, and GPAP sizes its batches to
fit. A host hands its plug to `gpap::engine_create_on`; GPAP needs nothing else from mallob.

## Build and run

GPAP comes in with CMake `FetchContent` (CMake 3.18 or later), built without CUDA as a static
library. Until the GPAP side is merged into GPAP's `main`, the build pins a commit of GPAP's
`mallob-mgi-main` branch (GPAP's `main` plus the embedding interface);
`-DFETCHCONTENT_SOURCE_DIR_GPAP=<GPAP checkout>` builds against a local GPAP instead.

```bash
cmake --preset linux-release-gpu        # or by hand: -DMALLOB_USE_GPU=1 -DMALLOB_USE_GPAP=1
cmake --build build/linux-release-gpu -j --target test_gpap_mgi
build/linux-release-gpu/test_gpap_mgi   # from the repository root; --compare also times both plugs
```

`MALLOB_SUBPROC_DISPATCH_PATH` must be the build directory (the presets set it): CMake copies
MGI's and GPAP's kernels to `<build>/mgi_kernel` and `<build>/gpap_kernel`, and MGI loads them
from there at run time.

On WSL2, where NVIDIA ships no OpenCL, we ran on PoCL's CUDA driver, installed with GPAP's own
script: in a GPAP clone (for example `build/_deps/gpap-src`), run `scripts/setup_opencl.sh cuda`
once, then `source <(scripts/setup_opencl.sh env)` in the shell that runs the test.

[src/test/test_gpap_mgi.cpp](../src/test/test_gpap_mgi.cpp) checks `MgiGpu` on its own
(transfers larger than its bounce buffer, offsets, kernel launches, the memory it grants), known
answers, and then GPAP on `MgiGpu` against GPAP on its own OpenCL plug, on 7 instances from
`instances/`: the same unit and binary clauses (689, 567 and 5451 binary clauses, 24 units on the
structured ones), on both of GPAP's propagation kernels, and the same vivified clauses.

## Where it ran

| Machine | OpenCL | `test_gpap_mgi` |
|---|---|---|
| T4 (Google Colab) | NVIDIA, driver 580.82 | passed, assert and release builds and the `linux-release-gpu` preset (2026-12-09) |
| RTX 4080 Laptop (WSL2) | PoCL 7.2 over CUDA | passed, assert and release builds (2026-12-09) |

Earlier revisions also passed on an L4 (Colab) and an A100 (Technion cluster).

On the T4, the same probe sweeps through both plugs (`--compare`: same tuples, same batch, best
of 5 runs):

| Formula | Clauses | MGI time / GPAP's own OpenCL time, release build | assert build |
|---|---|---|---|
| entertainment08-1 | 1.0k | 1.09 | 1.02 |
| towers05-10 | 0.7k | 1.04 | 1.04 |
| roverg10-1 | 2.2k | 1.01 | 1.00 |
| roverg10-2 | 45k | 1.06 | 1.05 |
| r3unknown_10k | 43k | 1.01 | 1.01 |

GPAP runs a sweep on a job queue, in a few launches, so `MgiGpu`'s cost per launch (it waits for
each launch and copies through a bounce buffer) no longer shows; before the queue, MGI took 1.26
and 1.41 times as long on the two large formulas (L4, 2026-11-23). Creating an engine on `MgiGpu`
takes 3.5 to 5 s longer on the T4 (0.8 s on PoCL), because MGI compiles `bcp.cl` for each engine.

## Caveats

- **Debug builds compile unoptimised.** With `DEBUG` (`MALLOB_ASSERT` > 0), MGI compiles kernels
  on NVIDIA with `-cl-nv-opt-level=0`; on the T4 that cost the sweeps above no measurable time.
- **`MgiGpu` works around MGI's behaviour instead of changing it:**
  - MGI's queue is out-of-order and its transfers do not wait for queued tasks, so every launch
    waits for the previous one and every transfer waits for the last launch;
  - MGI's reads and writes of device-local memory leave a staging buffer behind each time, so host
    transfers go through one persistent 8 MiB host-visible buffer;
  - MGI aborts the process on a failed allocation, so `MgiGpu` refuses buffers past its own limit
    (its memory budget, at most 1 GiB) with an error GPAP can report.
- **Leaks.** `freeObj` retains instead of releasing (`clRetain*`), so buffers, events and cloned
  kernels are never freed. Every buffer an engine frees stays allocated: with the test's 1 GiB
  budget, up to about 220 MB of row buffers per engine, plus its parameter blocks and argument
  copies. That is fine for the test, but a long-running worker would run the GPU out of memory,
  and MGI aborts on a failed allocation. Not fixed here.
- **Not covered:** mallob's own MGI resolution worker. Its part of `test_mgi_base` hung on PoCL
  (2026-11-23: the task never leaves `CL_SUBMITTED`); it passes the API part.

## Next steps to discuss

1. **Where GPAP runs in mallob.** `AlgoGPAP` gets the job's clauses and returns clauses for
   sharing: GPAP can mine new short clauses from the formula, and shorten (vivify) clauses the
   solvers learned.
2. **MGI items that limit a heavy user like GPAP:** ordering of transfers against queued tasks,
   the leaks, returning errors instead of aborting, compiling a kernel file once per process, and
   device queries (largest work group, memory) for the launch rules. When `freeObj` releases, it
   must also erase the handle from MGI's per-memory maps: OpenCL can hand the same handle out
   again, and `ProtectedMap::insert` asserts on a duplicate in debug builds.
3. **Upstreaming.** GPAP's `mallob-mgi-main` into GPAP's `main`, then pin a release here.
4. **Memory.** How much of the GPU mallob gives GPAP: `MgiGpu`'s budget is the grant GPAP sizes to.

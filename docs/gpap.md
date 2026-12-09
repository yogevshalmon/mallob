# GPAP on MGI

[GPAP](https://github.com/yogevshalmon/gpap) is a GPU library for SAT. It runs unit propagation
on many partial assignments at once, one per GPU row. With that it finds clauses the formula
implies (units and binary clauses whose negation propagates to a conflict) and shortens given
clauses (vivification). Its C and C++ API takes a formula and returns clauses.

This integration runs GPAP's engine on MGI, mallob's GPU layer, so GPAP's GPU work goes through
the same `mgi::DeferredAPI` as mallob's own kernels.

## How it works

```
mallob process
 └─ mgi::DeferredAPI (OpenCL)
     ├─ mallob's own MGI kernels
     └─ MgiGpu  ←  GPAP engine
```

GPAP reaches the GPU only through one interface, `gpap::Gpu` (GPAP's `<gpap/gpu_api.hpp>`):
allocate, copy, read back, run a kernel, report memory. GPAP ships a CUDA and an OpenCL
implementation of it. `MgiGpu` ([src/app/sat/gpap/mgi_gpu.hpp](../src/app/sat/gpap/mgi_gpu.hpp))
implements it on MGI. A host opens one with `MgiGpu::open` and passes it to
`gpap::engine_create_on`, which returns an ordinary GPAP engine; GPAP needs nothing else from
mallob.

- **Kernels.** `MgiGpu` loads GPAP's OpenCL kernel file, `bcp.cl`, with MGI's kernel loader and
  runs each kernel as an MGI task. Launch sizes and argument layout follow GPAP's launch rules
  (`<gpap/opencl_launch.hpp>`), the same rules as GPAP's own OpenCL plug.
- **Memory.** `MgiGpu` gets a memory budget when it is opened. It reports the budget to GPAP as a
  grant (`GpuMemory::GRANT`), less what it holds, and GPAP sizes its batches to fit. It refuses a
  buffer larger than the budget or 1 GiB with an error GPAP reports, because MGI aborts the
  process on a failed allocation.
- **Ordering.** MGI's queue may run tasks out of order, and its transfers do not wait for queued
  tasks. So each launch waits for the previous one, and each transfer waits for the last launch.
- **Transfers.** Host copies go through one persistent 8 MiB host-visible buffer, because MGI's
  direct reads and writes of device memory leave a staging buffer behind each time.

## Build

GPAP comes in through CMake `FetchContent` (CMake 3.18 or later) at the commit pinned in
[CMakeLists.txt](../CMakeLists.txt), built as a static library without CUDA. To build against a
local GPAP checkout instead, add `-DFETCHCONTENT_SOURCE_DIR_GPAP=<path>`.

```bash
cmake --preset linux-release-gpu        # or by hand: -DMALLOB_USE_GPU=1 -DMALLOB_USE_GPAP=1
cmake --build build/linux-release-gpu -j --target test_gpap_mgi
```

MGI loads kernels at run time from the build directory: CMake copies MGI's and GPAP's kernels to
`<build>/mgi_kernel` and `<build>/gpap_kernel`, and `MALLOB_SUBPROC_DISPATCH_PATH` must name the
build directory (the presets set it).

Without a vendor OpenCL driver (for example on WSL2, where NVIDIA ships none), PoCL's CUDA driver
works. In a GPAP checkout (for example `build/linux-release-gpu/_deps/gpap-src`), run
`scripts/setup_opencl.sh cuda` once, then `source <(scripts/setup_opencl.sh env)` in the shell
that runs mallob.

## Test

```bash
build/linux-release-gpu/test_gpap_mgi             # from the repository root
build/linux-release-gpu/test_gpap_mgi --compare   # also times both plugs on the same sweeps
```

[src/test/test_gpap_mgi.cpp](../src/test/test_gpap_mgi.cpp) checks `MgiGpu` on its own
(transfers larger than its bounce buffer, offsets, launches, the memory it grants) and on a small
formula with known answers. It then runs GPAP on `MgiGpu` and on GPAP's own OpenCL plug over 7
formulas from `instances/`, and requires the same results from both: the same mined clauses on
each of GPAP's propagation kernels, and the same vivified clauses under each vivification rule.

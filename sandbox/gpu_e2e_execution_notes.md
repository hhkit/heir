# GPU E2E Execution Notes

These notes capture the current execution route for the sandbox GPU MVP.

## Preferred Route: Upstream MLIR GPU/NVVM

Use upstream MLIR's GPU/NVVM path first.

Relevant upstream facts:

- `scf.forall` is a target-independent parallel region. Its `mapping`
  attributes can describe concrete processing elements such as CUDA grid/thread
  dimensions, but later lowerings decide how to materialize those mappings.
  Source: https://mlir.llvm.org/docs/Dialects/SCFDialect/
- MLIR's GPU dialect has `gpu.launch`, `gpu.launch_func`, `gpu.module`,
  `gpu.binary`, and an NVVM compilation flow. Source:
  https://mlir.llvm.org/docs/Dialects/GPU/
- MLIR documents `gpu-lower-to-nvvm-pipeline` as the default NVVM target
  compilation pipeline. It lowers primary dialects including `arith`, `memref`,
  `scf`, `vector`, `gpu`, and `nvgpu`, but it requires explicitly parallel IR;
  it does not discover GPU parallelism itself. Source:
  https://mlir.llvm.org/docs/Dialects/GPU/

This matches the MVP shape: HEIR should make coefficient parallelism explicit
before invoking the GPU/NVVM path.

## Fallback Route: IREE CUDA

Use IREE only if the upstream route fails one of the agreed MVP requirements:

1. It cannot compile the relinearization pipeline.
2. It compiles but cannot execute on the RTX 5090.
3. It executes but is clearly too slow to be a useful GPU baseline.

IREE is a plausible fallback because its CUDA deployment docs describe
compiling for CUDA with `iree-compile --iree-hal-target-device=cuda` and
installing a runtime with the CUDA HAL driver. Source:
https://iree.dev/guides/deployment-configurations/gpu-cuda/

## Sandbox Harness Shape

Use a Python driver for the MVP harness. The driver should orchestrate:

1. HEIR lowering for the CPU reference path.
2. HEIR lowering plus GPU/NVVM lowering for the GPU path.
3. Host/GPU input and output marshaling.
4. CPU/GPU output comparison.
5. Baseline timing collection.

Keep any C++ or CUDA runtime shim as small as possible and call it from the
Python driver only when MLIR runner-style execution is insufficient.

Current entrypoint:

```text
bazel run //sandbox:gpu_mvp_harness -- probe
bazel run //sandbox:gpu_mvp_harness -- lower --allow-planned-gpu-failure
```

The harness currently writes:

```text
/tmp/heir_gpu_mvp/manifest.json
/tmp/heir_gpu_mvp/cpu_reference.mlir
/tmp/heir_gpu_mvp/planned_gpu.mlir
/tmp/heir_gpu_mvp/lowering_report.json
```

It also has a `compare` subcommand for exact comparison of future CPU/GPU JSON
runner outputs.

## Data Layout

Use explicit component x coefficient x limb buffers at the harness boundary.

This is intentionally more physical than the polynomial type system and easier
to compare across CPU and GPU. The polynomial lowering can still use tensors
internally; the harness boundary should flatten or reshape those tensors into
the explicit physical layout.

## CPU Reference

Use the existing HEIR lowering path as the CPU reference unless it becomes
harder than writing a tiny standalone reference for the specific
relinearization case.

The MVP correctness requirement is CPU/GPU equality, not a new formally
specified standalone evaluator.

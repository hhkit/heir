# GPU MVP TODO

This TODO tracks the remaining work to make the sandbox relinearization GPU MVP
run end-to-end on an RTX 5090.

## Current State

- The sandbox harness exists at
  [`sandbox/gpu_mvp_harness.py`](gpu_mvp_harness.py).
- `bazel run //sandbox:gpu_mvp_harness -- probe` reports the planned ABI and
  available tools.
- `--polynomial-apply-coeff-to-forall` exists, implemented by
  [`lib/Dialect/Polynomial/Transforms/PolynomialApplyCoeffToForall.cpp`](../lib/Dialect/Polynomial/Transforms/PolynomialApplyCoeffToForall.cpp),
  and rewrites coefficient-form `polynomial.apply_coefficientwise` to
  `scf.forall` while preserving the surrounding polynomial type contract with
  `polynomial.to_tensor` and `polynomial.from_tensor`.
- Positive lit coverage for `apply_coefficientwise -> scf.forall` lives in
  [`tests/Dialect/Polynomial/Transforms/apply_coeff_to_forall.mlir`](../tests/Dialect/Polynomial/Transforms/apply_coeff_to_forall.mlir)
  and covers semantic `rns.convert_basis`, lowered basis-conversion-like bodies,
  and simple modular arithmetic bodies.
- `bazel run //sandbox:gpu_mvp_harness -- lower` is implemented by
  [`sandbox/gpu_mvp_harness.py`](gpu_mvp_harness.py) and produces the
  CPU-reference IR and planned GPU IR in `/tmp/heir_gpu_mvp`.

## TODO

1. Add negative or edge coverage for `apply_coefficientwise -> scf.forall`.
   - Cover non-coefficient-form inputs if this becomes a common failure mode.
   - Cover multi-op bodies with non-hoistable constants if canonicalization
     starts obscuring cloned-body checks.

2. Normalize named pointwise polynomial ops.
   - Lower or canonicalize `polynomial.add`, `polynomial.sub`, and
     `polynomial.mul_scalar` through the same coefficient-region abstraction.
   - Ensure eval-form `polynomial.mul` has a GPU-compatible pointwise lowering.

3. Decide the MVP NTT/INTT route in code.
   - First try reusing the existing `PolynomialToModArith` NTT/INTT expansion.
   - GPU-map the resulting loop structure if possible.
   - Add a sandbox call boundary only if the expanded loop route blocks E2E.

4. Handle wide modular multiplication correctly.
   - Audit generated `mod_arith.mul` lowering for the 40-bit YOLO moduli.
   - Ensure GPU lowering does not silently overflow `i64`.
   - Add a focused test for representative 40-bit modular multiplication.

5. Extend the harness from lowering-only to execution.
   - Compile the planned GPU IR through upstream MLIR GPU/NVVM.
   - Add the minimum runtime invocation needed to execute on an RTX 5090.
   - Keep the Python driver as the orchestration entrypoint.

6. Add CPU/GPU output materialization.
   - Emit or collect output as explicit component x coefficient x limb buffers.
   - Use exact integer comparison via the existing `compare` subcommand.
   - Compare `out: 2 x 1024 x 2` for the relinearization pipeline.

7. Add baseline timing.
   - Report GPU compile time separately from GPU execution time.
   - Report CPU-reference timing separately.
   - Do not enforce a speedup bar before correctness is stable.

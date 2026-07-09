# Polynomial `apply_coefficientwise` GPU MVP

## Goal

Extend HEIR with a minimal GPU-oriented lowering for
`polynomial.apply_coefficientwise`, using the existing polynomial/RNS/modarith
pipeline as much as possible.

The MVP should prove that coefficient-parallel polynomial work can become a GPU
kernel formation point and can execute the relinearization pipeline
end-to-end on an RTX 5090. This is a sandbox spike: correctness and a baseline
GPU timing matter more than a stable backend architecture.

Although `polynomial.apply_coefficientwise` is the first kernel boundary, the
relinearization snapshots show that full E2E also needs NTT/INTT, eval-form
pointwise arithmetic, tensor layout plumbing, RNS slicing/packing, and correct
wide modular multiplication.

## Starting Pipeline

Use the existing path that produces the IR shape captured in:

```text
sandbox/relinearize_after_attach_ntt_roots.mlir
sandbox/relinearize_after_rns_lower_convert_basis.mlir
sandbox/relinearize_after_polynomial_to_mod_arith.mlir
```

```text
ckks-decompose-relinearize
-> ckks-to-lwe
-> lwe-decompose
-> lwe-to-polynomial
-> convert-polynomial-mul-to-ntt
-> attach-ntt-roots
```

At this point, key basis-extension work appears as
`polynomial.apply_coefficientwise` over polynomial coefficients. For example:

```mlir
%3 = polynomial.apply_coefficientwise(%1 : !poly2) {
^bb0(%coeff: !rns_L0, %i: index):
  %converted = rns.convert_basis %coeff {targetBasis = !rns_L2}
      : !rns_L0 -> !rns_L2
  polynomial.yield %converted : !rns_L2
} -> !poly4
```

The same relinearization pipeline also contains operations that are not
coefficientwise:

```text
polynomial.ntt
polynomial.intt
```

and operations that are pointwise after tensor/polynomial materialization:

```text
polynomial.mul in eval form
polynomial.add
polynomial.sub
polynomial.mul_scalar
rns.extract_slice
tensor.extract / extract_slice / from_elements / reshape / concat
```

Eval/NTT form is still preferred for multiplication-heavy polynomial work:
`polynomial.mul` becomes pointwise over evaluation slots after NTT. That does
not mean `polynomial.apply_coefficientwise` should lower eval-form inputs as if
they were coefficients. The operation's region receives a coefficient and a
degree/index, so this pass must treat it as coefficient-domain semantics. If a
value is in eval form, the pipeline should either convert it back to coeff form
before this pass or use a separate eval-slot-parallel lowering with explicit
semantics.

Today `PolynomialToModArith` lowers this to a sequential `scf.for` with
`tensor.extract` and `tensor.insert`. The GPU MVP should replace that lowering
for `apply_coefficientwise` with an `scf.forall`-based lowering before
`rns.convert_basis` is expanded. Keeping `rns.convert_basis` semantic during
kernel formation makes the first pass simpler; after the `forall` has been
formed, the normal RNS lowering should expand the body to scalar `rns` and
`mod_arith` operations. If `rns-lower-convert-basis` cannot handle operations
inside `scf.forall` regions, the fallback is to run RNS lowering first and form
the `forall` around the already-expanded scalar body.

## Proposed MVP Pipeline

```text
                    +--------------------------------+
                    | scheme-to-polynomial lowering  |
                    | ckks-decompose-relinearize     |
                    | -> ckks-to-lwe                 |
                    | -> lwe-decompose               |
                    | -> lwe-to-polynomial           |
                    +--------------------------------+
                                    |
                                    v
                    +--------------------------------+
                    | polynomial-domain preparation  |
                    | convert-polynomial-mul-to-ntt  |
                    | -> attach-ntt-roots            |
                    | -> normalize-coeff-pointwise   |
                    +--------------------------------+
                                    |
                                    v
                    +--------------------------------+
                    | polynomial op-classification   |
                    +--------------------------------+
                                    |
              +---------------------+---------------------+
              |                     |                     |
              v                     v                     v
    +--------------------+ +--------------------+ +--------------------+
    | coeff-domain maps  | | eval-domain maps   | | domain transforms  |
    | apply_coeffwise    | | eval mul/add/sub   | | polynomial.ntt     |
    | coeff add/sub      | | eval mul_scalar    | | polynomial.intt    |
    | coeff mul_scalar   | |                    | |                    |
    +--------------------+ +--------------------+ +--------------------+
              |                     |                     |
              v                     v                     v
    +--------------------+ +--------------------+ +--------------------+
    | polynomial-apply-  | | slot-parallel      | | staged transform   |
    | coeff-to-forall    | | tensor/scf.forall  | | lowering           |
    +--------------------+ +--------------------+ +--------------------+
              |                     |                     |
              +---------------------+---------------------+
                                    |
                                    v
                    +--------------------------------+
                    | shared tensor/scf/rns/arith IR |
                    | rns-lower-convert-basis        |
                    | -> polynomial-to-mod-arith     |
                    +--------------------------------+
                                    |
                                    v
                    +--------------------------------+
                    | GPU execution lowering         |
                    | upstream MLIR GPU/NVVM         |
                    | -> sandbox runtime harness     |
                    +--------------------------------+
```

The executable pass sequence is still serial, but the polynomial lowering phase
should be designed as a fork/join over disjoint polynomial op classes:
coefficient-domain maps, eval-domain pointwise maps, and NTT/INTT domain
transforms. Structural materialization through tensors is the shared lowering
substrate used by those branches rather than a fourth compute branch.

The current harness sequence is:

```text
ckks-decompose-relinearize
-> ckks-to-lwe
-> lwe-decompose
-> lwe-to-polynomial
-> convert-polynomial-mul-to-ntt
-> attach-ntt-roots
-> polynomial-normalize-coeff-pointwise
-> polynomial-apply-coeff-to-forall
-> rns-lower-convert-basis
-> polynomial-to-mod-arith
```

The executable sandbox harness now runs
`--polynomial-normalize-coeff-pointwise` immediately before
`--polynomial-apply-coeff-to-forall`, so coefficient-form named pointwise ops
join the same coefficient-region lowering path as explicit
`polynomial.apply_coefficientwise`.

Use upstream MLIR GPU/NVVM lowering first. This is a good fit because upstream
MLIR has an NVVM lowering pipeline for explicitly parallel GPU IR; the HEIR
work in this MVP is to make coefficient parallelism explicit before invoking
that route. See `sandbox/gpu_e2e_execution_notes.md` for the web-backed
execution notes.

Use IREE as the fallback execution route if the upstream MLIR GPU/NVVM path:

1. cannot compile the relinearization pipeline;
2. compiles but cannot execute on the RTX 5090; or
3. executes but is clearly too slow to be a useful GPU baseline.

## New Pass

Add a new pass:

```text
--polynomial-apply-coeff-to-forall
```

Possible location:

```text
sandbox/
```

If the spike graduates from sandbox, the production location can be decided
later. Plausible homes are:

```text
lib/Dialect/Polynomial/Conversions/PolynomialToGPU/
lib/Dialect/Polynomial/Transforms/
```

The pass should be narrow and conservative.

## Pass Responsibilities

1. Match `polynomial.apply_coefficientwise`.
2. Require coefficient-form input polynomials. Eval-form inputs are left
   unchanged by this pass; silently treating evaluation slots as coefficients
   would change the meaning of the region.
3. Require statically known polynomial degree.
4. Convert polynomial values to tensors of coefficients:

   ```text
   !polynomial.polynomial<ring = #ring>
   -> tensor<N x coefficient-type>
   ```

   Reuse the same type-materialization logic as `PolynomialToModArith`.

5. Emit `scf.forall` over the polynomial degree.
6. In each `forall` body:
   - extract the input coefficient at the current coefficient index;
   - map the region coefficient block argument to that extracted value;
   - map the region degree block argument to the `forall` induction variable;
   - clone the original `apply_coefficientwise` body;
   - insert the yielded coefficient into the shared output tensor.
7. Replace the original `apply_coefficientwise` with the resulting tensor value.

Before this pass, `--polynomial-normalize-coeff-pointwise` rewrites
coefficient-form named polynomial pointwise operations:

```text
polynomial.add
polynomial.sub
polynomial.mul_scalar
```

For binary `add` and `sub`, the normalization materializes the right-hand side
with `polynomial.to_tensor` and extracts the matching coefficient inside the
`apply_coefficientwise` body. Eval-form pointwise ops are intentionally not
normalized through this path.

When their operands/results are in coefficient form, these can become aliases
of `polynomial.apply_coefficientwise`, in the same spirit that named linalg
operations can be represented by `linalg.generic`. This gives the coefficient
GPU path one coefficient-region abstraction to lower. For the MVP, correctness
is more important than optimizing these aliases into distinct
coefficient-by-limb kernels.

This pass is not responsible for `polynomial.ntt` or `polynomial.intt`. Those
are not coefficientwise operations: each output depends on multiple input
coefficients through either a full transform or a staged butterfly network. Full
E2E therefore needs a separate MVP path for NTT/INTT, either by reusing the
existing `polynomial-to-mod-arith` expansion and GPU-mapping the resulting
loops, or by adding dedicated sandbox GPU NTT kernels. The lowest-risk first
route is to reuse the existing expansion and specialize later.

Eval-form `polynomial.mul` is pointwise over evaluation slots and RNS limbs
after materialization. The named add/sub/mul-scalar operations can be pointwise
in either coefficient or eval representation, but should keep their domain
explicit so the GPU path does not confuse coefficient indices with NTT slots.
Eval-form pointwise ops should not alias `polynomial.apply_coefficientwise`;
they should lower through a separate slot-parallel tensor/`scf.forall` path.

## Lowering Shape

Conceptually, the conversion should produce:

```mlir
%out = tensor.empty() : tensor<1024x!rns_L2>
%result = scf.forall (%i) in (1024)
    shared_outs(%shared = %out) -> tensor<1024x!rns_L2> {
  %coeff = tensor.extract %input[%i] : tensor<1024x!rns_L0>

  // Cloned polynomial.apply_coefficientwise region body.
  // For basis conversion this may include:
  //   rns.extract_residue
  //   mod_arith.lift
  //   mod_arith.encapsulate
  //   mod_arith.reduce
  //   rns.pack

  scf.forall.in_parallel {
    // Insert the yielded coefficient at index %i.
  }
}
```

The exact insertion op should follow MLIR's current tensor destination style for
`scf.forall` shared outputs.

## Target And Execution Boundary

The polynomial lowering should first target this IR boundary:

```text
scf.forall + tensor + rns + mod_arith + arith
```

Then rely on standard MLIR GPU lowering to map:

```text
scf.forall -> gpu.launch / gpu.func
tensor -> memref through bufferization
arith/modarith/rns -> scalar arithmetic lowering
```

Tensors are acceptable as the physical representation through this stage. The
execution pipeline should bufferize later for GPU execution rather than making
the polynomial pass directly manage memrefs and runtime ABI details.

Direct CUDA source emission from HEIR is out of scope for the MVP. The E2E demo
still needs executable GPU code, but that should come from upstream MLIR
GPU/NVVM lowering and a sandbox-only runtime harness. The harness should be a
Python driver that orchestrates HEIR lowering, GPU lowering, execution,
comparison, and timing. IREE is the backup if the upstream lowering route hits
one of the fallback triggers above.

The sandbox harness entrypoint is:

```text
bazel run //sandbox:gpu_mvp_harness -- probe
bazel run //sandbox:gpu_mvp_harness -- lower
```

The `lower` command writes a manifest, CPU-reference IR, planned-GPU IR, stderr
logs, and a lowering report to `/tmp/heir_gpu_mvp` by default.

The harness boundary should use explicit component x coefficient x limb buffers.
This layout exposes the physical ciphertext structure needed by the GPU path
and gives the CPU/GPU comparison a simple shared representation. The polynomial
lowering may still use tensors internally and reshape or flatten into this
layout at the harness boundary.

For the current relinearization pipeline, the physical shapes are:

```text
arg0: 3 x 1024 x 2       // ciphertext component x coefficient x L1 limb
arg1: 2 x 2 x 1024 x 3   // key-switch component x output component x coefficient x L2 limb
out:  2 x 1024 x 2       // ciphertext component x coefficient x L1 limb
```

The CPU/GPU comparison should use exact integer equality for every output limb.

## Parallelization Strategy

Parallelize over coefficients first:

```text
parallel: coefficient index
inside each thread: all limb work needed for that coefficient
```

This is important because RNS basis conversion is not purely limbwise.
`rns.convert_basis` needs multiple source limbs to compute target limbs, so it
does not naturally fit a simple independent limb loop.

This does not reject limb-level IR. The MVP should still expose limb work inside
the coefficient body after RNS lowering, because that is the right level for
reasoning about FHE arithmetic. The conservative choice is just not to split a
single basis conversion across independent limb work-items yet.
The tradeoffs are written out in
`sandbox/coefficient_parallel_basis_conversion_caveats.md`.

Later optimized passes can use coefficient-by-limb parallelism for simpler ops
such as:

```text
polynomial.add
polynomial.sub
polynomial.mul_scalar
```

but the first GPU kernel should keep basis conversion coefficient-parallel.
Fusion is deferred until the first E2E path works.

NTT/INTT need a different parallelization strategy. They are staged global
coefficient transforms, not per-coefficient maps. For the MVP, it is acceptable
to GPU-map the loop structure produced by the existing lowering before
designing a high-performance butterfly implementation.

Eval-form pointwise arithmetic should use slot-parallel work rather than the
coefficient-region path. Coefficient-domain basis conversion and eval-domain
pointwise multiplication can both be GPU-parallel, but they are distinct
domains and should remain explicit in the lowering pipeline.

Modular multiplication is a correctness-critical detail. The relinearization moduli are
roughly 40-bit values, so multiplying two residues needs more than 64 bits
before reduction. Any GPU lowering for `mod_arith.mul`, NTT butterflies,
eval-form `polynomial.mul`, or `mul_scalar` must avoid silent `i64` overflow.

## First Test And Demo

Create a reduced lit test based on
`sandbox/relinearize_after_attach_ntt_roots.mlir`.

Input:

```mlir
%3 = polynomial.apply_coefficientwise(%1 : !poly2) {
^bb0(%coeff: !rns_L0, %i: index):
  %converted = rns.convert_basis %coeff {targetBasis = !rns_L2}
      : !rns_L0 -> !rns_L2
  polynomial.yield %converted : !rns_L2
} -> !poly4
```

Expected checks:

```text
CHECK: scf.forall
CHECK: tensor.extract
CHECK: rns.convert_basis
CHECK: scf.forall.in_parallel
```

If the test runs after `rns-lower-convert-basis`, check for the lowered body
instead:

```text
CHECK: rns.extract_residue
CHECK: mod_arith.lift
CHECK: mod_arith.encapsulate
CHECK: mod_arith.reduce
CHECK: rns.pack
```

Per repository convention, use `CHECK`, not `CHECK-LABEL`.

The reduced lit test is not the acceptance demo. The MVP demo input is the
relinearization pipeline, based on
`tests/Dialect/LWE/Conversions/lwe_to_polynomial/lower_relinearize_to_polynomial.mlir`.
The sandbox harness should compile and run both:

```text
CPU reference path using the existing HEIR lowering
GPU path on RTX 5090
```

and compare their outputs for equality. It should also report baseline GPU
timing so later work has a performance reference. Timing-only is enough for the
MVP; there is no minimum speedup bar before correctness is stable.

The full demo must exercise more than `apply_coefficientwise`. It should include
at least:

```text
basis conversion per coefficient
forward NTT
eval-form pointwise multiply/add
inverse NTT
RNS slice and basis reduction pieces
final sub, mul_scalar, and add
```

## Deferred Work

Defer the following until the basic kernel exists:

- default-on horizontal fusion of multiple `apply_coefficientwise` ops;
- fusion with `polynomial.ntt` or `polynomial.intt`;
- limb-major layout rewrites;
- register-pressure based kernel splitting;
- warp-shuffle NTT implementation;
- dedicated high-performance NTT/INTT kernels;
- full ciphertext-level layout selection;
- direct CUDA source emission from HEIR;
- basic fusion of `apply_coefficientwise` kernels;
- adding a new eval-domain generic region op such as
  `polynomial.apply_slotwise`; direct lowering of named eval-form pointwise ops
  is preferred for the MVP, and a new abstraction should only be reconsidered
  if those lowerings duplicate too much logic;
- productionizing the sandbox runtime harness.

## Success Criteria

The MVP is successful when:

1. A lit test shows `polynomial.apply_coefficientwise` lowering to `scf.forall`.
2. The original coefficient region body is preserved inside the parallel body.
3. The output tensor type matches the polynomial coefficient tensor shape.
4. Named polynomial elementwise ops can normalize to
   `polynomial.apply_coefficientwise`.
5. Eval-form pointwise polynomial arithmetic has a GPU-compatible lowering.
6. NTT/INTT have an MVP GPU-compatible lowering, even if it is not yet the
   final optimized kernel design.
7. The GPU path correctly handles modular multiplication without `i64`
   overflow.
8. The relinearization pipeline can compile through the sandbox GPU path.
9. The sandbox harness can execute the GPU path on an RTX 5090.
10. The GPU result matches the CPU reference result.
11. The harness reports baseline GPU timing.

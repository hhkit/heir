# Polynomial GPU MVP

## Core Idea

The MVP is deliberately simple:

1. Lower polynomial-level parallelism to `scf.forall`.
2. Keep the IR in normal MLIR dialects: `scf`, `tensor`, `rns`, `mod_arith`,
   and `arith`.
3. Hand that IR to upstream MLIR GPU/NVVM lowering.

HEIR's job in this spike is not to become a GPU backend. HEIR's job is to make
the polynomial computation explicit enough that upstream MLIR can see parallel
work.

The first implemented path is coefficient-domain work:

```text
polynomial.apply_coefficientwise
-> scf.forall over coefficient index
```

The full relinearization path also needs eval-domain pointwise arithmetic and
NTT/INTT. Those are separate operation classes and should not be forced through
`polynomial.apply_coefficientwise`.

## Pipeline Graph

The executable pass sequence is serial, but conceptually the polynomial phase is
a fork/join over disjoint polynomial operation classes.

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

The current runnable sandbox sequence is:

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

For a concrete pass-by-pass mock dump with 32 coefficients and 4 RNS limbs, see
[`sandbox/polynomial_gpu_mvp_mock_pipeline_ir.md`](polynomial_gpu_mvp_mock_pipeline_ir.md).

The sandbox harness runs that planned GPU lowering with:

```text
python3 sandbox/gpu_mvp_harness.py lower
```

## Transform Sketches

This section is the main contract for the MVP. Each transform should be
understandable from its local IR rewrite.

### Scheme To Polynomial

Purpose: move from scheme/LWE-level operations into polynomial operations.

```mlir
// input IR
%out = ckks.relinearize %ct, %key : ...

//   |
//   v

%poly_ct = lwe.to_polynomial %ct : ...
%poly_key = lwe.to_polynomial %key : ...
```

This phase is existing infrastructure. The GPU MVP starts once the program is
mostly in the Polynomial dialect.

### Convert Polynomial Mul To NTT

Purpose: prefer eval form for multiplication-heavy polynomial work.

```mlir
// input IR
%prod = polynomial.mul %a, %b : !poly_coeff

//   |
//   v

%a_eval = polynomial.ntt %a : !poly_coeff
%b_eval = polynomial.ntt %b : !poly_coeff
%prod_eval = polynomial.mul %a_eval, %b_eval : !poly_eval
```

If a coeff-domain consumer later needs the value, this pass inserts an INTT:

```mlir
%prod_coeff = polynomial.intt %prod_eval : !poly_eval
```

This matters because `polynomial.apply_coefficientwise` is coeff-only. Eval
slots are not coefficients.

### Attach NTT Roots

Purpose: make NTT/INTT operations explicit enough to lower.

```mlir
// input IR
%eval = polynomial.ntt %poly : !poly_coeff

//   |
//   v

%eval = polynomial.ntt %poly {root = #root} : !poly_coeff
```

The exact attribute shape depends on the coefficient modulus or RNS basis. The
important point is that the transform metadata travels with the op before later
lowering expands the transform.

### Normalize Coeff Pointwise

Purpose: route coeff-form named pointwise ops through the same coefficient
region abstraction as explicit `polynomial.apply_coefficientwise`.

Implemented pass:

```text
--polynomial-normalize-coeff-pointwise
```

```mlir
// input IR
%sum = polynomial.add %lhs, %rhs : !poly_coeff

//   |
//   v

%rhs_tensor = polynomial.to_tensor %rhs : !poly_coeff -> tensor<Nx!coeff>
%sum = polynomial.apply_coefficientwise(%lhs : !poly_coeff) {
^bb0(%lhs_coeff: !coeff, %i: index):
  %rhs_coeff = tensor.extract %rhs_tensor[%i] : tensor<Nx!coeff>
  %sum_coeff = mod_arith.add %lhs_coeff, %rhs_coeff : !coeff
  polynomial.yield %sum_coeff : !coeff
} -> !poly_coeff
```

Also normalized:

```text
polynomial.sub
polynomial.mul_scalar
```

RNS coefficients lower limbwise inside the apply body:

```mlir
%lhs0 = rns.extract_residue %lhs_coeff {index = 0 : index} : !rns -> !q0
%rhs0 = rns.extract_residue %rhs_coeff {index = 0 : index} : !rns -> !q0
%sum0 = mod_arith.add %lhs0, %rhs0 : !q0
%packed = rns.pack %sum0, ... : !q0, ...
```

Eval-form `add/sub/mul/mul_scalar` are intentionally not normalized here. They
belong to the eval-domain slot-parallel path.

### Apply Coeff To Forall

Purpose: turn a coefficient-region operation into explicit parallel work.

Implemented pass:

```text
--polynomial-apply-coeff-to-forall
```

```mlir
// input IR
%out = polynomial.apply_coefficientwise(%in : !poly_q0) {
^bb0(%coeff: !rns_q0, %i: index):
  %converted = rns.convert_basis %coeff {targetBasis = !rns_q01}
      : !rns_q0 -> !rns_q01
  polynomial.yield %converted : !rns_q01
} -> !poly_q01

//   |
//   v

%in_tensor = polynomial.to_tensor %in : !poly_q0 -> tensor<Nx!rns_q0>
%empty = tensor.empty() : tensor<Nx!rns_q01>
%out_tensor = scf.forall (%i) in (N)
    shared_outs(%shared = %empty) -> tensor<Nx!rns_q01> {
  %coeff = tensor.extract %in_tensor[%i] : tensor<Nx!rns_q0>

  %converted = rns.convert_basis %coeff {targetBasis = !rns_q01}
      : !rns_q0 -> !rns_q01
  %slice = tensor.from_elements %converted : tensor<1x!rns_q01>

  scf.forall.in_parallel {
    tensor.parallel_insert_slice %slice into %shared[%i] [1] [1]
        : tensor<1x!rns_q01> into tensor<Nx!rns_q01>
  }
}
%out = polynomial.from_tensor %out_tensor : tensor<Nx!rns_q01> -> !poly_q01
```

Verifier rule:

```text
polynomial.apply_coefficientwise requires coeff form.
```

Eval-form `apply_coefficientwise` is rejected instead of being interpreted as a
slotwise operation. In coeff form, the loop index names a polynomial
coefficient. In eval form, the analogous index names an NTT/evaluation slot.
Those domains are not interchangeable.

### Lower RNS Convert Basis

Purpose: expand semantic basis conversion inside the parallel body.

```mlir
// input IR inside scf.forall
%converted = rns.convert_basis %coeff {targetBasis = !rns_q01}
    : !rns_q0 -> !rns_q01

//   |
//   v

%q0 = rns.extract_residue %coeff {index = 0 : index} : !rns_q0 -> !Zq0
%lifted = mod_arith.lift centered %q0 : !Zq0 -> i32
%q1_wide = mod_arith.encapsulate %lifted : i32 -> !Zq1
%q1 = mod_arith.reduce %q1_wide : !Zq1
%converted = rns.pack %q0, %q1 : !Zq0, !Zq1
```

The MVP parallelizes over coefficients first because basis conversion needs all
source limbs for one coefficient. Limb work stays inside the coefficient body
instead of becoming independent limb work-items.

### Polynomial To Mod Arith

Purpose: remove remaining Polynomial dialect operations by materializing tensor
and scalar arithmetic.

```mlir
// input IR
%poly_tensor = polynomial.to_tensor %poly : !poly -> tensor<Nx!coeff>

//   |
//   v

%coeff = tensor.extract %poly_tensor[%i] : tensor<Nx!coeff>
%sum = mod_arith.add %coeff, %other : !coeff
```

For the MVP, this pass is reused as much as possible. The new coefficient
parallel path exists to avoid lowering `apply_coefficientwise` to a sequential
loop too early.

### Eval-Domain Slot Parallel Lowering

Purpose: lower eval-form pointwise operations without pretending eval slots are
coefficients.

Planned, not yet implemented.

```mlir
// input IR
%prod = polynomial.mul %a_eval, %b_eval : !poly_eval
%sum = polynomial.add %prod, %c_eval : !poly_eval

//   |
//   v

%a_tensor = polynomial.to_tensor %a_eval : !poly_eval -> tensor<Nx!coeff>
%b_tensor = polynomial.to_tensor %b_eval : !poly_eval -> tensor<Nx!coeff>
%out = scf.forall (%slot) in (N) shared_outs(...) {
  %a = tensor.extract %a_tensor[%slot] : tensor<Nx!coeff>
  %b = tensor.extract %b_tensor[%slot] : tensor<Nx!coeff>
  %prod = mod_arith.mul %a, %b : !coeff
  ...
}
```

This is still `scf.forall`, but it is slot-domain work, not coefficient-domain
`apply_coefficientwise`. The separate lowering keeps eval slots from being
confused with polynomial coefficients.

### NTT And INTT Lowering

Purpose: lower domain transforms. These are not maps.

Planned MVP route:

1. Reuse the existing `polynomial-to-mod-arith` expansion for NTT/INTT.
2. GPU-map the resulting loop structure if it is usable.
3. Only add sandbox library calls or dedicated kernels if the expanded route
   blocks end-to-end execution.

```mlir
// input IR
%eval = polynomial.ntt %coeff : !poly_coeff
%coeff2 = polynomial.intt %eval : !poly_eval

//   |
//   v

// Staged butterfly-style arithmetic, not independent coefficient maps.
scf.for ... {
  scf.for ... {
    %sum = mod_arith.add ...
    %diff = mod_arith.sub ...
    %twiddled = mod_arith.mul ...
  }
}
```

NTT/INTT may become GPU kernels, but they should not be represented as
`polynomial.apply_coefficientwise`.

## Execution Boundary

Target this IR boundary first:

```text
scf.forall + tensor + rns + mod_arith + arith
```

Then rely on upstream MLIR to lower:

```text
scf.forall -> gpu.launch / gpu.func
tensor -> memref through bufferization
arith/mod_arith/rns -> scalar arithmetic
```

The sandbox runtime boundary should use explicit component x coefficient x limb
buffers:

```text
arg0: 3 x 1024 x 2       // ciphertext component x coefficient x L1 limb
arg1: 2 x 2 x 1024 x 3   // key-switch component x output component x coefficient x L2 limb
out:  2 x 1024 x 2       // ciphertext component x coefficient x L1 limb
```

CPU/GPU comparison should use exact integer equality for every output limb.

The arithmetic lowering must preserve the width required by FHE moduli. The
relinearization moduli are roughly 40-bit values, so multiplying two residues
needs more than 64 bits before reduction. GPU lowering for `mod_arith.mul`, NTT
butterflies, eval-form `polynomial.mul`, and `mul_scalar` must not silently
overflow `i64`.

Direct CUDA source emission from HEIR is out of scope. IREE remains a fallback
if upstream MLIR GPU/NVVM cannot compile or execute the MVP on the RTX 5090.

## Test And Demo Plan

Already covered:

```text
polynomial.apply_coefficientwise -> scf.forall
coeff-form add/sub/mul_scalar -> apply_coefficientwise
coeff-form add -> apply_coefficientwise -> scf.forall
eval-form apply_coefficientwise rejected by verifier
eval-form add left for eval-domain lowering
```

The full demo should compile and run the relinearization pipeline based on:

```text
tests/Dialect/LWE/Conversions/lwe_to_polynomial/lower_relinearize_to_polynomial.mlir
```

The demo must exercise:

```text
basis conversion per coefficient
forward NTT
eval-form pointwise multiply/add
inverse NTT
RNS slice and basis reduction pieces
final sub, mul_scalar, and add
```

Success means:

1. The relinearization pipeline compiles through the sandbox GPU path.
2. The GPU path executes on the RTX 5090.
3. The GPU result exactly matches the CPU reference.
4. The harness reports baseline GPU timing.

## Deferred Work

- eval-domain slot-parallel lowering;
- GPU-compatible NTT/INTT lowering;
- horizontal fusion of multiple coefficient kernels;
- fusion with NTT/INTT;
- limb-major layout rewrites;
- register-pressure based kernel splitting;
- warp-shuffle NTT implementation;
- dedicated high-performance NTT/INTT kernels;
- full ciphertext-level layout selection;
- direct CUDA source emission from HEIR;
- adding a new eval-domain generic region op such as
  `polynomial.apply_slotwise`;
- productionizing the sandbox runtime harness.

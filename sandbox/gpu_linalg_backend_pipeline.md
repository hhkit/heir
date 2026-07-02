---
title: GPU Linalg Backend Pipeline Notes
---

# GPU Linalg Backend Pipeline Notes

This note documents the current HEIR CKKS/LWE lowering stack and a proposed
lowering plan for a GPU backend whose exit dialect is `linalg`.

The goal is not to mirror a software library API such as OpenFHE or Lattigo.
Instead, the backend should preserve enough FHE semantics to make GPU kernel
formation decisions, then lower into structured `linalg` kernels over
ciphertext components, RNS limbs, and polynomial coefficients.

## Terminology

### Scheme dialect

HEIR scheme dialects represent FHE scheme semantics. For CKKS, this is the
`ckks` dialect:

- `ckks.add`
- `ckks.sub`
- `ckks.negate`
- `ckks.mul`
- `ckks.add_plain`
- `ckks.sub_plain`
- `ckks.mul_plain`
- `ckks.rotate`
- `ckks.relinearize`
- `ckks.rescale`
- `ckks.level_reduce`
- `ckks.bootstrap`

This layer is the best place to reason about high-level CKKS meaning: scale,
level, multiplication depth, ciphertext size, rotations, bootstrapping, and
management placement.

### LWE layer

In HEIR, `lwe` is the lower-level ciphertext algebra substrate used by several
schemes. CKKS values are typed with LWE/RLWE-style types and attributes:

- `!lwe.lwe_ciphertext`
- `!lwe.lwe_plaintext`
- `#lwe.ciphertext_space`
- `#lwe.plaintext_space`
- `#lwe.modulus_chain`
- `#polynomial.ring`
- `!rns.rns<...>`

The `lwe` dialect also contains reusable lower-level operations, including:

- `lwe.radd`
- `lwe.rsub`
- `lwe.rmul`
- `lwe.rmul_plain`
- `lwe.rnegate`
- `lwe.extract_coeff`
- `lwe.from_coeffs`
- `lwe.key_switch_inner`
- `lwe.extract_slice`
- `lwe.convert_basis`
- `lwe.rmul_ring_elt`
- `lwe.mod_down`

This layer is the best place to expose the ciphertext structure needed to build
kernels.

### Limb-level IR

HEIR does not currently have a dialect literally named "limb IR." The closest
existing representation is a disciplined subset of:

```text
rns + polynomial + mod_arith + tensor/memref/linalg
```

An RNS coefficient type is represented as a tuple of modular integer limbs:

```mlir
!Zq0 = !mod_arith.int<1095233372161 : i64>
!Zq1 = !mod_arith.int<1032955396097 : i64>
!rns_L1 = !rns.rns<!Zq0, !Zq1>

#ring_L1 = #polynomial.ring<
  coefficientType = !rns_L1,
  polynomialModulus = <1 + x**1024>
>
```

For a GPU backend, the practical "limb-level" boundary is where the IR still
knows:

- ciphertext component index
- RNS limb index
- polynomial coefficient index
- input/output RNS bases
- key-switch material shape
- modulus and ring metadata
- whether an operation is coefficient-domain, NTT-domain, or basis-conversion
  work, if that domain is represented

## Current HEIR CKKS Pipeline

The high-level path for `--mlir-to-ckks` is:

```text
standard MLIR / linalg / tensor / arith
  -> secret arithmetic
  -> mgmt + tensor_ext
  -> ckks ops over LWE/RLWE ciphertext types
```

In more detail:

1. Frontend IR starts in standard MLIR dialects such as `func`, `arith`,
   `tensor`, `linalg`, `scf`, and `affine`.
2. HEIR lowers into secret arithmetic using `secret` and `tensor_ext`.
3. Management insertion adds scheme-agnostic `mgmt` operations for
   relinearization, rescaling/modulus switching, and bootstrapping placement.
4. Parameter passes generate and propagate CKKS metadata, including
   `ckks.schemeParam`, rings, RNS moduli, scales, levels, ciphertext spaces,
   and plaintext spaces.
5. `secret` lowers to `ckks`, producing scheme-level CKKS operations typed with
   LWE/RLWE types.

After `--mlir-to-ckks`, a typical program may contain:

```text
ckks + lwe types + rns types + polynomial ring attrs + func/arith/tensor
```

## Current Scheme-to-Backend Path

For software-library backends such as OpenFHE and Lattigo, HEIR uses a
scheme-to-backend path:

```text
ckks / bgv scheme dialects
  -> common lwe ops for the shared subset
  -> backend exit dialect
  -> source code emitter
```

The `ckks-to-lwe` pass lowers common arithmetic operations:

```text
ckks.add        -> lwe.radd
ckks.add_plain  -> lwe.radd_plain
ckks.sub        -> lwe.rsub
ckks.sub_plain  -> lwe.rsub_plain
ckks.negate     -> lwe.rnegate
ckks.mul        -> lwe.rmul
ckks.mul_plain  -> lwe.rmul_plain
```

Some CKKS operations remain scheme-specific unless handled by another pass or by
the backend:

```text
ckks.rotate
ckks.relinearize
ckks.rescale
ckks.level_reduce
ckks.bootstrap
```

## Key Switching Path

HEIR has an explicit lowering from `ckks.relinearize` to a lower-level
key-switch primitive:

```text
ckks.relinearize
  -> lwe.extract_coeff
  -> lwe.key_switch_inner
  -> lwe.from_coeffs
  -> ckks.add / lwe.radd
```

For a size-3 post-multiply ciphertext, the conceptual rewrite is:

```text
[c0, c1, c2]
  -> key_switch_inner(c2, ksk) = [k0, k1]
  -> [c0 + k0, c1 + k1]
```

Then `lwe.key_switch_inner` can be decomposed further:

```text
lwe.key_switch_inner
  -> partition input RNS limbs
  -> basis-extend each partition
  -> multiply extended partitions by KSK ciphertexts
  -> accumulate ciphertext products
```

In current HEIR terms this uses operations such as:

```text
lwe.extract_slice
lwe.convert_basis
lwe.rmul_ring_elt
lwe.radd
```

This is a strong candidate boundary for GPU kernel formation.

## Proposed GPU Backend Boundary

Because `linalg` is the desired exit dialect, the backend should materialize
CKKS/LWE ciphertext values as shaped tensors that expose the physical
ciphertext iteration space. Each CKKS/LWE operation should then lower to one or
more `linalg` operations over those tensors.

The important distinction is:

```text
semantic ciphertext value
  !lwe.lwe_ciphertext<...>

materialized ciphertext tensor
  tensor_or_memref<component x limb x coefficient x word>
```

We verified that `linalg.generic` can syntactically operate over tensors of
`!lwe.lwe_ciphertext` values, but that form hides the component/limb/coefficient
parallelism that the GPU backend needs. The preferred backend path is therefore
to introduce physical ciphertext tensors before lowering CKKS/LWE operations to
`linalg`.

The tensor materialization must be metadata-preserving. The physical shape
alone is not enough; the generated tensor values, wrapper ops, or `linalg` ops
must retain enough metadata to recover the ring, RNS basis, modulus chain,
ciphertext space, plaintext space, scale/level, ciphertext component count, and
NTT/coefficient-domain state.

Recommended input:

```text
ckks + lwe types + rns/polynomial metadata + func/arith/tensor
```

Recommended internal lowering stages:

```text
ckks semantic ops
  -> explicit lwe ciphertext algebra ops
  -> metadata-preserving ciphertext tensor materialization
  -> linalg kernels over component x limb x coefficient tensors
```

Recommended exit:

```text
linalg + arith + tensor/memref + scf/affine
```

Depending on how much lowering the backend owns, the entry point could be one
of two levels:

1. CKKS-level entry: consume `ckks` ops and make all backend decisions.
2. LWE-level entry: first run CKKS decomposition passes, then consume explicit
   `lwe` key-switch/ciphertext algebra ops.

The CKKS-level entry gives more room for fusion and scheduling. The LWE-level
entry gives a simpler first implementation because key-switch and ciphertext
component structure are already explicit.

## Proposed Lowering Plan

### Stage 0: Scope the MVP

Start with a CKKS subset:

```text
ckks.add
ckks.sub
ckks.negate
ckks.mul_plain
ckks.mul
ckks.relinearize
ckks.rescale
ckks.level_reduce
```

Defer initially:

```text
ckks.rotate
ckks.bootstrap
dynamic rotations
multi-GPU scheduling
advanced fusion across large CKKS regions
```

### Stage 1: Normalize CKKS

Run canonicalization and existing CKKS/LWE decomposition where useful:

```text
ckks.relinearize
  -> lwe.key_switch_inner
```

Choose whether to lower common CKKS arithmetic to `lwe` before GPU lowering:

```text
ckks.add / sub / mul / mul_plain
  -> lwe.radd / rsub / rmul / rmul_plain
```

For an MVP, this is likely helpful: it moves the backend input closer to
ciphertext algebra without losing the ring/RNS type metadata.

### Stage 2: Materialize Ciphertexts as Tensors

Map ciphertexts to structured tensor or memref views with stable dimensions:

```text
ciphertext component
  x RNS limb
  x polynomial coefficient
```

Potential shape:

```text
memref<num_components x num_limbs x poly_degree x index_or_word_type>
```

If NTT representation is explicit, carry a domain attribute or split types so
the backend can distinguish coefficient-domain and NTT-domain buffers.

This should be a metadata-preserving conversion. The physical buffer shape
alone is not enough; the generated IR must still know the ring, RNS basis,
modulus chain, ciphertext space, plaintext space, scale/level, ciphertext
component count, and NTT/coefficient-domain state.

For an MVP, that metadata may live as attrs on wrapper ops or generated
`linalg` ops. Longer term, a small GPU/linalg ciphertext-layout dialect may be
cleaner.

### Stage 3: Lower Elementwise Ciphertext Ops

Lower simple ops to `linalg.generic` over limbs and coefficients:

```text
lwe.radd / ckks.add
lwe.rsub / ckks.sub
lwe.rnegate / ckks.negate
lwe.radd_plain / ckks.add_plain
lwe.rsub_plain / ckks.sub_plain
```

These are straightforward structured maps:

```text
for component
  for limb
    for coefficient
      out = modular_add/sub/neg(...)
```

The modular arithmetic may remain in `mod_arith` initially, then lower later to
`arith` plus reduction operations.

### Stage 4: Lower Multiplication

Lower `ckks.mul` / `lwe.rmul` into a graph of polynomial kernels.

Conceptual work:

```text
component convolution
polynomial multiplication
optional NTT/INTT
per-limb modular multiply/add/reduce
```

For GPU codegen, this likely becomes multiple `linalg` kernels:

```text
forward NTT
dyadic multiply
inverse NTT
component accumulation
```

If inputs are already in NTT form, skip the transform kernels and lower directly
to dyadic multiplication.

### Stage 5: Lower Key Switching

Lower `lwe.key_switch_inner` into explicit linalg kernels:

```text
decompose / partition input limbs
basis extension
external product with key-switch key
accumulation
mod-down or basis reduction if required
```

Candidate kernel boundaries:

```text
1. Extract or view RNS partitions
2. Basis extend each partition
3. Multiply each extended partition by KSK ciphertext
4. Reduce/accumulate partial ciphertexts
```

This stage should preserve enough structure for fusion. For example, a
relinearize after multiply may fuse parts of multiply output handling with the
input decomposition for key switching.

### Stage 6: Lower Rescale and Level Reduce

Lower:

```text
ckks.rescale
ckks.level_reduce
lwe.mod_down
lwe.convert_basis
```

to kernels for:

```text
RNS limb dropping
approximate division / scale adjustment
basis conversion
modular correction terms
```

This is where `rns` and `mod_arith` lowering become central.

### Stage 7: Lower Rotate

Lower `ckks.rotate` as:

```text
automorphism / coefficient permutation
  -> key switch
```

A first implementation can require static shifts. Dynamic shifts should be a
later extension because they complicate key selection and scheduling.

### Stage 8: Lower to Linalg Exit IR

At the exit boundary, the backend should produce structured compute in:

```text
linalg.generic
linalg.map
linalg.reduce
arith
tensor or memref
scf/affine where needed
```

This `linalg` IR is the handoff point to standard MLIR GPU lowering or to a
custom linalg-to-GPU pipeline.

## Pass Sketch

Possible pass sequence:

```text
--mlir-to-ckks
--canonicalize
--cse
--ckks-decompose-relinearize
--ckks-to-lwe-for-gpu          # existing ckkstolwe subset or GPU-specific variant
--gpu-materialize-ct-tensors   # choose component/limb/coeff tensor layout
--gpu-lower-lwe-to-linalg      # ciphertext algebra kernels
--gpu-lower-rns-to-linalg      # basis conversion, mod-down, limb kernels
--canonicalize
--cse
```

The GPU-specific passes may be combined initially, but keeping the conceptual
split is useful:

- Ciphertext tensor materialization exposes GPU iteration spaces.
- LWE lowering handles ciphertext semantics.
- RNS lowering handles limb arithmetic.

## Open Design Questions

1. Should the backend input be CKKS-level or LWE-level?

   CKKS-level preserves more fusion opportunities. LWE-level is easier to make
   concrete and aligns with `lwe.key_switch_inner`.

2. Should HEIR add an explicit GPU/linalg ciphertext layout dialect?

   A layout dialect could avoid encoding too much in raw memref shapes and attrs.
   For an MVP, structured memrefs plus attrs may be enough.

3. How should NTT domain be represented?

   Options include type attributes, buffer attributes, or separate ops for
   domain conversion. This matters for avoiding redundant NTT/INTT kernels.

4. Should `lwe.key_switch_inner` be the primary GPU kernelization boundary?

   It is a good first boundary because it exposes the expensive core of
   relinearization and rotation while retaining FHE meaning.

5. How much should existing `mod_arith` lowering be reused?

   Existing scalar lowerings are useful for correctness, but GPU kernels may
   need structured vectorized lowering that preserves limb/coefficient loops
   until `linalg`.

## Recommended MVP

The smallest useful path is:

```text
CKKS program with add/mul/relinearize/rescale
  -> decompose relinearize to lwe.key_switch_inner
  -> lower common CKKS ops to LWE
  -> materialize ciphertexts as metadata-preserving component x limb x coefficient tensors
  -> lower each CKKS/LWE op to one or more linalg ops over those tensors
```

Do not start with bootstrap or dynamic rotations. They are important but will
force runtime/key management and scheduling complexity before the basic
ciphertext data path is stable.

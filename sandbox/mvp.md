polynomial -> gpu

This is the "big" program:
```
bazel-bin/tools/heir-opt --ckks-decompose-relinearize --ckks-to-lwe --lwe-decompose --lwe-to-polynomial --convert-polynomial-mul-to-ntt --attach-ntt-roots --rns-lower-convert-basis tests/Dialect/LWE/Conversions/lwe_to_polynomial/lower_relinearize_to_polynomial.mlir

```

MVP?

1. polynomial.apply_coefficientwise -> scf.forall
2. horizontal kernel fusion of polynomial.apply_coefficientwise with shared prime sequences
3. lower pointwise polynomial ops without confusing domains:
   - coeff-form mul_scalar/sub/add can canonicalize through polynomial.apply_coefficientwise
   - eval-form pointwise ops need slot-parallel lowering, not apply_coefficientwise
4. implement fusion interface? (maybe need to fix, only supports vertical fusion)
5. innermost loop should be across limb, but RNS ops operate on multiple limbs

what we lower to:
  for p .. poly
    for c .. in coeff
      rns. ...  // cannot be trivially lowered to limbwise loop
      pol.add ... // which can be trivially lowered to a limbwise loop
      for l in L1
  for p .. poly
    for c in coeff
      for l in L2

  => swap to have c in the innermost + loop fusion

  for p .. poly
    for l in L
      for c .. in coeff


but RNS ops that do 'convert_basis' affect multiple limbs,
so they can't be in a for l in L loop


SPIKE (Cerium)
0. Cerium Fusions?
  1. Anything with the same opcode fuses into one kernel dispatch?
     "Batched" horizontal fusion
  2. Greedy vertical fusion -> Kernel Splitting
    1. Do any MLIR-based frameworks (IREE, base MLIR, etc.) do kernel splitting? 
      (If a kernel requires too many registers for the hardware, does it do have an algorithm for it?)
2. NTT-specific stuff:
  - Precompute don't store
  - Warp shuffle instead of shmem

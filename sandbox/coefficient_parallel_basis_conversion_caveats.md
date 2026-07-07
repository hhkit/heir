# Coefficient-Parallel Basis Conversion Caveats

The MVP lowers `polynomial.apply_coefficientwise` to one parallel work item per
polynomial coefficient:

```text
parallel work item: one coefficient
inside the work item: all RNS limb work needed for that coefficient
```

This is the conservative first GPU mapping for `rns.convert_basis`.

## Why Not Limb-Parallel First?

RNS basis conversion is not a simple independent map over limbs. To compute a
target limb, the conversion may need information from multiple source limbs,
for example mixed-radix coefficients or products derived from the full input
basis. That creates cross-limb data dependencies within a single coefficient.

A simple coefficient x limb mapping is still appropriate for operations like:

```text
polynomial.add
polynomial.sub
polynomial.mul_scalar
```

but it is not automatically correct for basis conversion unless the algorithm
is explicitly restructured around those dependencies.

## Cost Of The MVP Mapping

Expected costs:

- less parallelism for basis conversion, because the limb loop is serial inside
  each coefficient work item;
- more per-thread scalar work and potentially higher register pressure;
- weaker memory coalescing than a layout-specialized limb-parallel kernel;
- limited opportunity to share repeated basis-conversion constants across
  threads unless the later lowering hoists them.

Why this is acceptable for the MVP:

- polynomial degree is already a useful parallel dimension;
- it preserves correctness without designing a GPU-specific RNS algorithm;
- it keeps the first kernel boundary aligned with the existing
  `polynomial.apply_coefficientwise` abstraction;
- it still exposes the limb-level scalar operations inside the kernel body
  after `rns-lower-convert-basis`, so later passes can inspect and specialize
  them.

## Follow-Up Direction

After the E2E run works, specialize basis conversion separately instead of
forcing it through the same lowering as simple limbwise polynomial arithmetic.

Possible follow-ups:

- use component x coefficient x limb physical layout throughout GPU lowering;
- split simple elementwise polynomial aliases into coefficient x limb kernels;
- add a dedicated GPU lowering for basis conversion that makes cross-limb
  dependencies explicit;
- hoist and cache basis-conversion constants;
- benchmark coefficient-parallel conversion against a specialized limb-aware
  implementation.


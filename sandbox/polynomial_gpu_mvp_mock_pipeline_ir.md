# Mock `--mlir-print-ir-after-all` For Polynomial GPU MVP

Illustrative IR, not a checked test. It shows the intended shape of the whole
MVP pipeline when the polynomial degree is 32 and the RNS basis has 4 limbs.

```mlir
// Assumed types.
!q0 = !mod_arith.int<1095233372161 : i64>
!q1 = !mod_arith.int<1032955396097 : i64>
!q2 = !mod_arith.int<998595133441 : i64>
!q3 = !mod_arith.int<1002198353921 : i64>
!rns4 = !rns.rns<!q0, !q1, !q2, !q3>

#ring = #polynomial.ring<
  coefficientType = !rns4,
  polynomialModulus = <1 + x**32>
>
!poly_coeff = !polynomial.polynomial<ring = #ring, form = coeff>
!poly_eval = !polynomial.polynomial<ring = #ring, form = eval>

// -----// IR Dump Before ckks-decompose-relinearize
module {
  func.func @relinearize(%ct: !ckks.ciphertext, %ksk: !ckks.eval_key)
      -> !ckks.ciphertext {
    %out = ckks.relinearize %ct, %ksk : (!ckks.ciphertext, !ckks.eval_key)
        -> !ckks.ciphertext
    return %out : !ckks.ciphertext
  }
}

// -----// IR Dump After ckks-decompose-relinearize
module {
  func.func @relinearize(%ct: !ckks.ciphertext, %ksk: !ckks.eval_key)
      -> !ckks.ciphertext {
    %c0, %c1, %c2 = ckks.decompose_ciphertext %ct
        : !ckks.ciphertext -> (!ckks.poly, !ckks.poly, !ckks.poly)
    %k0, %k1 = ckks.decompose_eval_key %ksk
        : !ckks.eval_key -> (!ckks.poly, !ckks.poly)

    %p0 = ckks.mul %c2, %k0 : !ckks.poly
    %p1 = ckks.mul %c2, %k1 : !ckks.poly
    %r0 = ckks.add %c0, %p0 : !ckks.poly
    %r1 = ckks.add %c1, %p1 : !ckks.poly
    %out = ckks.pack_ciphertext %r0, %r1
        : (!ckks.poly, !ckks.poly) -> !ckks.ciphertext
    return %out : !ckks.ciphertext
  }
}

// -----// IR Dump After ckks-to-lwe
module {
  func.func @relinearize(%ct: !lwe.ciphertext, %ksk: !lwe.keyswitch_key)
      -> !lwe.ciphertext {
    %c0, %c1, %c2 = lwe.decompose_ciphertext %ct
        : !lwe.ciphertext -> (!lwe.rlwe, !lwe.rlwe, !lwe.rlwe)
    %k0, %k1 = lwe.decompose_keyswitch_key %ksk
        : !lwe.keyswitch_key -> (!lwe.rlwe, !lwe.rlwe)

    %p0 = lwe.mul %c2, %k0 : !lwe.rlwe
    %p1 = lwe.mul %c2, %k1 : !lwe.rlwe
    %r0 = lwe.add %c0, %p0 : !lwe.rlwe
    %r1 = lwe.add %c1, %p1 : !lwe.rlwe
    %out = lwe.pack_ciphertext %r0, %r1
        : (!lwe.rlwe, !lwe.rlwe) -> !lwe.ciphertext
    return %out : !lwe.ciphertext
  }
}

// -----// IR Dump After lwe-decompose
module {
  func.func @relinearize(%ct: tensor<3x!lwe.rlwe>,
                         %ksk: tensor<2x2x!lwe.rlwe>)
      -> tensor<2x!lwe.rlwe> {
    %c0 = tensor.extract %ct[%c0] : tensor<3x!lwe.rlwe>
    %c1 = tensor.extract %ct[%c1] : tensor<3x!lwe.rlwe>
    %c2 = tensor.extract %ct[%c2] : tensor<3x!lwe.rlwe>

    %k00 = tensor.extract %ksk[%c0, %c0] : tensor<2x2x!lwe.rlwe>
    %k01 = tensor.extract %ksk[%c0, %c1] : tensor<2x2x!lwe.rlwe>

    %p0 = lwe.mul %c2, %k00 : !lwe.rlwe
    %p1 = lwe.mul %c2, %k01 : !lwe.rlwe
    %r0 = lwe.add %c0, %p0 : !lwe.rlwe
    %r1 = lwe.add %c1, %p1 : !lwe.rlwe
    %out = tensor.from_elements %r0, %r1 : tensor<2x!lwe.rlwe>
    return %out : tensor<2x!lwe.rlwe>
  }
}

// -----// IR Dump After lwe-to-polynomial
module {
  func.func @relinearize(%ct: tensor<3x!poly_coeff>,
                         %ksk: tensor<2x2x!poly_coeff>)
      -> tensor<2x!poly_coeff> {
    %c0 = tensor.extract %ct[%c0] : tensor<3x!poly_coeff>
    %c1 = tensor.extract %ct[%c1] : tensor<3x!poly_coeff>
    %c2 = tensor.extract %ct[%c2] : tensor<3x!poly_coeff>

    %k00 = tensor.extract %ksk[%c0, %c0] : tensor<2x2x!poly_coeff>
    %k01 = tensor.extract %ksk[%c0, %c1] : tensor<2x2x!poly_coeff>

    %p0 = polynomial.mul %c2, %k00 : !poly_coeff
    %p1 = polynomial.mul %c2, %k01 : !poly_coeff
    %r0 = polynomial.add %c0, %p0 : !poly_coeff
    %r1 = polynomial.add %c1, %p1 : !poly_coeff
    %out = tensor.from_elements %r0, %r1 : tensor<2x!poly_coeff>
    return %out : tensor<2x!poly_coeff>
  }
}

// -----// IR Dump After convert-polynomial-mul-to-ntt
module {
  func.func @relinearize(%ct: tensor<3x!poly_coeff>,
                         %ksk: tensor<2x2x!poly_coeff>)
      -> tensor<2x!poly_coeff> {
    %c0 = tensor.extract %ct[%c0] : tensor<3x!poly_coeff>
    %c1 = tensor.extract %ct[%c1] : tensor<3x!poly_coeff>
    %c2 = tensor.extract %ct[%c2] : tensor<3x!poly_coeff>
    %k00 = tensor.extract %ksk[%c0, %c0] : tensor<2x2x!poly_coeff>
    %k01 = tensor.extract %ksk[%c0, %c1] : tensor<2x2x!poly_coeff>

    %c2_eval = polynomial.ntt %c2 : !poly_coeff
    %k00_eval = polynomial.ntt %k00 : !poly_coeff
    %k01_eval = polynomial.ntt %k01 : !poly_coeff

    %p0_eval = polynomial.mul %c2_eval, %k00_eval : !poly_eval
    %p1_eval = polynomial.mul %c2_eval, %k01_eval : !poly_eval

    %p0 = polynomial.intt %p0_eval : !poly_eval
    %p1 = polynomial.intt %p1_eval : !poly_eval
    %r0 = polynomial.add %c0, %p0 : !poly_coeff
    %r1 = polynomial.add %c1, %p1 : !poly_coeff
    %out = tensor.from_elements %r0, %r1 : tensor<2x!poly_coeff>
    return %out : tensor<2x!poly_coeff>
  }
}

// -----// IR Dump After attach-ntt-roots
module {
  func.func @relinearize(%ct: tensor<3x!poly_coeff>,
                         %ksk: tensor<2x2x!poly_coeff>)
      -> tensor<2x!poly_coeff> {
    %c2_eval = polynomial.ntt %c2 {root = #root_32_rns4} : !poly_coeff
    %k00_eval = polynomial.ntt %k00 {root = #root_32_rns4} : !poly_coeff
    %k01_eval = polynomial.ntt %k01 {root = #root_32_rns4} : !poly_coeff

    %p0_eval = polynomial.mul %c2_eval, %k00_eval : !poly_eval
    %p1_eval = polynomial.mul %c2_eval, %k01_eval : !poly_eval

    %p0 = polynomial.intt %p0_eval {root = #root_32_rns4} : !poly_eval
    %p1 = polynomial.intt %p1_eval {root = #root_32_rns4} : !poly_eval
    %r0 = polynomial.add %c0, %p0 : !poly_coeff
    %r1 = polynomial.add %c1, %p1 : !poly_coeff
    %out = tensor.from_elements %r0, %r1 : tensor<2x!poly_coeff>
    return %out : tensor<2x!poly_coeff>
  }
}

// -----// IR Dump After polynomial-normalize-coeff-pointwise
module {
  func.func @relinearize(%ct: tensor<3x!poly_coeff>,
                         %ksk: tensor<2x2x!poly_coeff>)
      -> tensor<2x!poly_coeff> {
    // NTT/INTT and eval-form multiplication stay in their own operation class.
    %p0_eval = polynomial.mul %c2_eval, %k00_eval : !poly_eval
    %p0 = polynomial.intt %p0_eval {root = #root_32_rns4} : !poly_eval

    // Coeff-form add normalizes to apply_coefficientwise.
    %p0_tensor = polynomial.to_tensor %p0
        : !poly_coeff -> tensor<32x!rns4>
    %r0 = polynomial.apply_coefficientwise(%c0 : !poly_coeff) {
    ^bb0(%c0_coeff: !rns4, %i: index):
      %p0_coeff = tensor.extract %p0_tensor[%i] : tensor<32x!rns4>

      %c0_q0 = rns.extract_residue %c0_coeff {index = 0 : index}
          : !rns4 -> !q0
      %p0_q0 = rns.extract_residue %p0_coeff {index = 0 : index}
          : !rns4 -> !q0
      %sum_q0 = mod_arith.add %c0_q0, %p0_q0 : !q0

      // Same pattern for q1, q2, q3.
      %sum = rns.pack %sum_q0, %sum_q1, %sum_q2, %sum_q3
          : !q0, !q1, !q2, !q3
      polynomial.yield %sum : !rns4
    } -> !poly_coeff

    // Same shape for r1.
    %out = tensor.from_elements %r0, %r1 : tensor<2x!poly_coeff>
    return %out : tensor<2x!poly_coeff>
  }
}

// -----// IR Dump After polynomial-apply-coeff-to-forall
module {
  func.func @relinearize(%ct: tensor<3x!poly_coeff>,
                         %ksk: tensor<2x2x!poly_coeff>)
      -> tensor<2x!poly_coeff> {
    %c0_tensor = polynomial.to_tensor %c0
        : !poly_coeff -> tensor<32x!rns4>
    %p0_tensor = polynomial.to_tensor %p0
        : !poly_coeff -> tensor<32x!rns4>
    %init = tensor.empty() : tensor<32x!rns4>

    %r0_tensor = scf.forall (%i) in (32)
        shared_outs(%shared = %init) -> tensor<32x!rns4> {
      %c0_coeff = tensor.extract %c0_tensor[%i] : tensor<32x!rns4>
      %p0_coeff = tensor.extract %p0_tensor[%i] : tensor<32x!rns4>

      %c0_q0 = rns.extract_residue %c0_coeff {index = 0 : index}
          : !rns4 -> !q0
      %p0_q0 = rns.extract_residue %p0_coeff {index = 0 : index}
          : !rns4 -> !q0
      %sum_q0 = mod_arith.add %c0_q0, %p0_q0 : !q0

      // Same pattern for q1, q2, q3.
      %sum = rns.pack %sum_q0, %sum_q1, %sum_q2, %sum_q3
          : !q0, !q1, !q2, !q3
      %slice = tensor.from_elements %sum : tensor<1x!rns4>

      scf.forall.in_parallel {
        tensor.parallel_insert_slice %slice into %shared[%i] [1] [1]
            : tensor<1x!rns4> into tensor<32x!rns4>
      }
    }

    %r0 = polynomial.from_tensor %r0_tensor
        : tensor<32x!rns4> -> !poly_coeff
    %out = tensor.from_elements %r0, %r1 : tensor<2x!poly_coeff>
    return %out : tensor<2x!poly_coeff>
  }
}

// -----// IR Dump After rns-lower-convert-basis
module {
  func.func @relinearize(%ct: tensor<3x!poly_coeff>,
                         %ksk: tensor<2x2x!poly_coeff>)
      -> tensor<2x!poly_coeff> {
    %r0_tensor = scf.forall (%i) in (32)
        shared_outs(%shared = %init) -> tensor<32x!rns4> {
      %coeff = tensor.extract %basis_input[%i] : tensor<32x!rns4>

      %q0 = rns.extract_residue %coeff {index = 0 : index} : !rns4 -> !q0
      %q1 = rns.extract_residue %coeff {index = 1 : index} : !rns4 -> !q1
      %q2 = rns.extract_residue %coeff {index = 2 : index} : !rns4 -> !q2
      %q3 = rns.extract_residue %coeff {index = 3 : index} : !rns4 -> !q3

      %lift0 = mod_arith.lift centered %q0 : !q0 -> i64
      %lift1 = mod_arith.lift centered %q1 : !q1 -> i64
      %lift2 = mod_arith.lift centered %q2 : !q2 -> i64
      %lift3 = mod_arith.lift centered %q3 : !q3 -> i64

      %acc = arith.addi %lift0, %lift1 : i64
      %acc2 = arith.addi %acc, %lift2 : i64
      %acc3 = arith.addi %acc2, %lift3 : i64

      %new_q0_wide = mod_arith.encapsulate %acc3 : i64 -> !q0
      %new_q0 = mod_arith.reduce %new_q0_wide : !q0
      // Same reconstruction/reduction for q1, q2, q3.
      %out_coeff = rns.pack %new_q0, %new_q1, %new_q2, %new_q3
          : !q0, !q1, !q2, !q3
      %slice = tensor.from_elements %out_coeff : tensor<1x!rns4>

      scf.forall.in_parallel {
        tensor.parallel_insert_slice %slice into %shared[%i] [1] [1]
            : tensor<1x!rns4> into tensor<32x!rns4>
      }
    }
    ...
  }
}

// -----// IR Dump After polynomial-to-mod-arith
module {
  func.func @relinearize(%ct: tensor<3x32x4xi64>,
                         %ksk: tensor<2x2x32x4xi64>)
      -> tensor<2x32x4xi64> {
    %c0 = tensor.extract_slice %ct[0, 0, 0] [1, 32, 4] [1, 1, 1]
        : tensor<3x32x4xi64> to tensor<32x4xi64>
    %c2 = tensor.extract_slice %ct[2, 0, 0] [1, 32, 4] [1, 1, 1]
        : tensor<3x32x4xi64> to tensor<32x4xi64>

    // NTT/INTT are now staged scalar loops over coefficients and limbs.
    %c2_eval = scf.for ... iter_args(...) {
      // butterfly arithmetic over 32 coefficients and 4 limbs
    }

    // Coeff-form add path is already scf.forall.
    %r0 = scf.forall (%i) in (32)
        shared_outs(%shared = %init) -> tensor<32x4xi64> {
      %c0_limb_vector = tensor.extract_slice %c0[%i, 0] [1, 4] [1, 1]
          : tensor<32x4xi64> to tensor<1x4xi64>
      %p0_limb_vector = tensor.extract_slice %p0[%i, 0] [1, 4] [1, 1]
          : tensor<32x4xi64> to tensor<1x4xi64>

      %q0_sum = arith.addi %c0_q0, %p0_q0 : i64
      %q0_reduced = arith.remui %q0_sum, %q0_const : i64
      // Same for q1, q2, q3.

      %packed = tensor.from_elements %q0_reduced, %q1_reduced,
          %q2_reduced, %q3_reduced : tensor<4xi64>
      %slice = tensor.expand_shape %packed [[0, 1]]
          : tensor<4xi64> into tensor<1x4xi64>

      scf.forall.in_parallel {
        tensor.parallel_insert_slice %slice into %shared[%i, 0] [1, 4] [1, 1]
            : tensor<1x4xi64> into tensor<32x4xi64>
      }
    }

    %out = tensor.empty() : tensor<2x32x4xi64>
    %out0 = tensor.insert_slice %r0 into %out[0, 0, 0] [1, 32, 4] [1, 1, 1]
        : tensor<32x4xi64> into tensor<2x32x4xi64>
    %out1 = tensor.insert_slice %r1 into %out0[1, 0, 0] [1, 32, 4] [1, 1, 1]
        : tensor<32x4xi64> into tensor<2x32x4xi64>
    return %out1 : tensor<2x32x4xi64>
  }
}

// -----// IR Dump After upstream MLIR GPU/NVVM lowering
module {
  gpu.module @kernels {
    gpu.func @relinearize_coeff_kernel(
        %ct: memref<3x32x4xi64>,
        %ksk: memref<2x2x32x4xi64>,
        %out: memref<2x32x4xi64>) kernel {
      %bid = gpu.block_id x
      %tid = gpu.thread_id x
      %coeff = arith.addi %bid, %tid : index

      gpu.if %coeff < %c32 {
        // One GPU work item owns one coefficient.
        %c0_q0 = memref.load %ct[%c0, %coeff, %c0] : memref<3x32x4xi64>
        %p0_q0 = memref.load %tmp[%c0, %coeff, %c0] : memref<2x32x4xi64>
        %sum_q0 = arith.addi %c0_q0, %p0_q0 : i64
        %red_q0 = arith.remui %sum_q0, %q0_const : i64

        // Same for q1, q2, q3.
        memref.store %red_q0, %out[%c0, %coeff, %c0]
            : memref<2x32x4xi64>
        gpu.return
      }
      gpu.return
    }
  }

  func.func @relinearize(%ct: memref<3x32x4xi64>,
                         %ksk: memref<2x2x32x4xi64>,
                         %out: memref<2x32x4xi64>) {
    gpu.launch_func @kernels::@relinearize_coeff_kernel
        blocks in (%grid_x, %c1, %c1)
        threads in (%block_x, %c1, %c1)
        args(%ct : memref<3x32x4xi64>,
             %ksk : memref<2x2x32x4xi64>,
             %out : memref<2x32x4xi64>)
    return
  }
}
```

The exact GPU dialect sequence will depend on the upstream lowering pipeline,
bufferization choices, and whether NTT/INTT are emitted as loops or calls. The
shape above is the intended destination: explicit GPU work mapped from
coefficient-parallel `scf.forall`, using component x coefficient x limb buffers.

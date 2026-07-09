// RUN: heir-opt --polynomial-apply-coeff-to-forall --split-input-file %s | FileCheck %s

!Zq0 = !mod_arith.int<17 : i32>
!Zq1 = !mod_arith.int<97 : i32>
!rns_q0 = !rns.rns<!Zq0>
!rns_q01 = !rns.rns<!Zq0, !Zq1>
#ring_q0 = #polynomial.ring<coefficientType = !rns_q0, polynomialModulus = <1 + x**4>>
#ring_q01 = #polynomial.ring<coefficientType = !rns_q01, polynomialModulus = <1 + x**4>>
!poly_q0 = !polynomial.polynomial<ring = #ring_q0>
!poly_q01 = !polynomial.polynomial<ring = #ring_q01>

// CHECK: func.func @apply_coeff_to_forall
func.func @apply_coeff_to_forall(%arg0: !poly_q0) -> !poly_q01 {
  // CHECK: %[[TENSOR:.*]]      = polynomial.to_tensor %{{.*}} : {{.*}} -> tensor<4x!{{.*}}>
  // CHECK: %[[EMPTY:.*]]       = tensor.empty() : tensor<4x!{{.*}}>
  // CHECK: %[[FORALL:.*]]      = scf.forall (%[[IV:.*]]) in (4) shared_outs(%[[OUT:.*]] = %[[EMPTY]]) -> (tensor<4x!{{.*}}>) {
  // CHECK:   %[[COEFF:.*]]     = tensor.extract %[[TENSOR]][%[[IV]]] : tensor<4x!{{.*}}>
  // CHECK:   %[[CONVERTED:.*]] = rns.convert_basis %[[COEFF]] {targetBasis = !{{.*}}} : !{{.*}} -> !{{.*}}
  // CHECK:   %[[SLICE:.*]]     = tensor.from_elements %[[CONVERTED]] : tensor<1x!{{.*}}>
  // CHECK:   scf.forall.in_parallel {
  // CHECK:     tensor.parallel_insert_slice %[[SLICE]] into %[[OUT]][%[[IV]]] [1] [1] : tensor<1x!{{.*}}> into tensor<4x!{{.*}}>
  // CHECK:   }
  // CHECK: }
  // CHECK: %[[POLY:.*]]        = polynomial.from_tensor %[[FORALL]] : tensor<4x!{{.*}}> -> !{{.*}}
  // CHECK: return %[[POLY]]
  %0 = polynomial.apply_coefficientwise(%arg0 : !poly_q0) {
  ^bb0(%coeff: !rns_q0, %i: index):
    %1 = rns.convert_basis %coeff {targetBasis = !rns_q01} : !rns_q0 -> !rns_q01
    polynomial.yield %1 : !rns_q01
  } -> !poly_q01
  return %0 : !poly_q01
}

// -----

!Zq0 = !mod_arith.int<17 : i32>
!Zq1 = !mod_arith.int<97 : i32>
!rns_q0 = !rns.rns<!Zq0>
!rns_q01 = !rns.rns<!Zq0, !Zq1>
#ring_q0 = #polynomial.ring<coefficientType = !rns_q0, polynomialModulus = <1 + x**4>>
#ring_q01 = #polynomial.ring<coefficientType = !rns_q01, polynomialModulus = <1 + x**4>>
!poly_q0 = !polynomial.polynomial<ring = #ring_q0>
!poly_q01 = !polynomial.polynomial<ring = #ring_q01>

// CHECK: func.func @apply_coeff_to_forall_lowered_basis_body
func.func @apply_coeff_to_forall_lowered_basis_body(%arg0: !poly_q0) -> !poly_q01 {
  // CHECK: %[[LOWERED_TENSOR:.*]]         = polynomial.to_tensor %{{.*}} : {{.*}} -> tensor<4x!{{.*}}>
  // CHECK: %[[LOWERED_EMPTY:.*]]          = tensor.empty() : tensor<4x!{{.*}}>
  // CHECK: scf.forall (%[[LOWERED_IV:.*]]) in (4) shared_outs(%[[LOWERED_OUT:.*]] = %[[LOWERED_EMPTY]]) -> (tensor<4x!{{.*}}>) {
  // CHECK:   %[[LOWERED_COEFF:.*]]        = tensor.extract %[[LOWERED_TENSOR]][%[[LOWERED_IV]]] : tensor<4x!{{.*}}>
  // CHECK:   %[[LOWERED_RESIDUE0:.*]]     = rns.extract_residue %[[LOWERED_COEFF]] {index = 0 : index} : !{{.*}} -> !{{.*}}
  // CHECK:   %[[LOWERED_LIFTED:.*]]       = mod_arith.lift centered %[[LOWERED_RESIDUE0]] : !{{.*}} -> i32
  // CHECK:   %[[LOWERED_RESIDUE1:.*]]     = rns.extract_residue %[[LOWERED_COEFF]] {index = 0 : index} : !{{.*}} -> !{{.*}}
  // CHECK:   %[[LOWERED_ENCAPSULATED:.*]] = mod_arith.encapsulate %[[LOWERED_LIFTED]] : i32 -> !{{.*}}
  // CHECK:   %[[LOWERED_REDUCED:.*]]      = mod_arith.reduce %[[LOWERED_ENCAPSULATED]] : !{{.*}}
  // CHECK:   %[[LOWERED_PACKED:.*]]       = rns.pack %[[LOWERED_RESIDUE1]], %[[LOWERED_REDUCED]] : !{{.*}}, !{{.*}}
  // CHECK:   %[[LOWERED_SLICE:.*]]        = tensor.from_elements %[[LOWERED_PACKED]] : tensor<1x!{{.*}}>
  // CHECK:   scf.forall.in_parallel {
  // CHECK:     tensor.parallel_insert_slice %[[LOWERED_SLICE]] into %[[LOWERED_OUT]][%[[LOWERED_IV]]] [1] [1] : tensor<1x!{{.*}}> into tensor<4x!{{.*}}>
  // CHECK:   }
  // CHECK: }
  %0 = polynomial.apply_coefficientwise(%arg0 : !poly_q0) {
  ^bb0(%coeff: !rns_q0, %i: index):
    %1 = rns.extract_residue %coeff {index = 0 : index} : !rns_q0 -> !Zq0
    %2 = mod_arith.lift centered %1 : !Zq0 -> i32
    %3 = rns.extract_residue %coeff {index = 0 : index} : !rns_q0 -> !Zq0
    %4 = mod_arith.encapsulate %2 : i32 -> !Zq1
    %5 = mod_arith.reduce %4 : !Zq1
    %6 = rns.pack %3, %5 : !Zq0, !Zq1
    polynomial.yield %6 : !rns_q01
  } -> !poly_q01
  return %0 : !poly_q01
}

// -----

!Zq0 = !mod_arith.int<17 : i32>
!rns_q0 = !rns.rns<!Zq0>
#ring_q0 = #polynomial.ring<coefficientType = !rns_q0, polynomialModulus = <1 + x**4>>
!poly_q0 = !polynomial.polynomial<ring = #ring_q0>

// CHECK: func.func @apply_coeff_to_forall_arithmetic_body
func.func @apply_coeff_to_forall_arithmetic_body(%arg0: !poly_q0) -> !poly_q0 {
  // CHECK: %[[ARITH_TENSOR:.*]]     = polynomial.to_tensor %{{.*}} : {{.*}} -> tensor<4x!{{.*}}>
  // CHECK: %[[ARITH_EMPTY:.*]]      = tensor.empty() : tensor<4x!{{.*}}>
  // CHECK: scf.forall (%[[ARITH_IV:.*]]) in (4) shared_outs(%[[ARITH_OUT:.*]] = %[[ARITH_EMPTY]]) -> (tensor<4x!{{.*}}>) {
  // CHECK:   %[[ARITH_COEFF:.*]]    = tensor.extract %[[ARITH_TENSOR]][%[[ARITH_IV]]] : tensor<4x!{{.*}}>
  // CHECK:   %[[ARITH_RESIDUE0:.*]] = rns.extract_residue %[[ARITH_COEFF]] {index = 0 : index} : !{{.*}} -> !{{.*}}
  // CHECK:   %[[ARITH_RESIDUE1:.*]] = rns.extract_residue %[[ARITH_COEFF]] {index = 0 : index} : !{{.*}} -> !{{.*}}
  // CHECK:   %[[ARITH_SUM:.*]]      = mod_arith.add %[[ARITH_RESIDUE0]], %[[ARITH_RESIDUE1]] : !{{.*}}
  // CHECK:   %[[ARITH_PACKED:.*]]   = rns.pack %[[ARITH_SUM]] : !{{.*}}
  // CHECK:   %[[ARITH_SLICE:.*]]    = tensor.from_elements %[[ARITH_PACKED]] : tensor<1x!{{.*}}>
  // CHECK:   scf.forall.in_parallel {
  // CHECK:     tensor.parallel_insert_slice %[[ARITH_SLICE]] into %[[ARITH_OUT]][%[[ARITH_IV]]] [1] [1] : tensor<1x!{{.*}}> into tensor<4x!{{.*}}>
  // CHECK:   }
  // CHECK: }
  %0 = polynomial.apply_coefficientwise(%arg0 : !poly_q0) {
  ^bb0(%coeff: !rns_q0, %i: index):
    %1 = rns.extract_residue %coeff {index = 0 : index} : !rns_q0 -> !Zq0
    %2 = rns.extract_residue %coeff {index = 0 : index} : !rns_q0 -> !Zq0
    %3 = mod_arith.add %1, %2 : !Zq0
    %4 = rns.pack %3 : !Zq0
    polynomial.yield %4 : !rns_q0
  } -> !poly_q0
  return %0 : !poly_q0
}

// -----

!Zq0 = !mod_arith.int<17 : i32>
!rns_q0 = !rns.rns<!Zq0>
#ring_q0 = #polynomial.ring<coefficientType = !rns_q0, polynomialModulus = <1 + x**4>>
!poly_q0 = !polynomial.polynomial<ring = #ring_q0>

// CHECK: func.func @apply_coeff_to_forall_index_dependent_body
func.func @apply_coeff_to_forall_index_dependent_body(%arg0: !poly_q0) -> !poly_q0 {
  // CHECK: %[[INDEX_TENSOR:.*]]      = polynomial.to_tensor %{{.*}} : {{.*}} -> tensor<4x!{{.*}}>
  // CHECK: %[[INDEX_EMPTY:.*]]       = tensor.empty() : tensor<4x!{{.*}}>
  // CHECK: scf.forall (%[[INDEX_IV:.*]]) in (4) shared_outs(%[[INDEX_OUT:.*]] = %[[INDEX_EMPTY]]) -> (tensor<4x!{{.*}}>) {
  // CHECK:   %[[INDEX_COEFF:.*]]     = tensor.extract %[[INDEX_TENSOR]][%[[INDEX_IV]]] : tensor<4x!{{.*}}>
  // CHECK:   %[[INDEX_RESIDUE:.*]]   = rns.extract_residue %[[INDEX_COEFF]] {index = 0 : index} : !{{.*}} -> !{{.*}}
  // CHECK:   %[[INDEX_CAST:.*]]      = arith.index_cast %[[INDEX_IV]] : index to i32
  // CHECK:   %[[INDEX_ENCAP:.*]]     = mod_arith.encapsulate %[[INDEX_CAST]] : i32 -> !{{.*}}
  // CHECK:   %[[INDEX_REDUCED:.*]]   = mod_arith.reduce %[[INDEX_ENCAP]] : !{{.*}}
  // CHECK:   %[[INDEX_SUM:.*]]       = mod_arith.add %[[INDEX_RESIDUE]], %[[INDEX_REDUCED]] : !{{.*}}
  // CHECK:   %[[INDEX_PACKED:.*]]    = rns.pack %[[INDEX_SUM]] : !{{.*}}
  // CHECK:   %[[INDEX_SLICE:.*]]     = tensor.from_elements %[[INDEX_PACKED]] : tensor<1x!{{.*}}>
  // CHECK:   scf.forall.in_parallel {
  // CHECK:     tensor.parallel_insert_slice %[[INDEX_SLICE]] into %[[INDEX_OUT]][%[[INDEX_IV]]] [1] [1] : tensor<1x!{{.*}}> into tensor<4x!{{.*}}>
  // CHECK:   }
  // CHECK: }
  %0 = polynomial.apply_coefficientwise(%arg0 : !poly_q0) {
  ^bb0(%coeff: !rns_q0, %i: index):
    %1 = rns.extract_residue %coeff {index = 0 : index} : !rns_q0 -> !Zq0
    %2 = arith.index_cast %i : index to i32
    %3 = mod_arith.encapsulate %2 : i32 -> !Zq0
    %4 = mod_arith.reduce %3 : !Zq0
    %5 = mod_arith.add %1, %4 : !Zq0
    %6 = rns.pack %5 : !Zq0
    polynomial.yield %6 : !rns_q0
  } -> !poly_q0
  return %0 : !poly_q0
}

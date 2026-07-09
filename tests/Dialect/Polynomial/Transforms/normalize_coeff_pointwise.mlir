// RUN: heir-opt --polynomial-normalize-coeff-pointwise --split-input-file %s | FileCheck %s

!Zq0 = !mod_arith.int<17 : i32>
#ring_q0 = #polynomial.ring<coefficientType = !Zq0, polynomialModulus = <1 + x**4>>
!poly_q0 = !polynomial.polynomial<ring = #ring_q0>

// CHECK: func.func @normalize_mod_arith_add
func.func @normalize_mod_arith_add(%lhs: !poly_q0, %rhs: !poly_q0) -> !poly_q0 {
  // CHECK: %[[RHS_TENSOR:.*]] = polynomial.to_tensor %[[RHS:.*]] : {{.*}} -> tensor<4x!{{.*}}>
  // CHECK: polynomial.apply_coefficientwise(%{{.*}} : !{{.*}}) {
  // CHECK: ^{{.*}}(%[[LHS_COEFF:.*]]: !{{.*}}, %[[I:.*]]: index):
  // CHECK:   %[[RHS_COEFF:.*]] = tensor.extract %[[RHS_TENSOR]][%[[I]]] : tensor<4x!{{.*}}>
  // CHECK:   %[[SUM:.*]] = mod_arith.add %[[LHS_COEFF]], %[[RHS_COEFF]] : !{{.*}}
  // CHECK:   polynomial.yield %[[SUM]] : !{{.*}}
  // CHECK: }
  %0 = polynomial.add %lhs, %rhs : !poly_q0
  return %0 : !poly_q0
}

// -----

!Zq0 = !mod_arith.int<17 : i32>
#ring_q0 = #polynomial.ring<coefficientType = !Zq0, polynomialModulus = <1 + x**4>>
!poly_q0 = !polynomial.polynomial<ring = #ring_q0>

// CHECK: func.func @normalize_mod_arith_sub
func.func @normalize_mod_arith_sub(%lhs: !poly_q0, %rhs: !poly_q0) -> !poly_q0 {
  // CHECK: polynomial.apply_coefficientwise
  // CHECK: mod_arith.sub
  // CHECK: polynomial.yield
  %0 = polynomial.sub %lhs, %rhs : !poly_q0
  return %0 : !poly_q0
}

// -----

!Zq0 = !mod_arith.int<17 : i32>
#ring_q0 = #polynomial.ring<coefficientType = !Zq0, polynomialModulus = <1 + x**4>>
!poly_q0 = !polynomial.polynomial<ring = #ring_q0>

// CHECK: func.func @normalize_mod_arith_mul_scalar
func.func @normalize_mod_arith_mul_scalar(%poly: !poly_q0, %scalar: !Zq0) -> !poly_q0 {
  // CHECK: polynomial.apply_coefficientwise
  // CHECK: mod_arith.mul
  // CHECK: polynomial.yield
  %0 = polynomial.mul_scalar %poly, %scalar : !poly_q0, !Zq0
  return %0 : !poly_q0
}

// -----

!Zq0 = !mod_arith.int<17 : i32>
!Zq1 = !mod_arith.int<97 : i32>
!rns_q01 = !rns.rns<!Zq0, !Zq1>
#ring_q01 = #polynomial.ring<coefficientType = !rns_q01, polynomialModulus = <1 + x**4>>
!poly_q01 = !polynomial.polynomial<ring = #ring_q01>

// CHECK: func.func @normalize_rns_add
func.func @normalize_rns_add(%lhs: !poly_q01, %rhs: !poly_q01) -> !poly_q01 {
  // CHECK: polynomial.apply_coefficientwise
  // CHECK: rns.extract_residue
  // CHECK: mod_arith.add
  // CHECK: mod_arith.add
  // CHECK: rns.pack
  // CHECK: polynomial.yield
  %0 = polynomial.add %lhs, %rhs : !poly_q01
  return %0 : !poly_q01
}

// -----

!Zq0 = !mod_arith.int<17 : i32>
#ring_q0 = #polynomial.ring<coefficientType = !Zq0, polynomialModulus = <1 + x**4>>
!eval_poly_q0 = !polynomial.polynomial<ring = #ring_q0, form = eval>

// CHECK: func.func @eval_form_add_is_unchanged
func.func @eval_form_add_is_unchanged(%lhs: !eval_poly_q0, %rhs: !eval_poly_q0) -> !eval_poly_q0 {
  // CHECK-NOT: polynomial.apply_coefficientwise
  // CHECK: polynomial.add
  %0 = polynomial.add %lhs, %rhs : !eval_poly_q0
  return %0 : !eval_poly_q0
}

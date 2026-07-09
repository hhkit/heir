// RUN: heir-opt --polynomial-normalize-coeff-pointwise --polynomial-apply-coeff-to-forall %s | FileCheck %s

!Zq0 = !mod_arith.int<17 : i32>
#ring_q0 = #polynomial.ring<coefficientType = !Zq0, polynomialModulus = <1 + x**4>>
!poly_q0 = !polynomial.polynomial<ring = #ring_q0>

// CHECK: func.func @normalize_add_to_forall(%[[LHS:.*]]: !{{.*}}, %[[RHS:.*]]: !{{.*}})
func.func @normalize_add_to_forall(%lhs: !poly_q0, %rhs: !poly_q0) -> !poly_q0 {
  // CHECK-DAG: %[[RHS_TENSOR:.*]] = polynomial.to_tensor %[[RHS]] : {{.*}} -> tensor<4x!{{.*}}>
  // CHECK-DAG: %[[LHS_TENSOR:.*]] = polynomial.to_tensor %[[LHS]] : {{.*}} -> tensor<4x!{{.*}}>
  // CHECK: scf.forall (%[[IV:.*]]) in (4)
  // CHECK:   %[[LHS_COEFF:.*]] = tensor.extract %[[LHS_TENSOR]][%[[IV]]] : tensor<4x!{{.*}}>
  // CHECK:   %[[RHS_COEFF:.*]] = tensor.extract %[[RHS_TENSOR]][%[[IV]]] : tensor<4x!{{.*}}>
  // CHECK:   %[[SUM:.*]] = mod_arith.add %[[LHS_COEFF]], %[[RHS_COEFF]] : !{{.*}}
  // CHECK:   tensor.from_elements %[[SUM]] : tensor<1x!{{.*}}>
  // CHECK: polynomial.from_tensor
  // CHECK-NOT: polynomial.add
  %0 = polynomial.add %lhs, %rhs : !poly_q0
  return %0 : !poly_q0
}

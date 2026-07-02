// bazel-bin/tools/heir-opt --ckks-decompose-relinearize --ckks-to-lwe --lwe-decompose --lwe-to-polynomial --convert-polynomial-mul-to-ntt --attach-ntt-roots --rns-lower-convert-basis tests/Dialect/LWE/Conversions/lwe_to_polynomial/lower_relinearize_to_polynomial.mlir
!Z1032955396097_i64 = !mod_arith.int<1032955396097 : i64>
!Z1095233372161_i64 = !mod_arith.int<1095233372161 : i64>
!Z998595133441_i64 = !mod_arith.int<998595133441 : i64>
!rns_L0 = !rns.rns<!Z1095233372161_i64>
!rns_L0_1 = !rns.rns<!Z1032955396097_i64>
!rns_L0_2 = !rns.rns<!Z998595133441_i64>
!rns_L1 = !rns.rns<!Z1095233372161_i64, !Z1032955396097_i64>
!rns_L2 = !rns.rns<!Z1095233372161_i64, !Z1032955396097_i64, !Z998595133441_i64>
#ring_rns_L0_1_x1024 = #polynomial.ring<coefficientType = !rns_L0, polynomialModulus = <1 + x**1024>>
#ring_rns_L0_1_x1024_1 = #polynomial.ring<coefficientType = !rns_L0_1, polynomialModulus = <1 + x**1024>>
#ring_rns_L0_1_x1024_2 = #polynomial.ring<coefficientType = !rns_L0_2, polynomialModulus = <1 + x**1024>>
#ring_rns_L1_1_x1024 = #polynomial.ring<coefficientType = !rns_L1, polynomialModulus = <1 + x**1024>>
#ring_rns_L2_1_x1024 = #polynomial.ring<coefficientType = !rns_L2, polynomialModulus = <1 + x**1024>>
!poly = !polynomial.polynomial<ring = #ring_rns_L1_1_x1024>
!poly1 = !polynomial.polynomial<ring = #ring_rns_L2_1_x1024, form = eval>
!poly2 = !polynomial.polynomial<ring = #ring_rns_L0_1_x1024>
!poly3 = !polynomial.polynomial<ring = #ring_rns_L0_1_x1024_1>
!poly4 = !polynomial.polynomial<ring = #ring_rns_L2_1_x1024>
!poly5 = !polynomial.polynomial<ring = #ring_rns_L0_1_x1024_2>
module attributes {ckks.schemeParam = #ckks.scheme_param<logN = 10, Q = [1095233372161, 1032955396097], P = [998595133441], logDefaultScale = 45>} {
  func.func @test_relin(%arg0: tensor<3x!poly>, %arg1: tensor<2x2x!poly1>) -> tensor<2x!poly> {
    %0 = rns.constant <[#mod_arith.value<730155581452 : !Z1095233372161_i64> : !Z1095233372161_i64, #mod_arith.value<968395683871 : !Z1032955396097_i64> : !Z1032955396097_i64]> : !rns_L1
    %c1 = arith.constant 1 : index
    %c0 = arith.constant 0 : index
    %c0_0 = arith.constant 0 : index
    %extracted = tensor.extract %arg0[%c0_0] : tensor<3x!poly>
    %c1_1 = arith.constant 1 : index
    %extracted_2 = tensor.extract %arg0[%c1_1] : tensor<3x!poly>
    %c2 = arith.constant 2 : index
    %extracted_3 = tensor.extract %arg0[%c2] : tensor<3x!poly>
    %1 = polynomial.extract_slice %extracted_3 {size = 1 : index, start = 0 : index} : !poly -> !poly2
    %2 = polynomial.extract_slice %extracted_3 {size = 1 : index, start = 1 : index} : !poly -> !poly3
    %3 = polynomial.apply_coefficientwise(%1 : !poly2) {
    ^bb0(%arg2: !rns_L0, %arg3: index):
      %20 = rns.extract_residue %arg2 {index = 0 : index} : !rns_L0 -> !Z1095233372161_i64
      %21 = mod_arith.lift centered %20 : !Z1095233372161_i64 -> i64
      %from_elements_18 = tensor.from_elements %21 : tensor<1xi64>
      %22 = rns.extract_residue %arg2 {index = 0 : index} : !rns_L0 -> !Z1095233372161_i64
      %23 = mod_arith.encapsulate %21 : i64 -> !Z1032955396097_i64
      %24 = mod_arith.reduce %23 : !Z1032955396097_i64
      %25 = mod_arith.encapsulate %21 : i64 -> !Z998595133441_i64
      %26 = mod_arith.reduce %25 : !Z998595133441_i64
      %27 = rns.pack %22, %24, %26 : !Z1095233372161_i64, !Z1032955396097_i64, !Z998595133441_i64
      polynomial.yield %27 : !rns_L2
    } -> !poly4
    %4 = polynomial.ntt %3 {root = #polynomial.primitive_root<value = #rns.value<[#mod_arith.value<7777623874 : !Z1095233372161_i64> : !Z1095233372161_i64, #mod_arith.value<344871727669 : !Z1032955396097_i64> : !Z1032955396097_i64, #mod_arith.value<282959006046 : !Z998595133441_i64> : !Z998595133441_i64]>, degree = 2048 : i64>} : !poly4
    %5 = polynomial.apply_coefficientwise(%2 : !poly3) {
    ^bb0(%arg2: !rns_L0_1, %arg3: index):
      %20 = rns.extract_residue %arg2 {index = 0 : index} : !rns_L0_1 -> !Z1032955396097_i64
      %21 = mod_arith.lift centered %20 : !Z1032955396097_i64 -> i64
      %from_elements_18 = tensor.from_elements %21 : tensor<1xi64>
      %22 = mod_arith.encapsulate %21 : i64 -> !Z1095233372161_i64
      %23 = mod_arith.reduce %22 : !Z1095233372161_i64
      %24 = rns.extract_residue %arg2 {index = 0 : index} : !rns_L0_1 -> !Z1032955396097_i64
      %25 = mod_arith.encapsulate %21 : i64 -> !Z998595133441_i64
      %26 = mod_arith.reduce %25 : !Z998595133441_i64
      %27 = rns.pack %23, %24, %26 : !Z1095233372161_i64, !Z1032955396097_i64, !Z998595133441_i64
      polynomial.yield %27 : !rns_L2
    } -> !poly4
    %6 = polynomial.ntt %5 {root = #polynomial.primitive_root<value = #rns.value<[#mod_arith.value<7777623874 : !Z1095233372161_i64> : !Z1095233372161_i64, #mod_arith.value<344871727669 : !Z1032955396097_i64> : !Z1032955396097_i64, #mod_arith.value<282959006046 : !Z998595133441_i64> : !Z998595133441_i64]>, degree = 2048 : i64>} : !poly4
    %extracted_slice = tensor.extract_slice %arg1[%c0, 0] [1, 2] [1, 1] : tensor<2x2x!poly1> to tensor<2x!poly1>
    %from_elements = tensor.from_elements %4, %4 : tensor<2x!poly1>
    %7 = polynomial.mul %from_elements, %extracted_slice : tensor<2x!poly1>
    %extracted_slice_4 = tensor.extract_slice %arg1[%c1, 0] [1, 2] [1, 1] : tensor<2x2x!poly1> to tensor<2x!poly1>
    %from_elements_5 = tensor.from_elements %6, %6 : tensor<2x!poly1>
    %8 = polynomial.mul %from_elements_5, %extracted_slice_4 : tensor<2x!poly1>
    %9 = polynomial.add %7, %8 : tensor<2x!poly1>
    %10 = polynomial.intt %9 {root = #polynomial.primitive_root<value = #rns.value<[#mod_arith.value<719080804208 : !Z1095233372161_i64> : !Z1095233372161_i64, #mod_arith.value<627385979195 : !Z1032955396097_i64> : !Z1032955396097_i64, #mod_arith.value<308967671692 : !Z998595133441_i64> : !Z998595133441_i64]>, degree = 2048 : i64>} : tensor<2x!poly1>
    %c0_6 = arith.constant 0 : index
    %extracted_7 = tensor.extract %10[%c0_6] : tensor<2x!poly4>
    %11 = polynomial.extract_slice %extracted_7 {size = 2 : index, start = 0 : index} : !poly4 -> !poly
    %12 = polynomial.extract_slice %extracted_7 {size = 1 : index, start = 2 : index} : !poly4 -> !poly5
    %13 = polynomial.apply_coefficientwise(%12 : !poly5) {
    ^bb0(%arg2: !rns_L0_2, %arg3: index):
      %20 = rns.extract_residue %arg2 {index = 0 : index} : !rns_L0_2 -> !Z998595133441_i64
      %21 = mod_arith.lift centered %20 : !Z998595133441_i64 -> i64
      %from_elements_18 = tensor.from_elements %21 : tensor<1xi64>
      %22 = mod_arith.encapsulate %21 : i64 -> !Z1095233372161_i64
      %23 = mod_arith.reduce %22 : !Z1095233372161_i64
      %24 = mod_arith.encapsulate %21 : i64 -> !Z1032955396097_i64
      %25 = mod_arith.reduce %24 : !Z1032955396097_i64
      %26 = rns.pack %23, %25 : !Z1095233372161_i64, !Z1032955396097_i64
      polynomial.yield %26 : !rns_L1
    } -> !poly
    %c1_8 = arith.constant 1 : index
    %extracted_9 = tensor.extract %10[%c1_8] : tensor<2x!poly4>
    %14 = polynomial.extract_slice %extracted_9 {size = 2 : index, start = 0 : index} : !poly4 -> !poly
    %15 = polynomial.extract_slice %extracted_9 {size = 1 : index, start = 2 : index} : !poly4 -> !poly5
    %16 = polynomial.apply_coefficientwise(%15 : !poly5) {
    ^bb0(%arg2: !rns_L0_2, %arg3: index):
      %20 = rns.extract_residue %arg2 {index = 0 : index} : !rns_L0_2 -> !Z998595133441_i64
      %21 = mod_arith.lift centered %20 : !Z998595133441_i64 -> i64
      %from_elements_18 = tensor.from_elements %21 : tensor<1xi64>
      %22 = mod_arith.encapsulate %21 : i64 -> !Z1095233372161_i64
      %23 = mod_arith.reduce %22 : !Z1095233372161_i64
      %24 = mod_arith.encapsulate %21 : i64 -> !Z1032955396097_i64
      %25 = mod_arith.reduce %24 : !Z1032955396097_i64
      %26 = rns.pack %23, %25 : !Z1095233372161_i64, !Z1032955396097_i64
      polynomial.yield %26 : !rns_L1
    } -> !poly
    %from_elements_10 = tensor.from_elements %11, %14 : tensor<2x!poly>
    %from_elements_11 = tensor.from_elements %13, %16 : tensor<2x!poly>
    %17 = polynomial.sub %from_elements_10, %from_elements_11 : tensor<2x!poly>
    %18 = polynomial.mul_scalar %17, %0 : tensor<2x!poly>, !rns_L1
    %c0_12 = arith.constant 0 : index
    %extracted_13 = tensor.extract %18[%c0_12] : tensor<2x!poly>
    %c1_14 = arith.constant 1 : index
    %extracted_15 = tensor.extract %18[%c1_14] : tensor<2x!poly>
    %from_elements_16 = tensor.from_elements %extracted_13, %extracted_15 : tensor<2x!poly>
    %from_elements_17 = tensor.from_elements %extracted, %extracted_2 : tensor<2x!poly>
    %19 = polynomial.add %from_elements_16, %from_elements_17 : tensor<2x!poly>
    return %19 : tensor<2x!poly>
  }
}

#map = affine_map<(d0) -> (d0)>

!Zq0 = !mod_arith.int<1095233372161 : i64>
!rns_L0 = !rns.rns<!Zq0>
#ring_L0 = #polynomial.ring<coefficientType = !rns_L0, polynomialModulus = <1 + x**1024>>
#encoding = #lwe.inverse_canonical_encoding<scaling_factor = 0>
#plaintext_space = #lwe.plaintext_space<ring = #ring_L0, encoding = #encoding>
#ciphertext_space = #lwe.ciphertext_space<ring = #ring_L0, encryption_type = lsb>
#key = #lwe.key<>
!ct = !lwe.lwe_ciphertext<plaintext_space = #plaintext_space, ciphertext_space = #ciphertext_space, key = #key>

module attributes {
  ckks.schemeParam = #ckks.scheme_param<logN = 10, Q = [1095233372161], P = [], logDefaultScale = 45>
} {
  func.func @semantic_linalg(%a: tensor<4x!ct>, %b: tensor<4x!ct>, %init: tensor<4x!ct>) -> tensor<4x!ct> {
    %out = linalg.generic {
      indexing_maps = [#map, #map, #map],
      iterator_types = ["parallel"]
    } ins(%a, %b : tensor<4x!ct>, tensor<4x!ct>)
      outs(%init : tensor<4x!ct>) {
    ^bb0(%x: !ct, %y: !ct, %z: !ct):
      %r = ckks.add %x, %y : (!ct, !ct) -> !ct
      linalg.yield %r : !ct
    } -> tensor<4x!ct>
    return %out : tensor<4x!ct>
  }
}

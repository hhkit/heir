#map = affine_map<(c, i) -> (c, i)>

!Zq0 = !mod_arith.int<1095233372161 : i64>

module {
  func.func @ckks_add_limb(
      %lhs: tensor<2x1024x!Zq0>,
      %rhs: tensor<2x1024x!Zq0>,
      %init: tensor<2x1024x!Zq0>) -> tensor<2x1024x!Zq0> {
    %out = linalg.generic {
      indexing_maps = [#map, #map, #map],
      iterator_types = ["parallel", "parallel"]
    } ins(%lhs, %rhs : tensor<2x1024x!Zq0>, tensor<2x1024x!Zq0>)
      outs(%init : tensor<2x1024x!Zq0>) {
    ^bb0(%a: !Zq0, %b: !Zq0, %old: !Zq0):
      %sum = mod_arith.add %a, %b : !Zq0
      linalg.yield %sum : !Zq0
    } -> tensor<2x1024x!Zq0>
    return %out : tensor<2x1024x!Zq0>
  }
}

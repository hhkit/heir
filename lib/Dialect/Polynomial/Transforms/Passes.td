#ifndef LIB_DIALECT_POLYNOMIAL_TRANSFORMS_PASSES_TD_
#define LIB_DIALECT_POLYNOMIAL_TRANSFORMS_PASSES_TD_

include "mlir/Pass/PassBase.td"

def PolyMulToNTT : Pass <"convert-polynomial-mul-to-ntt", "func::FuncOp"> {
  let summary = "Optimally inserts NTT/INTT into a Polynomial IR";
  let description = [{
    This pass converts polynomial multiplication operations to use the Number
    Theoretic Transform (NTT) domain. It uses a demand-based analysis to
    minimize the number of NTT and INTT operations inserted into the graph,
    rather than a local greedy approach.
    (* example filepath=tests/Dialect/Polynomial/Transforms/poly_mul_to_ntt_optimal_placement.mlir *)
  }];
  let dependentDialects = ["mlir::heir::polynomial::PolynomialDialect"];

  let statistics = [
    // Note that these statistics count the number of ops inserted, *not* the number
    // of Zq NTTs/INTTs. These may be different, e.g., if an NTT op takes an RNS
    // polynomial.
    Statistic<"numNttsInserted", "num-ntts-inserted", "Number of NTT ops inserted">,
    Statistic<"numInttsInserted", "num-intts-inserted", "Number of INTT ops inserted">
  ];
}

def AttachNTTRoots : Pass <"attach-ntt-roots"> {
  let summary = "Attach appropriate roots of unity to NTTs and INTTs";
  let description = [{
    This pass attaches roots of unity to NTTs and INTTs. It should be run after -convert-polynomial-mul-to-ntt.
    It can be run before or after split-rns-ntt, but it is required before lowering to ModArith.
    (* example filepath=tests/Dialect/Polynomial/Transforms/attach_ntt_roots.mlir *)
  }];
  let dependentDialects = ["mlir::heir::polynomial::PolynomialDialect"];
}

def PolynomialApplyCoeffToForall : Pass <"polynomial-apply-coeff-to-forall"> {
  let summary = "Lower polynomial.apply_coefficientwise bodies to scf.forall";
  let description = [{
    This pass rewrites coefficient-form polynomial.apply_coefficientwise ops to
    expose coefficient-level parallelism through scf.forall. The rewrite keeps
    the surrounding polynomial type contract intact by materializing the input
    polynomial with polynomial.to_tensor and wrapping the forall result with
    polynomial.from_tensor.
  }];
  let dependentDialects = [
    "mlir::heir::polynomial::PolynomialDialect",
    "mlir::scf::SCFDialect",
    "mlir::tensor::TensorDialect"
  ];
}

def PolynomialNormalizeCoeffPointwise : Pass <"polynomial-normalize-coeff-pointwise"> {
  let summary = "Normalize coeff-form polynomial pointwise ops to apply_coefficientwise";
  let description = [{
    This pass rewrites coefficient-form polynomial.add, polynomial.sub, and
    polynomial.mul_scalar to polynomial.apply_coefficientwise. Binary ops
    materialize the right-hand-side polynomial with polynomial.to_tensor and
    extract the matching coefficient inside the apply_coefficientwise body.

    Eval-form ops are intentionally left for a separate eval-domain slot
    lowering path.
  }];
  let dependentDialects = [
    "mlir::arith::ArithDialect",
    "mlir::heir::mod_arith::ModArithDialect",
    "mlir::heir::polynomial::PolynomialDialect",
    "mlir::heir::rns::RNSDialect",
    "mlir::tensor::TensorDialect"
  ];
}

#endif  // LIB_DIALECT_POLYNOMIAL_TRANSFORMS_PASSES_TD_

#include "lib/Dialect/Polynomial/Transforms/PolynomialNormalizeCoeffPointwise.h"

#include "lib/Dialect/ModArith/IR/ModArithOps.h"
#include "lib/Dialect/ModArith/IR/ModArithTypes.h"
#include "lib/Dialect/Polynomial/IR/PolynomialOps.h"
#include "lib/Dialect/Polynomial/IR/PolynomialTypes.h"
#include "lib/Dialect/RNS/IR/RNSOps.h"
#include "lib/Dialect/RNS/IR/RNSTypes.h"
#include "llvm/include/llvm/ADT/TypeSwitch.h"            // from @llvm-project
#include "mlir/include/mlir/Dialect/Arith/IR/Arith.h"    // from @llvm-project
#include "mlir/include/mlir/Dialect/Tensor/IR/Tensor.h"  // from @llvm-project
#include "mlir/include/mlir/IR/Builders.h"               // from @llvm-project
#include "mlir/include/mlir/IR/BuiltinTypes.h"           // from @llvm-project
#include "mlir/include/mlir/IR/Location.h"               // from @llvm-project
#include "mlir/include/mlir/IR/PatternMatch.h"           // from @llvm-project
#include "mlir/include/mlir/Support/LLVM.h"              // from @llvm-project
#include "mlir/include/mlir/Support/LogicalResult.h"     // from @llvm-project
#include "mlir/include/mlir/Transforms/GreedyPatternRewriteDriver.h"  // from @llvm-project

namespace mlir {
namespace heir {
namespace polynomial {

#define GEN_PASS_DEF_POLYNOMIALNORMALIZECOEFFPOINTWISE
#include "lib/Dialect/Polynomial/Transforms/Passes.h.inc"

namespace {

enum class CoeffPointwiseOp { Add, Sub, Mul };

RankedTensorType getCoefficientTensorType(PolynomialType type) {
  int64_t degree =
      type.getRing().getPolynomialModulus().getPolynomial().getDegree();
  return RankedTensorType::get({degree}, type.getRing().getCoefficientType());
}

bool isSupportedCoeffType(Type type) {
  if (auto rnsType = dyn_cast<rns::RNSType>(type)) {
    return llvm::all_of(rnsType.getBasisTypes(), isSupportedCoeffType);
  }
  return isa<mod_arith::ModArithType, IntegerType, FloatType>(type);
}

Value createScalarCoeffOp(ImplicitLocOpBuilder& builder,
                          CoeffPointwiseOp opKind, Value lhs, Value rhs) {
  Type type = lhs.getType();
  if (isa<mod_arith::ModArithType>(type)) {
    switch (opKind) {
      case CoeffPointwiseOp::Add:
        return mod_arith::AddOp::create(builder, lhs, rhs);
      case CoeffPointwiseOp::Sub:
        return mod_arith::SubOp::create(builder, lhs, rhs);
      case CoeffPointwiseOp::Mul:
        return mod_arith::MulOp::create(builder, lhs, rhs);
    }
  }

  if (isa<IntegerType>(type)) {
    switch (opKind) {
      case CoeffPointwiseOp::Add:
        return arith::AddIOp::create(builder, lhs, rhs);
      case CoeffPointwiseOp::Sub:
        return arith::SubIOp::create(builder, lhs, rhs);
      case CoeffPointwiseOp::Mul:
        return arith::MulIOp::create(builder, lhs, rhs);
    }
  }

  if (isa<FloatType>(type)) {
    switch (opKind) {
      case CoeffPointwiseOp::Add:
        return arith::AddFOp::create(builder, lhs, rhs);
      case CoeffPointwiseOp::Sub:
        return arith::SubFOp::create(builder, lhs, rhs);
      case CoeffPointwiseOp::Mul:
        return arith::MulFOp::create(builder, lhs, rhs);
    }
  }

  return nullptr;
}

Value createCoeffOp(ImplicitLocOpBuilder& builder, CoeffPointwiseOp opKind,
                    Value lhs, Value rhs) {
  auto rnsType = dyn_cast<rns::RNSType>(lhs.getType());
  if (!rnsType) {
    return createScalarCoeffOp(builder, opKind, lhs, rhs);
  }

  SmallVector<Value> results;
  results.reserve(rnsType.getBasisTypes().size());
  for (auto [i, basisType] : llvm::enumerate(rnsType.getBasisTypes())) {
    auto indexAttr = builder.getIndexAttr(i);
    Value lhsResidue = rns::ExtractResidueOp::create(builder, lhs, indexAttr);
    Value rhsResidue = rns::ExtractResidueOp::create(builder, rhs, indexAttr);
    Value result = createScalarCoeffOp(builder, opKind, lhsResidue, rhsResidue);
    if (!result) {
      return nullptr;
    }
    if (result.getType() != basisType) {
      return nullptr;
    }
    results.push_back(result);
  }
  return rns::PackOp::create(builder, rnsType, results);
}

LogicalResult requireCoeffForm(PolynomialType type, PatternRewriter& rewriter,
                               Operation* op) {
  if (type.getForm() != Form::COEFF) {
    return rewriter.notifyMatchFailure(op, "expected coefficient form");
  }
  return success();
}

struct NormalizeAdd : public OpRewritePattern<AddOp> {
  using OpRewritePattern<AddOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(AddOp op,
                                PatternRewriter& rewriter) const override {
    auto polyType = dyn_cast<PolynomialType>(op.getResult().getType());
    if (!polyType) {
      return rewriter.notifyMatchFailure(op, "expected polynomial result type");
    }
    if (failed(requireCoeffForm(polyType, rewriter, op))) {
      return failure();
    }

    Type coeffType = polyType.getRing().getCoefficientType();
    if (!isSupportedCoeffType(coeffType)) {
      return rewriter.notifyMatchFailure(op, "unsupported coefficient type");
    }

    Location loc = op.getLoc();
    RankedTensorType rhsTensorType = getCoefficientTensorType(polyType);
    Value rhsTensor =
        ToTensorOp::create(rewriter, loc, rhsTensorType, op.getRhs());
    auto apply = ApplyCoefficientwiseOp::create(
        rewriter, loc, op.getLhs(), polyType,
        [&](ImplicitLocOpBuilder& builder, Value lhsCoeff, Value degree) {
          Value rhsCoeff =
              tensor::ExtractOp::create(builder, rhsTensor, ValueRange{degree});
          return createCoeffOp(builder, CoeffPointwiseOp::Add, lhsCoeff,
                               rhsCoeff);
        });
    rewriter.replaceOp(op, apply);
    return success();
  }
};

struct NormalizeSub : public OpRewritePattern<SubOp> {
  using OpRewritePattern<SubOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(SubOp op,
                                PatternRewriter& rewriter) const override {
    auto polyType = dyn_cast<PolynomialType>(op.getResult().getType());
    if (!polyType) {
      return rewriter.notifyMatchFailure(op, "expected polynomial result type");
    }
    if (failed(requireCoeffForm(polyType, rewriter, op))) {
      return failure();
    }

    Type coeffType = polyType.getRing().getCoefficientType();
    if (!isSupportedCoeffType(coeffType)) {
      return rewriter.notifyMatchFailure(op, "unsupported coefficient type");
    }

    Location loc = op.getLoc();
    RankedTensorType rhsTensorType = getCoefficientTensorType(polyType);
    Value rhsTensor =
        ToTensorOp::create(rewriter, loc, rhsTensorType, op.getRhs());
    auto apply = ApplyCoefficientwiseOp::create(
        rewriter, loc, op.getLhs(), polyType,
        [&](ImplicitLocOpBuilder& builder, Value lhsCoeff, Value degree) {
          Value rhsCoeff =
              tensor::ExtractOp::create(builder, rhsTensor, ValueRange{degree});
          return createCoeffOp(builder, CoeffPointwiseOp::Sub, lhsCoeff,
                               rhsCoeff);
        });
    rewriter.replaceOp(op, apply);
    return success();
  }
};

struct NormalizeMulScalar : public OpRewritePattern<MulScalarOp> {
  using OpRewritePattern<MulScalarOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(MulScalarOp op,
                                PatternRewriter& rewriter) const override {
    auto polyType = dyn_cast<PolynomialType>(op.getOutput().getType());
    if (!polyType) {
      return rewriter.notifyMatchFailure(op, "expected polynomial result type");
    }
    if (failed(requireCoeffForm(polyType, rewriter, op))) {
      return failure();
    }

    Type coeffType = polyType.getRing().getCoefficientType();
    if (!isSupportedCoeffType(coeffType)) {
      return rewriter.notifyMatchFailure(op, "unsupported coefficient type");
    }

    auto apply = ApplyCoefficientwiseOp::create(
        rewriter, op.getLoc(), op.getPolynomial(), polyType,
        [&](ImplicitLocOpBuilder& builder, Value coeff, Value degree) {
          (void)degree;
          return createCoeffOp(builder, CoeffPointwiseOp::Mul, coeff,
                               op.getScalar());
        });
    rewriter.replaceOp(op, apply);
    return success();
  }
};

struct PolynomialNormalizeCoeffPointwise
    : impl::PolynomialNormalizeCoeffPointwiseBase<
          PolynomialNormalizeCoeffPointwise> {
  using PolynomialNormalizeCoeffPointwiseBase::
      PolynomialNormalizeCoeffPointwiseBase;

  void runOnOperation() override {
    MLIRContext* context = &getContext();
    RewritePatternSet patterns(context);
    patterns.add<NormalizeAdd, NormalizeSub, NormalizeMulScalar>(context);
    if (failed(applyPatternsGreedily(getOperation(), std::move(patterns)))) {
      signalPassFailure();
    }
  }
};

}  // namespace

}  // namespace polynomial
}  // namespace heir
}  // namespace mlir

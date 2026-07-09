#include "lib/Dialect/Polynomial/Transforms/PolynomialApplyCoeffToForall.h"

#include <cstdint>

#include "lib/Dialect/Polynomial/IR/PolynomialOps.h"
#include "lib/Dialect/Polynomial/IR/PolynomialTypes.h"
#include "mlir/include/mlir/Dialect/SCF/IR/SCF.h"        // from @llvm-project
#include "mlir/include/mlir/Dialect/Tensor/IR/Tensor.h"  // from @llvm-project
#include "mlir/include/mlir/IR/Builders.h"               // from @llvm-project
#include "mlir/include/mlir/IR/BuiltinTypes.h"           // from @llvm-project
#include "mlir/include/mlir/IR/IRMapping.h"              // from @llvm-project
#include "mlir/include/mlir/IR/Location.h"               // from @llvm-project
#include "mlir/include/mlir/IR/PatternMatch.h"           // from @llvm-project
#include "mlir/include/mlir/IR/ValueRange.h"             // from @llvm-project
#include "mlir/include/mlir/Support/LLVM.h"              // from @llvm-project
#include "mlir/include/mlir/Support/LogicalResult.h"     // from @llvm-project
#include "mlir/include/mlir/Transforms/GreedyPatternRewriteDriver.h"  // from @llvm-project

namespace mlir {
namespace heir {
namespace polynomial {

#define GEN_PASS_DEF_POLYNOMIALAPPLYCOEFFTOFORALL
#include "lib/Dialect/Polynomial/Transforms/Passes.h.inc"

namespace {

RankedTensorType getCoefficientTensorType(PolynomialType type) {
  int64_t degree =
      type.getRing().getPolynomialModulus().getPolynomial().getDegree();
  return RankedTensorType::get({degree}, type.getRing().getCoefficientType());
}

struct ApplyCoefficientwiseToForall
    : public OpRewritePattern<ApplyCoefficientwiseOp> {
  using OpRewritePattern<ApplyCoefficientwiseOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(ApplyCoefficientwiseOp op,
                                PatternRewriter& rewriter) const override {
    auto inputType = dyn_cast<PolynomialType>(op.getInput().getType());
    auto outputType = dyn_cast<PolynomialType>(op.getOutput().getType());
    if (!inputType || !outputType) {
      return rewriter.notifyMatchFailure(
          op, "expected polynomial input and output types");
    }

    if (inputType.getForm() != Form::COEFF) {
      return rewriter.notifyMatchFailure(
          op, "apply_coefficientwise forall lowering requires coeff form");
    }

    Location loc = op.getLoc();
    RankedTensorType inputTensorType = getCoefficientTensorType(inputType);
    RankedTensorType outputTensorType = getCoefficientTensorType(outputType);
    int64_t degree = outputTensorType.getShape()[0];
    if (inputTensorType.getShape()[0] != degree) {
      return rewriter.notifyMatchFailure(
          op, "input and output polynomial degrees must match");
    }

    auto inputTensor =
        ToTensorOp::create(rewriter, loc, inputTensorType, op.getInput());
    auto initTensor =
        tensor::EmptyOp::create(rewriter, loc, outputTensorType.getShape(),
                                outputTensorType.getElementType());

    SmallVector<OpFoldResult> lowerBounds{rewriter.getIndexAttr(0)};
    SmallVector<OpFoldResult> upperBounds{rewriter.getIndexAttr(degree)};
    SmallVector<OpFoldResult> steps{rewriter.getIndexAttr(1)};

    Operation* forallOp = scf::ForallOp::create(
        rewriter, loc, lowerBounds, upperBounds, steps,
        /*outputs=*/ValueRange{initTensor},
        /*mapping=*/std::nullopt,
        /*bodyBuilder=*/
        [&](OpBuilder& nestedBuilder, Location nestedLoc,
            ValueRange regionArgs) {
          Value iv = regionArgs.front();
          Value sharedOut = regionArgs.back();

          Value coeff = tensor::ExtractOp::create(nestedBuilder, nestedLoc,
                                                  inputTensor, ValueRange{iv});

          IRMapping mapping;
          mapping.map(op.getBody().getArgument(0), coeff);
          mapping.map(op.getBody().getArgument(1), iv);

          for (Operation& nestedOp :
               op.getBody().front().without_terminator()) {
            nestedBuilder.clone(nestedOp, mapping);
          }

          auto yield = cast<YieldOp>(op.getBody().front().getTerminator());
          Value yieldedValue = mapping.lookupOrDefault(yield.getOperand());
          auto yieldedSlice = tensor::FromElementsOp::create(
              nestedBuilder, nestedLoc, yieldedValue);

          auto terminator = scf::InParallelOp::create(nestedBuilder, nestedLoc);
          nestedBuilder.setInsertionPointToStart(terminator.getBody());
          tensor::ParallelInsertSliceOp::create(
              nestedBuilder, nestedLoc, yieldedSlice, sharedOut,
              /*offsets=*/SmallVector<OpFoldResult>{iv},
              /*sizes=*/
              SmallVector<OpFoldResult>{nestedBuilder.getIndexAttr(1)},
              /*strides=*/
              SmallVector<OpFoldResult>{nestedBuilder.getIndexAttr(1)});
        });

    auto outputTensor = forallOp->getResult(0);
    auto outputPolynomial =
        FromTensorOp::create(rewriter, loc, outputType, outputTensor);
    rewriter.replaceOp(op, outputPolynomial);
    return success();
  }
};

struct PolynomialApplyCoeffToForall
    : impl::PolynomialApplyCoeffToForallBase<PolynomialApplyCoeffToForall> {
  using PolynomialApplyCoeffToForallBase::PolynomialApplyCoeffToForallBase;

  void runOnOperation() override {
    MLIRContext* context = &getContext();
    RewritePatternSet patterns(context);
    patterns.add<ApplyCoefficientwiseToForall>(context);
    if (failed(applyPatternsGreedily(getOperation(), std::move(patterns)))) {
      signalPassFailure();
    }
  }
};

}  // namespace

}  // namespace polynomial
}  // namespace heir
}  // namespace mlir

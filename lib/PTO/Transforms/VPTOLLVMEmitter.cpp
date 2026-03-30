//===- VPTOLLVMEmitter.cpp - PTO Micro Instruction Set to official LLVM IR text emitter -------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "PTO/Transforms/VPTOLLVMEmitter.h"

#include "PTO/IR/PTO.h"
#include "PTO/IR/PTO.h"
#include "PTO/IR/PTOSyncUtils.h"
#include "PTO/Transforms/VPTOLowering.h"
#include "PTO/Transforms/HIVMIntrinsicNaming.h"

#include "mlir/Conversion/LLVMCommon/MemRefBuilder.h"
#include "mlir/Conversion/LLVMCommon/TypeConverter.h"
#include "mlir/Conversion/Passes.h"
#include "mlir/Conversion/ReconcileUnrealizedCasts/ReconcileUnrealizedCasts.h"
#include "mlir/Conversion/SCFToControlFlow/SCFToControlFlow.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Func/Transforms/FuncConversions.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/SCF/Transforms/Patterns.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Transforms/DialectConversion.h"
#include "mlir/Target/LLVMIR/Dialect/Builtin/BuiltinToLLVMIRTranslation.h"
#include "mlir/Target/LLVMIR/Dialect/LLVMIR/LLVMToLLVMIRTranslation.h"
#include "mlir/Target/LLVMIR/Export.h"
#include "llvm/ADT/SmallString.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/Analysis/LoopInfo.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/BasicBlock.h"
#include "llvm/IR/CFG.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/Dominators.h"
#include "llvm/IR/LLVMContext.h"
#include "llvm/IR/MDBuilder.h"
#include "llvm/IR/Module.h"
#include "llvm/Bitcode/BitcodeWriter.h"
#include "llvm/Transforms/Utils/BasicBlockUtils.h"
#include "llvm/Transforms/Utils/Cloning.h"
#include "llvm/Transforms/Utils/Local.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/Process.h"
#include "llvm/Support/Program.h"
#include "llvm/ADT/ScopeExit.h"
#include "llvm/Support/raw_ostream.h"

#include <optional>

using namespace mlir;

namespace mlir::pto {
namespace {

struct QueriedTargetAttrs {
  std::string targetCPU;
  std::string targetFeatures;
};

struct ABIExpr {
  enum class Kind { Constant, FuncArg, Mul };

  Kind kind = Kind::Constant;
  uint64_t constant = 0;
  unsigned argIndex = 0;
  std::unique_ptr<ABIExpr> lhs;
  std::unique_ptr<ABIExpr> rhs;

  static ABIExpr constantExpr(uint64_t value) {
    ABIExpr expr;
    expr.kind = Kind::Constant;
    expr.constant = value;
    return expr;
  }

  static ABIExpr argExpr(unsigned argIndex) {
    ABIExpr expr;
    expr.kind = Kind::FuncArg;
    expr.argIndex = argIndex;
    return expr;
  }

  static ABIExpr mulExpr(ABIExpr lhs, ABIExpr rhs) {
    ABIExpr expr;
    expr.kind = Kind::Mul;
    expr.lhs = std::make_unique<ABIExpr>(std::move(lhs));
    expr.rhs = std::make_unique<ABIExpr>(std::move(rhs));
    return expr;
  }
};

struct ExternalMemRefABISpec {
  unsigned addressSpace = 1;
  int64_t rank = 0;
  ABIExpr offset = ABIExpr::constantExpr(0);
  ABIExpr totalSize = ABIExpr::constantExpr(1);
  ABIExpr stride = ABIExpr::constantExpr(1);
};

struct ExternalArgABISpec {
  bool isMemRef = false;
  ExternalMemRefABISpec memrefSpec;
};

struct FunctionABISpec {
  SmallVector<ExternalArgABISpec> args;
};

static Type getElementTypeFromVectorLike(Type type);
static std::optional<int64_t> getElementCountFromVectorLike(Type type);
static func::FuncOp getOrCreateExternalFunc(ModuleOp module, StringRef name,
                                            FunctionType type);

static std::string getElementTypeFragment(Type type) {
  if (type.isF16())
    return "f16";
  if (type.isBF16())
    return "bf16";
  if (type.isF32())
    return "f32";
  if (auto intType = dyn_cast<IntegerType>(type))
    return (intType.isUnsigned() ? "u" : "s") + std::to_string(intType.getWidth());
  return {};
}

static std::optional<uint64_t> parseRoundModeImmediate(StringRef roundMode) {
  if (roundMode == "ROUND_R")
    return 0; // __cce_simd::ROUND::R
  if (roundMode == "ROUND_A")
    return 1; // __cce_simd::ROUND::A
  if (roundMode == "ROUND_F")
    return 2; // __cce_simd::ROUND::F
  if (roundMode == "ROUND_C")
    return 3; // __cce_simd::ROUND::C
  if (roundMode == "ROUND_Z")
    return 4; // __cce_simd::ROUND::Z
  if (roundMode == "ROUND_O")
    return 5; // __cce_simd::ROUND::O
  return std::nullopt;
}

static std::optional<uint64_t> parseSaturationImmediate(StringRef sat) {
  if (sat == "RS_ENABLE")
    return 0; // __cce_simd::RoundingSaturation::ENABLE
  if (sat == "RS_DISABLE")
    return 1; // __cce_simd::RoundingSaturation::DISABLE
  return std::nullopt;
}

static std::optional<uint64_t> parsePartImmediate(StringRef part) {
  if (part == "PART_EVEN")
    return 0; // __cce_simd::Part::EVEN
  if (part == "PART_ODD")
    return 1; // __cce_simd::Part::ODD
  return std::nullopt;
}

static std::optional<uint64_t> parsePredicateLoadDistImmediate(StringRef dist) {
  if (dist.empty() || dist == "NORM")
    return 0;
  if (dist == "US")
    return 1;
  if (dist == "DS")
    return 2;
  return std::nullopt;
}

static std::optional<uint64_t> parsePredicateStoreDistImmediate(StringRef dist) {
  if (dist.empty() || dist == "NORM")
    return 0;
  if (dist == "PK")
    return 1;
  return std::nullopt;
}

static std::optional<uint64_t> parseLowerHighPartImmediate(StringRef part) {
  if (part == "LOWER")
    return 0;
  if (part == "HIGHER")
    return 1;
  return std::nullopt;
}

static std::optional<uint64_t> parseStrideImmediate(StringRef stride) {
  if (stride == "STRIDE_S3_B16")
    return 0;
  if (stride == "STRIDE_S4_B64")
    return 1;
  if (stride == "STRIDE_S8_B32")
    return 2;
  if (stride == "STRIDE_S2_B64")
    return 3;
  if (stride == "STRIDE_VSST_S8_B16")
    return 4;
  return std::nullopt;
}

static std::optional<uint64_t> parseVldx2DistImmediate(StringRef dist) {
  if (dist == "DINTLV_B8")
    return 0;
  if (dist == "DINTLV_B16")
    return 1;
  if (dist == "DINTLV_B32")
    return 2;
  if (dist == "BDINTLV")
    return 3;
  return std::nullopt;
}

static std::optional<uint64_t> parsePostModeImmediate(StringRef mode) {
  if (mode == "NO_POST_UPDATE")
    return 0;
  if (mode == "POST_UPDATE")
    return 1;
  return std::nullopt;
}

static std::optional<uint64_t> parseOrderImmediate(StringRef order) {
  if (order.empty() || order == "ASC" || order == "INC_ORDER")
    return 0;
  if (order == "DESC" || order == "DEC_ORDER")
    return 1;
  return std::nullopt;
}

static std::optional<uint64_t>
parsePredicatePatternLaneCount(StringRef pattern, unsigned bitWidth) {
  if (pattern == "PAT_ALL" || pattern == "PAT_ALLF") {
    switch (bitWidth) {
    case 8:
      return 256;
    case 16:
      return 128;
    case 32:
      return 64;
    default:
      return std::nullopt;
    }
  }
  if (!pattern.consume_front("PAT_VL"))
    return std::nullopt;
  uint64_t value = 0;
  if (pattern.getAsInteger(10, value))
    return std::nullopt;
  return value;
}

static Type getSignlessIntegerTypeWithSameWidth(Type type, Builder &builder) {
  if (auto intType = dyn_cast<IntegerType>(type))
    return builder.getIntegerType(intType.getWidth());
  if (auto floatType = dyn_cast<FloatType>(type))
    return builder.getIntegerType(floatType.getWidth());
  return {};
}

static std::string getVbrScalarFragment(Type type) {
  if (type.isF16())
    return "f16";
  if (type.isBF16())
    return "bf16";
  if (type.isF32())
    return "f32";
  if (auto intType = dyn_cast<IntegerType>(type))
    return (intType.isUnsigned() ? "u" : "s") + std::to_string(intType.getWidth());
  return {};
}

static std::string getCopyElementFragment(Type type) {
  auto ptrType = dyn_cast<pto::PtrType>(type);
  if (!ptrType)
    return {};
  Type elementType = ptrType.getElementType();
  unsigned byteWidth = 0;
  if (auto floatType = dyn_cast<FloatType>(elementType))
    byteWidth = (floatType.getWidth() + 7) / 8;
  else if (auto intType = dyn_cast<IntegerType>(elementType))
    byteWidth = (intType.getWidth() + 7) / 8;
  switch (byteWidth) {
  case 1:
    return "u8";
  case 2:
    return "u16";
  case 4:
  case 8:
    return "u32";
  default:
    return {};
  }
}

static std::optional<ABIExpr> buildABIExprFromValue(Value value);

static std::optional<ABIExpr> buildABIExprFromFoldResult(OpFoldResult ofr) {
  if (auto attr = ofr.dyn_cast<Attribute>()) {
    if (auto intAttr = dyn_cast<IntegerAttr>(attr))
      return ABIExpr::constantExpr(intAttr.getValue().getZExtValue());
    return std::nullopt;
  }
  return buildABIExprFromValue(ofr.get<Value>());
}

static std::optional<ABIExpr> buildABIExprFromValue(Value value) {
  if (auto blockArg = dyn_cast<BlockArgument>(value)) {
    auto func = dyn_cast<func::FuncOp>(blockArg.getOwner()->getParentOp());
    if (!func || blockArg.getOwner() != &func.getBody().front())
      return std::nullopt;
    return ABIExpr::argExpr(blockArg.getArgNumber());
  }

  if (auto constIndex = value.getDefiningOp<arith::ConstantIndexOp>())
    return ABIExpr::constantExpr(constIndex.value());
  if (auto constOp = value.getDefiningOp<arith::ConstantOp>()) {
    if (auto intAttr = dyn_cast<IntegerAttr>(constOp.getValue()))
      return ABIExpr::constantExpr(intAttr.getValue().getZExtValue());
  }
  if (auto castOp = value.getDefiningOp<arith::IndexCastOp>())
    return buildABIExprFromValue(castOp.getIn());
  if (auto castOp = value.getDefiningOp<arith::IndexCastUIOp>())
    return buildABIExprFromValue(castOp.getIn());
  if (auto extOp = value.getDefiningOp<arith::ExtUIOp>())
    return buildABIExprFromValue(extOp.getIn());
  if (auto extOp = value.getDefiningOp<arith::ExtSIOp>())
    return buildABIExprFromValue(extOp.getIn());
  if (auto truncOp = value.getDefiningOp<arith::TruncIOp>())
    return buildABIExprFromValue(truncOp.getIn());
  if (auto mulOp = value.getDefiningOp<arith::MulIOp>()) {
    auto lhs = buildABIExprFromValue(mulOp.getLhs());
    auto rhs = buildABIExprFromValue(mulOp.getRhs());
    if (!lhs || !rhs)
      return std::nullopt;
    return ABIExpr::mulExpr(std::move(*lhs), std::move(*rhs));
  }

  return std::nullopt;
}

static unsigned getExternalPointerAddressSpace(MemRefType type) {
  if (auto addrAttr = dyn_cast_or_null<pto::AddressSpaceAttr>(type.getMemorySpace())) {
    switch (addrAttr.getAddressSpace()) {
    case pto::AddressSpace::GM:
    case pto::AddressSpace::Zero:
      return 1;
    case pto::AddressSpace::VEC:
      return 6;
    default:
      break;
    }
  }
  return 1;
}

static std::optional<ABIExpr> deriveMemRefTotalSize(BlockArgument arg,
                                                    MemRefType type) {
  if (type.getRank() != 1)
    return std::nullopt;

  if (!type.isDynamicDim(0))
    return ABIExpr::constantExpr(type.getDimSize(0));

  for (Operation *user : arg.getUsers()) {
    auto reinterpret = dyn_cast<memref::ReinterpretCastOp>(user);
    if (!reinterpret || reinterpret.getSource() != arg)
      continue;

    std::optional<ABIExpr> accum;
    for (OpFoldResult size : reinterpret.getMixedSizes()) {
      auto sizeExpr = buildABIExprFromFoldResult(size);
      if (!sizeExpr)
        return std::nullopt;
      accum = accum ? ABIExpr::mulExpr(std::move(*accum), std::move(*sizeExpr))
                    : std::move(*sizeExpr);
    }
    if (accum)
      return accum;
  }

  return std::nullopt;
}

static llvm::StringMap<FunctionABISpec> collectFunctionABISpecs(ModuleOp module) {
  llvm::StringMap<FunctionABISpec> specs;
  module.walk([&](func::FuncOp funcOp) {
    if (funcOp.isExternal())
      return;

    FunctionABISpec funcSpec;
    funcSpec.args.reserve(funcOp.getNumArguments());

    for (BlockArgument arg : funcOp.getArguments()) {
      ExternalArgABISpec argSpec;
      if (auto memrefType = dyn_cast<MemRefType>(arg.getType())) {
        if (memrefType.getRank() == 1) {
          auto totalSize = deriveMemRefTotalSize(arg, memrefType);
          if (totalSize) {
            argSpec.isMemRef = true;
            argSpec.memrefSpec.addressSpace =
                getExternalPointerAddressSpace(memrefType);
            argSpec.memrefSpec.rank = 1;
            argSpec.memrefSpec.offset = ABIExpr::constantExpr(0);
            argSpec.memrefSpec.totalSize = std::move(*totalSize);
            argSpec.memrefSpec.stride = ABIExpr::constantExpr(1);
          }
        }
      }
      funcSpec.args.push_back(std::move(argSpec));
    }

    specs[funcOp.getName().str()] = std::move(funcSpec);
  });
  return specs;
}

static std::optional<uint64_t> parsePipeImmediate(llvm::StringRef pipe) {
  if (pipe == "PIPE_S")
    return 0;
  if (pipe == "PIPE_V")
    return 1;
  if (pipe == "PIPE_M")
    return 2;
  if (pipe == "PIPE_MTE1")
    return 3;
  if (pipe == "PIPE_MTE2")
    return 4;
  if (pipe == "PIPE_MTE3")
    return 5;
  if (pipe == "PIPE_ALL")
    return 6;
  if (pipe == "PIPE_MTE4")
    return 7;
  if (pipe == "PIPE_MTE5")
    return 8;
  if (pipe == "PIPE_V2")
    return 9;
  if (pipe == "PIPE_FIX")
    return 10;
  if (pipe == "VIRTUAL_PIPE_MTE2_L1A")
    return 11;
  if (pipe == "VIRTUAL_PIPE_MTE2_L1B")
    return 12;
  return std::nullopt;
}

static std::optional<uint64_t> parseEventImmediate(llvm::StringRef event) {
  if (!event.consume_front("EVENT_ID"))
    return std::nullopt;
  uint64_t value = 0;
  if (event.getAsInteger(10, value))
    return std::nullopt;
  return value;
}

static std::optional<uint64_t> parseLoadDistImmediate(llvm::StringRef dist) {
  if (dist.empty() || dist == "NORM")
    return 0;
  if (dist == "BLK")
    return 15;
  if (dist == "UNPK_B16")
    return 14;
  if (dist == "DINTLV_B32")
    return 19;
  return std::nullopt;
}

static std::optional<uint64_t> parseStoreDistImmediate(Type valueType,
                                                       llvm::StringRef dist) {
  Type elementType = getElementTypeFromVectorLike(valueType);
  if (!elementType)
    return std::nullopt;

  if (dist.empty()) {
    unsigned bitWidth = 0;
    if (auto intType = dyn_cast<IntegerType>(elementType))
      bitWidth = intType.getWidth();
    else if (auto floatType = dyn_cast<FloatType>(elementType))
      bitWidth = floatType.getWidth();
    switch (bitWidth) {
    case 8:
      return 0;
    case 16:
      return 1;
    case 32:
      return 2;
    default:
      return std::nullopt;
    }
  }

  if (dist == "NORM_B8")
    return 0;
  if (dist == "NORM_B16")
    return 1;
  if (dist == "NORM_B32")
    return 2;
  if (dist == "ONEPT_B8")
    return 3;
  if (dist == "ONEPT_B16")
    return 4;
  if (dist == "ONEPT_B32")
    return 5;
  if (dist == "PK_B16")
    return 6;
  if (dist == "PK_B32")
    return 7;
  if (dist == "INTLV_B8")
    return 8;
  if (dist == "INTLV_B16")
    return 9;
  if (dist == "PK_B64")
    return 10;
  if (dist == "INTLV_B32")
    return 11;
  if (dist == "PK4_B32")
    return 12;
  if (dist == "MRG4CHN_B8")
    return 13;
  if (dist == "MRG2CHN_B8")
    return 14;
  if (dist == "MRG2CHN_B16")
    return 15;
  return std::nullopt;
}

static Type convertVPTOType(Type type, Builder &builder) {
  if (auto vecType = dyn_cast<pto::VRegType>(type))
    return VectorType::get({vecType.getElementCount()}, vecType.getElementType());
  if (isa<pto::MaskType>(type))
    return VectorType::get({256}, builder.getI1Type());
  if (isa<pto::AlignType>(type))
    return VectorType::get({32}, builder.getIntegerType(8));
  if (auto ptrType = dyn_cast<pto::PtrType>(type)) {
    return LLVM::LLVMPointerType::get(
        builder.getContext(),
        static_cast<unsigned>(ptrType.getMemorySpace().getAddressSpace()));
  }
  return type;
}

static bool hasPtoPtrType(TypeRange types) {
  return llvm::any_of(types, [](Type type) { return isa<pto::PtrType>(type); });
}

static bool hasPtoMemRefMemorySpace(Type type) {
  if (auto memRefType = dyn_cast<MemRefType>(type))
    return isa<pto::AddressSpaceAttr>(memRefType.getMemorySpace());
  if (auto functionType = dyn_cast<FunctionType>(type))
    return llvm::any_of(functionType.getInputs(), hasPtoMemRefMemorySpace) ||
           llvm::any_of(functionType.getResults(), hasPtoMemRefMemorySpace);
  return false;
}

static bool hasPtoMemRefMemorySpace(TypeRange types) {
  return llvm::any_of(types, [](Type type) {
    return hasPtoMemRefMemorySpace(type);
  });
}

struct ConvertPtoMemRefSpaceCarrierOp final : ConversionPattern {
  ConvertPtoMemRefSpaceCarrierOp(TypeConverter &typeConverter,
                                 MLIRContext *context)
      : ConversionPattern(typeConverter, MatchAnyOpTypeTag(), 1, context) {}

  LogicalResult
  matchAndRewrite(Operation *op, ArrayRef<Value> operands,
                  ConversionPatternRewriter &rewriter) const override {
    if (!hasPtoMemRefMemorySpace(op->getOperandTypes()) &&
        !hasPtoMemRefMemorySpace(op->getResultTypes()))
      return failure();
    if (op->getNumRegions() != 0)
      return rewriter.notifyMatchFailure(
          op, "region ops with PTO memref spaces are handled structurally");

    FailureOr<Operation *> converted =
        convertOpResultTypes(op, operands, *typeConverter, rewriter);
    if (failed(converted))
      return failure();
    return success();
  }
};

struct ConvertMemRefReinterpretCastSpaceOp final
    : OpConversionPattern<memref::ReinterpretCastOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(memref::ReinterpretCastOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Type convertedResultType = getTypeConverter()->convertType(op.getType());
    auto memRefResultType = dyn_cast_or_null<MemRefType>(convertedResultType);
    if (!memRefResultType)
      return rewriter.notifyMatchFailure(op, "expected memref result type");

    rewriter.replaceOpWithNewOp<memref::ReinterpretCastOp>(
        op, memRefResultType, adaptor.getSource(), adaptor.getOffsets(),
        adaptor.getSizes(), adaptor.getStrides(), op.getStaticOffsets(),
        op.getStaticSizes(), op.getStaticStrides());
    return success();
  }
};

struct ConvertMemRefSubViewSpaceOp final
    : OpConversionPattern<memref::SubViewOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(memref::SubViewOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Type convertedResultType = getTypeConverter()->convertType(op.getType());
    auto memRefResultType = dyn_cast_or_null<MemRefType>(convertedResultType);
    if (!memRefResultType)
      return rewriter.notifyMatchFailure(op, "expected memref result type");

    rewriter.replaceOpWithNewOp<memref::SubViewOp>(
        op, memRefResultType, adaptor.getSource(), op.getMixedOffsets(),
        op.getMixedSizes(), op.getMixedStrides());
    return success();
  }
};

struct ConvertMemRefSpaceUnrealizedCastOp final
    : OpConversionPattern<UnrealizedConversionCastOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(UnrealizedConversionCastOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (op->getNumOperands() != 1 || op->getNumResults() != 1)
      return failure();
    if (!hasPtoMemRefMemorySpace(op->getOperandTypes()) &&
        !hasPtoMemRefMemorySpace(op->getResultTypes()))
      return failure();

    Type convertedResultType = getTypeConverter()->convertType(op.getResult(0).getType());
    if (!convertedResultType)
      return failure();

    Value input = adaptor.getOperands().front();
    if (input.getType() == convertedResultType) {
      rewriter.replaceOp(op, input);
      return success();
    }
    return failure();
  }
};

static LogicalResult normalizePtoMemRefSpaces(ModuleOp module,
                                              llvm::raw_ostream &diagOS) {
  MLIRContext *context = module.getContext();
  TypeConverter typeConverter;
  typeConverter.addConversion([](Type type) { return type; });
  typeConverter.addConversion([&](MemRefType type) -> Type {
    auto addrSpace = dyn_cast_or_null<pto::AddressSpaceAttr>(type.getMemorySpace());
    if (!addrSpace)
      return type;
    return MemRefType::get(
        type.getShape(), type.getElementType(), type.getLayout(),
        IntegerAttr::get(IntegerType::get(context, 64),
                         static_cast<int64_t>(addrSpace.getAddressSpace())));
  });
  typeConverter.addTypeAttributeConversion(
      [](MemRefType, pto::AddressSpaceAttr attr) -> Attribute {
        return IntegerAttr::get(IntegerType::get(attr.getContext(), 64),
                                static_cast<int64_t>(attr.getAddressSpace()));
      });
  auto materializeMemRefCast = [](OpBuilder &builder, Type resultType,
                                  ValueRange inputs, Location loc) -> Value {
    if (inputs.size() != 1)
      return {};
    return builder
        .create<UnrealizedConversionCastOp>(loc, TypeRange{resultType}, inputs)
        .getResult(0);
  };
  typeConverter.addSourceMaterialization(materializeMemRefCast);
  typeConverter.addTargetMaterialization(materializeMemRefCast);
  typeConverter.addArgumentMaterialization(materializeMemRefCast);

  ConversionTarget target(*context);
  target.addLegalOp<ModuleOp>();
  target.addDynamicallyLegalOp<func::FuncOp>(
      [&](func::FuncOp op) {
        return typeConverter.isSignatureLegal(op.getFunctionType()) &&
               typeConverter.isLegal(&op.getBody());
      });
  target.addDynamicallyLegalOp<func::CallOp>(
      [&](func::CallOp op) { return typeConverter.isLegal(op); });
  target.addDynamicallyLegalOp<func::ReturnOp>(
      [&](func::ReturnOp op) { return typeConverter.isLegal(op); });
  target.addDynamicallyLegalOp<cf::BranchOp, cf::CondBranchOp>(
      [&](Operation *op) {
        return isLegalForBranchOpInterfaceTypeConversionPattern(op,
                                                                typeConverter);
      });
  target.markUnknownOpDynamicallyLegal([&](Operation *op) {
    return typeConverter.isLegal(op->getOperandTypes()) &&
           typeConverter.isLegal(op->getResultTypes());
  });

  RewritePatternSet patterns(context);
  scf::populateSCFStructuralTypeConversionsAndLegality(typeConverter, patterns,
                                                       target);
  populateFunctionOpInterfaceTypeConversionPattern<func::FuncOp>(patterns,
                                                                 typeConverter);
  populateCallOpTypeConversionPattern(patterns, typeConverter);
  populateBranchOpInterfaceTypeConversionPattern(patterns, typeConverter);
  populateReturnOpTypeConversionPattern(patterns, typeConverter);
  patterns.add<ConvertMemRefReinterpretCastSpaceOp, ConvertMemRefSubViewSpaceOp,
               ConvertMemRefSpaceUnrealizedCastOp>(
      typeConverter, context);
  patterns.add<ConvertPtoMemRefSpaceCarrierOp>(typeConverter, context);

  if (failed(applyPartialConversion(module, target, std::move(patterns)))) {
    diagOS << "PTO Micro Instruction Set LLVM emission failed: memref address-space normalization "
              "failed\n";
    return failure();
  }

  SmallVector<UnrealizedConversionCastOp> castsToFold;
  module.walk([&](UnrealizedConversionCastOp castOp) {
    if (castOp->getNumOperands() != 1 || castOp->getNumResults() != 1)
      return;
    if (!hasPtoMemRefMemorySpace(castOp->getOperandTypes()) &&
        !hasPtoMemRefMemorySpace(castOp->getResultTypes()))
      return;
    Type convertedResultType = typeConverter.convertType(castOp.getResult(0).getType());
    if (convertedResultType && convertedResultType == castOp.getOperand(0).getType())
      castsToFold.push_back(castOp);
  });
  for (UnrealizedConversionCastOp castOp : castsToFold) {
    castOp.getResult(0).replaceAllUsesWith(castOp.getOperand(0));
    castOp.erase();
  }

  WalkResult leftover = module.walk([&](Operation *op) {
    if (hasPtoMemRefMemorySpace(op->getOperandTypes()) ||
        hasPtoMemRefMemorySpace(op->getResultTypes())) {
      diagOS << "PTO Micro Instruction Set LLVM emission failed: residual PTO memref address space on op "
             << op->getName().getStringRef() << "\n";
      op->print(diagOS);
      diagOS << "\n";
      return WalkResult::interrupt();
    }
    return WalkResult::advance();
  });
  if (leftover.wasInterrupted())
    return failure();
  return success();
}

struct ConvertPtoAddPtrOp final : OpConversionPattern<pto::AddPtrOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(pto::AddPtrOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto convertedResultType =
        getTypeConverter()->convertType(op.getResult().getType());
    auto llvmPtrType = dyn_cast_or_null<LLVM::LLVMPointerType>(convertedResultType);
    if (!llvmPtrType)
      return rewriter.notifyMatchFailure(op, "expected LLVM pointer result type");

    Value offset = adaptor.getOffset();
    if (offset.getType().isIndex())
      offset = rewriter.create<arith::IndexCastUIOp>(op.getLoc(),
                                                     rewriter.getI64Type(), offset);

    rewriter.replaceOpWithNewOp<LLVM::GEPOp>(
        op, llvmPtrType, cast<pto::PtrType>(op.getPtr().getType()).getElementType(),
        adaptor.getPtr(), ValueRange{offset});
    return success();
  }
};

struct ConvertPtoCastPtrOp final : OpConversionPattern<pto::CastPtrOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(pto::CastPtrOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Type convertedResultType =
        getTypeConverter()->convertType(op.getResult().getType());
    if (!convertedResultType)
      return rewriter.notifyMatchFailure(op, "could not convert castptr result type");

    Value input = adaptor.getInput();
    Type inputType = input.getType();
    if (inputType == convertedResultType) {
      rewriter.replaceOp(op, input);
      return success();
    }

    if (auto llvmPtrType = dyn_cast<LLVM::LLVMPointerType>(convertedResultType)) {
      if (isa<IntegerType>(inputType)) {
        rewriter.replaceOpWithNewOp<LLVM::IntToPtrOp>(op, llvmPtrType, input);
        return success();
      }
      auto sourcePtrType = dyn_cast<LLVM::LLVMPointerType>(inputType);
      if (!sourcePtrType)
        return rewriter.notifyMatchFailure(op, "expected integer or LLVM pointer input");
      if (sourcePtrType.getAddressSpace() == llvmPtrType.getAddressSpace()) {
        rewriter.replaceOpWithNewOp<LLVM::BitcastOp>(op, llvmPtrType, input);
        return success();
      }
      return rewriter.notifyMatchFailure(op, "cross-address-space ptr casts are unsupported");
    }

    if (auto resultIntType = dyn_cast<IntegerType>(convertedResultType)) {
      if (auto inputPtrType = dyn_cast<LLVM::LLVMPointerType>(inputType)) {
        rewriter.replaceOpWithNewOp<LLVM::PtrToIntOp>(op, resultIntType, input);
        return success();
      }
      if (auto inputIntType = dyn_cast<IntegerType>(inputType)) {
        unsigned srcWidth = inputIntType.getWidth();
        unsigned dstWidth = resultIntType.getWidth();
        if (srcWidth == dstWidth) {
          rewriter.replaceOp(op, input);
          return success();
        }
        if (srcWidth < dstWidth) {
          rewriter.replaceOpWithNewOp<LLVM::ZExtOp>(op, resultIntType, input);
          return success();
        }
        rewriter.replaceOpWithNewOp<LLVM::TruncOp>(op, resultIntType, input);
        return success();
      }
    }

    return rewriter.notifyMatchFailure(op, "unsupported castptr conversion");
  }
};

struct ConvertPtoLoadScalarOp final : OpConversionPattern<pto::LoadScalarOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(pto::LoadScalarOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto llvmPtrType = dyn_cast<LLVM::LLVMPointerType>(adaptor.getPtr().getType());
    if (!llvmPtrType)
      return rewriter.notifyMatchFailure(op, "expected LLVM pointer operand");

    Value offset = adaptor.getOffset();
    if (offset.getType().isIndex())
      offset = rewriter.create<arith::IndexCastUIOp>(op.getLoc(),
                                                     rewriter.getI64Type(), offset);

    Value elemPtr = adaptor.getPtr();
    if (!matchPattern(offset, m_Zero())) {
      elemPtr = rewriter.create<LLVM::GEPOp>(op.getLoc(), llvmPtrType,
                                             op.getValue().getType(), adaptor.getPtr(),
                                             ValueRange{offset});
    }

    rewriter.replaceOpWithNewOp<LLVM::LoadOp>(op, op.getValue().getType(), elemPtr);
    return success();
  }
};

struct ConvertPtoStoreScalarOp final : OpConversionPattern<pto::StoreScalarOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(pto::StoreScalarOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto llvmPtrType = dyn_cast<LLVM::LLVMPointerType>(adaptor.getPtr().getType());
    if (!llvmPtrType)
      return rewriter.notifyMatchFailure(op, "expected LLVM pointer operand");

    Value offset = adaptor.getOffset();
    if (offset.getType().isIndex())
      offset = rewriter.create<arith::IndexCastUIOp>(op.getLoc(),
                                                     rewriter.getI64Type(), offset);

    Value elemPtr = adaptor.getPtr();
    if (!matchPattern(offset, m_Zero())) {
      elemPtr = rewriter.create<LLVM::GEPOp>(op.getLoc(), llvmPtrType,
                                             adaptor.getValue().getType(),
                                             adaptor.getPtr(), ValueRange{offset});
    }

    rewriter.replaceOpWithNewOp<LLVM::StoreOp>(op, adaptor.getValue(), elemPtr);
    return success();
  }
};

struct ConvertPtoUnrealizedCastOp final
    : OpConversionPattern<UnrealizedConversionCastOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(UnrealizedConversionCastOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (op->getNumOperands() != 1 || op->getNumResults() != 1)
      return rewriter.notifyMatchFailure(op, "only 1:1 casts are supported");

    Type convertedResultType =
        getTypeConverter()->convertType(op.getResult(0).getType());
    if (!convertedResultType)
      return rewriter.notifyMatchFailure(op, "could not convert cast result type");

    Value input = adaptor.getOperands().front();
    if (auto llvmPtrType = dyn_cast<LLVM::LLVMPointerType>(convertedResultType)) {
      if (input.getType().isInteger(64)) {
        rewriter.replaceOpWithNewOp<LLVM::IntToPtrOp>(op, llvmPtrType, input);
        return success();
      }
    }
    if (input.getType() == convertedResultType) {
      rewriter.replaceOp(op, input);
      return success();
    }

    auto cast = rewriter.create<UnrealizedConversionCastOp>(
        op.getLoc(), TypeRange{convertedResultType}, input);
    rewriter.replaceOp(op, cast.getResults());
    return success();
  }
};

struct ConvertPtoPtrCarrierOp final : ConversionPattern {
  ConvertPtoPtrCarrierOp(TypeConverter &typeConverter, MLIRContext *context)
      : ConversionPattern(typeConverter, MatchAnyOpTypeTag(), 1, context) {}

  LogicalResult
  matchAndRewrite(Operation *op, ArrayRef<Value> operands,
                  ConversionPatternRewriter &rewriter) const override {
    if (isa<pto::AddPtrOp, pto::CastPtrOp, pto::LoadScalarOp, pto::StoreScalarOp,
            UnrealizedConversionCastOp>(op))
      return failure();
    if (!hasPtoPtrType(op->getOperandTypes()) && !hasPtoPtrType(op->getResultTypes()))
      return failure();
    if (op->getNumRegions() != 0)
      return rewriter.notifyMatchFailure(op, "region ops with pto.ptr are unsupported");

    SmallVector<Type> convertedResultTypes;
    if (failed(typeConverter->convertTypes(op->getResultTypes(), convertedResultTypes)))
      return failure();

    OperationState state(op->getLoc(), op->getName().getStringRef());
    state.addOperands(operands);
    state.addTypes(convertedResultTypes);
    state.addAttributes(op->getAttrs());
    state.addSuccessors(op->getSuccessors());

    Operation *newOp = rewriter.create(state);
    rewriter.replaceOp(op, newOp->getResults());
    return success();
  }
};

static LogicalResult normalizePtoPtrsToLLVM(ModuleOp module, llvm::raw_ostream &diagOS) {
  MLIRContext *context = module.getContext();
  TypeConverter typeConverter;
  typeConverter.addConversion([](Type type) { return type; });
  typeConverter.addConversion([&](pto::PtrType type) -> Type {
    return LLVM::LLVMPointerType::get(
        context, static_cast<unsigned>(type.getMemorySpace().getAddressSpace()));
  });
  auto materializePtrCast = [](OpBuilder &builder, Type resultType,
                               ValueRange inputs, Location loc) -> Value {
    if (inputs.size() != 1)
      return {};
    return builder
        .create<UnrealizedConversionCastOp>(loc, TypeRange{resultType}, inputs)
        .getResult(0);
  };
  typeConverter.addSourceMaterialization(materializePtrCast);
  typeConverter.addTargetMaterialization(materializePtrCast);
  typeConverter.addArgumentMaterialization(materializePtrCast);

  ConversionTarget target(*context);
  target.addLegalOp<ModuleOp>();
  target.addDynamicallyLegalOp<func::FuncOp>([&](func::FuncOp op) {
    return typeConverter.isSignatureLegal(op.getFunctionType()) &&
           typeConverter.isLegal(&op.getBody());
  });
  target.addDynamicallyLegalOp<func::CallOp>(
      [&](func::CallOp op) { return typeConverter.isLegal(op); });
  target.addDynamicallyLegalOp<func::ReturnOp>(
      [&](func::ReturnOp op) { return typeConverter.isLegal(op); });
  target.addDynamicallyLegalOp<cf::BranchOp, cf::CondBranchOp>(
      [&](Operation *op) {
        return isLegalForBranchOpInterfaceTypeConversionPattern(op,
                                                                typeConverter);
      });
  target.markUnknownOpDynamicallyLegal([&](Operation *op) {
    return typeConverter.isLegal(op->getOperandTypes()) &&
           typeConverter.isLegal(op->getResultTypes());
  });
  target.addIllegalOp<pto::AddPtrOp, pto::CastPtrOp, pto::LoadScalarOp,
                      pto::StoreScalarOp>();
  target.addDynamicallyLegalOp<UnrealizedConversionCastOp>([](UnrealizedConversionCastOp op) {
    return !hasPtoPtrType(op->getOperandTypes()) && !hasPtoPtrType(op->getResultTypes());
  });

  RewritePatternSet patterns(context);
  scf::populateSCFStructuralTypeConversionsAndLegality(typeConverter, patterns,
                                                       target);
  populateFunctionOpInterfaceTypeConversionPattern<func::FuncOp>(patterns,
                                                                 typeConverter);
  populateCallOpTypeConversionPattern(patterns, typeConverter);
  populateBranchOpInterfaceTypeConversionPattern(patterns, typeConverter);
  populateReturnOpTypeConversionPattern(patterns, typeConverter);
  patterns.add<ConvertPtoAddPtrOp, ConvertPtoCastPtrOp, ConvertPtoLoadScalarOp,
               ConvertPtoStoreScalarOp, ConvertPtoUnrealizedCastOp>(
      typeConverter, context);
  patterns.add<ConvertPtoPtrCarrierOp>(typeConverter, context);

  if (failed(applyPartialConversion(module, target, std::move(patterns)))) {
    diagOS << "PTO Micro Instruction Set LLVM emission failed: pto.ptr normalization failed\n";
    return failure();
  }

  SmallVector<UnrealizedConversionCastOp> castsToFold;
  module.walk([&](UnrealizedConversionCastOp castOp) {
    if (castOp->getNumOperands() != 1 || castOp->getNumResults() != 1)
      return;
    if (!hasPtoPtrType(castOp->getOperandTypes()) &&
        !hasPtoPtrType(castOp->getResultTypes()))
      return;
    Type convertedResultType = typeConverter.convertType(castOp.getResult(0).getType());
    if (convertedResultType && convertedResultType == castOp.getOperand(0).getType())
      castsToFold.push_back(castOp);
  });
  for (UnrealizedConversionCastOp castOp : castsToFold) {
    castOp.getResult(0).replaceAllUsesWith(castOp.getOperand(0));
    castOp.erase();
  }

  return success();
}

static Type getElementTypeFromVectorLike(Type type) {
  if (auto vecType = dyn_cast<pto::VRegType>(type))
    return vecType.getElementType();
  if (auto vecType = dyn_cast<VectorType>(type))
    return vecType.getElementType();
  return {};
}

static Type getElementTypeFromBufferLike(Type type) {
  if (auto ptrType = dyn_cast<pto::PtrType>(type))
    return ptrType.getElementType();
  if (auto memrefType = dyn_cast<MemRefType>(type))
    return memrefType.getElementType();
  return {};
}

static std::optional<int64_t> getElementCountFromVectorLike(Type type) {
  if (auto vecType = dyn_cast<pto::VRegType>(type))
    return vecType.getElementCount();
  if (auto vecType = dyn_cast<VectorType>(type)) {
    if (vecType.getRank() != 1)
      return std::nullopt;
    return vecType.getShape().front();
  }
  return std::nullopt;
}

static Value castIntegerLikeTo(Operation *anchor, Value value, Type targetType) {
  OpBuilder builder(anchor);
  builder.setInsertionPoint(anchor);

  if (value.getType() == targetType)
    return value;

  auto targetInt = dyn_cast<IntegerType>(targetType);
  if (value.getType().isIndex() && targetInt)
    return builder.create<arith::IndexCastOp>(anchor->getLoc(), targetType, value);
  if (auto sourceInt = dyn_cast<IntegerType>(value.getType())) {
    if (targetInt) {
      if (sourceInt.getWidth() < targetInt.getWidth())
        return builder.create<arith::ExtUIOp>(anchor->getLoc(), targetType, value);
      if (sourceInt.getWidth() > targetInt.getWidth())
        return builder.create<arith::TruncIOp>(anchor->getLoc(), targetType, value);
      return value;
    }
    if (targetType.isIndex())
      return builder.create<arith::IndexCastOp>(anchor->getLoc(), targetType, value);
  }

  return {};
}

static FailureOr<Value> convertElementOffsetToBytes(Operation *anchor, Value offset,
                                                    Type elementType) {
  OpBuilder builder(anchor);
  builder.setInsertionPoint(anchor);

  Value offsetI32 = castIntegerLikeTo(anchor, offset, builder.getI32Type());
  if (!offsetI32)
    return failure();

  unsigned bitWidth = 0;
  if (auto intType = dyn_cast<IntegerType>(elementType))
    bitWidth = intType.getWidth();
  else if (auto floatType = dyn_cast<FloatType>(elementType))
    bitWidth = floatType.getWidth();
  if (bitWidth == 0 || bitWidth % 8 != 0)
    return failure();

  Value scale = builder.create<arith::ConstantOp>(
      anchor->getLoc(), builder.getI32IntegerAttr(bitWidth / 8));
  return builder.create<arith::MulIOp>(anchor->getLoc(), offsetI32, scale)
      .getResult();
}

static FailureOr<Value> convertBufferOffsetToBytes(Operation *anchor, Value offset,
                                                   Type bufferType) {
  Type elementType = getElementTypeFromBufferLike(bufferType);
  if (!elementType) {
    OpBuilder builder(anchor);
    builder.setInsertionPoint(anchor);
    Value offsetI32 = castIntegerLikeTo(anchor, offset, builder.getI32Type());
    if (!offsetI32)
      return failure();
    return offsetI32;
  }
  return convertElementOffsetToBytes(anchor, offset, elementType);
}

static FailureOr<Value> requirePointerABIAddress(Operation *anchor, Value address,
                                                 llvm::raw_ostream &diagOS) {
  if (isa<LLVM::LLVMPointerType>(address.getType()))
    return address;

  diagOS << "PTO Micro Instruction Set LLVM emission failed: expected pointer-ABI address after "
            "pre-emit canonicalization, but saw "
         << address.getType() << " on op ";
  anchor->print(diagOS);
  diagOS << "\n";
  return failure();
}

static Value getI64Constant(OpBuilder &builder, Location loc, uint64_t value) {
  return builder.create<arith::ConstantOp>(loc, builder.getI64IntegerAttr(value))
      .getResult();
}

static Value getI32Constant(OpBuilder &builder, Location loc, uint64_t value) {
  return builder.create<arith::ConstantOp>(loc, builder.getI32IntegerAttr(value))
      .getResult();
}

static Value buildAllTrueMask(OpBuilder &builder, Location loc) {
  auto maskType = VectorType::get({256}, builder.getI1Type());
  auto attr = DenseElementsAttr::get(maskType, true);
  return builder.create<arith::ConstantOp>(loc, maskType, attr).getResult();
}

static FailureOr<Value> buildPltB32Mask(IRRewriter &builder, ModuleOp module,
                                        Location loc, uint64_t laneCount,
                                        llvm::raw_ostream &diagOS) {
  // Keep this helper narrowly scoped to the verified HIVM form we have observed
  // in emitc-generated device IR. For Expands/TExpandS, installed PTO source
  // calls pset_b32(PAT_ALL), but save-temps from the working emitc path show
  // that the compiler frontend does not preserve a pset-shaped HIVM intrinsic
  // here. Instead, the full-lane mask is materialized in the final device IR as
  // llvm.hivm.plt.b32.v300(i32 64), i.e. a canonical "all 64 b32 lanes active"
  // form that the backend accepts. Reproduce that observed lowering here; do
  // not treat it as evidence that pset_b32 and plt_b32 are generally
  // interchangeable at the source or PTO Micro Instruction Set level.
  Value laneCountValue = getI32Constant(builder, loc, laneCount);
  auto maskType = VectorType::get({256}, builder.getI1Type());
  auto funcType =
      builder.getFunctionType({builder.getI32Type()}, {maskType, builder.getI32Type()});
  auto callee =
      getOrCreateExternalFunc(module, "llvm.hivm.plt.b32.v300", funcType);
  auto call = builder.create<func::CallOp>(loc, callee, ValueRange{laneCountValue});
  return call.getResult(0);
}

static FailureOr<Value> buildPltB8Mask(IRRewriter &builder, ModuleOp module,
                                       Location loc, uint64_t laneCount,
                                       llvm::raw_ostream &diagOS) {
  Value laneCountValue = getI32Constant(builder, loc, laneCount);
  auto maskType = VectorType::get({256}, builder.getI1Type());
  auto funcType =
      builder.getFunctionType({builder.getI32Type()}, {maskType, builder.getI32Type()});
  auto callee =
      getOrCreateExternalFunc(module, "llvm.hivm.plt.b8.v300", funcType);
  auto call = builder.create<func::CallOp>(loc, callee, ValueRange{laneCountValue});
  return call.getResult(0);
}

static FailureOr<Value> buildPltB16Mask(IRRewriter &builder, ModuleOp module,
                                        Location loc, uint64_t laneCount,
                                        llvm::raw_ostream &diagOS) {
  Value laneCountValue = getI32Constant(builder, loc, laneCount);
  auto maskType = VectorType::get({256}, builder.getI1Type());
  auto funcType =
      builder.getFunctionType({builder.getI32Type()}, {maskType, builder.getI32Type()});
  auto callee =
      getOrCreateExternalFunc(module, "llvm.hivm.plt.b16.v300", funcType);
  auto call = builder.create<func::CallOp>(loc, callee, ValueRange{laneCountValue});
  return call.getResult(0);
}

static FailureOr<Value> buildPredicateMaskFromPattern(IRRewriter &builder,
                                                      ModuleOp module,
                                                      Location loc,
                                                      StringRef pattern,
                                                      unsigned bitWidth,
                                                      llvm::raw_ostream &diagOS) {
  auto laneCount = parsePredicatePatternLaneCount(pattern, bitWidth);
  if (!laneCount) {
    diagOS << "PTO Micro Instruction Set LLVM emission failed: unsupported predicate pattern "
           << pattern << " for b" << bitWidth << "\n";
    return failure();
  }
  switch (bitWidth) {
  case 8:
    return buildPltB8Mask(builder, module, loc, *laneCount, diagOS);
  case 16:
    return buildPltB16Mask(builder, module, loc, *laneCount, diagOS);
  case 32:
    return buildPltB32Mask(builder, module, loc, *laneCount, diagOS);
  default:
    return failure();
  }
}

static FailureOr<std::string> buildTypedVectorCallee(StringRef base,
                                                     Type type,
                                                     StringRef suffix = ".x") {
  std::string elem = getElementTypeFragment(getElementTypeFromVectorLike(type));
  auto lanes = getElementCountFromVectorLike(type);
  if (elem.empty() || !lanes)
    return failure();
  return ("llvm.hivm." + base + ".v" + std::to_string(*lanes) + elem +
          suffix)
      .str();
}

static FailureOr<Value> buildPsetB32Mask(IRRewriter &builder, Location loc,
                                         ModuleOp module, pto::PsetB32Op pset,
                                         llvm::raw_ostream &diagOS) {
  StringRef pattern = pset.getPattern();
  if (pattern == "PAT_ALL")
    // For PAT_ALL specifically, the verified emitc LLVM/HIVM path canonicalizes
    // full-mask construction to plt_b32(64) before instruction selection,
    // even though the source-level PTO mapping is still
    // pset_b32(PAT_ALL) -> __builtin_cce_pset_b32.
    return buildPltB32Mask(builder, module, loc, /*laneCount=*/64, diagOS);

  diagOS << "PTO Micro Instruction Set LLVM emission failed: unsupported pset_b32 pattern "
         << pattern << "\n";
  return failure();
}

static FailureOr<Value> buildPsetB16Mask(IRRewriter &builder, Location loc,
                                         ModuleOp module, pto::PsetB16Op pset,
                                         llvm::raw_ostream &diagOS) {
  StringRef pattern = pset.getPattern();
  if (pattern == "PAT_ALL")
    return buildPltB16Mask(builder, module, loc, /*laneCount=*/128, diagOS);

  diagOS << "PTO Micro Instruction Set LLVM emission failed: unsupported pset_b16 pattern "
         << pattern << "\n";
  return failure();
}

static FailureOr<Value> packLoopPair(Operation *anchor, Value low, Value high) {
  OpBuilder builder(anchor);
  builder.setInsertionPoint(anchor);

  Value lowI64 = castIntegerLikeTo(anchor, low, builder.getI64Type());
  Value highI64 = castIntegerLikeTo(anchor, high, builder.getI64Type());
  if (!lowI64 || !highI64)
    return failure();

  Value shift = getI64Constant(builder, anchor->getLoc(), 40);
  Value highShifted =
      builder.create<arith::ShLIOp>(anchor->getLoc(), highI64, shift).getResult();
  return builder.create<arith::OrIOp>(anchor->getLoc(), highShifted, lowI64)
      .getResult();
}

static FailureOr<Value> packLoopSize(Operation *anchor, Value loop2, Value loop1) {
  OpBuilder builder(anchor);
  builder.setInsertionPoint(anchor);

  Value loop2I64 = castIntegerLikeTo(anchor, loop2, builder.getI64Type());
  Value loop1I64 = castIntegerLikeTo(anchor, loop1, builder.getI64Type());
  if (!loop2I64 || !loop1I64)
    return failure();

  Value shift = getI64Constant(builder, anchor->getLoc(), 21);
  Value loop2Shifted =
      builder.create<arith::ShLIOp>(anchor->getLoc(), loop2I64, shift).getResult();
  return builder.create<arith::OrIOp>(anchor->getLoc(), loop2Shifted, loop1I64)
      .getResult();
}

static FailureOr<Value>
packCopyGmToUbConfig0(Operation *anchor, pto::CopyGmToUbufOp op,
                      ValueRange operands) {
  if (operands.size() != 11)
    return failure();

  OpBuilder builder(anchor);
  builder.setInsertionPoint(anchor);
  Location loc = anchor->getLoc();

  auto getI64Operand = [&](unsigned idx) -> Value {
    return castIntegerLikeTo(anchor, operands[idx], builder.getI64Type());
  };

  Value sid = getI64Operand(2);
  Value nBurst = getI64Operand(3);
  Value lenBurst = getI64Operand(4);
  Value leftPadding = getI64Operand(5);
  Value rightPadding = getI64Operand(6);
  Value dataSelect = castIntegerLikeTo(anchor, operands[7], builder.getI64Type());
  Value cacheCtl = getI64Operand(8);
  if (!sid || !nBurst || !lenBurst || !leftPadding || !rightPadding ||
      !dataSelect || !cacheCtl)
    return failure();

  auto shl = [&](Value value, uint64_t amount) -> Value {
    return builder.create<arith::ShLIOp>(loc, value,
                                         getI64Constant(builder, loc, amount));
  };
  auto bitOr = [&](Value lhs, Value rhs) -> Value {
    return builder.create<arith::OrIOp>(loc, lhs, rhs);
  };

  Value config = sid;
  config = bitOr(config, shl(nBurst, 4));
  config = bitOr(config, shl(lenBurst, 25));
  config = bitOr(config, shl(leftPadding, 46));
  config = bitOr(config, shl(rightPadding, 52));
  config = bitOr(config, shl(dataSelect, 58));
  config = bitOr(config, shl(cacheCtl, 60));
  return config;
}

static FailureOr<Value>
packCopyGmToUbConfig1(Operation *anchor, ValueRange operands) {
  if (operands.size() != 11)
    return failure();
  return packLoopPair(anchor, operands[9], operands[10]);
}

static FailureOr<Value>
packCopyUbToGmConfig0(Operation *anchor, ValueRange operands) {
  if (operands.size() != 8)
    return failure();

  OpBuilder builder(anchor);
  builder.setInsertionPoint(anchor);
  Location loc = anchor->getLoc();

  auto getI64Operand = [&](unsigned idx) -> Value {
    return castIntegerLikeTo(anchor, operands[idx], builder.getI64Type());
  };

  Value sid = getI64Operand(2);
  Value nBurst = getI64Operand(3);
  Value lenBurst = getI64Operand(4);
  Value reserved = getI64Operand(5);
  if (!sid || !nBurst || !lenBurst || !reserved)
    return failure();

  auto shl = [&](Value value, uint64_t amount) -> Value {
    return builder.create<arith::ShLIOp>(loc, value,
                                         getI64Constant(builder, loc, amount));
  };
  auto bitOr = [&](Value lhs, Value rhs) -> Value {
    return builder.create<arith::OrIOp>(loc, lhs, rhs);
  };

  Value config = sid;
  config = bitOr(config, shl(nBurst, 4));
  config = bitOr(config, shl(lenBurst, 25));
  config = bitOr(config, shl(reserved, 60));
  return config;
}

static FailureOr<Value>
packCopyUbToGmConfig1(Operation *anchor, ValueRange operands) {
  if (operands.size() != 8)
    return failure();
  return packLoopPair(anchor, operands[6], operands[7]);
}

static FailureOr<Value>
packCopyUbToUbConfig0(Operation *anchor, ValueRange operands) {
  if (operands.size() != 7)
    return failure();

  OpBuilder builder(anchor);
  builder.setInsertionPoint(anchor);
  Location loc = anchor->getLoc();

  auto getI64Operand = [&](unsigned idx) -> Value {
    return castIntegerLikeTo(anchor, operands[idx], builder.getI64Type());
  };

  Value sid = getI64Operand(2);
  Value nBurst = getI64Operand(3);
  Value lenBurst = getI64Operand(4);
  if (!sid || !nBurst || !lenBurst)
    return failure();

  auto shl = [&](Value value, uint64_t amount) -> Value {
    return builder.create<arith::ShLIOp>(loc, value,
                                         getI64Constant(builder, loc, amount));
  };
  auto bitOr = [&](Value lhs, Value rhs) -> Value {
    return builder.create<arith::OrIOp>(loc, lhs, rhs);
  };

  Value config = sid;
  config = bitOr(config, shl(nBurst, 4));
  config = bitOr(config, shl(lenBurst, 25));
  return config;
}

static FailureOr<Value>
packCopyUbToUbConfig1(Operation *anchor, ValueRange operands) {
  if (operands.size() != 7)
    return failure();
  return packLoopPair(anchor, operands[5], operands[6]);
}

static func::FuncOp getOrCreateExternalFunc(ModuleOp module, StringRef name,
                                            FunctionType type) {
  if (auto existing = module.lookupSymbol<func::FuncOp>(name))
    return existing;
  OpBuilder builder(module.getBodyRegion());
  builder.setInsertionPointToStart(module.getBody());
  auto func = builder.create<func::FuncOp>(module.getLoc(), name, type);
  func.setPrivate();
  return func;
}

static FailureOr<std::string> getConfirmedCallee(Operation *op) {
  if (isa<pto::SetLoop2StrideOutToUbOp>(op))
    return std::string("llvm.hivm.SET.LOOP2.STRIDE.OUTTOUB");
  if (isa<pto::SetLoop1StrideOutToUbOp>(op))
    return std::string("llvm.hivm.SET.LOOP1.STRIDE.OUTTOUB");
  if (isa<pto::SetLoopSizeOutToUbOp>(op))
    return std::string("llvm.hivm.SET.LOOP.SIZE.OUTTOUB");
  if (isa<pto::SetLoop2StrideUbToOutOp>(op))
    return std::string("llvm.hivm.SET.LOOP2.STRIDE.UBTOOUT");
  if (isa<pto::SetLoop1StrideUbToOutOp>(op))
    return std::string("llvm.hivm.SET.LOOP1.STRIDE.UBTOOUT");
  if (isa<pto::SetLoopSizeUbToOutOp>(op))
    return std::string("llvm.hivm.SET.LOOP.SIZE.UBTOOUT");
  if (isa<pto::CopyGmToUbufOp>(op)) {
    std::string elem = getCopyElementFragment(op->getOperand(0).getType());
    if (elem.empty())
      elem = "f32";
    return "llvm.hivm.MOV.OUT.TO.UB.ALIGN.V2." + elem + ".DV";
  }
  if (isa<pto::CopyUbufToGmOp>(op))
    return std::string("llvm.hivm.MOV.UB.TO.OUT.ALIGN.V2.DV");
  if (isa<pto::CopyUbufToUbufOp>(op))
    return std::string("llvm.hivm.MOV.UB.TO.UB.ALIGN.V2.DV");
  if (isa<pto::SetFlagOp>(op))
    return std::string("llvm.hivm.SET.FLAG.IMM");
  if (isa<pto::WaitFlagOp>(op))
    return std::string("llvm.hivm.WAIT.FLAG.IMM");
  if (isa<pto::BarrierOp>(op))
    return std::string("llvm.hivm.BARRIER");
  if (isa<pto::GetBufOp>(op))
    return std::string("llvm.hivm.GET.BUF");
  if (isa<pto::RlsBufOp>(op))
    return std::string("llvm.hivm.RLS.BUF");
  if (isa<pto::PltB8Op>(op))
    return std::string("llvm.hivm.plt.b8.v300");
  if (isa<pto::PltB16Op>(op))
    return std::string("llvm.hivm.plt.b16.v300");
  if (isa<pto::PltB32Op>(op))
    return std::string("llvm.hivm.plt.b32.v300");
  if (isa<pto::PldsOp>(op))
    return std::string("llvm.hivm.plds.b8");
  if (isa<pto::PldOp>(op))
    return std::string("llvm.hivm.pld.b8");
  if (isa<pto::PldiOp>(op))
    return std::string("llvm.hivm.pldi.b8");
  if (isa<pto::VldasOp>(op))
    return std::string("llvm.hivm.vldas");
  if (auto vldus = dyn_cast<pto::VldusOp>(op)) {
    std::string vec = getElementTypeFragment(
        getElementTypeFromVectorLike(vldus.getResult().getType()));
    auto lanes = getElementCountFromVectorLike(vldus.getResult().getType());
    if (vec.empty() || !lanes)
      return failure();
    return "llvm.hivm.vldus.v" + std::to_string(*lanes) + vec;
  }
  if (auto vlds = dyn_cast<pto::VldsOp>(op)) {
    std::string vec = getElementTypeFragment(getElementTypeFromVectorLike(vlds.getResult().getType()));
    auto lanes = getElementCountFromVectorLike(vlds.getResult().getType());
    if (vec.empty() || !lanes)
      return failure();
    std::string name = "llvm.hivm.vldsx1";
    name += ".v" + std::to_string(*lanes) + vec;
    return name;
  }
  if (auto vldsPost = dyn_cast<pto::VldsPostOp>(op)) {
    std::string vec =
        getElementTypeFragment(getElementTypeFromVectorLike(vldsPost.getResult().getType()));
    auto lanes = getElementCountFromVectorLike(vldsPost.getResult().getType());
    if (vec.empty() || !lanes)
      return failure();
    return "llvm.hivm.vldsx1.post.v" + std::to_string(*lanes) + vec;
  }
  if (auto vldsPost = dyn_cast<pto::VldsPostOp>(op)) {
    std::string vec =
        getElementTypeFragment(getElementTypeFromVectorLike(vldsPost.getResult().getType()));
    auto lanes = getElementCountFromVectorLike(vldsPost.getResult().getType());
    if (vec.empty() || !lanes)
      return failure();
    return "llvm.hivm.vldsx1.post.v" + std::to_string(*lanes) + vec;
  }
  if (auto vldx2 = dyn_cast<pto::Vldx2Op>(op))
    return buildTypedVectorCallee("vldx2", vldx2.getLow().getType(), "");
  if (auto gather = dyn_cast<pto::Vgather2Op>(op))
    return buildTypedVectorCallee("vgather2", gather.getResult().getType(), "");
  if (auto gather = dyn_cast<pto::VgatherbOp>(op))
    return buildTypedVectorCallee("vgatherb", gather.getResult().getType(), "");
  if (auto gather = dyn_cast<pto::Vgather2BcOp>(op))
    return buildTypedVectorCallee("vgather2_bc", gather.getResult().getType(), "");
  if (auto load = dyn_cast<pto::VsldOp>(op))
    return buildTypedVectorCallee("vsld", load.getResult().getType(), "");
  if (auto load = dyn_cast<pto::VsldbOp>(op))
    return buildTypedVectorCallee("vsldb", load.getResult().getType(), "");
  if (auto load = dyn_cast<pto::UvldOp>(op))
    return buildTypedVectorCallee("uvld", load.getResult().getType(), "");
  if (isa<pto::VabsOp>(op))
    return std::string("llvm.hivm.vabs.v64f32.x");
  if (auto vexp = dyn_cast<pto::VexpOp>(op)) {
    std::string vec =
        getElementTypeFragment(getElementTypeFromVectorLike(vexp.getResult().getType()));
    auto lanes = getElementCountFromVectorLike(vexp.getResult().getType());
    if (vec.empty() || !lanes)
      return failure();
    return "llvm.hivm.vexp.v" + std::to_string(*lanes) + vec + ".x";
  }
  if (auto unary = dyn_cast<pto::VlnOp>(op))
    return buildTypedVectorCallee("vln", unary.getResult().getType());
  if (auto unary = dyn_cast<pto::VsqrtOp>(op))
    return buildTypedVectorCallee("vsqrt", unary.getResult().getType());
  if (auto unary = dyn_cast<pto::VrecOp>(op))
    return buildTypedVectorCallee("vrec", unary.getResult().getType());
  if (auto unary = dyn_cast<pto::VreluOp>(op))
    return buildTypedVectorCallee("vrelu", unary.getResult().getType());
  if (auto unary = dyn_cast<pto::VnotOp>(op))
    return buildTypedVectorCallee("vnot", unary.getResult().getType());
  if (auto unary = dyn_cast<pto::VbcntOp>(op))
    return buildTypedVectorCallee("vbcnt", unary.getResult().getType());
  if (auto unary = dyn_cast<pto::VclsOp>(op))
    return buildTypedVectorCallee("vcls", unary.getResult().getType());
  if (auto vdup = dyn_cast<pto::VdupOp>(op)) {
    Type inputType = vdup.getInput().getType();
    std::string vec =
        getElementTypeFragment(getElementTypeFromVectorLike(vdup.getResult().getType()));
    auto lanes = getElementCountFromVectorLike(vdup.getResult().getType());
    if (vec.empty() || !lanes)
      return failure();
    if (isa<VectorType, pto::VRegType>(inputType))
      return "llvm.hivm.vdup.v" + std::to_string(*lanes) + vec + ".z";
    return "llvm.hivm.vdups.v" + std::to_string(*lanes) + vec + ".z";
  }
  if (auto vbr = dyn_cast<pto::VbrOp>(op)) {
    std::string scalar = getVbrScalarFragment(vbr.getValue().getType());
    if (scalar.empty())
      return failure();
    return "llvm.hivm.vbr." + scalar + ".v300";
  }
  if (auto binary = dyn_cast<pto::VaddOp>(op)) {
    std::string vec =
        getElementTypeFragment(getElementTypeFromVectorLike(binary.getResult().getType()));
    auto lanes = getElementCountFromVectorLike(binary.getResult().getType());
    if (vec.empty() || !lanes)
      return failure();
    return "llvm.hivm.vadd.v" + std::to_string(*lanes) + vec + ".x";
  }
  if (auto binary = dyn_cast<pto::VsubOp>(op)) {
    std::string vec =
        getElementTypeFragment(getElementTypeFromVectorLike(binary.getResult().getType()));
    auto lanes = getElementCountFromVectorLike(binary.getResult().getType());
    if (vec.empty() || !lanes)
      return failure();
    return "llvm.hivm.vsub.v" + std::to_string(*lanes) + vec + ".x";
  }
  if (auto binary = dyn_cast<pto::VmulOp>(op)) {
    std::string vec =
        getElementTypeFragment(getElementTypeFromVectorLike(binary.getResult().getType()));
    auto lanes = getElementCountFromVectorLike(binary.getResult().getType());
    if (vec.empty() || !lanes)
      return failure();
    return "llvm.hivm.vmul.v" + std::to_string(*lanes) + vec + ".x";
  }
  if (auto binary = dyn_cast<pto::VmulsOp>(op)) {
    std::string vec =
        getElementTypeFragment(getElementTypeFromVectorLike(binary.getResult().getType()));
    auto lanes = getElementCountFromVectorLike(binary.getResult().getType());
    if (vec.empty() || !lanes)
      return failure();
    return "llvm.hivm.vmuls.v" + std::to_string(*lanes) + vec + ".x";
  }
  if (auto binary = dyn_cast<pto::VaddsOp>(op)) {
    std::string vec =
        getElementTypeFragment(getElementTypeFromVectorLike(binary.getResult().getType()));
    auto lanes = getElementCountFromVectorLike(binary.getResult().getType());
    if (vec.empty() || !lanes)
      return failure();
    return "llvm.hivm.vadds.v" + std::to_string(*lanes) + vec + ".x";
  }
  if (auto binary = dyn_cast<pto::VmaxsOp>(op)) {
    std::string vec =
        getElementTypeFragment(getElementTypeFromVectorLike(binary.getResult().getType()));
    auto lanes = getElementCountFromVectorLike(binary.getResult().getType());
    if (vec.empty() || !lanes)
      return failure();
    return "llvm.hivm.vmaxs.v" + std::to_string(*lanes) + vec + ".x";
  }
  if (auto binary = dyn_cast<pto::VminsOp>(op)) {
    std::string vec =
        getElementTypeFragment(getElementTypeFromVectorLike(binary.getResult().getType()));
    auto lanes = getElementCountFromVectorLike(binary.getResult().getType());
    if (vec.empty() || !lanes)
      return failure();
    return "llvm.hivm.vmins.v" + std::to_string(*lanes) + vec + ".x";
  }
  if (auto binary = dyn_cast<pto::VlreluOp>(op)) {
    std::string vec =
        getElementTypeFragment(getElementTypeFromVectorLike(binary.getResult().getType()));
    auto lanes = getElementCountFromVectorLike(binary.getResult().getType());
    if (vec.empty() || !lanes)
      return failure();
    return "llvm.hivm.vlrelu.v" + std::to_string(*lanes) + vec + ".x";
  }
  if (auto binary = dyn_cast<pto::VshlsOp>(op))
    return buildTypedVectorCallee("vshls", binary.getResult().getType());
  if (auto binary = dyn_cast<pto::VshrsOp>(op))
    return buildTypedVectorCallee("vshrs", binary.getResult().getType());
  if (auto binary = dyn_cast<pto::VaddcOp>(op))
    return buildTypedVectorCallee("vaddc", binary.getResult().getType());
  if (auto binary = dyn_cast<pto::VsubcOp>(op))
    return buildTypedVectorCallee("vsubc", binary.getResult().getType());
  if (auto binary = dyn_cast<pto::VaddcsOp>(op))
    return buildTypedVectorCallee("vaddcs", binary.getResult().getType());
  if (auto binary = dyn_cast<pto::VsubcsOp>(op))
    return buildTypedVectorCallee("vsubcs", binary.getResult().getType());
  if (auto binary = dyn_cast<pto::VselOp>(op))
    return buildTypedVectorCallee("vsel", binary.getResult().getType());
  if (auto binary = dyn_cast<pto::VselrOp>(op))
    return buildTypedVectorCallee("vselr", binary.getResult().getType(), "");
  if (auto binary = dyn_cast<pto::Vselrv2Op>(op))
    return buildTypedVectorCallee("vselrv2", binary.getResult().getType(), "");
  if (auto binary = dyn_cast<pto::VdivOp>(op)) {
    std::string vec =
        getElementTypeFragment(getElementTypeFromVectorLike(binary.getResult().getType()));
    auto lanes = getElementCountFromVectorLike(binary.getResult().getType());
    if (vec.empty() || !lanes)
      return failure();
    return "llvm.hivm.vdiv.v" + std::to_string(*lanes) + vec + ".x";
  }
  if (auto binary = dyn_cast<pto::VmaxOp>(op)) {
    std::string vec =
        getElementTypeFragment(getElementTypeFromVectorLike(binary.getResult().getType()));
    auto lanes = getElementCountFromVectorLike(binary.getResult().getType());
    if (vec.empty() || !lanes)
      return failure();
    return "llvm.hivm.vmax.v" + std::to_string(*lanes) + vec + ".x";
  }
  if (auto binary = dyn_cast<pto::VminOp>(op)) {
    std::string vec =
        getElementTypeFragment(getElementTypeFromVectorLike(binary.getResult().getType()));
    auto lanes = getElementCountFromVectorLike(binary.getResult().getType());
    if (vec.empty() || !lanes)
      return failure();
    return "llvm.hivm.vmin.v" + std::to_string(*lanes) + vec + ".x";
  }
  if (auto binary = dyn_cast<pto::VandOp>(op)) {
    std::string vec =
        getElementTypeFragment(getElementTypeFromVectorLike(binary.getResult().getType()));
    auto lanes = getElementCountFromVectorLike(binary.getResult().getType());
    if (vec.empty() || !lanes)
      return failure();
    return "llvm.hivm.vand.v" + std::to_string(*lanes) + vec + ".x";
  }
  if (auto binary = dyn_cast<pto::VorOp>(op)) {
    std::string vec =
        getElementTypeFragment(getElementTypeFromVectorLike(binary.getResult().getType()));
    auto lanes = getElementCountFromVectorLike(binary.getResult().getType());
    if (vec.empty() || !lanes)
      return failure();
    return "llvm.hivm.vor.v" + std::to_string(*lanes) + vec + ".x";
  }
  if (auto binary = dyn_cast<pto::VxorOp>(op)) {
    std::string vec =
        getElementTypeFragment(getElementTypeFromVectorLike(binary.getResult().getType()));
    auto lanes = getElementCountFromVectorLike(binary.getResult().getType());
    if (vec.empty() || !lanes)
      return failure();
    return "llvm.hivm.vxor.v" + std::to_string(*lanes) + vec + ".x";
  }
  if (auto binary = dyn_cast<pto::VshlOp>(op)) {
    std::string vec =
        getElementTypeFragment(getElementTypeFromVectorLike(binary.getResult().getType()));
    auto lanes = getElementCountFromVectorLike(binary.getResult().getType());
    if (vec.empty() || !lanes)
      return failure();
    return "llvm.hivm.vshl.v" + std::to_string(*lanes) + vec + ".x";
  }
  if (auto binary = dyn_cast<pto::VshrOp>(op)) {
    std::string vec =
        getElementTypeFragment(getElementTypeFromVectorLike(binary.getResult().getType()));
    auto lanes = getElementCountFromVectorLike(binary.getResult().getType());
    if (vec.empty() || !lanes)
      return failure();
    return "llvm.hivm.vshr.v" + std::to_string(*lanes) + vec + ".x";
  }
  if (auto unary = dyn_cast<pto::VcaddOp>(op)) {
    std::string vec =
        getElementTypeFragment(getElementTypeFromVectorLike(unary.getResult().getType()));
    auto lanes = getElementCountFromVectorLike(unary.getResult().getType());
    if (vec.empty() || !lanes)
      return failure();
    return "llvm.hivm.vcadd.v" + std::to_string(*lanes) + vec + ".x";
  }
  if (auto unary = dyn_cast<pto::VcmaxOp>(op)) {
    std::string vec =
        getElementTypeFragment(getElementTypeFromVectorLike(unary.getResult().getType()));
    auto lanes = getElementCountFromVectorLike(unary.getResult().getType());
    if (vec.empty() || !lanes)
      return failure();
    return "llvm.hivm.vcmax.v" + std::to_string(*lanes) + vec + ".x";
  }
  if (auto unary = dyn_cast<pto::VcminOp>(op)) {
    std::string vec =
        getElementTypeFragment(getElementTypeFromVectorLike(unary.getResult().getType()));
    auto lanes = getElementCountFromVectorLike(unary.getResult().getType());
    if (vec.empty() || !lanes)
      return failure();
    return "llvm.hivm.vcmin.v" + std::to_string(*lanes) + vec + ".x";
  }
  if (auto vtrc = dyn_cast<pto::VtrcOp>(op)) {
    std::string vec =
        getElementTypeFragment(getElementTypeFromVectorLike(vtrc.getResult().getType()));
    auto lanes = getElementCountFromVectorLike(vtrc.getResult().getType());
    if (vec.empty() || !lanes)
      return failure();
    return "llvm.hivm.vtrc." + vec + ".x";
  }
  if (auto vcvt = dyn_cast<pto::VcvtOp>(op)) {
    Type inputElemType = getElementTypeFromVectorLike(vcvt.getInput().getType());
    Type resultElemType = getElementTypeFromVectorLike(vcvt.getResult().getType());
    if (!inputElemType || !resultElemType)
      return failure();
    if (inputElemType.isF32() && resultElemType.isBF16())
      return std::string("llvm.hivm.vcvtff.f322bf16.x");
    if (inputElemType.isBF16() && resultElemType.isF32())
      return std::string("llvm.hivm.vcvtff.bf162f32.x");
    return failure();
  }
  if (auto vsts = dyn_cast<pto::VstsOp>(op)) {
    std::string vec = getElementTypeFragment(getElementTypeFromVectorLike(vsts.getValue().getType()));
    auto lanes = getElementCountFromVectorLike(vsts.getValue().getType());
    if (vec.empty() || !lanes)
      return failure();
    std::string name = "llvm.hivm.vstsx1";
    name += ".v" + std::to_string(*lanes) + vec;
    return name;
  }
  if (auto vstsPost = dyn_cast<pto::VstsPostOp>(op)) {
    std::string vec = getElementTypeFragment(
        getElementTypeFromVectorLike(vstsPost.getValue().getType()));
    auto lanes = getElementCountFromVectorLike(vstsPost.getValue().getType());
    if (vec.empty() || !lanes)
      return failure();
    return "llvm.hivm.vstsx1.post.v" + std::to_string(*lanes) + vec;
  }
  if (auto vstsPost = dyn_cast<pto::VstsPostOp>(op)) {
    std::string vec =
        getElementTypeFragment(getElementTypeFromVectorLike(vstsPost.getValue().getType()));
    auto lanes = getElementCountFromVectorLike(vstsPost.getValue().getType());
    if (vec.empty() || !lanes)
      return failure();
    return "llvm.hivm.vstsx1.post.v" + std::to_string(*lanes) + vec;
  }
  if (auto vcmp = dyn_cast<pto::VcmpOp>(op)) {
    std::string elem = getElementTypeFragment(getElementTypeFromVectorLike(vcmp.getSrc0().getType()));
    if (elem.empty())
      return failure();
    return "llvm.hivm.vcmp." + vcmp.getCmpMode().str() + "." + elem + ".z";
  }
  if (auto vcmps = dyn_cast<pto::VcmpsOp>(op)) {
    std::string elem = getElementTypeFragment(getElementTypeFromVectorLike(vcmps.getSrc().getType()));
    if (elem.empty())
      return failure();
    return "llvm.hivm.vcmps." + vcmps.getCmpMode().str() + "." + elem + ".z";
  }
  if (isa<pto::PnotOp>(op))
    return std::string("llvm.hivm.pnot");
  if (isa<pto::PselOp>(op))
    return std::string("llvm.hivm.psel");
  if (isa<pto::PpackOp>(op))
    return std::string("llvm.hivm.ppack");
  if (isa<pto::PunpackOp>(op))
    return std::string("llvm.hivm.punpack");
  if (isa<pto::PdintlvB8Op>(op))
    return std::string("llvm.hivm.pdintlv.b8");
  if (isa<pto::PintlvB16Op>(op))
    return std::string("llvm.hivm.pintlv.b16");
  if (auto opI = dyn_cast<pto::VintlvOp>(op))
    return buildTypedVectorCallee("vintlv", opI.getLow().getType(), "");
  if (auto opI = dyn_cast<pto::VdintlvOp>(op))
    return buildTypedVectorCallee("vdintlv", opI.getLow().getType(), "");
  if (auto opI = dyn_cast<pto::Vintlvv2Op>(op))
    return buildTypedVectorCallee("vintlvv2", opI.getResult().getType(), "");
  if (auto opI = dyn_cast<pto::Vdintlvv2Op>(op))
    return buildTypedVectorCallee("vdintlvv2", opI.getResult().getType(), "");
  if (auto vci = dyn_cast<pto::VciOp>(op))
    return buildTypedVectorCallee("vci", vci.getResult().getType(), "");
  if (isa<pto::VbitsortOp>(op))
    return std::string("llvm.hivm.vbitsort");
  if (isa<pto::Vmrgsort4Op>(op))
    return std::string("llvm.hivm.vmrgsort4");
  if (auto opI = dyn_cast<pto::VmullOp>(op))
    return buildTypedVectorCallee("vmull", opI.getLow().getType(), "");
  if (auto opI = dyn_cast<pto::VmulaOp>(op))
    return buildTypedVectorCallee("vmula", opI.getResult().getType(), "");
  if (auto store = dyn_cast<pto::VscatterOp>(op))
    return buildTypedVectorCallee("vscatter", store.getValue().getType(), "");
  if (isa<pto::PstsOp>(op))
    return std::string("llvm.hivm.psts.b8");
  if (isa<pto::PstOp>(op))
    return std::string("llvm.hivm.pst.b8");
  if (isa<pto::PstiOp>(op))
    return std::string("llvm.hivm.psti.b8");
  if (auto store = dyn_cast<pto::VsstOp>(op))
    return buildTypedVectorCallee("vsst", store.getValue().getType(), "");
  if (auto store = dyn_cast<pto::Vstx2Op>(op))
    return buildTypedVectorCallee("vstx2", store.getLow().getType(), "");
  if (auto store = dyn_cast<pto::VsstbOp>(op))
    return buildTypedVectorCallee("vsstb", store.getValue().getType(), "");
  if (isa<pto::VstaOp>(op))
    return std::string("llvm.hivm.vsta");
  if (isa<pto::VstasOp>(op))
    return std::string("llvm.hivm.vstas");
  if (isa<pto::VstarOp>(op))
    return std::string("llvm.hivm.vstar");
  if (isa<pto::PstuOp>(op))
    return std::string("llvm.hivm.pstu.b16");
  if (auto store = dyn_cast<pto::VstuOp>(op))
    return buildTypedVectorCallee("vstu", store.getValue().getType(), "");
  if (auto store = dyn_cast<pto::VstusOp>(op))
    return buildTypedVectorCallee("vstus", store.getValue().getType(), "");
  if (auto store = dyn_cast<pto::VsturOp>(op))
    return buildTypedVectorCallee("vstur", store.getValue().getType(), "");
  return failure();
}

static LogicalResult
guardNoMemRefIntrinsicArgs(Operation *op, StringRef calleeName,
                           ValueRange callArgs, llvm::raw_ostream &diagOS) {
  if (calleeName != "llvm.hivm.vldsx1" && calleeName != "llvm.hivm.vstsx1")
    return success();

  for (auto [idx, arg] : llvm::enumerate(callArgs)) {
    Type argType = arg.getType();
    if (!isa<MemRefType, UnrankedMemRefType>(argType))
      continue;
    diagOS << "PTO Micro Instruction Set LLVM emission failed: intrinsic ABI guard rejected memref "
              "argument #"
           << idx << " for " << calleeName << " from "
           << op->getName().getStringRef() << " (" << argType << ")\n";
    return failure();
  }
  return success();
}

static LogicalResult rewriteVPTOOp(Operation *op, ModuleOp module,
                                   llvm::raw_ostream &diagOS) {
  IRRewriter builder(op->getContext());
  builder.setInsertionPoint(op);
  Location loc = op->getLoc();

  if (auto pset = dyn_cast<pto::PsetB32Op>(op)) {
    auto mask = buildPsetB32Mask(builder, loc, module, pset, diagOS);
    if (failed(mask))
      return failure();
    builder.replaceOp(op, *mask);
    return success();
  }

  if (auto pset = dyn_cast<pto::PsetB8Op>(op)) {
    auto mask =
        buildPredicateMaskFromPattern(builder, module, loc, pset.getPattern(), 8, diagOS);
    if (failed(mask))
      return failure();
    builder.replaceOp(op, *mask);
    return success();
  }

  if (auto pset = dyn_cast<pto::PsetB16Op>(op)) {
    auto mask = buildPsetB16Mask(builder, loc, module, pset, diagOS);
    if (failed(mask))
      return failure();
    builder.replaceOp(op, *mask);
    return success();
  }

  if (auto pset = dyn_cast<pto::PgeB8Op>(op)) {
    auto mask =
        buildPredicateMaskFromPattern(builder, module, loc, pset.getPattern(), 8, diagOS);
    if (failed(mask))
      return failure();
    builder.replaceOp(op, *mask);
    return success();
  }

  if (auto pset = dyn_cast<pto::PgeB16Op>(op)) {
    auto mask =
        buildPredicateMaskFromPattern(builder, module, loc, pset.getPattern(), 16, diagOS);
    if (failed(mask))
      return failure();
    builder.replaceOp(op, *mask);
    return success();
  }

  if (auto pset = dyn_cast<pto::PgeB32Op>(op)) {
    auto mask =
        buildPredicateMaskFromPattern(builder, module, loc, pset.getPattern(), 32, diagOS);
    if (failed(mask))
      return failure();
    builder.replaceOp(op, *mask);
    return success();
  }

  if (auto vbr = dyn_cast<pto::VbrOp>(op)) {
    auto calleeName = getConfirmedCallee(op);
    if (failed(calleeName)) {
      diagOS << "PTO Micro Instruction Set LLVM emission failed: unsupported op "
             << op->getName().getStringRef() << "\n";
      return failure();
    }

    Type resultType = convertVPTOType(vbr.getResult().getType(), builder);
    Type scalarType = vbr.getValue().getType();
    if (!resultType || !scalarType) {
      diagOS << "PTO Micro Instruction Set LLVM emission failed: could not materialize vbr types\n";
      return failure();
    }

    auto funcType = builder.getFunctionType({scalarType}, {resultType});
    auto callee = getOrCreateExternalFunc(module, *calleeName, funcType);
    auto call =
        builder.create<func::CallOp>(loc, callee, ValueRange{vbr.getValue()});
    builder.replaceOp(op, call.getResults());
    return success();
  }

  auto calleeName = getConfirmedCallee(op);
  if (failed(calleeName)) {
    diagOS << "PTO Micro Instruction Set LLVM emission failed: unsupported op "
           << op->getName().getStringRef() << "\n";
    return failure();
  }

  SmallVector<Type> resultTypes;
  for (Type type : op->getResultTypes())
    resultTypes.push_back(convertVPTOType(type, builder));

  SmallVector<Value> callArgs;

  if (isa<pto::SetLoop2StrideOutToUbOp, pto::SetLoop1StrideOutToUbOp,
          pto::SetLoop2StrideUbToOutOp, pto::SetLoop1StrideUbToOutOp>(op)) {
    auto packed = packLoopPair(op, op->getOperand(0), op->getOperand(1));
    if (failed(packed))
      return failure();
    callArgs.push_back(*packed);
  } else if (isa<pto::SetLoopSizeOutToUbOp, pto::SetLoopSizeUbToOutOp>(op)) {
    auto packed = packLoopSize(op, op->getOperand(0), op->getOperand(1));
    if (failed(packed))
      return failure();
    callArgs.push_back(*packed);
  } else if (auto copy = dyn_cast<pto::CopyGmToUbufOp>(op)) {
    auto config0 = packCopyGmToUbConfig0(op, copy, op->getOperands());
    auto config1 = packCopyGmToUbConfig1(op, op->getOperands());
    if (failed(config0) || failed(config1))
      return failure();
    callArgs.push_back(op->getOperand(1));
    callArgs.push_back(op->getOperand(0));
    callArgs.push_back(*config0);
    callArgs.push_back(*config1);
  } else if (isa<pto::CopyUbufToGmOp>(op)) {
    auto config0 = packCopyUbToGmConfig0(op, op->getOperands());
    auto config1 = packCopyUbToGmConfig1(op, op->getOperands());
    if (failed(config0) || failed(config1))
      return failure();
    callArgs.push_back(op->getOperand(1));
    callArgs.push_back(op->getOperand(0));
    callArgs.push_back(*config0);
    callArgs.push_back(*config1);
  } else if (isa<pto::CopyUbufToUbufOp>(op)) {
    auto config0 = packCopyUbToUbConfig0(op, op->getOperands());
    auto config1 = packCopyUbToUbConfig1(op, op->getOperands());
    if (failed(config0) || failed(config1))
      return failure();
    callArgs.push_back(op->getOperand(1));
    callArgs.push_back(op->getOperand(0));
    callArgs.push_back(*config0);
    callArgs.push_back(*config1);
  } else if (auto setFlag = dyn_cast<pto::SetFlagOp>(op)) {
    auto src = parsePipeImmediate(stringifyPIPE(setFlag.getSrcPipe().getPipe()));
    auto dst = parsePipeImmediate(stringifyPIPE(setFlag.getDstPipe().getPipe()));
    auto event = parseEventImmediate(stringifyEVENT(setFlag.getEventId().getEvent()));
    if (!src || !dst || !event)
      return failure();
    callArgs.push_back(getI64Constant(builder, loc, *src));
    callArgs.push_back(getI64Constant(builder, loc, *dst));
    callArgs.push_back(getI64Constant(builder, loc, *event));
  } else if (auto waitFlag = dyn_cast<pto::WaitFlagOp>(op)) {
    auto src =
        parsePipeImmediate(stringifyPIPE(waitFlag.getSrcPipe().getPipe()));
    auto dst =
        parsePipeImmediate(stringifyPIPE(waitFlag.getDstPipe().getPipe()));
    auto event =
        parseEventImmediate(stringifyEVENT(waitFlag.getEventId().getEvent()));
    if (!src || !dst || !event)
      return failure();
    callArgs.push_back(getI64Constant(builder, loc, *src));
    callArgs.push_back(getI64Constant(builder, loc, *dst));
    callArgs.push_back(getI64Constant(builder, loc, *event));
  } else if (auto barrier = dyn_cast<pto::BarrierOp>(op)) {
    auto pipe = parsePipeImmediate(stringifyPIPE(barrier.getPipe().getPipe()));
    if (!pipe)
      return failure();
    callArgs.push_back(getI64Constant(builder, loc, *pipe));
  } else if (auto getBuf = dyn_cast<pto::GetBufOp>(op)) {
    auto opType = parseSyncOpTypeLikeAttr(getBuf.getOpTypeAttr());
    if (failed(opType))
      return failure();
    auto pipe = mapSyncOpTypeToPipe(*opType);
    if (!isConcreteSyncPipe(pipe))
      return failure();
    auto pipeImm = parsePipeImmediate(stringifyPIPE(pipe));
    if (!pipeImm)
      return failure();
    callArgs.push_back(getI64Constant(builder, loc, *pipeImm));
    callArgs.push_back(getI64Constant(builder, loc, getBuf.getBufId()));
    callArgs.push_back(getI64Constant(builder, loc, getBuf.getMode()));
  } else if (auto rlsBuf = dyn_cast<pto::RlsBufOp>(op)) {
    auto opType = parseSyncOpTypeLikeAttr(rlsBuf.getOpTypeAttr());
    if (failed(opType))
      return failure();
    auto pipe = mapSyncOpTypeToPipe(*opType);
    if (!isConcreteSyncPipe(pipe))
      return failure();
    auto pipeImm = parsePipeImmediate(stringifyPIPE(pipe));
    if (!pipeImm)
      return failure();
    callArgs.push_back(getI64Constant(builder, loc, *pipeImm));
    callArgs.push_back(getI64Constant(builder, loc, rlsBuf.getBufId()));
    callArgs.push_back(getI64Constant(builder, loc, rlsBuf.getMode()));
  } else if (isa<pto::PltB8Op, pto::PltB16Op, pto::PltB32Op>(op)) {
    Value laneCount = castIntegerLikeTo(op, op->getOperand(0), builder.getI32Type());
    if (!laneCount)
      return failure();
    callArgs.push_back(laneCount);
  } else if (auto plds = dyn_cast<pto::PldsOp>(op)) {
    auto offsetBytes =
        convertBufferOffsetToBytes(op, plds.getOffset(), plds.getSource().getType());
    auto basePtr = requirePointerABIAddress(op, plds.getSource(), diagOS);
    auto dist = parsePredicateLoadDistImmediate(plds.getDist().value_or("NORM"));
    if (failed(offsetBytes) || failed(basePtr) || !dist)
      return failure();
    callArgs.push_back(*basePtr);
    callArgs.push_back(*offsetBytes);
    callArgs.push_back(getI32Constant(builder, loc, *dist));
  } else if (auto pld = dyn_cast<pto::PldOp>(op)) {
    auto offsetBytes =
        convertBufferOffsetToBytes(op, pld.getOffset(), pld.getSource().getType());
    auto basePtr = requirePointerABIAddress(op, pld.getSource(), diagOS);
    auto dist = parsePredicateLoadDistImmediate(pld.getDist());
    if (failed(offsetBytes) || failed(basePtr) || !dist)
      return failure();
    callArgs.push_back(*basePtr);
    callArgs.push_back(*offsetBytes);
    callArgs.push_back(getI32Constant(builder, loc, *dist));
  } else if (auto pldi = dyn_cast<pto::PldiOp>(op)) {
    auto basePtr = requirePointerABIAddress(op, pldi.getSource(), diagOS);
    Value offset = castIntegerLikeTo(op, pldi.getOffset(), builder.getI32Type());
    auto dist = parsePredicateLoadDistImmediate(pldi.getDist());
    if (failed(basePtr) || !offset || !dist)
      return failure();
    callArgs.push_back(*basePtr);
    callArgs.push_back(offset);
    callArgs.push_back(getI32Constant(builder, loc, *dist));
  } else if (auto vldas = dyn_cast<pto::VldasOp>(op)) {
    callArgs.push_back(vldas.getSource());
  } else if (auto vldus = dyn_cast<pto::VldusOp>(op)) {
    callArgs.push_back(vldus.getSource());
    callArgs.push_back(vldus.getAlign());
  } else if (auto vlds = dyn_cast<pto::VldsOp>(op)) {
    Type elementType = getElementTypeFromVectorLike(vlds.getResult().getType());
    auto offsetBytes = convertElementOffsetToBytes(
        op, op->getOperand(1), elementType);
    auto basePtr = requirePointerABIAddress(op, op->getOperand(0), diagOS);
    auto dist = parseLoadDistImmediate(vlds.getDist().value_or("NORM"));
    if (!elementType || failed(offsetBytes) || failed(basePtr) || !dist) {
      if (elementType && succeeded(basePtr) && !dist)
        diagOS << "PTO Micro Instruction Set LLVM emission failed: unsupported vlds dist immediate\n";
      return failure();
    }
    callArgs.push_back(*basePtr);
    callArgs.push_back(*offsetBytes);
    callArgs.push_back(getI32Constant(builder, loc, *dist));
    callArgs.push_back(getI32Constant(builder, loc, 0));
  } else if (auto vldsPost = dyn_cast<pto::VldsPostOp>(op)) {
    Type elementType = getElementTypeFromVectorLike(vldsPost.getResult().getType());
    auto offsetBytes = convertElementOffsetToBytes(
        op, vldsPost.getOffset(), elementType);
    auto dist = parseLoadDistImmediate(vldsPost.getDist().value_or("NORM"));
    if (!elementType || failed(offsetBytes) || !dist)
      return failure();
    callArgs.push_back(vldsPost.getSource());
    callArgs.push_back(*offsetBytes);
    callArgs.push_back(getI32Constant(builder, loc, *dist));
    callArgs.push_back(getI32Constant(builder, loc, 1));
  } else if (auto vldx2 = dyn_cast<pto::Vldx2Op>(op)) {
    auto offsetBytes =
        convertBufferOffsetToBytes(op, vldx2.getOffset(), vldx2.getSource().getType());
    auto basePtr = requirePointerABIAddress(op, vldx2.getSource(), diagOS);
    auto dist = parseVldx2DistImmediate(vldx2.getDist());
    if (failed(offsetBytes) || failed(basePtr) || !dist)
      return failure();
    callArgs.push_back(*basePtr);
    callArgs.push_back(*offsetBytes);
    callArgs.push_back(getI32Constant(builder, loc, *dist));
  } else if (auto gather = dyn_cast<pto::Vgather2Op>(op)) {
    auto basePtr = requirePointerABIAddress(op, gather.getSource(), diagOS);
    Value activeLanes =
        castIntegerLikeTo(op, gather.getActiveLanes(), builder.getI32Type());
    if (failed(basePtr) || !activeLanes)
      return failure();
    callArgs.push_back(*basePtr);
    callArgs.push_back(gather.getOffsets());
    callArgs.push_back(activeLanes);
  } else if (auto gather = dyn_cast<pto::VgatherbOp>(op)) {
    auto basePtr = requirePointerABIAddress(op, gather.getSource(), diagOS);
    Value activeLanes =
        castIntegerLikeTo(op, gather.getActiveLanes(), builder.getI32Type());
    if (failed(basePtr) || !activeLanes)
      return failure();
    callArgs.push_back(*basePtr);
    callArgs.push_back(gather.getOffsets());
    callArgs.push_back(activeLanes);
  } else if (auto gather = dyn_cast<pto::Vgather2BcOp>(op)) {
    auto basePtr = requirePointerABIAddress(op, gather.getSource(), diagOS);
    if (failed(basePtr))
      return failure();
    callArgs.push_back(*basePtr);
    callArgs.push_back(gather.getOffsets());
    callArgs.push_back(gather.getMask());
  } else if (auto load = dyn_cast<pto::VsldOp>(op)) {
    auto offsetBytes =
        convertBufferOffsetToBytes(op, load.getOffset(), load.getSource().getType());
    auto basePtr = requirePointerABIAddress(op, load.getSource(), diagOS);
    auto stride = parseStrideImmediate(load.getStride());
    if (failed(offsetBytes) || failed(basePtr) || !stride)
      return failure();
    callArgs.push_back(*basePtr);
    callArgs.push_back(*offsetBytes);
    callArgs.push_back(getI32Constant(builder, loc, *stride));
  } else if (auto load = dyn_cast<pto::VsldbOp>(op)) {
    auto basePtr = requirePointerABIAddress(op, load.getSource(), diagOS);
    Value offset = castIntegerLikeTo(op, load.getOffset(), builder.getI32Type());
    if (failed(basePtr) || !offset)
      return failure();
    callArgs.push_back(*basePtr);
    callArgs.push_back(offset);
    callArgs.push_back(load.getMask());
    callArgs.push_back(getI32Constant(builder, loc, 0));
  } else if (auto load = dyn_cast<pto::UvldOp>(op)) {
    auto offsetBytes =
        convertBufferOffsetToBytes(op, load.getOffset(), load.getSource().getType());
    auto basePtr = requirePointerABIAddress(op, load.getSource(), diagOS);
    if (failed(offsetBytes) || failed(basePtr))
      return failure();
    callArgs.push_back(*basePtr);
    callArgs.push_back(*offsetBytes);
  } else if (auto vabs = dyn_cast<pto::VabsOp>(op)) {
    Value input = op->getOperand(0);
    Value mask = op->getOperand(1);
    Type vecType = resultTypes.front();
    Type maskType = convertVPTOType(mask.getType(), builder);
    if (input.getType() != vecType || mask.getType() != maskType) {
      diagOS << "PTO Micro Instruction Set LLVM emission failed: unexpected vabs operand types\n";
      return failure();
    }
    callArgs.push_back(input);
    callArgs.push_back(mask);
  } else if (auto vexp = dyn_cast<pto::VexpOp>(op)) {
    Value input = vexp.getInput();
    Value mask = vexp.getMask();
    Type vecType = resultTypes.front();
    Type maskType = convertVPTOType(mask.getType(), builder);
    if (input.getType() != vecType || mask.getType() != maskType) {
      diagOS << "PTO Micro Instruction Set LLVM emission failed: unexpected vexp operand types\n";
      return failure();
    }
    callArgs.push_back(input);
    callArgs.push_back(mask);
  } else if (isa<pto::VlnOp, pto::VsqrtOp, pto::VrecOp, pto::VreluOp,
                 pto::VnotOp, pto::VbcntOp, pto::VclsOp>(op)) {
    callArgs.append(op->operand_begin(), op->operand_end());
  } else if (auto vdup = dyn_cast<pto::VdupOp>(op)) {
    Type scalarType = getElementTypeFromVectorLike(vdup.getResult().getType());
    bool vectorInput = isa<VectorType, pto::VRegType>(vdup.getInput().getType());
    if (!vectorInput && (!scalarType || vdup.getInput().getType() != scalarType)) {
      diagOS << "PTO Micro Instruction Set LLVM emission failed: unexpected vdup operand types\n";
      return failure();
    }
    if (vectorInput && vdup.getInput().getType() != resultTypes.front()) {
      diagOS << "PTO Micro Instruction Set LLVM emission failed: vector-input vdup requires matching result type\n";
      return failure();
    }
    auto mask = buildPltB32Mask(builder, module, loc, /*laneCount=*/64, diagOS);
    if (failed(mask))
      return failure();
    callArgs.push_back(vdup.getInput());
    callArgs.push_back(*mask);
    callArgs.push_back(getI32Constant(builder, loc, 1));
  } else if (isa<pto::VaddOp, pto::VsubOp, pto::VmulOp, pto::VdivOp, pto::VmaxOp,
                 pto::VminOp, pto::VandOp, pto::VorOp, pto::VxorOp, pto::VshlOp,
                 pto::VshrOp>(op)) {
    callArgs.append(op->operand_begin(), op->operand_end());
  } else if (isa<pto::VmulsOp, pto::VaddsOp, pto::VmaxsOp, pto::VminsOp,
                 pto::VlreluOp, pto::VshlsOp, pto::VshrsOp>(op)) {
    callArgs.push_back(op->getOperand(0));
    callArgs.push_back(op->getOperand(1));
    auto laneCount = getElementCountFromVectorLike(op->getResult(0).getType());
    if (!laneCount) {
      diagOS << "PTO Micro Instruction Set LLVM emission failed: could not determine lane count for "
             << op->getName().getStringRef() << "\n";
      return failure();
    }
    auto mask = buildPltB32Mask(builder, module, loc, *laneCount, diagOS);
    if (failed(mask))
      return failure();
    callArgs.push_back(*mask);
  } else if (isa<pto::VaddcOp, pto::VsubcOp, pto::VaddcsOp, pto::VsubcsOp,
                 pto::VselOp, pto::VselrOp, pto::Vselrv2Op, pto::PnotOp,
                 pto::PselOp, pto::PintlvB16Op, pto::VintlvOp, pto::VdintlvOp,
                 pto::VmullOp, pto::VmulaOp>(op)) {
    callArgs.append(op->operand_begin(), op->operand_end());
  } else if (auto ppack = dyn_cast<pto::PpackOp>(op)) {
    auto part = parseLowerHighPartImmediate(ppack.getPart());
    if (!part)
      return failure();
    callArgs.push_back(ppack.getInput());
    callArgs.push_back(getI32Constant(builder, loc, *part));
  } else if (auto punpack = dyn_cast<pto::PunpackOp>(op)) {
    auto part = parseLowerHighPartImmediate(punpack.getPart());
    if (!part)
      return failure();
    callArgs.push_back(punpack.getInput());
    callArgs.push_back(getI32Constant(builder, loc, *part));
  } else if (isa<pto::VcaddOp, pto::VcmaxOp, pto::VcminOp>(op)) {
    callArgs.push_back(op->getOperand(0));
    callArgs.push_back(op->getOperand(1));
  } else if (auto opI = dyn_cast<pto::Vintlvv2Op>(op)) {
    auto part = parseLowerHighPartImmediate(opI.getPart());
    if (!part)
      return failure();
    callArgs.push_back(opI.getLhs());
    callArgs.push_back(opI.getRhs());
    callArgs.push_back(getI32Constant(builder, loc, *part));
  } else if (auto opI = dyn_cast<pto::Vdintlvv2Op>(op)) {
    auto part = parseLowerHighPartImmediate(opI.getPart());
    if (!part)
      return failure();
    callArgs.push_back(opI.getLhs());
    callArgs.push_back(opI.getRhs());
    callArgs.push_back(getI32Constant(builder, loc, *part));
  } else if (auto vci = dyn_cast<pto::VciOp>(op)) {
    auto order =
        parseOrderImmediate(vci.getOrderAttr() ? *vci.getOrder() : StringRef{});
    if (!order)
      return failure();
    callArgs.push_back(vci.getIndex());
    callArgs.push_back(getI32Constant(builder, loc, *order));
  } else if (auto opI = dyn_cast<pto::VbitsortOp>(op)) {
    Value repeat = castIntegerLikeTo(op, opI.getRepeatTimes(), builder.getI32Type());
    if (!repeat)
      return failure();
    callArgs.push_back(opI.getDestination());
    callArgs.push_back(opI.getSource());
    callArgs.push_back(opI.getIndices());
    callArgs.push_back(repeat);
  } else if (isa<pto::Vmrgsort4Op>(op)) {
    callArgs.append(op->operand_begin(), op->operand_end());
  } else if (auto vtrc = dyn_cast<pto::VtrcOp>(op)) {
    auto roundMode = parseRoundModeImmediate(vtrc.getRoundMode());
    if (!roundMode) {
      diagOS << "PTO Micro Instruction Set LLVM emission failed: unsupported round mode "
             << vtrc.getRoundMode() << "\n";
      return failure();
    }
    auto laneCount = getElementCountFromVectorLike(vtrc.getResult().getType());
    if (!laneCount) {
      diagOS << "PTO Micro Instruction Set LLVM emission failed: could not determine lane count for "
             << op->getName().getStringRef() << "\n";
      return failure();
    }
    auto mask = buildPltB32Mask(builder, module, loc, *laneCount, diagOS);
    if (failed(mask))
      return failure();
    callArgs.push_back(vtrc.getInput());
    callArgs.push_back(getI32Constant(builder, loc, *roundMode));
    callArgs.push_back(*mask);
  } else if (auto vcvt = dyn_cast<pto::VcvtOp>(op)) {
    Type inputElemType = getElementTypeFromVectorLike(vcvt.getInput().getType());
    Type resultElemType = getElementTypeFromVectorLike(vcvt.getResult().getType());
    auto inputLanes = getElementCountFromVectorLike(vcvt.getInput().getType());
    if (!inputElemType || !resultElemType || !inputLanes) {
      diagOS << "PTO Micro Instruction Set LLVM emission failed: could not determine vcvt type shape\n";
      return failure();
    }

    callArgs.push_back(vcvt.getInput());
    if (inputElemType.isF32() && resultElemType.isBF16()) {
      auto roundMode = vcvt.getRoundModeAttr()
                           ? parseRoundModeImmediate(*vcvt.getRoundMode())
                           : std::nullopt;
      auto sat = vcvt.getSatAttr() ? parseSaturationImmediate(*vcvt.getSat())
                                   : std::nullopt;
      auto part =
          vcvt.getPartAttr() ? parsePartImmediate(*vcvt.getPart()) : std::nullopt;
      if (!roundMode || !sat || !part) {
        diagOS << "PTO Micro Instruction Set LLVM emission failed: f32->bf16 vcvt requires valid "
                  "round_mode/sat/part attrs\n";
        return failure();
      }
      auto mask = buildPltB32Mask(builder, module, loc, *inputLanes, diagOS);
      if (failed(mask))
        return failure();
      callArgs.push_back(*mask);
      callArgs.push_back(getI32Constant(builder, loc, *roundMode));
      callArgs.push_back(getI32Constant(builder, loc, *sat));
      callArgs.push_back(getI32Constant(builder, loc, *part));
    } else if (inputElemType.isBF16() && resultElemType.isF32()) {
      auto part =
          vcvt.getPartAttr() ? parsePartImmediate(*vcvt.getPart()) : std::nullopt;
      if (!part) {
        diagOS << "PTO Micro Instruction Set LLVM emission failed: bf16->f32 vcvt requires valid "
                  "part attr\n";
        return failure();
      }
      auto mask = buildPltB16Mask(builder, module, loc, *inputLanes, diagOS);
      if (failed(mask))
        return failure();
      callArgs.push_back(*mask);
      callArgs.push_back(getI32Constant(builder, loc, *part));
    } else {
      diagOS << "PTO Micro Instruction Set LLVM emission failed: unsupported vcvt type pair "
             << vcvt.getInput().getType() << " -> " << vcvt.getResult().getType()
             << "\n";
      return failure();
    }
  } else if (auto vsts = dyn_cast<pto::VstsOp>(op)) {
    Type elementType = getElementTypeFromVectorLike(vsts.getValue().getType());
    auto offsetBytes = convertElementOffsetToBytes(
        op, op->getOperand(2), elementType);
    auto basePtr = requirePointerABIAddress(op, op->getOperand(1), diagOS);
    auto dist = parseStoreDistImmediate(vsts.getValue().getType(),
                                        vsts.getDist().value_or(""));
    if (!elementType || failed(offsetBytes) || failed(basePtr) || !dist) {
      if (elementType && succeeded(basePtr) && !dist)
        diagOS << "PTO Micro Instruction Set LLVM emission failed: unsupported vsts dist immediate\n";
      return failure();
    }
    callArgs.push_back(op->getOperand(0));
    callArgs.push_back(*basePtr);
    callArgs.push_back(*offsetBytes);
    callArgs.push_back(getI32Constant(builder, loc, *dist));
    callArgs.push_back(getI32Constant(builder, loc, 0));
    callArgs.push_back(op->getOperand(3));
  } else if (auto vstsPost = dyn_cast<pto::VstsPostOp>(op)) {
    Type elementType = getElementTypeFromVectorLike(vstsPost.getValue().getType());
    auto offsetBytes = convertElementOffsetToBytes(op, vstsPost.getOffset(), elementType);
    auto dist = parseStoreDistImmediate(vstsPost.getValue().getType(),
                                        vstsPost.getDist().value_or(""));
    if (!elementType || failed(offsetBytes) || !dist)
      return failure();
    callArgs.push_back(vstsPost.getValue());
    callArgs.push_back(vstsPost.getDestination());
    callArgs.push_back(*offsetBytes);
    callArgs.push_back(getI32Constant(builder, loc, *dist));
    callArgs.push_back(getI32Constant(builder, loc, 1));
    callArgs.push_back(vstsPost.getMask());
  } else if (auto store = dyn_cast<pto::VscatterOp>(op)) {
    auto basePtr = requirePointerABIAddress(op, store.getDestination(), diagOS);
    Value activeLanes =
        castIntegerLikeTo(op, store.getActiveLanes(), builder.getI32Type());
    if (failed(basePtr) || !activeLanes)
      return failure();
    callArgs.push_back(store.getValue());
    callArgs.push_back(*basePtr);
    callArgs.push_back(store.getOffsets());
    callArgs.push_back(activeLanes);
  } else if (isa<pto::VcmpOp, pto::VcmpsOp, pto::PdintlvB8Op>(op)) {
    callArgs.append(op->operand_begin(), op->operand_end());
  } else if (auto psts = dyn_cast<pto::PstsOp>(op)) {
    Value offset = castIntegerLikeTo(op, psts.getOffset(), builder.getI32Type());
    if (!offset)
      return failure();
    callArgs.push_back(psts.getValue());
    callArgs.push_back(psts.getDestination());
    callArgs.push_back(offset);
    callArgs.push_back(getI32Constant(builder, loc, 1));
    callArgs.push_back(getI32Constant(builder, loc, 0));
  } else if (auto pst = dyn_cast<pto::PstOp>(op)) {
    auto offsetBytes = convertBufferOffsetToBytes(op, pst.getOffset(),
                                                  pst.getDestination().getType());
    auto basePtr = requirePointerABIAddress(op, pst.getDestination(), diagOS);
    auto dist = parsePredicateStoreDistImmediate(pst.getDist());
    if (failed(offsetBytes) || failed(basePtr) || !dist)
      return failure();
    callArgs.push_back(pst.getValue());
    callArgs.push_back(*basePtr);
    callArgs.push_back(*offsetBytes);
    callArgs.push_back(getI32Constant(builder, loc, *dist));
  } else if (auto pst = dyn_cast<pto::PstiOp>(op)) {
    auto basePtr = requirePointerABIAddress(op, pst.getDestination(), diagOS);
    Value offset = castIntegerLikeTo(op, pst.getOffset(), builder.getI32Type());
    auto dist = parsePredicateStoreDistImmediate(pst.getDist());
    if (failed(basePtr) || !offset || !dist)
      return failure();
    callArgs.push_back(pst.getValue());
    callArgs.push_back(*basePtr);
    callArgs.push_back(offset);
    callArgs.push_back(getI32Constant(builder, loc, *dist));
    callArgs.push_back(getI32Constant(builder, loc, 0));
  } else if (auto store = dyn_cast<pto::VsstOp>(op)) {
    auto offsetBytes = convertBufferOffsetToBytes(op, store.getOffset(),
                                                  store.getDestination().getType());
    auto basePtr = requirePointerABIAddress(op, store.getDestination(), diagOS);
    auto stride = parseStrideImmediate(store.getStride());
    if (failed(offsetBytes) || failed(basePtr) || !stride)
      return failure();
    callArgs.push_back(store.getValue());
    callArgs.push_back(*basePtr);
    callArgs.push_back(*offsetBytes);
    callArgs.push_back(getI32Constant(builder, loc, *stride));
  } else if (auto store = dyn_cast<pto::Vstx2Op>(op)) {
    Type elementType = getElementTypeFromVectorLike(store.getLow().getType());
    auto offsetBytes = convertElementOffsetToBytes(op, store.getOffset(), elementType);
    auto basePtr = requirePointerABIAddress(op, store.getDestination(), diagOS);
    auto dist = parseStoreDistImmediate(store.getLow().getType(), store.getDist());
    if (!elementType || failed(offsetBytes) || failed(basePtr) || !dist)
      return failure();
    callArgs.push_back(store.getLow());
    callArgs.push_back(store.getHigh());
    callArgs.push_back(*basePtr);
    callArgs.push_back(*offsetBytes);
    callArgs.push_back(getI32Constant(builder, loc, *dist));
    callArgs.push_back(store.getMask());
  } else if (auto store = dyn_cast<pto::VsstbOp>(op)) {
    auto basePtr = requirePointerABIAddress(op, store.getDestination(), diagOS);
    Value offset = castIntegerLikeTo(op, store.getOffset(), builder.getI32Type());
    if (failed(basePtr) || !offset)
      return failure();
    callArgs.push_back(store.getValue());
    callArgs.push_back(*basePtr);
    callArgs.push_back(offset);
    callArgs.push_back(store.getMask());
    callArgs.push_back(getI32Constant(builder, loc, 0));
  } else if (auto store = dyn_cast<pto::VstaOp>(op)) {
    auto offsetBytes = convertBufferOffsetToBytes(op, store.getOffset(),
                                                  store.getDestination().getType());
    auto basePtr = requirePointerABIAddress(op, store.getDestination(), diagOS);
    if (failed(offsetBytes) || failed(basePtr))
      return failure();
    callArgs.push_back(store.getValue());
    callArgs.push_back(*basePtr);
    callArgs.push_back(*offsetBytes);
  } else if (auto store = dyn_cast<pto::VstasOp>(op)) {
    auto basePtr = requirePointerABIAddress(op, store.getDestination(), diagOS);
    Value offset = castIntegerLikeTo(op, store.getOffset(), builder.getI32Type());
    if (failed(basePtr) || !offset)
      return failure();
    callArgs.push_back(store.getValue());
    callArgs.push_back(*basePtr);
    callArgs.push_back(offset);
    callArgs.push_back(getI32Constant(builder, loc, 0));
  } else if (auto store = dyn_cast<pto::VstarOp>(op)) {
    auto basePtr = requirePointerABIAddress(op, store.getDestination(), diagOS);
    if (failed(basePtr))
      return failure();
    callArgs.push_back(store.getValue());
    callArgs.push_back(*basePtr);
  } else if (auto store = dyn_cast<pto::PstuOp>(op)) {
    auto basePtr = requirePointerABIAddress(op, store.getBase(), diagOS);
    if (failed(basePtr))
      return failure();
    callArgs.push_back(store.getAlignIn());
    callArgs.push_back(store.getValue());
    callArgs.push_back(*basePtr);
  } else if (auto store = dyn_cast<pto::VstuOp>(op)) {
    auto basePtr = requirePointerABIAddress(op, store.getBase(), diagOS);
    auto mode = parsePostModeImmediate(store.getMode());
    if (failed(basePtr) || !mode)
      return failure();
    callArgs.push_back(store.getAlignIn());
    callArgs.push_back(store.getOffsetIn());
    callArgs.push_back(store.getValue());
    callArgs.push_back(*basePtr);
    callArgs.push_back(getI32Constant(builder, loc, *mode));
  } else if (auto store = dyn_cast<pto::VstusOp>(op)) {
    auto basePtr = requirePointerABIAddress(op, store.getBase(), diagOS);
    auto mode = parsePostModeImmediate(store.getMode());
    if (failed(basePtr) || !mode)
      return failure();
    callArgs.push_back(store.getAlignIn());
    callArgs.push_back(store.getOffset());
    callArgs.push_back(store.getValue());
    callArgs.push_back(*basePtr);
    callArgs.push_back(getI32Constant(builder, loc, *mode));
  } else if (auto store = dyn_cast<pto::VsturOp>(op)) {
    auto basePtr = requirePointerABIAddress(op, store.getBase(), diagOS);
    auto mode = parsePostModeImmediate(store.getMode());
    if (failed(basePtr) || !mode)
      return failure();
    callArgs.push_back(store.getAlignIn());
    callArgs.push_back(store.getValue());
    callArgs.push_back(*basePtr);
    callArgs.push_back(getI32Constant(builder, loc, *mode));
  } else {
    diagOS << "PTO Micro Instruction Set LLVM emission failed: op lowering is not implemented for "
           << op->getName().getStringRef() << "\n";
    return failure();
  }

  if (failed(guardNoMemRefIntrinsicArgs(op, *calleeName, callArgs, diagOS)))
    return failure();

  SmallVector<Type> argTypes;
  for (Value arg : callArgs)
    argTypes.push_back(arg.getType());

  auto funcType = builder.getFunctionType(argTypes, resultTypes);
  auto callee = getOrCreateExternalFunc(module, *calleeName, funcType);
  auto call = builder.create<func::CallOp>(loc, callee, callArgs);
  if (op->getNumResults() == 0)
    builder.eraseOp(op);
  else
    builder.replaceOp(op, call.getResults());
  return success();
}

static LogicalResult rewriteVPTOOps(ModuleOp module, llvm::raw_ostream &diagOS) {
  SmallVector<Operation *> opsToRewrite;
  module.walk([&](Operation *op) {
    if (op->getName().getDialectNamespace() == "pto")
      opsToRewrite.push_back(op);
  });

  for (Operation *op : opsToRewrite) {
    if (failed(rewriteVPTOOp(op, module, diagOS)))
      return failure();
  }

  bool hasVPTO = false;
  module.walk([&](Operation *op) {
    if (op->getName().getDialectNamespace() == "pto")
      hasVPTO = true;
  });
  return success(!hasVPTO);
}

static Type normalizeTypeForOfficialLLVMLowering(Type type, Builder &builder) {
  type = convertVPTOType(type, builder);

  if (auto memrefType = dyn_cast<MemRefType>(type)) {
    auto addrAttr =
        dyn_cast_or_null<pto::AddressSpaceAttr>(memrefType.getMemorySpace());
    if (!addrAttr)
      return type;
    unsigned addrSpace = getExternalPointerAddressSpace(memrefType);
    return MemRefType::get(memrefType.getShape(), memrefType.getElementType(),
                           memrefType.getLayout(),
                           builder.getI64IntegerAttr(addrSpace));
  }

  if (auto memrefType = dyn_cast<UnrankedMemRefType>(type)) {
    auto addrAttr =
        dyn_cast_or_null<pto::AddressSpaceAttr>(memrefType.getMemorySpace());
    if (!addrAttr)
      return type;
    // Official MemRef-to-LLVM conversion requires integer memory spaces.
    return UnrankedMemRefType::get(memrefType.getElementType(),
                                   builder.getI64IntegerAttr(
                                       static_cast<int64_t>(AddressSpace::GM)));
  }

  return type;
}

static void normalizeFuncSignaturesForOfficialLLVMLowering(ModuleOp module) {
  Builder builder(module.getContext());

  for (func::FuncOp funcOp : module.getOps<func::FuncOp>()) {
    FunctionType oldType = funcOp.getFunctionType();
    SmallVector<Type> newInputs;
    SmallVector<Type> newResults;
    bool changed = false;

    newInputs.reserve(oldType.getNumInputs());
    for (Type input : oldType.getInputs()) {
      Type normalized = normalizeTypeForOfficialLLVMLowering(input, builder);
      changed |= (normalized != input);
      newInputs.push_back(normalized);
    }

    newResults.reserve(oldType.getNumResults());
    for (Type result : oldType.getResults()) {
      Type normalized = normalizeTypeForOfficialLLVMLowering(result, builder);
      changed |= (normalized != result);
      newResults.push_back(normalized);
    }

    if (!changed)
      continue;

    auto newType = builder.getFunctionType(newInputs, newResults);
    funcOp.setFunctionTypeAttr(TypeAttr::get(newType));

    if (funcOp.isExternal())
      continue;
    Block &entry = funcOp.getBody().front();
    for (auto [arg, newType] : llvm::zip(entry.getArguments(), newInputs))
      if (arg.getType() != newType)
        arg.setType(newType);
  }
}

static llvm::StringMap<unsigned>
collectVecScopeLoopCounts(ModuleOp module) {
  llvm::StringMap<unsigned> counts;
  module.walk([&](scf::ForOp forOp) {
    if (!forOp->hasAttr("llvm.loop.aivector_scope"))
      return;
    auto func = forOp->getParentOfType<func::FuncOp>();
    if (!func)
      return;
    counts[func.getName().str()]++;
  });
  return counts;
}

static bool satisfiesAIVectorScopeLatchPostcondition(llvm::Loop *loop) {
  llvm::BasicBlock *latch = loop->getLoopLatch();
  if (!latch)
    return false;

  llvm::SmallVector<llvm::BasicBlock *, 4> preds(llvm::predecessors(latch));
  if (preds.size() != 1)
    return false;

  auto *predTerm = preds.front()->getTerminator();
  return predTerm && predTerm->getNumSuccessors() == 1 &&
         predTerm->getSuccessor(0) == latch;
}

static llvm::SmallVector<llvm::Loop *, 8>
collectTopLevelLoopsInPreorder(llvm::LoopInfo &loopInfo) {
  llvm::SmallVector<llvm::Loop *, 8> loops;
  for (llvm::Loop *loop : loopInfo)
    loops.push_back(loop);
  return loops;
}

// Bisheng imposes a strict CFG contract on loops carrying
// `llvm.loop.aivector_scope` metadata:
//   1. the latch must have exactly one predecessor
//   2. that predecessor must have exactly one successor, namely the latch
//
// The generic SCF/LLVM lowering pipeline does not preserve this shape for us.
// Unary-style lowering can legitimately materialize extra CFG around the loop
// backedge, for example a fast-path/slow-path `scf.if` whose branches both feed
// the latch. Even if the condition later folds to a constant, the exported LLVM
// CFG can still violate the Bisheng-only latch contract.
//
// Therefore PTO Micro Instruction Set LLVM emission treats this as a required postcondition instead
// of a best-effort cleanup:
//   - if the loop already satisfies the contract, keep it as-is
//   - otherwise normalize all latch predecessors through a dummy block
//   - if normalization still cannot re-establish the contract, fail the export
//
// Failing loudly here is intentional. Silently attaching aivscope metadata to
// an unsupported latch shape only defers the problem into Bisheng as a backend
// crash, which makes future regressions harder to diagnose.
static LogicalResult ensureDummyPredForAIVectorScopeLatch(llvm::Loop *loop,
                                                          llvm::raw_ostream &diagOS) {
  if (satisfiesAIVectorScopeLatchPostcondition(loop))
    return success();

  llvm::BasicBlock *latch = loop->getLoopLatch();
  if (!latch) {
    diagOS << "PTO Micro Instruction Set LLVM emission failed: aivscope loop is missing a latch\n";
    return failure();
  }

  llvm::SmallVector<llvm::BasicBlock *, 4> preds(llvm::predecessors(latch));
  if (preds.empty()) {
    diagOS << "PTO Micro Instruction Set LLVM emission failed: aivscope latch has no predecessor\n";
    return failure();
  }

  auto *dummy = llvm::SplitBlockPredecessors(
      latch, preds, "aivscope.dummy", static_cast<llvm::DominatorTree *>(nullptr),
      static_cast<llvm::LoopInfo *>(nullptr), nullptr, /*PreserveLCSSA=*/false);
  if (!dummy) {
    diagOS << "PTO Micro Instruction Set LLVM emission failed: failed to normalize aivscope latch "
              "predecessors\n";
    return failure();
  }

  if (!satisfiesAIVectorScopeLatchPostcondition(loop)) {
    diagOS << "PTO Micro Instruction Set LLVM emission failed: normalized aivscope latch still does "
              "not satisfy the single-predecessor/single-successor contract\n";
    return failure();
  }
  return success();
}

static LogicalResult attachAIVectorScopeMetadata(
    llvm::Module &llvmModule, const llvm::StringMap<unsigned> &counts,
    llvm::raw_ostream &diagOS) {
  for (llvm::Function &function : llvmModule) {
    auto it = counts.find(function.getName());
    if (it == counts.end() || it->second == 0)
      continue;

    llvm::DominatorTree dt(function);
    llvm::LoopInfo loopInfo(dt);
    if (loopInfo.empty()) {
      diagOS << "PTO Micro Instruction Set LLVM emission failed: expected " << it->second
             << " aivscope loop(s) in function " << function.getName()
             << ", but no LLVM loops were found\n";
      return failure();
    }

    unsigned expectedCount = it->second;
    for (unsigned index = 0; index < expectedCount; ++index) {
      auto loops = collectTopLevelLoopsInPreorder(loopInfo);
      if (loops.size() <= index) {
        diagOS << "PTO Micro Instruction Set LLVM emission failed: expected at least "
               << expectedCount << " top-level loop(s) in function "
               << function.getName() << ", but only found " << loops.size()
               << " after lowering\n";
        return failure();
      }

      llvm::Loop *loop = loops[index];
      if (failed(ensureDummyPredForAIVectorScopeLatch(loop, diagOS)))
        return failure();

      dt.recalculate(function);
      loopInfo.releaseMemory();
      loopInfo.analyze(dt);
      loops = collectTopLevelLoopsInPreorder(loopInfo);
      if (loops.size() <= index) {
        diagOS << "PTO Micro Instruction Set LLVM emission failed: aivscope loop disappeared after "
                  "latch normalization in function "
               << function.getName() << "\n";
        return failure();
      }
      loop = loops[index];

      llvm::BasicBlock *latch = loop->getLoopLatch();
      if (!latch) {
        diagOS << "PTO Micro Instruction Set LLVM emission failed: aivscope loop has no latch after "
                  "normalization in function "
               << function.getName() << "\n";
        return failure();
      }
      auto *terminator = latch->getTerminator();
      if (!terminator) {
        diagOS << "PTO Micro Instruction Set LLVM emission failed: aivscope latch has no terminator "
                  "in function "
               << function.getName() << "\n";
        return failure();
      }

      llvm::LLVMContext &ctx = llvmModule.getContext();
      llvm::Metadata *ops[] = {
          nullptr, llvm::MDNode::get(ctx, llvm::MDString::get(ctx, "llvm.loop.aivector_scope"))};
      auto *loopID = llvm::MDNode::getDistinct(ctx, ops);
      loopID->replaceOperandWith(0, loopID);
      terminator->setMetadata(llvm::LLVMContext::MD_loop, loopID);
    }
  }
  return success();
}

static void attachHIVMKernelAnnotations(llvm::Module &llvmModule) {
  llvm::NamedMDNode *annotations = llvmModule.getOrInsertNamedMetadata(
      "hivm.annotations");
  llvm::LLVMContext &ctx = llvmModule.getContext();
  llvm::Type *i32Ty = llvm::Type::getInt32Ty(ctx);
  llvm::Constant *one = llvm::ConstantInt::get(i32Ty, 1);

  auto addAnnotation = [&](llvm::Function &function, llvm::StringRef kind) {
    llvm::Metadata *ops[] = {
        llvm::ValueAsMetadata::get(&function),
        llvm::MDString::get(ctx, kind),
        llvm::ConstantAsMetadata::get(one)};
    annotations->addOperand(llvm::MDNode::get(ctx, ops));
  };

  for (llvm::Function &function : llvmModule) {
    if (function.isDeclaration())
      continue;
    if (function.getLinkage() != llvm::GlobalValue::ExternalLinkage)
      continue;

    llvm::StringRef name = function.getName();
    if (name.contains(".extracted") || name.contains(".vector.thread"))
      continue;

    addAnnotation(function, "kernel");
    addAnnotation(function, "kernel_with_simd");
  }
}

static FailureOr<std::string> extractQuotedLLVMFnAttr(llvm::StringRef ir,
                                                      llvm::StringRef key) {
  std::string pattern = "\"";
  pattern += key.str();
  pattern += "\"=\"";
  size_t start = ir.find(pattern);
  if (start == llvm::StringRef::npos)
    return failure();
  start += pattern.size();
  size_t end = ir.find('"', start);
  if (end == llvm::StringRef::npos || end <= start)
    return failure();
  return ir.slice(start, end).str();
}

static FailureOr<QueriedTargetAttrs>
queryDefaultTargetAttrs(const VPTOEmissionOptions &options,
                        llvm::raw_ostream &diagOS) {
  static llvm::StringMap<QueriedTargetAttrs> cache;

  if (options.targetTriple.empty() || options.march.empty() ||
      options.aicoreArch.empty()) {
    diagOS << "PTO Micro Instruction Set LLVM emission failed: missing target query options\n";
    return failure();
  }

  std::string cacheKey =
      options.targetTriple + "|" + options.march + "|" + options.aicoreArch;
  if (auto it = cache.find(cacheKey); it != cache.end())
    return it->second;

  auto bisheng = llvm::sys::findProgramByName("bisheng");
  if (!bisheng) {
    diagOS << "PTO Micro Instruction Set LLVM emission failed: unable to find 'bisheng' in PATH\n";
    return failure();
  }
  const std::string &bishengPath = *bisheng;

  llvm::SmallString<64> inputPath;
  llvm::SmallString<64> outputPath;
  int inputFD = -1;
  int outputFD = -1;
  if (auto ec = llvm::sys::fs::createTemporaryFile("ptoas-vpto-target-query",
                                                   "c", inputFD, inputPath)) {
    diagOS << "PTO Micro Instruction Set LLVM emission failed: cannot create bisheng query input: "
           << ec.message() << "\n";
    return failure();
  }
  if (auto ec = llvm::sys::fs::createTemporaryFile("ptoas-vpto-target-query",
                                                   "ll", outputFD, outputPath)) {
    llvm::sys::fs::remove(inputPath);
    llvm::sys::Process::SafelyCloseFileDescriptor(inputFD);
    diagOS << "PTO Micro Instruction Set LLVM emission failed: cannot create bisheng query output: "
           << ec.message() << "\n";
    return failure();
  }

  auto cleanup = llvm::make_scope_exit([&]() {
    llvm::sys::fs::remove(inputPath);
    llvm::sys::fs::remove(outputPath);
  });

  {
    llvm::raw_fd_ostream inputOS(inputFD, /*shouldClose=*/false);
    inputOS << "void f(void) {}\n";
  }
  llvm::sys::Process::SafelyCloseFileDescriptor(inputFD);
  llvm::sys::Process::SafelyCloseFileDescriptor(outputFD);

  llvm::SmallString<128> stderrPath;
  int stderrFD = -1;
  if (auto ec = llvm::sys::fs::createTemporaryFile("ptoas-vpto-target-query",
                                                   "stderr", stderrFD,
                                                   stderrPath)) {
    diagOS << "PTO Micro Instruction Set LLVM emission failed: cannot create bisheng query stderr: "
           << ec.message() << "\n";
    return failure();
  }
  auto stderrCleanup = llvm::make_scope_exit([&]() {
    llvm::sys::fs::remove(stderrPath);
  });
  llvm::sys::Process::SafelyCloseFileDescriptor(stderrFD);

  llvm::SmallVector<std::string> argStorage = {
      bishengPath,
      ("--target=" + options.targetTriple),
      ("-march=" + options.march),
      ("--cce-aicore-arch=" + options.aicoreArch),
      "--cce-aicore-only",
      "-x",
      "c",
      inputPath.str().str(),
      "-S",
      "-emit-llvm",
      "-o",
      outputPath.str().str(),
  };
  llvm::SmallVector<llvm::StringRef> args;
  args.reserve(argStorage.size());
  for (const std::string &arg : argStorage)
    args.push_back(arg);

  std::string execErr;
  bool execFailed = false;
  int rc = llvm::sys::ExecuteAndWait(
      bishengPath, args, std::nullopt,
      {std::nullopt, std::nullopt, llvm::StringRef(stderrPath)}, 0, 0,
      &execErr, &execFailed);

  auto stderrBuffer = llvm::MemoryBuffer::getFile(stderrPath);
  llvm::StringRef stderrText =
      stderrBuffer ? stderrBuffer.get()->getBuffer() : llvm::StringRef();

  if (execFailed || rc != 0) {
    diagOS << "PTO Micro Instruction Set LLVM emission failed: bisheng target query failed\n";
    diagOS << "Command:";
    for (llvm::StringRef arg : args)
      diagOS << " " << arg;
    diagOS << "\n";
    if (!execErr.empty())
      diagOS << execErr << "\n";
    if (!stderrText.empty())
      diagOS << stderrText << "\n";
    return failure();
  }

  auto outputBuffer = llvm::MemoryBuffer::getFile(outputPath);
  if (!outputBuffer) {
    diagOS << "PTO Micro Instruction Set LLVM emission failed: cannot read bisheng query output\n";
    return failure();
  }

  FailureOr<std::string> targetCPU =
      extractQuotedLLVMFnAttr(outputBuffer.get()->getBuffer(), "target-cpu");
  FailureOr<std::string> targetFeatures = extractQuotedLLVMFnAttr(
      outputBuffer.get()->getBuffer(), "target-features");
  if (failed(targetCPU) || failed(targetFeatures)) {
    diagOS << "PTO Micro Instruction Set LLVM emission failed: cannot parse bisheng target attrs\n";
    diagOS << outputBuffer.get()->getBuffer() << "\n";
    return failure();
  }

  QueriedTargetAttrs attrs{*targetCPU, *targetFeatures};
  cache[cacheKey] = attrs;
  return attrs;
}

static LogicalResult
applyQueriedTargetAttrs(ModuleOp module, const VPTOEmissionOptions &options,
                        llvm::raw_ostream &diagOS) {
  FailureOr<QueriedTargetAttrs> attrs = queryDefaultTargetAttrs(options, diagOS);
  if (failed(attrs)) {
    if (options.defaultTargetCPU.empty() ||
        options.defaultTargetFeatures.empty())
      return failure();
    diagOS << "PTO Micro Instruction Set LLVM emission: falling back to configured default target attributes\n";
    attrs = QueriedTargetAttrs{options.defaultTargetCPU,
                               options.defaultTargetFeatures};
  }

  MLIRContext *ctx = module.getContext();
  StringAttr cpuAttr = StringAttr::get(ctx, attrs->targetCPU);
  LLVM::TargetFeaturesAttr featureAttr =
      LLVM::TargetFeaturesAttr::get(ctx, attrs->targetFeatures);
  module.walk([&](LLVM::LLVMFuncOp funcOp) {
    funcOp.setTargetCpuAttr(cpuAttr);
    funcOp.setTargetFeaturesAttr(featureAttr);
  });
  return success();
}

static llvm::Value *castABIValue(llvm::IRBuilder<> &builder, llvm::Value *value,
                                 llvm::Type *targetType) {
  if (value->getType() == targetType)
    return value;

  if (auto *targetPtr = dyn_cast<llvm::PointerType>(targetType)) {
    auto *sourcePtr = dyn_cast<llvm::PointerType>(value->getType());
    if (!sourcePtr)
      return nullptr;
    if (sourcePtr->getAddressSpace() == targetPtr->getAddressSpace())
      return builder.CreateBitCast(value, targetType);
    return builder.CreateAddrSpaceCast(value, targetType);
  }

  if (targetType->isIntegerTy()) {
    if (value->getType()->isIntegerTy()) {
      unsigned srcWidth = value->getType()->getIntegerBitWidth();
      unsigned dstWidth = targetType->getIntegerBitWidth();
      if (srcWidth == dstWidth)
        return value;
      if (srcWidth < dstWidth)
        return builder.CreateZExt(value, targetType);
      return builder.CreateTrunc(value, targetType);
    }
  }

  return nullptr;
}

static llvm::Value *materializeABIExpr(llvm::IRBuilder<> &builder,
                                       const ABIExpr &expr,
                                       llvm::Function *wrapper,
                                       llvm::Type *targetType) {
  switch (expr.kind) {
  case ABIExpr::Kind::Constant:
    return llvm::ConstantInt::get(targetType, expr.constant);
  case ABIExpr::Kind::FuncArg: {
    if (expr.argIndex >= wrapper->arg_size())
      return nullptr;
    return castABIValue(builder, wrapper->getArg(expr.argIndex), targetType);
  }
  case ABIExpr::Kind::Mul: {
    llvm::Value *lhs =
        materializeABIExpr(builder, *expr.lhs, wrapper, targetType);
    llvm::Value *rhs =
        materializeABIExpr(builder, *expr.rhs, wrapper, targetType);
    if (!lhs || !rhs)
      return nullptr;
    return builder.CreateMul(lhs, rhs);
  }
  }
  return nullptr;
}

static unsigned getMemRefExpandedArgCount(int64_t rank) {
  return 2u + 1u + static_cast<unsigned>(rank) + static_cast<unsigned>(rank);
}

static llvm::Value *resolveInsertedAggregateValue(llvm::Value *value,
                                                  llvm::ArrayRef<unsigned> idxs) {
  auto *insert = dyn_cast<llvm::InsertValueInst>(value);
  if (!insert)
    return nullptr;

  if (insert->getIndices() == idxs)
    return insert->getInsertedValueOperand();

  return resolveInsertedAggregateValue(insert->getAggregateOperand(), idxs);
}

static llvm::Value *resolveAddrSpaceRoundTrip(llvm::Value *value) {
  auto *outerCast = dyn_cast<llvm::AddrSpaceCastInst>(value);
  if (!outerCast)
    return nullptr;

  auto *innerCast = dyn_cast<llvm::AddrSpaceCastInst>(outerCast->getPointerOperand());
  if (!innerCast)
    return nullptr;

  llvm::Value *original = innerCast->getPointerOperand();
  if (original->getType() != outerCast->getType())
    return nullptr;

  auto *innerDstPtr = dyn_cast<llvm::PointerType>(innerCast->getType());
  auto *outerDstPtr = dyn_cast<llvm::PointerType>(outerCast->getType());
  auto *origPtr = dyn_cast<llvm::PointerType>(original->getType());
  if (!innerDstPtr || !outerDstPtr || !origPtr)
    return nullptr;

  if (innerDstPtr->getAddressSpace() == origPtr->getAddressSpace())
    return nullptr;
  if (outerDstPtr->getAddressSpace() != origPtr->getAddressSpace())
    return nullptr;

  return original;
}

static void simplifyAggregateCarrierOps(llvm::Function &function) {
  bool changed = true;
  while (changed) {
    changed = false;

    SmallVector<llvm::Instruction *> toErase;
    for (llvm::BasicBlock &block : function) {
      for (llvm::Instruction &inst : block) {
        if (auto *cast = dyn_cast<llvm::AddrSpaceCastInst>(&inst)) {
          if (llvm::Value *resolved = resolveAddrSpaceRoundTrip(cast)) {
            cast->replaceAllUsesWith(resolved);
            toErase.push_back(cast);
            changed = true;
            continue;
          }
        }

        if (auto *extract = dyn_cast<llvm::ExtractValueInst>(&inst)) {
          if (llvm::Value *resolved =
                  resolveInsertedAggregateValue(extract->getAggregateOperand(),
                                               extract->getIndices())) {
            extract->replaceAllUsesWith(resolved);
            toErase.push_back(extract);
            changed = true;
            continue;
          }
        }

        if (llvm::isInstructionTriviallyDead(&inst)) {
          toErase.push_back(&inst);
          changed = true;
        }
      }
    }

    for (llvm::Instruction *inst : toErase)
      if (!inst->isTerminator())
        inst->eraseFromParent();
  }
}

static LogicalResult rewriteFunctionsToEmitCStyleABI(
    llvm::Module &llvmModule, const llvm::StringMap<FunctionABISpec> &specs,
    llvm::raw_ostream &diagOS) {
  SmallVector<llvm::Function *> funcs;
  for (llvm::Function &function : llvmModule)
    if (!function.isDeclaration())
      funcs.push_back(&function);

  for (llvm::Function *function : funcs) {
    auto it = specs.find(function->getName());
    if (it == specs.end())
      continue;

    const FunctionABISpec &spec = it->second;
    if (spec.args.empty())
      continue;

    bool needsRewrite =
        llvm::any_of(spec.args, [](const ExternalArgABISpec &arg) {
          return arg.isMemRef;
        });
    if (!needsRewrite)
      continue;

    SmallVector<llvm::Type *> publicArgTypes;
    SmallVector<unsigned> oldArgBaseIndex(spec.args.size(), 0);
    unsigned oldArgCursor = 0;
    bool supported = true;
    for (auto [idx, argSpec] : llvm::enumerate(spec.args)) {
      oldArgBaseIndex[idx] = oldArgCursor;
      if (argSpec.isMemRef) {
        if (argSpec.memrefSpec.rank != 1) {
          supported = false;
          break;
        }
        publicArgTypes.push_back(llvm::PointerType::get(
            llvmModule.getContext(), argSpec.memrefSpec.addressSpace));
        oldArgCursor += getMemRefExpandedArgCount(argSpec.memrefSpec.rank);
      } else {
        if (oldArgCursor >= function->arg_size()) {
          supported = false;
          break;
        }
        publicArgTypes.push_back(function->getArg(oldArgCursor)->getType());
        ++oldArgCursor;
      }
    }

    if (!supported || oldArgCursor != function->arg_size()) {
      diagOS << "PTO Micro Instruction Set LLVM emission warning: skipping ABI rewrite for "
             << function->getName()
             << " because the lowered signature does not match the seam spec\n";
      continue;
    }

    std::string originalName = function->getName().str();
    std::string tempName = "__ptoas_old_" + originalName;
    function->setName(tempName);
    function->setLinkage(llvm::GlobalValue::InternalLinkage);

    auto *publicType = llvm::FunctionType::get(function->getReturnType(),
                                               publicArgTypes,
                                               function->isVarArg());
    llvm::Function *replacement = llvm::Function::Create(
        publicType, llvm::GlobalValue::ExternalLinkage, originalName, &llvmModule);
    replacement->copyAttributesFrom(function);
    replacement->setLinkage(llvm::GlobalValue::ExternalLinkage);

    unsigned publicArgIndex = 0;
    for (llvm::Argument &arg : replacement->args())
      arg.setName("arg" + std::to_string(publicArgIndex++));

    llvm::BasicBlock *bridgeEntry = llvm::BasicBlock::Create(
        llvmModule.getContext(), "entry", replacement);
    llvm::IRBuilder<> builder(bridgeEntry);

    llvm::ValueToValueMapTy vmap;
    for (auto [idx, argSpec] : llvm::enumerate(spec.args)) {
      llvm::Value *publicArg = replacement->getArg(idx);
      unsigned oldBase = oldArgBaseIndex[idx];
      if (!argSpec.isMemRef) {
        llvm::Value *casted = castABIValue(
            builder, publicArg, function->getArg(oldBase)->getType());
        if (!casted) {
          diagOS << "PTO Micro Instruction Set LLVM emission failed: cannot cast scalar arg for "
                 << originalName << "\n";
          return failure();
        }
        vmap[function->getArg(oldBase)] = casted;
        continue;
      }

      llvm::Type *oldPtrTy = function->getArg(oldBase)->getType();
      llvm::Type *oldAlignedPtrTy = function->getArg(oldBase + 1)->getType();
      llvm::Type *oldOffsetTy = function->getArg(oldBase + 2)->getType();
      llvm::Type *oldSizeTy = function->getArg(oldBase + 3)->getType();
      llvm::Type *oldStrideTy = function->getArg(oldBase + 4)->getType();

      llvm::Value *allocated = castABIValue(builder, publicArg, oldPtrTy);
      llvm::Value *aligned = castABIValue(builder, publicArg, oldAlignedPtrTy);
      llvm::Value *offset = materializeABIExpr(
          builder, argSpec.memrefSpec.offset, replacement, oldOffsetTy);
      llvm::Value *size = materializeABIExpr(
          builder, argSpec.memrefSpec.totalSize, replacement, oldSizeTy);
      llvm::Value *stride = materializeABIExpr(
          builder, argSpec.memrefSpec.stride, replacement, oldStrideTy);
      if (!allocated || !aligned || !offset || !size || !stride) {
        diagOS << "PTO Micro Instruction Set LLVM emission failed: cannot materialize direct ABI for "
               << originalName << "\n";
        return failure();
      }

      vmap[function->getArg(oldBase)] = allocated;
      vmap[function->getArg(oldBase + 1)] = aligned;
      vmap[function->getArg(oldBase + 2)] = offset;
      vmap[function->getArg(oldBase + 3)] = size;
      vmap[function->getArg(oldBase + 4)] = stride;
    }

    llvm::SmallVector<llvm::ReturnInst *, 4> returns;
    llvm::CloneFunctionInto(replacement, function, vmap,
                            llvm::CloneFunctionChangeType::LocalChangesOnly,
                            returns);

    llvm::BasicBlock *oldEntry = &replacement->getEntryBlock();
    llvm::BasicBlock *clonedEntry = oldEntry->getNextNode();
    if (!clonedEntry) {
      diagOS << "PTO Micro Instruction Set LLVM emission failed: cloned function body is empty for "
             << originalName << "\n";
      return failure();
    }
    builder.CreateBr(clonedEntry);

    function->eraseFromParent();
    simplifyAggregateCarrierOps(*replacement);
  }

  return success();
}

static std::unique_ptr<llvm::Module>
buildLLVMModuleFromVPTO(ModuleOp module, llvm::LLVMContext &llvmContext,
                        const VPTOEmissionOptions &options,
                        llvm::raw_ostream &diagOS) {
  OwningOpRef<ModuleOp> cloned(cast<ModuleOp>(module->clone()));
  auto vecScopeCounts = collectVecScopeLoopCounts(*cloned);

  if (failed(convertVPTOEmissionBoundaryToPtr(*cloned, &diagOS)))
    return nullptr;

  if (failed(normalizePtoMemRefSpaces(*cloned, diagOS)))
    return nullptr;

  if (failed(normalizePtoPtrsToLLVM(*cloned, diagOS)))
    return nullptr;

  if (failed(rewriteVPTOOps(*cloned, diagOS))) {
    diagOS << "PTO Micro Instruction Set LLVM emission failed: PTO Micro Instruction Set-to-call rewriting failed\n";
    return nullptr;
  }
  normalizeFuncSignaturesForOfficialLLVMLowering(*cloned);

  PassManager pm(cloned->getContext());
  pm.enableVerifier();
  pm.addPass(createConvertSCFToCFPass());
  pm.addPass(createArithToLLVMConversionPass());
  pm.addPass(createConvertIndexToLLVMPass());
  pm.addPass(createFinalizeMemRefToLLVMConversionPass());
  pm.addPass(createConvertFuncToLLVMPass());
  pm.addPass(createConvertControlFlowToLLVMPass());
  pm.addPass(createReconcileUnrealizedCastsPass());
  if (failed(pm.run(*cloned))) {
    diagOS << "PTO Micro Instruction Set LLVM emission failed: official lowering pipeline failed\n";
    return nullptr;
  }

  if (failed(applyQueriedTargetAttrs(*cloned, options, diagOS)))
    return nullptr;

  registerBuiltinDialectTranslation(*cloned->getContext());
  registerLLVMDialectTranslation(*cloned->getContext());
  auto llvmModule = translateModuleToLLVMIR(cloned.get(), llvmContext);
  if (!llvmModule) {
    diagOS << "PTO Micro Instruction Set LLVM emission failed: LLVM IR export failed\n";
    return nullptr;
  }

  if (failed(attachAIVectorScopeMetadata(*llvmModule, vecScopeCounts, diagOS)))
    return nullptr;
  attachHIVMKernelAnnotations(*llvmModule);
  llvmModule->setModuleIdentifier("ptoas.hivm.official");
  llvmModule->setSourceFileName("ptoas.hivm.official");
  return llvmModule;
}

} // namespace

LogicalResult
translateVPTOModuleToLLVMText(ModuleOp module, llvm::raw_ostream &os,
                              const VPTOEmissionOptions &options,
                              llvm::raw_ostream &diagOS) {
  llvm::LLVMContext llvmContext;
  auto llvmModule = buildLLVMModuleFromVPTO(module, llvmContext, options, diagOS);
  if (!llvmModule)
    return failure();
  llvmModule->print(os, nullptr);
  return success();
}

LogicalResult
translateVPTOModuleToLLVMBitcode(ModuleOp module, llvm::raw_ostream &os,
                                 const VPTOEmissionOptions &options,
                                 llvm::raw_ostream &diagOS) {
  llvm::LLVMContext llvmContext;
  auto llvmModule = buildLLVMModuleFromVPTO(module, llvmContext, options, diagOS);
  if (!llvmModule)
    return failure();
  llvm::WriteBitcodeToFile(*llvmModule, os);
  return success();
}

} // namespace mlir::pto

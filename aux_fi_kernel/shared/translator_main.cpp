// Standalone driver for the upstream Buddy AME dialect and lower-ame pass.
#include "Dialect/AME/AMEDialect.h"
#include "Dialect/AME/Transform.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Parser/Parser.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Target/LLVMIR/Export.h"
#include "mlir/Target/LLVMIR/Dialect/Builtin/BuiltinToLLVMIRTranslation.h"
#include "mlir/Target/LLVMIR/Dialect/LLVMIR/LLVMToLLVMIRTranslation.h"
#include "llvm/IR/LLVMContext.h"
#include "llvm/IR/Module.h"
#include "llvm/IR/Verifier.h"
#include "llvm/Support/raw_ostream.h"

int main(int argc, char **argv) {
  if (argc != 2) return 2;
  mlir::DialectRegistry registry;
  registry.insert<::buddy::ame::AMEDialect, mlir::LLVM::LLVMDialect>();
  mlir::registerBuiltinDialectTranslation(registry);
  mlir::registerLLVMDialectTranslation(registry);
  mlir::MLIRContext context(registry);
  auto module = mlir::parseSourceFile<mlir::ModuleOp>(argv[1], &context);
  if (!module) return 3;
  mlir::PassManager pm(&context);
  pm.addPass(::buddy::ame::createLegalizeForLLVMExportPass());
  if (mlir::failed(pm.run(*module))) return 4;
  llvm::LLVMContext llctx;
  auto result = mlir::translateModuleToLLVMIR(*module, llctx);
  if (!result || llvm::verifyModule(*result, &llvm::errs())) return 5;
  result->print(llvm::outs(), nullptr);
  return 0;
}

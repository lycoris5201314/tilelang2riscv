# 编译与复测

## 依赖与范围

需要已有的 RuyiAI AME LLVM/Buddy 轻量翻译驱动、RISC-V clang、AME_gem5 和 CPU PyTorch 环境；版本/可执行文件 SHA256 见 [toolchain.json](evidence/toolchain.json)。本包不下载或重建工具链，不保证上游任意最新版可直接接收这些 IR。

沿用项目根目录中的以下安装位置：

- work/ame-tuning/build/bin/ame-tuning-translate 和 llc。
- AME_gen5/toolchain/install/bin/clang。
- AME_gen5/build/RISCV/gem5.fast 和 example/ame_config.py。
- AME_gen5/example/common 的启动、链接及运行时头文件。
- .venv-cpu 中的 numpy、torch。

shared/translator_main.cpp 和 translator_CMakeLists.txt 保留轻量翻译器构建入口供审阅。AME dialect 定义和降级 pass 来自固定 Buddy 提交；这里不是用标准上游 mlir-opt 直接编译。shared/bench_round3.py、guest.c、runtime_direct.c、embed.S 和 RVV 头文件为当前本地驱动的原始快照。bench_round3.py 包含同驱动历史上共享的 Sinkhorn 分支；本包复测入口只提供 aux 用例。

所有命令在 WSL 执行。把本仓库放在项目内，先设置下列示例路径，按实际仓库位置修改 AUX。所有输出必须位于 PROJECT_ROOT 中。

```bash
PROJECT_ROOT=/home/sun/RuYi_AI_RISCV
AUX="$PROJECT_ROOT/work/aux-fi-github-publish-20261127/repository/aux_fi_kernel"
```

## 只编译

```bash
python3 -B "$AUX/tools/compile.py" r3/aux_codex32_tuasm   --project-root "$PROJECT_ROOT"   --out "$PROJECT_ROOT/outputs/aux_publish_compile/tu32"
```

输出 kernel.ll、kernel.s、kernel.o，以及需要时的 helper.s / helper.o；commands.json 记录实际参数。这一步不运行模拟器，尚未生成最终客体 ELF。

编译参数保留每版 flags.json / helper.flags.json / opt.json。MLIR 降级后用 llc 的 +xame,+xame-gem5 生成对象；RVV helper 使用 rv64gcv_xxiangshanztt / lp64d。共享最小 RVV 头文件随包保存。核内源文件保持不变。

## 生成同份随机输入、链接 ELF、gem5 运行并逐元素核验

```bash
"$PROJECT_ROOT/.venv-cpu/bin/python" -B "$AUX/tools/reproduce.py"   r3/aux_codex_glm_e4_pop64 a_glm_e4_64k a_glm_e4_64k90   --project-root "$PROJECT_ROOT"   --out "$PROJECT_ROOT/outputs/aux_publish_reproduce/glm_e4"

"$PROJECT_ROOT/.venv-cpu/bin/python" -B "$AUX/tools/reproduce.py"   r3/aux_codex32_tuasm a_scale64k a_scale64k90   --project-root "$PROJECT_ROOT"   --out "$PROJECT_ROOT/outputs/aux_publish_reproduce/tu32"
```

脚本复用原始随机生成规则与 PyTorch 参考，先要求新生成的输入/参考 SHA256 与已归档的相应用例一致，再执行编译、链接、三次计时、完整输出及边界检查。输入、ELF、IR、汇编、模拟器日志和结果均写入指定输出目录。大规模 gem5 可能耗时较长。

复测脚本仅接受 r3 源码包，r1/r2 先使用只编译入口；历史分桶等版本需要配套旧驱动的工作区容量约定。它使用冻结的 direct-guards-v5 驱动。原始第一/二轮和第三轮 v3 性能表保持历史口径；用新驱动复跑旧版本会产生新的周期，不能声称重现旧驱动表中的数字。链接路径、工具版本、输入形状或代码布局变化，也可能改变 gem5 周期。

通用入口只支持 cases_round3.json 中 generic_generator=true 的已登记输入。人工构造的掩码位、极端负数等边界保留其历史核验记录，不会用随机输入冒充重放。GLM 版本强制 E<=4。实验性大专家版本限定 E<=1025、路由总数<=INT32_MAX；这只是本次验证域，不是通用产品参数上限。

## 完整性检查

```bash
python3 -B "$AUX/tools/verify_package.py"
```

核对文件 SHA256、每版源码与结果的对应关系、三次周期中位数和所有对比百分比。它检查归档包的一致性，不会重新模拟全部历史实验。

原始291回归摘要按版本保存；性能测试本身也做完整输出验证。没有完整291记录的版本已在总结中标出，不能因为其他版本通过就推定本版本也跑过。

发布时验证：4 个代表版本经本包编译入口通过；GLM 短输入、TU32 的33路由尾部、unroll16 的129路由边界经本包复测入口完成 gem5 运行并通过完整输出比较。详见 [publication_checks.json](evidence/publication_checks.json)。

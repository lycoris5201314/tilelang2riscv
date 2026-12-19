# 复现 aux_fi 的 gem5 单例测试

## 环境

- Linux、Python 3.10 以上、GNU readelf，以及已构建的 [AME_gem5](https://github.com/OpenXiangShan/AME_gem5/tree/6677b2c8f6e76363050427009d47c5481f9e53bf)。使用该仓库的 RISC-V gem5.fast、example/ame_config.py、裸机启动与链接脚本、m5op.S、libgcc.a 和 toolchain/install/bin 下的 Clang 21.0.0git 与 llvm-objdump。二进制不随包分发。版本与文件摘要见 [scope.json](evidence/scope.json)。
- [TileKernels](https://github.com/deepseek-ai/TileKernels/tree/36d9e45d38e204ebb87e6f6e833821eee0482fe5) 的 `tile_kernels/testing/generator.py` 中的 `generate_topk_idx` 按 CPU 设备适配。使用 `torch.manual_seed(20261202)`，生成形状 [4001×8,9×8] 的 bfloat16 随机分数，取未排序 top-2。大于等于 9 的编号替换成 −1，删除两个位置都无效的整行。CPU 参考为同提交的 `tile_kernels/torch/moe.py` 中的 `aux_fi`，q=1。
- 为避免不同版本 topk 的同分排序变化，`harness/routes.b85` 无损保存冻结编号。原值加 1 后按字节压缩，脚本还原为 little-endian int64 并校验 SHA-256。`case.json` 中保存 CPU 参考的精确 FP32 字节，脚本还用整型独立重算。大体积 ELF、工具链、原始跟踪和其他工作目录不在仓库内。
- 直编来自 [tilelang-riscv](https://github.com/RuyiAI-Stack/tilelang-riscv/tree/23984e73683976e956a75339c8a0ee0881e18d0f) 和 [Buddy](https://github.com/buddy-compiler/buddy-mlir/tree/bdce02a27af8f62708dbe60b60d308fdc31e7c58)，入口为 `get_aux_fi_kernel.get_tir(2,9,1)`。保留 LLVM 生成的 [kernel.s](baseline/kernel.s)。本复现从该汇编开始，不依赖重新构建 TileLang。Clang 21 汇编时略去其无法解析的 LLVM 24 架构属性行，指定 `-mno-relax`，避免调用缩短四字节。ELF 属性与原构建可不同，链接后的完整反汇编已比对一致。

## 运行

在当前目录设置 `GEM5` 为已构建的仓库根目录。每个目标使用一个尚不存在的输出目录。

```bash
export GEM5=/path/to/AME_gem5
python3 -B run.py "$GEM5" baseline runs/baseline
python3 -B run.py "$GEM5" pop9_split32 runs/pop9_split32
for src in versions/*
do
  name=$(basename "$src")
  python3 -B run.py "$GEM5" "$name" "all-runs/$name" || exit 1
done
```

脚本会核对输入、编译内核与 ABI 包装、链接原始计时驱动、检查目标文件及 ELF、启动 gem5、核对三次全量输出、保护区和输入，再打印包含全部周期和误差的 JSON。目标目录保留命令、反汇编、日志、周期包和 m5out。`cycles-output.bin` 的小端布局是 3 个 uint64 周期和 3×9 个 FP32 输出。`system.cpu.numCycles` 覆盖更宽的统计窗，仅作辅助校验。

三次调用均使用同一份已嵌入的输入。输出目录、命令行长度和代码地址可能影响模拟的访存状态。曾在另一长度路径下复测基线得到 8,043,724 / 8,041,681 / 8,038,921，未替换正式数字。发布前把工作路径固定为绝对路径长 58 个 ASCII 字符，基线和所有发布版的周期包逐字节复现。为复核原始周期可运行以下示例，要求当前路径长度能容纳等长的输出目录。

```bash
python3 -B - "$GEM5" <<'PY'
import pathlib, subprocess, sys
root=pathlib.Path.cwd()
names=["baseline"]+sorted(p.name for p in (root/"versions").iterdir())
for i,name in enumerate(names):
    path=root/("recheck%02d"%i)
    total=len(str(path).encode())
    if total>58: raise SystemExit("Use a shorter working path")
    path=path.with_name(path.name+"_"*(58-total))
    subprocess.run([sys.executable,"-B","run.py",sys.argv[1],name,str(path)],check=True)
PY
```

## 运行边界

- 公开支持的是本次冻结的连续路由表。非负专家编号须小于 E，计数不得溢出 int32，q 为正。额外 E4 检查不计入正式分数。对照其他任务需要重新冻结输入和测量协议。
- 机器码检查覆盖内核对象、包装、最终链接代码、向量操作数及可执行段范围。启动代码、文件回传、m5 统计伪指令与 rdcycle 属于 gem5 测试驱动。测试 ELF 不能原样当成 cmodel 固件。未做 cmodel 运行、RTL 认证或实芯片测量。
- 内核采用逐版手写 C 和 RVV 内联汇编，保留 MLIR 的外部描述符接口。逐版 `build.json` 列出编译单元及单独参数。个别旧移植文件开头的准备阶段注释保留自实测前的源码，实际验收以各版 `result.json`、`isa_audit.json` 和 `evidence/publication_checks.json` 为准。
- 只有达到门槛的 11 版和基线在本目录提供构建入口。其余实验通过 [比较记录](evidence/comparisons.json) 查阅改动、三次测量、输出包和源文件哈希。每版证据中的原路径 `r1`、`r2`、`r3` 均相对于 [原版目录](../aux_fi_inst_gem5/versions/)。

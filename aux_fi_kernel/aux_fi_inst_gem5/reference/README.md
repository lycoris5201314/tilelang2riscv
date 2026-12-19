# 原算子参考

保留 TileKernels 提交 36d9e45d38e204ebb87e6f6e833821eee0482fe5 的原始文件及许可证。

- aux_fi_kernel.py：原 TileLang 源码。
- moe.py：原 PyTorch CPU 参考，其中 aux_fi 为本任务的比较标准。
- TileKernels_LICENSE：上游许可证。

原文件保持字节不变。公开输入为 [N,K] 的 int64 专家编号，输出为 [E] 的 float32；原专门用例是 K=3、E=4，大规模扩展同时测 K=8、E=256 等形状。

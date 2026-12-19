# tilelang2riscv

算子在 RISC-V / AME_gem5 上的实现、验证与性能优化记录。

- [sinkhorn_kernel](sinkhorn_kernel/)：26个已验收优化版本、纯AME基线、逐版性能总结与复现说明。
- [aux_fi_kernel](aux_fi_kernel/) 收录[原 gem5 版本](aux_fi_kernel/aux_fi_inst_gem5/)及[按 cmodel 支持指令改写、在 gem5 实测的 11 个优化里程碑](aux_fi_kernel/aux_fi_inst_cmode/性能与版本总结.md)。

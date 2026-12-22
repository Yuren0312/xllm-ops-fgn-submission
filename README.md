# FusedGatedInjectGroupRmsNorm — Ascend Atlas 800T A3 算子提交（R13-S6 终态）

个人代码仓（供 Ascend-CANN 验收）：`Yuren0312/xllm-ops-fgn-submission`，分支 `main`，commit = 本仓 main 最新提交。
公开 PR：https://github.com/xLLM-AI/xllm-ops/pull/166 （fork 分支 `Yuren0312/xllm-ops:feat/fused_gated_inject_group_rms_norm`）。
访问说明：GitHub 账号 Ascend-CANN 为组织账号，个人仓无法按协作者邀请（API 404）；本仓已设为 public，任何账号可直接读取。

## 内容

| 路径 | 说明 |
|---|---|
| `xllm_ops/fused_gated_inject_group_rms_norm/` | 算子完整源码（23 文件：op_host / tiling / op_kernel / aclnn / CMake / tests / docs），R13-S6 终态，README 列编译安装调用自验命令 |
| `task_submission/` | 交付七件套（R13-S6 回填版）：1_自验证步骤说明、2.1/2.2 精度、3.1/3.2 性能、4.1/4.2 内存 |
| `交付件/01_算子设计文档_FusedGatedInjectGroupRmsNorm.md` | §4-1 算子设计文档（功能说明、接口设计、核心优化思路、验证方法） |
| `交付件/04_自测报告_R13S6_终态.md` | §4-3 自测报告（S6 终态，达标） |

## 自验结果（R13-S6 终态，2026-12-22，Ascend Atlas 800T A3 单卡独占）

- 精度：官方 66/66 PASS（verify_066.json sha16 `f96bc83490be7152`，VERIFY_EXIT=0）
- 性能：16/16 全过，n_pass 16/16 — vs torch_npu 均值 7.843×（逐项 5.832–10.258×）；vs vllm-ascend 均值 2.128×（逐项 1.640–2.598×）
- 内存：ACLNN `GetWorkspaceSize` 探针 7 模式全 0（WORKSPACESIZE_ACLNN=0）
- 交付头 sha16：main.h `3d8783d3961526cf`（20,416 B）；三 kernel .o `0bb71a6909139612` / `84211fd0ae107c1d` / `9e018f2b554c6947`；vendor lib 87,984 B（INJ_HIT=15）

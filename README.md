# FusedGatedInjectGroupRmsNorm — Ascend Atlas 800T A3 算子提交（私仓）

个人代码仓（私仓，供 Ascend-CANN 验收）：`Yuren0312/xllm-ops-fgn-submission`，分支 `main`。
公开 PR：https://github.com/xLLM-AI/xllm-ops/pull/166 （fork 分支 `Yuren0312/xllm-ops:feat/fused_gated_inject_group_rms_norm`）。

## 内容

| 路径 | 说明 |
|---|---|
| `xllm_ops/fused_gated_inject_group_rms_norm/` | 算子完整源码（op_host / tiling / op_kernel / aclnn / CMake / tests），对应上游 `xLLM-AI/xllm-ops` 的 `xllm_ops/fused_gated_inject_group_rms_norm/` 目录；README 与 PR #166 分支同版（含 ACLNN 实测 workspace 512 B 更正） |
| `task_submission/` | 交付七件套：1_自验证步骤说明、2.1/2.2 精度报告+日志、3.1/3.2 性能报告+日志、4.1/4.2 内存报告+日志（C 轮回填版） |

## 自验结果（Ascend 910 A3，2026-12-19，单卡独占）

- 精度：官方 66/66 用例 PASS（verify_066.json sha16 `e0d25595bb1b5ea8`，matched_ratio 全 1.0，max_abs ≤ 0.03125）；另自造 6 个边界例 6/6 PASS（72/72 双证，见算子科 neg6_D03 回执）
- 性能：16/16 例实测完成；vs torch_npu 常规组合基线均值 3.445x；vs vllm-ascend 基线均值 0.935x（0/16 达标 vllm 门槛，照实报）
- 内存：ACLNN 直调实测 WORKSPACESIZE=512 B 恒定（空张量 0 B，探针额外分配 208–1,024 B）；源码字面置 0 与运行时 512 B 不一致照实，4.1/4.2 照实记「不通过（实测 512 B 非 0）」；禁引「workspace=0 已达标」
- 新核三颗 .o sha16：`f8a14031f2938b87` / `68155aafe20f9e4a` / `f0c36f3d7a87afe4`；lib `63b74e7070785ca4`
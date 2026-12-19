# FusedGatedInjectGroupRmsNorm — Ascend Atlas 800T A3 算子提交（私仓）

个人代码仓（私仓，供 Ascend-CANN 验收）：`Yuren0312/xllm-ops-fgn-submission`，分支 `main`。

## 内容

| 路径 | 说明 |
|---|---|
| `xllm_ops/fused_gated_inject_group_rms_norm/` | 算子完整源码（op_host / tiling / op_kernel / aclnn / CMake / tests），对应上游 `xLLM-AI/xllm-ops` 的 `xllm_ops/fused_gated_inject_group_rms_norm/` 目录 |
| `xllm_ops/fused_gated_inject_group_rms_norm/README.md` | 编译 / 安装 / 调用 / 自验命令 |
| `task_submission/` | 交付七件套：1_自验证步骤说明、2.1/2.2 精度报告+日志、3.1/3.2 性能报告+日志、4.1/4.2 内存报告+日志 |

## 自验结果（Ascend 910 A3，2026-12-19）

- 精度：66/66 用例 PASS（VERIFY_EXIT=0，matched_ratio 全 1.0，max_abs ≤ 0.03125）
- 新核三颗 .o sha16：`f8a14031f2938b87` / `68155aafe20f9e4a` / `f0c36f3d7a87afe4`；lib `63b74e7070785ca4`
- 上游 PR：`xLLM-AI/xllm-ops`（fork 分支见 `Yuren0312/xllm-ops`）
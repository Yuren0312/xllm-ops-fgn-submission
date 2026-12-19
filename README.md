# xllm-ops-fgn-submission

Private submission workspace for the Ascend Atlas 800T A3 custom operator **fused_gated_inject_group_rms_norm** (target upstream: `xLLM-AI/xllm-ops` → `xllm_ops/fused_gated_inject_group_rms_norm`).

## 内容

```
xllm-ops-fgn-submission/
├── README.md                             # 本文件
├── 提交说明.md                            # 任务广场「提交验收【说明】」同文
├── xllm_ops/fused_gated_inject_group_rms_norm/   # 待验收算子源码（与上游 PR #166 同一份）
└── task_submission/                      # 任务书 §4 交付件（7 件，2026-12-19 A3 实测终版回填）
    ├── 1_自验证步骤说明.md
    ├── 2.1_精度自验证报告.xlsx   ├── 2.2_精度自验证日志.log
    ├── 3.1_性能自验证报告.xlsx   ├── 3.2_性能自验证日志.log
    ├── 4.1_内存自验证报告.xlsx   ├── 4.2_内存自验证日志.log
```

## 待验收代码地址

- 私仓：https://github.com/Yuren0312/xllm-ops-fgn-submission ｜ 分支 `main` ｜ commit：本目录本次提交（`git log` / 网页 Commits 第一条）
- 上游 PR：https://github.com/xLLM-AI/xllm-ops/pull/166 （fork `Yuren0312/xllm-ops` 分支 `feat/fused_gated_inject_group_rms_norm`，head `5171313e5c3355261b71ff1d0f976c7d3da2cb7e`）
- 算子目录：`xllm_ops/fused_gated_inject_group_rms_norm/`
- 目标硬件：Ascend Atlas 800T A3（`ascend910_93`）；实测环境：CANN 9.2.1 / PyTorch 2.10.0+cpu / torch_npu 2.10.0.post7 / Python 3.12.16（2026-12-19，host f6bbda2af718；构建目录 build_fgn）

## 编译 / 安装 / 调用 / 自验

见 `xllm_ops/fused_gated_inject_group_rms_norm/README.md` 与 `task_submission/1_自验证步骤说明.md`。

## 口径

数值以 `task_submission/` 报告与同仓原始日志为准；未实测项不写「已过」。
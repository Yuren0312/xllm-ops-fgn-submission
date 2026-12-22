# FusedGatedInjectGroupRmsNorm · 算子设计文档（R13-S6 终态）

Yuren0312｜2026-12-22｜§4-1 算子设计文档｜交付头 R13-S6（`main.h` sha256前16 `3d8783d3961526cf`，20,416 B）
详细版 39,292 B 留档：`交付件\impl\fused_gated_inject_group_rms_norm\docs\zh\fused_gated_inject_group_rms_norm.md`

## 1 功能说明

`FusedGatedInjectGroupRmsNorm` 把「多流门控残差注入」与「逐流分组 RMSNorm」融合为单内核，一次读出 residual 同时产出 `residual_out` 与 `normed`：

```
residual_out[t,h,:] = residual[t,h,:] + gate[t,h] * output[t,:]
normed[t,h,:]       = RMSNorm_group(residual_out[t,h,:]) * (weight[h,:] + (addGammaOffset ? 1 : 0))
RMSNorm_group(x)    = x / sqrt(mean(x^2) + epsilon)
```

- 输入：`residual[..., H*G]`、`output[..., G]`（沿流维 H 广播）、`gate[..., H]`（每 token 每流一个标量）、`weight[H*G]`（1-D affine gamma）
- 输出：`normed`、`residual_out`（均与 residual 同 shape/dtype，独立分配）
- 属性：`epsilon`（默认 1e-6）、`addGammaOffset`（true＝gamma=weight+1，false＝gamma=weight）
- dtype：bfloat16／float16／float32，输入输出同 dtype；内部规约与乘加在 FLOAT32 域执行

## 2 接口设计

- aclnn 两段式接口（`op_host/op_api/aclnn_fused_gated_inject_group_rms_norm.h`）：
  - `aclnnStatus aclnnFusedGatedInjectGroupRmsNormGetWorkspaceSize(const aclTensor* residual, const aclTensor* output, const aclTensor* gate, const aclTensor* weight, double epsilon, bool addGammaOffset, const aclTensor* normedOut, const aclTensor* residualOutOut, uint64_t* workspaceSize, aclOpExecutor** executor)`
  - `aclnnStatus aclnnFusedGatedInjectGroupRmsNorm(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor, aclrtStream stream)`
- **workspaceSize 恒为 0**（`aclnn_…cpp` L210–211 `*workspaceSize = 0;`；tiling 两分支 `workspaces[0] = 0;`；kernel 三入口 `(void)workspace;`）→ 运行期零额外 HBM 工作区
- 参数校验（host InferShape/Tiling）：rank≥2、weight 为 1D、前导维匹配、`width == num_streams * group_size`、dtype 一致；空张量（num_tokens==0）直接成功返回
- 支持动态 shape / 动态 rank；随 `aclrtStream` 异步执行

## 3 目标硬件与软件栈

Atlas 800T A3（ascend910_93，1 NPU 单卡独占 `ASCEND_RT_VISIBLE_DEVICES=0`）；CANN 9.2.1（V100R001C12SPC002B201）；PyTorch 2.10.0+cpu；torch_npu 2.10.0.post7；Python 3.12.16；npu-smi 26.1.1

## 4 算法与分块设计

- 问题形状：`[..., H*G]`，H = num_streams ∈ {2,4,8}；G = group_size ∈ {2560, 3072, 3584, 4096, 5120}，另覆盖非 32B 对齐尾部（如 195）与超宽维（8192）
- 按 (token, 流) 切分任务：每个 (t, h) 独立求 `residual_out`，对其 G 维分组归约（FP32 累加）求 `mean(x^2)`，再乘 gamma/gate 回写
- 非 2 的幂维（3072/3584/4096/5120）独立寻址、不要求 G 为 2 的幂或 32B 对齐
- `output[t,:]` 被 H 个流共享（多流复用读），`gate[t,h]` 为标量乘；gamma 驻 UB 复用（gamma UB cache）

## 5 核心优化思路

### 5.1 非 2 的幂维高效访存（对齐折叠 → 归约折叠泛化）

- 对齐折叠（aligned fold，R02a 起）：把 G 维按 32B 对齐块切分并折叠为等宽块 + 尾部块，消除非对齐/非 2 幂维的标量尾处理
- **R13-S6 归约折叠泛化**：把折叠策略从部分例推广到全部 16 例（非 dim 例也吃到折叠收益）；相对 S3，16 例中 15 例 −5.7%…−15.5%，dim4096_t1024_h4 由 84.18 → **74.16 µs（−11.9%）**，16/16 例全正收益；16/16 例全过门限

### 5.2 多流高效访存

- 多流（H 流）共享 `output[t,:]`：一次读入、H 流复用；`gate[t,h]` 标量乘融入残差注入
- 单次读 `residual` 同时产出 `residual_out` 与 `normed`（融合省去一遍 HBM 读写）
- gamma 驻 UB 复用（`ubcache`，R09 起；R11-A 扩缓存生效范围），避免 weight/gamma 重复从 HBM 读取：单 (t,h) 流量 **4G → 3G**
- 去每流 `PipeBarrier<PIPE_ALL>`（R07），减少流水线空泡

### 5.3 HBM 带宽逼近设计

- 运行期**零 HBM workspace**（192–211 行链路同上），全部中间量驻 UB → 无额外 HBM 往返
- 目标：把 16 例的设备侧耗时压到接近「HBM 读 residual/output/gate/weight + 写 normed/residual_out」的理论下界；实测 vs vllm-ascend 单核融合基线均值 **2.128×**（1.640–2.598×），vs torch_npu 组合基线均值 **7.843×**（5.832–10.258×）
- 未测口径（照实）：每例有效带宽 GB/s 与理论峰值占比未单独出表，不写数字

## 6 优化演进与实测（16 固定例，vs torch_npu 均值／vs vllm-ascend 均值）

| 轮次 | 改法 | 结果 |
|---|---|---|
| R02a-fix2 | 对齐折叠 | 4.155／1.124（6/16、0/16） |
| R04 | GetWorkspaceSize 512B→0 | 探针全 0 |
| R07 | 去每流 PipeBarrier<PIPE_ALL> | 5.164／1.397（13/16、3/16） |
| R09 | gamma 驻 UB 复用 | 5.109／1.382（11/16、2/16） |
| R11-A | 扩 ubcache 生效范围 | 5.400／1.462（13/16、7/16，n_pass 5/16） |
| **R13-S6（终态）** | **归约折叠泛化** | **7.843／2.128（16/16、16/16，n_pass 16/16 达标）** |

## 7 验证方法

1. 编译安装：`bash build.sh --pkg --ops="fused_gated_inject_group_rms_norm" --soc="ascend910_93"`；产物三 .o sha16 `0bb71a6909139612`／`84211fd0ae107c1d`／`9e018f2b554c6947`
2. 精度（66 例）：`pytest -q tests/test_fused_gated_inject_group_rms_norm.py -s` + `verify_against_golden.py` → **66/66 PASS**，VERIFY_EXIT=0，verify_066.json sha16 `f96bc83490be7152`；容差 BF16 2^-7／FP16 2^-8／FP32 2^-13、matched_ratio≥0.99
3. 性能（16 例）：`bench_fused_gated_inject_group_rms_norm.py --warmup 15 --iters 30`，torch_npu.profiler kernel_details.csv Device Duration(us)；门限 torch 逐例≥4.5× 且均值≥6.0×、vllm 逐例≥1.50× 且均值≥1.80× → **16/16 全过**；五跑复测一致（7.840–7.851／2.127–2.130）
4. 内存/workspace：aclnn 探针 7 模式全 `WORKSPACESIZE_ACLNN=0`（`30cdabc2` 5 模式＋`23a2dd24` 扩 2 模式 7/7）
5. 报告件：`2.1/2.2` 精度、`3.1/3.2` 性能、`4.1/4.2` 内存；自验步骤见 `1_自验证步骤说明.md`

## 8 复现与文件清单

- 源码：`xllm_ops/fused_gated_inject_group_rms_norm/`（23 文件：CMakeLists／README／docs／op_host／op_kernel／tests）
- 交付头 sha16：main.h `3d8783d3961526cf`（20,416 B）／base.h `eca2634d1528827d`（8,982 B）／pair.h `abf73d220b4fa600`（9,617 B）／split_d.h `e8f1e0a43a349248`（10,881 B）／kernel.cpp `259b32c9438149b0`／tiling.cpp `53d1f078660b5647`／aclnn.cpp `02bd14bb4648c8d7`
- 私仓：https://github.com/Yuren0312/xllm-ops-fgn-submission ；上游 PR：https://github.com/xLLM-AI/xllm-ops/pull/166
- 复现命令与 7 件套见 `task_submission\1_自验证步骤说明.md`
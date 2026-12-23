# flash-linear-attention-npu 算子 Bug 分析总结

> 数据来源：[open bug issues（author=QXuanYun, label=bug, state=open）](https://github.com/flashserve/flash-linear-attention-npu/issues?q=is%3Aissue+state%3Aopen+label%3Abug+author%3AQXuanYun) 共 **21 单**；[算子清单 docs/op_list.md](https://github.com/flashserve/flash-linear-attention-npu/blob/main/docs/op_list.md)；#1552 专项分析。
> 统计时间：2026-12-22。

## 一、总体画像

- **标签/分支**：21 单全部为 `bug / main / v26.12.0`，提出人 `QXuanYun`；截至统计时均处于 open 状态（仅 #1575 有 3 条讨论记录）。
- **统一环境**：Ascend 950PR（`Ascend950PR_9579`，`arch35` / `DAV_3510`）、CANN 9.2.1、PyTorch 2.12.0、torch_npu 2.12.0、ATK 26.11.11，精度比较器 `mixed_tolerance_bm`（FP32 默认 `rtol=9.77e-4`、`atol=1.53e-5`、`matched_ratio>=0.99`，双界守卫 `|err|<=0.01 || |err|<=32*ULP`）。
- **源码基线**：实测基线 commit `f589e5b4f8bbd2c5f2cc51d8b33128eceb22e4bf`，逐行核对上游 `main@b5397b52ed`，绝大多数缺陷在当前 main 仍存在；评测主要基于 1,000 例正式集 + 独立聚焦轮 A/B 对照。
- **涉及范围**：12 个算子（含 2 个跨算子的文档 issue），覆盖 GDN / KDA / CausalConv1d 前向、反向及独立门控算子。
- **最大共性**：9/21 单本质是「**FP32 输出契约 vs BF16 中间 workspace / 阶段接口写回**」失配，在正负相消或长链归约下被放大；其余集中在边界条件（尾块、掩码、屏障、哨兵值、布局推断）与测试标杆/文档缺陷。

## 二、算子清单（按算子聚合，共 12 个）

| # | 算子 / 入口 | Issue | 核心 Bug 场景 | 受影响输出与规模 | 是否日落 |
|---|---|---|---|---|---|
| 1 | `npu_chunk_gated_delta_rule_fwd`（chunk32） | #1549 | `FixpipeHalfBf16` 把 `scale==0.f` 当"不缩放"哨兵 | `o` 在 `scale=±0.0` 输出未缩放原值；16/1000 FAIL（+4 潜伏） | 否 |
| 2 | `npu_causal_conv1d_bwd` | #1550 | SiLU/Swish 反向直算 `(d+y·e)/d²`，`y≤-84.29` FP32 溢出 | `dx/dw/db` 全 NaN；30/1000 FAIL（`-84.29~-44.36` 隐性下溢） | 否 |
| 3 | `npu_kda_gate_cumsum` | #1551、#1574 | `H==T>1` head-major 被 shape 启发式误判为 sequence-major 转置错读；raw FP32 无补偿顺序累加吞并微增量 | `gk`；65+35/1000 FAIL（+1 潜伏），`max_abs` 最高 260.45 | **是** |
| 4 | `npu_pre_process_bwd_kernel_merged` | #1552 | L2 `DFX_IN` 漏列 `scale/chunkSize` → `ExecutorCache` 跨调用复用旧 scale | `dhm` 左半 `E_r`；23/1000 FAIL + 37 例静默污染，倒序胜负互换 | 否 |
| 5 | `npu_recurrent_gated_delta_rule` | #1553、#1560 | `RAW_GATE` 朴素 `ln(1+exp(x))` 正尾清零/负尾吞没；api/design 文档与 CPU 标杆未对齐 #1278 的 A5 BF16 state 逐 token 回流 | `state` 12/1000 FAIL（+12 BF16 遮蔽）；500 例 BF16 中 86.8% 受回流差异影响 | 否 |
| 6 | `npu_prepare_wy_repr_bwd_full` | #1554、#1573、#1561 | `C=64` 低精非满尾块 `ProcessKKTA5` 128B UB 被 256B `LoadAlign` 越界宽读、缺奇偶列掩码；`BlockMmadKKT` 将 `K@Kᵀ` 降为 `kType` 写回 UB；README `dw` 头维写反 | `dg=NaN` 26 例（109 个 NaN，跨轮 7 例 PASS→FAIL 翻转）；`scalar_dtype=fp32` 299/517 FAIL；文档 7 处错 | **是** |
| 7 | `npu_chunk_gated_delta_rule_fwd_h` | #1555、#1568 | `V=256` 尾块 `InitConstValue` 后缺 `PIPE_MTE2` 屏障；Preload 漏同步 #1413 FP32 carry + General `v_new_decay/C1 gmH` BF16 截断 | `final_state/v_new`；74 例确认功能损坏 + 确定性翻转；75/1000 FAIL | 否 |
| 8 | `npu_chunk_gated_delta_rule_bwd_finalize` | #1556 | 全局 `CAST_ROUND` 致 `G≤4` `dk` +0.178% 径向外扩偏置；`Stage8VF` 与 `design.md` BF16 截断边界不一致 | `dk/dg` 8/1000 FAIL（聚焦 20/36），`dk` 最大偏差 0.25 | 否 |
| 9 | `npu_prepare_wy_repr_bwd` | #1557、#1575 | CPU 标杆 `high_precision` 下 `dbeta` 两次窄化到 `k.dtype`；13 个 workspace slot + `gmKkt_` 全按 BF16 落盘，`unit-lower-a` 高条件数相消 | 111 例纯 `dbeta` 假 FAIL；8/1000 FAIL（vs 纯 FP64 151/172 FAIL） | **是** |
| 10 | `npu_chunk_bwd_dqkwg` | #1558、#1572、#1561 | 执行器无种子/CPU 升精失配/全非负分布/全局排序；Vector 两次复用 BF16 `gmDg` + Cube 4 路中间积 BF16 落盘；README `dqOut/dkOut` 头维错 | `dg` 852/1000 FAIL（7,713 守卫点）；修标杆前 0/1000 PASS；文档 2 处错 | **是** |
| 11 | `npu_chunk_kda_fwd` | #1559、#1570、#1571 | CPU 参考 FP16 计分溢出产 NaN 且比较器静默 PASS、`use_exp2=False` 漏处理；C64 V2 9 处强制 BF16 阶段接口；V1 FP16 `SCORE_T` 降 BF16 + 四阶段低精 GM 写回 | `final_state`：509/509 非零终态 FAIL（rel_L2 0.17%~0.44%）、94/1000 + 9/13 FAIL；标杆 819,200 NaN | 否 |
| 12 | `npu_chunk_kda_bwd`（V2 优化路径） | #1569 | `Prepare→Dhu` 3 处 GM 中继 + `Dhu` 内部 3 处 BF16 截断，叠加 7 份 BF16 saved cache，经参数归约放大 | `dbeta/dA_log/dDtBias` 763/1000 FAIL，`dA_log` 21 例/43 点触发 `>0.01 & >32-ULP` | 否 |

## 三、Bug 场景分类汇总

1. **低精写回与 FP32 精度超差（9 单）**：#1556、#1568、#1569、#1570、#1571、#1572、#1573、#1574、#1575。
   典型链路：Cube L0C 已 FP32 累加，却经 Fixpipe 按 BF16/FP16 落盘到 GM/UB，随后被 `row_sum − col_sum`、`(dg_B+dg_C)−dg_D`、跨块递推或 `(B,T,K)` 参数归约放大；高条件数相消（`unit-lower-a`、零均值 `randn`、正负抵消序列）是主要触发器。
2. **数值稳定性 / NaN 与非有限污染（3 单）**：#1550 SiLU 极负预激活倒数公式溢出；#1553 朴素 softplus 正尾 `Exp=+Inf` 清零历史状态；#1554 UB 越界宽读使 `0.0×stale(Inf/NaN)` 污染 `dg`。
3. **同步 / 屏障 / 确定性（1 单）**：#1555 `V=256` 宽尾块缺 `PIPE_MTE2`，高列 `v[144:256]` 归零且同输入跨复跑 FAIL/PASS 翻转。
4. **布局推断 / 缓存键 / 哨兵值（3 单）**：#1551 `H==T` 歧义、#1552 缓存键漏标量属性导致同进程跨调用污染、#1549 `0.f` 哨兵吞掉合法 `scale=±0.0`。
5. **测试标杆与文档契约（5 单）**：#1557/#1558/#1559 为 CPU 执行器/参考实现缺陷（假失败、0% 通过、NaN 被静默判 PASS），#1560/#1561 为文档与 #1278 决议、GVA `HK/HV` 头维不一致。

## 四、与日落清单交叉

`docs/op_list.md` 共 37 个算子（GDN 19 / KDA 11 / 卷积 4 / CP 3），其中 **10 个明确标注「已弃用（日落）」**，统一 **2027-01-15（v26.12.0）移除**，且同样适用于不带 `npu_` 前缀的入口：

| 类别 | 日落算子 | 工程名 | 替代算子 |
|---|---|---|---|
| GDN | `npu_chunk_bwd_dqkwg` | `chunk_bwd_dqkwg` | `npu_chunk_gated_delta_rule_bwd` |
| GDN | `npu_chunk_bwd_dv_local` | `chunk_bwd_dv_local` | `npu_chunk_gated_delta_rule_bwd` |
| GDN | `npu_prepare_wy_repr_bwd`（暂缺 README） | `prepare_wy_repr_bwd` | `npu_chunk_gated_delta_rule_bwd` |
| GDN | `npu_prepare_wy_repr_bwd_da` | `prepare_wy_repr_bwd_da` | `npu_chunk_gated_delta_rule_bwd` |
| GDN | `npu_prepare_wy_repr_bwd_full` | `prepare_wy_repr_bwd_full` | `npu_chunk_gated_delta_rule_bwd` |
| GDN | `npu_chunk_local_cumsum` | `chunk_local_cumsum` | `npu_chunk_gated_delta_rule_fwd` |
| GDN | `npu_chunk_scaled_dot_kkt` | `chunk_scaled_dot_kkt` | `npu_chunk_gated_delta_rule_fwd` |
| GDN | `npu_recompute_w_u_fwd` | `recompute_w_u_fwd` | `npu_chunk_gated_delta_rule_fwd` / `..._bwd` |
| KDA | `npu_chunk_kda_bwd_intra`（暂缺 README） | `chunk_kda_bwd_intra` | `npu_chunk_kda_bwd` |
| KDA | `npu_kda_gate_cumsum`（暂缺 README） | `kda_gate_cumsum` | `npu_chunk_kda_fwd` |

另 1 个同日移除的兼容弃用项（未写「日落」字样）：`npu_causal_conv1d`（旧 Host metadata 接口；替代 `causal_conv1d_fn` / `causal_conv1d_update`）。注意 #1550 的 `npu_causal_conv1d_bwd` **不在**弃用清单内。

**交叉结果**：21 个 bug 中有 **9 单（43%）命中 4 个日落算子**：

| 日落算子 | 命中 issue | 场景 |
|---|---|---|
| `npu_chunk_bwd_dqkwg` | #1558、#1572、#1561 | CPU 标杆缺陷、dg 双层 BF16 精度超差、README HK/HV 头维错 |
| `npu_prepare_wy_repr_bwd_full` | #1554、#1573、#1561 | C=64 尾块 UB 越界宽读致 dg=NaN、KKT 低精写回致 dg 超差、README 7 处头维错 |
| `npu_prepare_wy_repr_bwd` | #1557、#1575 | CPU 标杆 dbeta 两次窄化假失败、workspace 全 BF16 写回致 dbeta/dg 超差 |
| `npu_kda_gate_cumsum` | #1551、#1574 | `H==T>1` 布局误判错读、raw FP32 无补偿累加吞并微增量 |

其余 **12 单落在 8 个非日落的活跃算子**：`npu_chunk_gated_delta_rule_fwd`(#1549)、`npu_causal_conv1d_bwd`(#1550)、`npu_pre_process_bwd_kernel_merged`(#1552)、`npu_recurrent_gated_delta_rule`(#1553/#1560)、`npu_chunk_gated_delta_rule_fwd_h`(#1555/#1568)、`npu_chunk_gated_delta_rule_bwd_finalize`(#1556)、`npu_chunk_kda_fwd`(#1559/#1570/#1571)、`npu_chunk_kda_bwd` V2 优化路径(#1569)。

## 五、#1552 专项：是否必须同进程异 scale？多进程并发能否发现？

**结论：不是必须显式构造「异 scale 调用」，但必须满足「同进程、同线程、同缓存键、标量不同」的碰撞条件；多进程并发（每进程独立跑 case）基本发现不了该缺陷。**

### 触发条件

根因是 `aclnnPreProcessBwdKernelMergedGetWorkspaceSize` 的 `L2_DFX_PHASE_1(..., DFX_IN(...))` 漏列 `scale` 与 `chunkSize`，使线程本地 L2 `ExecutorCache`（`InitExecutorCacheThreadLocal` → `CheckCacheable` → `GetFromCache`）的缓存键不含这两个标量。需同时满足：

1. 同一进程、同一线程先后两次调用（缓存为 ThreadLocal 的 `aclOpExecutor*`）；
2. 张量元信息（shape/dtype/format）、gate 模式、`cu_seqlens` 等已入键字段完全一致；
3. 标量 `scale` 不同（`chunkSize` 目前被强拦截为 64，属潜伏项）；
4. 第二次调用错命中前序缓存，跳过 `l0op`/tiling 重建，`tiling_.scale` 冻结为旧值 `scale_prev`。

不要求紧邻两次调用：`#717`（pos=143）隔开 10 次异键调用后仍命中 `#657`（pos=132）的缓存；也不要求专门构造测试——ATK 按分片单进程单线程顺序跑 1,000 例就自然形成 60 例碰撞集，其中 **23 例 FAIL、37 例暗伤静默通过**（`dhm` 右半区 `P_r` 与 scale 无关、稀释误差，加上 `"0":"bf16"` override）。

### 不同调度方式的检出能力

| 运行方式 | 能否复现 | 原因 / 实测证据 |
|---|---|---|
| 每进程跑 1 个 case，多进程并发 | **不能** | 各进程 ThreadLocal cache 独立，等价孤立单跑 `#717`（`job-6`：1 PASS，`E_max=1.0267e-4`，比正式轮 `0.080380` 小 ~783×） |
| 多进程并发，每进程内同线程顺序跑多个 case | **能，但靠进程内顺序碰撞，与并发无关** | 只要某进程内出现「同键异 scale」前后脚即触发；按 case 打散到多进程反而降低命中率 |
| 同进程多线程并发跑多 case | **不稳定** | 各线程 ThreadLocal cache 互不共享，且执行顺序不可控；issue 中稳定复现用的是单进程单线程 |
| 同进程单线程顺序跑 + 正/倒序 A/B | **最可靠** | `job-5` 将 `#602..#717` 倒序：原 5 个 FAIL 全转 PASS、原 5 个 PASS 全转 FAIL，胜负精确互换 |

### 检出注意点与修复

- **容易漏检**：60 例碰撞仅 23 例被判 FAIL，另 37 例已污染但静默通过（25 例含 13~826 个超限点，`E_max` 最高 `0.030109`）。建议专项校验 `dhm[..., 0:128]`（`E_r` 左半区）或去掉 dtype override；覆盖 4 种 gate 模板 × `scale ∈ {0.0, 2^-12, 2^-8, 128^-0.5, 0.25, 1.0}`。
- **潜伏风险**：`chunkSize` 同样漏列，目前因 `chunkSize != 64` 被强拦截未触发；一旦放开多 chunkSize，将连 `workspaceSize` 一起错用旧值，可能引发越界/非法访存。
- **修复**：`DFX_IN` 补齐 `scale, chunkSize`（缓存键 +16 字节），同值调用零性能回退；参考同仓 `aclnn_pre_process_fwd_kernel_merged.cpp:343-345` 与已修复的 `#445`，建议在 CI 增加静态检查，强校验所有手写 `aclnn_*.cpp` 的 `DFX_IN(...)` 与 `GetWorkspaceSize` 形参集合及顺序一致。

## 六、修复优先级与治理建议

- **P0（功能/确定性/非有限，优先修）**：#1554（dg=NaN）、#1555（V=256 尾块屏障缺失/确定性翻转）、#1550（SiLU NaN）、#1551（布局错读）、#1552（缓存污染）、#1549（scale=0 哨兵）。其中 #1555 涉及公共模板 `block_mmad_pingpong_tla_multi.hpp`，修复后须回归所有复用该模板的算子。
- **P1（精度契约治理）**：#1570/#1571/#1572/#1573/#1575/#1569/#1568 需在「升精中间 buffer」与「显式声明混精精度边界」间做产品拍板（#1570 已明确要求二选一）；#1553/#1556/#1574 可直接对齐既有能力（复用 arch22 稳健 softplus、`CAST_RINT`、Neumaier 补偿累加）。
- **P2（先修标杆以去噪）**：#1557/#1558/#1559/#1560/#1561 建议先于内核修复合入，避免假失败掩盖真实问题；#1559 暴露的「CPU 标杆含 NaN 时比较器仍返回 PASS」应补负面单测。
- **日落算子取舍**：9 个相关 bug 距 2027-01-15 移除还有窗口期，短期仍需保障；活跃算子上的 12 单影响延续到替换后的长期版本，应作为修复主线。
- **协作状态**：#1575 曾于 12/18 被按管理规则自动关闭，维护者 `Canzovo` 要求邮件点对点沟通（1037306097@qq.com），作者回复已联系但无回复、问题仍存在，当前为 reopen 状态；其余 20 单暂无维护者回复。

## 附：21 个 Issue 索引

| Issue | 标题 |
|---|---|
| [#1549](https://github.com/flashserve/flash-linear-attention-npu/issues/1549) | ChunkGatedDeltaRuleFwd (arch35 chunk32) FixpipeHalfBf16 将 scale == 0.f 当作无缩放哨兵，导致显式 scale=±0.0 输出未缩放原值 |
| [#1550](https://github.com/flashserve/flash-linear-attention-npu/issues/1550) | CausalConv1dBwd ApplySiluBackward(One) 直接计算 (d+y*e)/d^2，有限极负预激活下 FP32 溢出产出 NaN 污染 dx/dw/db |
| [#1551](https://github.com/flashserve/flash-linear-attention-npu/issues/1551) | KdaGateCumsum L0 op_api 缺失显式布局标志，tiling 在独立 head-major H==T>1 输入上误判 sequence-major 导致转置错读 |
| [#1552](https://github.com/flashserve/flash-linear-attention-npu/issues/1552) | aclnnPreProcessBwdKernelMerged 同进程异 scale 调用时 L2_DFX_PHASE_1 的 DFX_IN 漏列 scale/chunkSize 触发 ExecutorCache 复用导致输出 dhm(E_r) 精度失败 |
| [#1553](https://github.com/flashserve/flash-linear-attention-npu/issues/1553) | RecurrentGatedDeltaRule arch35 RAW_GATE 朴素计算 Ln(1+Exp(x)) 未复用 arch22 稳健 softplus，正负尾分别导致状态清零与尾数吞没 |
| [#1554](https://github.com/flashserve/flash-linear-attention-npu/issues/1554) | PrepareWyReprBwdFull arch35 C=64 低精标量尾块 ProcessKKTA5 共享 UB 越界宽读且缺奇偶列掩码，有限输入下输出 dg=NaN |
| [#1555](https://github.com/flashserve/flash-linear-attention-npu/issues/1555) | ChunkGatedDeltaRuleFwdH arch35 V=256 宽尾块缺失 PIPE_MTE2 屏障导致高列状态归零与跨复跑确定性翻转 |
| [#1556](https://github.com/flashserve/flash-linear-attention-npu/issues/1556) | ChunkGatedDeltaRuleBwdFinalize arch35 使用 CAST_ROUND 引起 G<=4 dk 径向偏置，且 Stage8VF 与 design.md 指定标杆存在 BF16 截断边界不一致 |
| [#1557](https://github.com/flashserve/flash-linear-attention-npu/issues/1557) | tests/atk/prepare_wy_repr_bwd CPU 标杆在 high_precision 路径中将 dbeta 标量两次窄化为 k.dtype，导致大量假精度失败 |
| [#1558](https://github.com/flashserve/flash-linear-attention-npu/issues/1558) | tests/atk/chunk_bwd_dqkwg/executor_chunk_bwd_dqkwg.py 存在未设种子随机抽样、CPU 升精失配及非负分布相消放大等标杆缺陷 |
| [#1559](https://github.com/flashserve/flash-linear-attention-npu/issues/1559) | tests/atk/chunk_kda_fwd/executor_chunk_kda_fwd.py 低精参考 _stable_causal_scores 在 FP16 下溢出产 NaN，且 _gate_cumsum 未处理 use_exp2=False |
| [#1560](https://github.com/flashserve/flash-linear-attention-npu/issues/1560) | RecurrentGatedDeltaRule 文档（api.md/design.md）与 ATK CPU 标杆仍未对齐 #1278 确认的 arch35 BF16 state 逐 token 回流行为 |
| [#1561](https://github.com/flashserve/flash-linear-attention-npu/issues/1561) | chunk_bwd_dqkwg 与 prepare_wy_repr_bwd_full 的 README.md 存在多处 GVA 张量头维（HK/HV）文档错误 |
| [#1568](https://github.com/flashserve/flash-linear-attention-npu/issues/1568) | ChunkGatedDeltaRuleFwdH arch35 Preload 遗漏同步 #1413 FP32 状态延续且 General v_new_decay/C1 gmH BF16 截断致 FP32 final_state 精度超差 |
| [#1569](https://github.com/flashserve/flash-linear-attention-npu/issues/1569) | aclnnChunkKdaBwdV2 (arch35) 跨子核 GM 与 Dhu 内部 6 处 BF16 截断经参数归约放大，致 FP32 dbeta/dA_log/dDtBias 大面积精度超差并触发 32-ULP 越界 |
| [#1570](https://github.com/flashserve/flash-linear-attention-npu/issues/1570) | ChunkKdaFwd C64 V2 (aclnnChunkKdaFwdV2 / l0op::KdaFwdV2) 阶段接口强制 BF16 截断注入 FP32 final_state，致全部非零终态用例精度超差 |
| [#1571](https://github.com/flashserve/flash-linear-attention-npu/issues/1571) | ChunkKdaFwd V1 (arch35) FP16 路径强降 SCORE_T 为 BF16 且多阶段低精写回致 FP32 final_state 精度超差 |
| [#1572](https://github.com/flashserve/flash-linear-attention-npu/issues/1572) | ChunkBwdDqkwg (arch35) Vector 两次复用 BF16 gmDg 且 Cube 4 路中间积 BF16 落盘，正负相消下 dg 大面积精度超差 |
| [#1573](https://github.com/flashserve/flash-linear-attention-npu/issues/1573) | PrepareWyReprBwdFull (arch35) BlockMmadKKT 将 K@K^T 以低精 kType 写回 UB，行列相消后导致 FP32 dg 大面积精度超差 |
| [#1574](https://github.com/flashserve/flash-linear-attention-npu/issues/1574) | KdaGateCumsum (arch35) raw FP32 路径使用无补偿顺序累加，高条件数正负相消序列吞并微增量致 gk 精度超差 |
| [#1575](https://github.com/flashserve/flash-linear-attention-npu/issues/1575) | PrepareWyReprBwd (arch35) 跨阶段 dA/KKT workspace 全按 BF16 写回，unit-lower-a 高条件数相消下 FP32 dbeta/dg 精度超差 |

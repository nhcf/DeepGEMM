# DeepGEMM SM80 (A100) W8A8-INT8 MoE 优化 24-PR 渐进式提交指南

- 基础分支：`main` (`09e7d8e`)
- 栈顶分支：`pr24-sm80-prefill-gather-a-moe` (`8b151a4`)
- 提交作者：`aspeedOpsXilai <aspeedOpsXilai@users.noreply.github.com>`
- 远端推送状态：`pr01`–`pr24` 已推送至 `origin`；`pr25-sm80-docs-and-comments` 位于本地分支待审阅后提交

## 24-PR 渐进分支总表

| PR | 分支名 | Commit | 改动规模 | 主题 / 核心知识点 |
|---:|---|---|---:|---|
| 01 | `pr01-sm80-ptx-primitives` | `5cdae60` | 2 files changed, 85 insertions(+) | **feat(sm80): add SM80 PTX async copy, streaming store, and INT8 pack helpers**<br>SM80 `cp.async.cg.shared.global` 16B 零填充旁路、`st.global.cs.v4.u32` 流式写与 `cvt.pack.sat.s8.s32` 饱和打包原语 |
| 02 | `pr02-sm80-mma-swizzle` | `aa5f958` | 1 file changed, 62 insertions(+) | **feat(sm80): add SM80 INT8 MMA wrapper and XOR shared-memory swizzle**<br>`mma.sync.m16n8k32.s8` + `ldmatrix.x4/.x2`；`BLOCK_K=64` 偏移 `(row>>1)&3` 消除 32-Bank 冲突 |
| 03 | `pr03-sm80-plan-scheduler` | `b4c5028` | 2 files changed, 116 insertions(+) | **feat(sm80): add compact expert tile plan kernel and initial heuristics**<br>单 CTA CUB `BlockScan` 前缀和生成专家行区间，二分查找将紧凑块映射回专家 |
| 04 | `pr04-sm80-base-gemm-labeled` | `ddbedb4` | 5 files changed, 341 insertions(+) | **feat(sm80): add staged SM80 INT8 grouped GEMM kernel and Labeled layout API**<br>3-stage `cp.async` 流水与 `sm80_staged_int8_mma`，支持逐行 `Labeled` 无补零调度 |
| 05 | `pr05-sm80-contiguous-masked` | `d4d5aaf` | 5 files changed, 69 insertions(+), 19 deletions(-) | **feat(sm80): support Contiguous and Masked layouts for SM80 INT8 grouped GEMM**<br>支持 `Contiguous` 无效行清零填充与 `Masked` CUDA-Graph 3D 专家网格调度 |
| 06 | `pr06-sm80-compact-nopad` | `3b8dc43` | 5 files changed, 89 insertions(+), 25 deletions(-) | **feat(sm80): add Compact no-pad layout and fused routed epilogue**<br>`Compact` 彻底消除补零空算；`routed` 融合 `route_weights` 加权散射 Epilogue |
| 07 | `pr07-sm80-inline-plan` | `8f882a5` | 4 files changed, 57 insertions(+), 7 deletions(-) | **perf(sm80): fuse compact tile plan into CTA via SMEM BlockScan (InlinePlan)**<br>CTA 片内 ~1 KB SMEM `BlockScan` 直接算路由区间，省去独立 `build_plan` kernel launch |
| 08 | `pr08-sm80-short-k-narrow` | `db6f11e` | 3 files changed, 98 insertions(+), 6 deletions(-) | **perf(sm80): add single-barrier ShortKNarrow GEMM microkernel for decode down-proj**<br>专攻 Decode `K<=256`：`BlockM∈{8,16}, BlockN∈{64,128}`，所有 K stage 一次同步，1 次 barrier |
| 09 | `pr09-sm80-short-k-medium` | `378cbaa` | 3 files changed, 112 insertions(+), 4 deletions(-) | **perf(sm80): add 64x128 ShortK GEMM kernel with swizzled BF16 epilogue**<br>中等 Batch 64×128 8-Warp 短 K 核：SMEM BF16 Swizzle 后 128B 合并写回 |
| 10 | `pr10-sm80-build-moe-route` | `03d2707` | 4 files changed, 146 insertions(+), 1 deletion(-) | **feat(sm80): add warp-aggregated build_moe_route kernel for small-batch decode**<br>单 CTA Warp `__match_any_sync` 路由聚合，小 Batch 一核完成 `inverse/counts` 构表 |
| 11 | `pr11-sm80-compact-moe-route` | `ec2890e` | 3 files changed, 130 insertions(+), 1 deletion(-) | **feat(sm80): add compact_moe_route kernel to drop block-alignment padding**<br>折叠上游 Triton `align_block_size` 冗余 0 填充块，实现零补零块布局 |
| 12 | `pr12-sm80-per-token-quant` | `7901cff` | 5 files changed, 207 insertions(+) | **feat(sm80): add fused per_token_quant_int8 kernel with optional scatter**<br>`uint4` 向量化读取 BF16，位掩码整数规约 `absmax`，可选直接 scatter `TopK` 份 |
| 13 | `pr13-sm80-silu-mul-quant` | `866353c` | 4 files changed, 79 insertions(+) | **feat(sm80): add fused silu_and_mul_quant_int8 kernel with BF16 boundary parity**<br>`__bfloat162float(__float2bfloat16_rn(...))` 精准对齐两阶段 BF16 边界，零中间矩阵写回 |
| 14 | `pr14-sm80-triton-route-reduce` | `29a76ae` | 1 file changed, 146 insertions(+) | **feat(sm80): add Triton compact route compaction and exact FP32 MoE reduction**<br>Triton 紧凑路由去重与严格固定顺序 6-路 FP32 加权归约 |
| 15 | `pr15-sm80-moe-forward` | `f5cf807` | 1 file changed, 53 insertions(+), 1 deletion(-) | **feat(sm80): wire end-to-end sm80_w8a8_moe_forward pipeline with in-place buffer reuse**<br>`xq` 显存原地复用为 `activation`，串联端到端 `sm80_w8a8_moe_forward` |
| 16 | `pr16-sm80-cpp-lut-registry` | `9b9ecfe` | 4 files changed, 266 insertions(+), 19 deletions(-) | **feat(sm80): add C++ O(1) shape-bucketed LUT registry and runtime config override**<br>C++ 按 `(layout, E, N, K, m_max)` 哈希分桶 O(1) LUT 分发，支持运行时覆盖与安全回退 |
| 17 | `pr17-sm80-json-lut-loader` | `b366c1a` | 2 files changed, 101 insertions(+) | **feat(sm80): add JSON LUT loader with automatic SM80 device config discovery**<br>自动识别 GPU 型号并加载 `configs/sm80_int8/<device>/*.json`，支持环境变量关闭/覆盖 |
| 18 | `pr18-sm80-a100-decode-lut-configs` | `bfd53c3` | 3 files changed, 198 insertions(+) | **perf(sm80): add A100-SXM4-80GB decode and mid-batch LUT configs**<br>A100-SXM4-80GB 实测调优 Decode & 中等 Batch JSON 配置（命中 `InlinePlan` 与 `ShortKNarrow`） |
| 19 | `pr19-sm80-prefill-dynamic-smem` | `6f0fffd` | 4 files changed, 194 insertions(+), 2 deletions(-) | **perf(sm80): add 8-warp dynamic-SMEM prefill grouped INT8 GEMM kernel**<br>8-Warp 动态 SMEM（>48 KB，72 KB 2 CTA/SM）+ K 循环外预计算基址消除索引开销 |
| 20 | `pr20-sm80-prefill-double-buf` | `34fc0f4` | 1 file changed, 37 insertions(+), 7 deletions(-) | **perf(sm80): overlap ldmatrix and INT8 MMA with register fragment double buffering**<br>`BLOCK_K==128` 启用寄存器 `a[2]/b[2]` ping-pong 双缓冲重叠 `ldmatrix` 与 MMA |
| 21 | `pr21-sm80-prefill-shortk-cs` | `1f4ccd8` | 2 files changed, 52 insertions(+), 21 deletions(-) | **perf(sm80): add Prefill short-K overlapped drain and streaming store epilogue**<br>短 K 阶梯排空 `cp_async_wait<2/1/0>` 重叠消费 + Epilogue `st.global.cs` 保护 L2 Cache |
| 22 | `pr22-sm80-prefill-l2-swizzle-configs` | `fe4a7ce` | 7 files changed, 36 insertions(+), 12 deletions(-) | **perf(sm80): add 2D L2 cache CTA swizzle for Prefill GEMM and enable A100 Prefill LUT**<br>2D CTA L2 Swizzle（`kGroupM=8` 局部窗）大幅提升权重 L2 复用，补齐 A100 Prefill LUT |
| 23 | `pr23-sm80-prefill-gather-a-gemm` | `52fecd1` | 4 files changed, 48 insertions(+), 17 deletions(-) | **perf(sm80): add GatherA indexed activation load to Prefill INT8 GEMM**<br>`p.route_slots` 在 K 循环外查表按需 gather 激活，循环内保持 100% 连续 128B 访存 |
| 24 | `pr24-sm80-prefill-gather-a-moe` | `8b151a4` | 1 file changed, 58 insertions(+), 1 deletion(-) | **perf(sm80): eliminate 6x activation scatter in Prefill MoE via GatherA**<br>`_write_compact_inverse` 顺手构造 `GatherTokens` 反查表；`rows>4096` 免去 6× 散射写与 L2 冲刷 |

## 最终等价性与 A100 GPU 0 复现验证结果

- **文件等价性**：`pr24-sm80-prefill-gather-a-moe` 与参考实现仓库 全量 22 个改动/新增文件 `diff -u` 差异为 **0**（`DIFF_FAIL=0`）。
- **精度复现（`E=160, H=5120, I=192, Top-6`，NVIDIA A100-SXM4-80GB）**：
  - 4 种 GEMM Layout（Compact / Labeled / Contiguous / Masked）+ Routed：`max_abs = 0.0`
  - `ShortKNarrow` 24 组通用矩阵（`K=128/192/256, BlockM=8/16, BlockN=64/128, InlinePlan=T/F, Routed=T/F`）：`max_abs = 0.0`
  - Decode `sm80_w8a8_moe_forward`（`B=1, 4, 8, 16, 32, 64, 128`，含 CUDA Graph capture & replay）：`max_abs = 0.0`
  - Prefill `sm80_w8a8_moe_forward`（`B=256, 2048, 4096, 8192`）+ `GatherA` vs `Scatter` 位等价：`max_abs = 0.0`
- **性能复现（A100 GPU 0，CUDA Event 中位数）**：
  - Decode `B=64`（CUDA Graph）：`full_moe = 345.4 us`，`down_gemm = 121.1 us`
  - Decode `B=128`（CUDA Graph）：`full_moe = 360.0 us`，`down_gemm = 132.7 us`
  - Prefill `B=4096`（`rows=24576`）：`quant = 47.5 us`，`gate_up = 383.0 us`，`down = 454.0 us`，`full_moe = 1102.5 us`
  - Prefill `B=8192`（`rows=49152`）：`quant = 84.5 us`，`gate_up = 643.3 us`，`down = 834.6 us`，`full_moe = 1920.2 us`

## 后续推送与建 PR 参考命令（待您确认后再执行）

```bash
# 示例：逐个推送全部分支到 origin（仅在需要提 PR 时运行）
git push -u origin pr01-sm80-ptx-primitives pr02-sm80-mma-swizzle ... pr24-sm80-prefill-gather-a-moe
# 或一次性推送：
git push -u origin 'refs/heads/pr*'
```

# Tominer 的 Pearl V4 FP8 实验后端

本分支新增 `tominer fp8`。常规启动、V2/V3 证书检查、矿池配置和原有内核保持不变。新入口通过本机 Unix 套接字与 Pearl Gateway 通信，需要 Gateway 提供 V4 工作和完整父块。此模式没有直接接入旧版 Stratum，不会自动切换算法、连接默认矿池或设置钱包。

## 依赖与构建

Rust 二进制在编译时内嵌 Python 工作程序。运行计算时使用 [Pearl 参考实现](https://github.com/pearl-research-labs/pearl/tree/e43a8ff42a2d87c1f97eb5a18dc78b4d483e00d2) 的 `pearl_gemm`、`miner_base` 和 `pearl_mining`。内核来自仍在开发的 [PR 311](https://github.com/pearl-research-labs/pearl/pull/311)、[PR 581](https://github.com/pearl-research-labs/pearl/pull/581) 和 [PR 598](https://github.com/pearl-research-labs/pearl/pull/598)，依赖已固定到 PR 598 的具体提交。此提交包含 fused A/B noising 的调用方工作区接口；本工作程序已为两侧分配 split-K partial、counter，并为 B 侧分配 Gram 缓冲。PR 598 声明主要是重构，仍未合并；修改 Python 工作程序后需重新编译 Tominer。

在 Linux 上准备近期稳定版 Rust、C/C++ 工具链、Git、uv 和 Python 3.12。Tominer 和 Pearl 的源码目录应当并列，避免嵌套 Cargo 工作区。下列脚本只创建依赖环境，目标目录必须尚不存在。

```bash
cargo build --release --locked -p tominer-daemon
bash fp8/prepare.sh cu13 "$HOME/pearl-v4-cu13"
```

| 选项 | 适用范围 |
| --- | --- |
| `cu13` | 上游 CUDA 13 环境，需匹配驱动。使用上游 uv.lock。 |
| `cu128` | CUDA 12.8 实验配置，使用独立目录、PyTorch 2.10.0 cu128、`nvidia-cutlass-dsl==4.8.0` 的 cu12 库和 `quack-kernels==0.6.5`（覆盖上游对 PyTorch 2.14、CUDA 13 的依赖）。尚未验证 JIT 编译和数值兼容性；不能据此认定驱动 570.86.10 可以运行。 |

安装脚本不改系统驱动。依赖安装、模块导入和成功生成有效证明是三个独立的检查步骤。机器上没有指定虚拟环境时，传入 `--python` 选择解释器。Pearl 主分支的 FP8 grinding 与 jackpot 改动见 [PR 578](https://github.com/pearl-research-labs/pearl/pull/578)；本次核对过上述固定提交与主分支的 `batch_proof.rs`、`unpredictability.rs`、`jackpot_policy.rs` 和 `embedded_cache.rs`，对应文件的 Git blob SHA 一致。这不等于主网已启用 FP8。

### CUDA 12.8 原生内核移植状态

`fp8/cuda128/lottery_fold.cu` 是独立的 SM120 抽签消息折叠内核。输入必须是当前 V4 协议 4 × 128 区域在 **peel/unscale 之前** 的 FP32 累加器；输出每块 16 个小端 u32 字，供 keyed BLAKE3 与门槛比较。对应的 `fp8/cuda128_lottery.py` 提供 CPU 对照、PyTorch CUDA 张量封装和 CPU 端命中筛选。这份代码尚未接入 `worker.py` 的稠密挖矿流程。

在有 CUDA 12.8 nvcc 的 Linux 构建机上，可仅编译内核文件；此命令不运行 GPU：

```bash
bash fp8/cuda128/build.sh
```

开发机缺少 nvcc，目前只有官方 Rust 固定向量对应的 CPU 测试通过，CUDA 源码尚未编译。驱动 570 的完整可用路径仍需移植前量化、承诺哈希、噪声因子、FP8 量化与去噪、带原始累加器抽签和 BF16 peel 的混合 GEMM；当前 `prepare.sh cu128` 覆盖依赖版本不能替代这些原生内核。尤其不能把旧版 BPM 的 V4 16 × 32 FP8 实验核直接当成此 4 × 128 流程。上述各环节完成后还要在用户单独允许时做实卡位级对照与完整证明验证。H200 继续使用同一工程中的上游 SM90 路线，本次没有实卡验证。

### 两台不同驱动共用一份工程（2026-12-22 复核）

结论：**结构上可行，代码里已经按算力分派，但没有一台机器实测过，因此还不能称为“双驱动可用版”。**

已核实的约束：

- 驱动 570.86.10 是 CUDA 12.8 GA 的配套 Linux 驱动（CUDA 12.8 发行说明表 1），并且 CUDA 12.x 的次版本兼容下限是 525.60.13，所以 570.86.10 运行 CUDA 12.8 运行时与 `sm_120` 内核在版本关系上是成立的。
- CUDA 13.x 的次版本兼容下限是 **580**，590/595 分支分别对应 CUDA 13.1/13.2。因此驱动 570.86.10 **不能**跑上游 cu13 环境；H200 的 595.71.05 可以。
- `worker.py` 已经按 `torch.cuda.get_device_capability()` 在 SM90 与 SM120 之间分派，`prepare.sh` 已经有 `cu13` 与 `cu128` 两套互不干扰的环境。也就是说“一份工程、两个环境、两台机器”已经是当前工程的形态，缺的是 cu128 那一侧的可用性证明。
- 上游固定提交 `e43a8ff` 的 `pearl-gemm/pyproject.toml` 把依赖钉在 CUDA 13：`nvidia-cutlass-dsl[cu13]>=4.8.0`、`cuda-python>=13.0,<13.1`、`quack-kernels>=0.6.4`、`apache-tvm-ffi>=0.1.11,<0.1.12`，`cuda` extra 为 `torch==2.14.0` 与 `triton~=3.8.0`。
- 本轮发现 `prepare.sh cu128` 原先的 `nvidia-cutlass-dsl==4.6.2` 覆盖**低于上游声明的 4.8.0 下限**（且 `quack-kernels==0.6.4` 正好钉死 `4.6.2`），已改为 `nvidia-cutlass-dsl==4.8.0` + `quack-kernels==0.6.5`。依据：PyPI 上 `nvidia-cutlass-dsl-libs-cu12==4.8.0` 提供 cp312 x86_64 轮子，依赖 `cuda-bindings>=12.8` 且不再强制 `nvidia-cuda-nvdisasm>=13.3`；`quack-kernels==0.6.5` 要求 `nvidia-cutlass-dsl>=4.7`，与 4.8.0 相容。`cuda-python` 仍覆盖为 `>=12.8,<13`（12.8.0/12.9.x 均提供 `cuda-bindings`），`torch==2.10.0+cu128` 的 cp312 Linux 轮子在 PyTorch 索引中存在。
- 该提交里 Triton 只在两个地方被真正导入：`pearl_gemm.activation_peel._kernel`（该子包不被 `pearl_gemm/__init__.py` 导入）和 `autotune.py` 某个函数内的延迟导入；`worker.py` 的稠密挖矿路径不经过它们，因此 `triton~=3.8.0` 不是该路径的必要依赖。
- 以上只是元数据层面的自洽：`cu128` 环境仍**从未实际安装、导入或 JIT**，所以“cu12 版 DSL JIT 出的 SM120 内核与 cu13 版逐位一致”仍是未验证项。
- 已直接拉取本工作区固定的 `e43a8ff` 并核对对象树：该提交**本身就含** SM120 专用 CuTe 内核 `mixed_gemm/_kernel_sm120.py` 与 `noisy_quant/_kernel_sm120.py`，且 `mixed_gemm/_host.py` 的 `_SUPPORTED_ARCHS = (SM90, SM100, SM120)`、SM120 抽签族为 4 行、默认配置 `tile_m=128, tile_n=128, cluster 1x1`，与 `worker.py` 的 4 × 128 一致。也就是说 5090 的原生 FP8 内核不需要我们重写，缺的只是 cu12 侧依赖链能否 JIT 出这些内核。
- `fp8/cuda128/lottery_fold.cu` 这条自研 CUDA C++ 路线与上面的 CuTe DSL 路线是**两条并行方案**，它只覆盖 7 个环节里的抽签折叠一个，未接入 `worker.py`，且开发机没有 `nvcc`，至今没有编译过。

因此剩余工作按优先级是：①在 5090 机器上装 `cu128` 环境，验证导入、首次 JIT，并把 cu128 与 cu13 两侧的命中与证明字节做一致性对照；②H200 侧只做一次离线自检（`--self-test --gpu N`）；③两步都通过后才谈得上替换生产矿机。在此之前，本分支的实测状态仍是：CPU 测试通过，GPU 实测 0 次。

### 2026-12-23 复核：上游动向、轮子内容与离线可行性

**上游没有出现需要我们跟随的变化。**

- Pearl `master` 最新 `18ef9a0`（v1.6.3，安全加固），`fp8-scheme` 最新 `1406165`（把 master 合入 fp8-scheme 的记录提交）；`miner-optimizations` 分支最新 `06fd4dc`（#597，vLLM 侧 CPU-B 发布优化）。相对我们固定的 `e43a8ff`，`06fd4dc` 在 `pearl-gemm` 的差异集中在 `noisy_quant/_kernel.py`、`_kernel_common.py`、`_quantization_ops.py`、`pre_quant/_kernel.py`、`mixed_gemm/_lottery.py` 和 `noisy_quant/_host.py`（+1 行 `nonce_tail_only`）；**`_kernel_sm90.py` 与 `_kernel_sm120.py` 四个文件零差异**，`pyproject.toml` 也零差异，`mixed_gemm` 的公开签名仍是 `(a_codes, a_scales, commitment_hash_b, …)`，`noisy_quant_b_workspace_shapes` 仍在。因此 `worker.py` 与固定提交的接口无需改动。
- Pearl 新增的开 PR 均与算力无关：#600 `pearl-stratum-proxy`（fp8-scheme 基线上，矿池代理）、#599 许可证、#565 指标导出。#598 仍 open、head 仍 `e43a8ff`。
- BPM（`pushsoftnow/blackwell_pearl_miner`）最新仍是 `fd427253`（12-10），这一轮加的是 `--test-fp8` 诊断探针：在参考向量不匹配时回读 `f780` 的原始 FP32 累加器（`acc0`）与固定参考 `[0x4889b9e7, 0xc82ba848, 0x480c5757, 0x46f55328]` 比对，说明其 FP8 内核至今仍在排查数值偏差；仍是实验状态，不能当现成的 5090 后端。
- `tomprl/tominer` 最新仍为 `f445fa7`（12-17），已在本分支历史中；其后无新提交。需要注意的是历史里已有的 `fe9dcef`：HAL 在 `cuModuleLoadDataEx` 之前检查 CUBIN ELF，`EI_OSABI=0x41` 且 `EI_ABIVERSION>=8` 的 CUDA 13 产物在 `driver_version < 13000` 上直接判为不支持并回落 PTX —— 这是旧 Rust 内核路径对“13 编译、12 驱动”的显式防护，与 `fp8` 分环境方案互相独立。

**cu128 轮子层面的离线核查（仍非安装、非 JIT）。**

- 下载并解包 `quack-kernels==0.6.5` 的 wheel 后核对：包含 `quack/gemm_sm120.py`，其中确实有 `class GemmSm120`、`mma_n_warp_run`、`_sf_group_vmk`；`pearl_gemm` 的 `_kernel_sm120.py` 所导入的 `quack.copy_utils`、`quack.sm80_utils`、`quack.gemm_base`、`quack.pipeline`、`quack.rounding`、`quack.cute_dsl_utils` 全部存在。即 `pearl-gemm` 依赖的 SM120 底座在该版本上存在。
- 下载 `nvidia-cutlass-dsl==4.8.0`、`nvidia-cutlass-dsl-libs-base==4.8.0`、`nvidia-cutlass-dsl-libs-core==4.8.0` 后核对：Pearl 内核源码用到的 DSL 符号都在（`Boolean`、`Float8E4M3FN`、`Float8E8M0FNU`、`BFloat16`、`Int32/Int64/Uint32/Float32`、`const_expr`、`range_constexpr`、`recast_ptr`、`recast_tensor`、`make_fake_tensor`、`make_fake_stream`、`from_dlpack`、`TiledMma`），子模块 `cutlass.cute.nvgpu.warp`、`cutlass.pipeline`、`cutlass.utils.blackwell_helpers`、`cutlass.utils.blockscaled_layout`、`cutlass.cute.runtime` 均存在。
- `nvidia-cutlass-dsl-libs-cu12==4.8.0` 的元数据确认有 `cp312-manylinux_2_28_x86_64` 轮子，依赖 `cuda-bindings>=12.8`；该 91.7 MB 轮子在本轮下载时卡在传输阶段被中止，因此只核到元数据与索引条目，未解包其二进制。
- 仍未验证的：cu12 版 DSL 实际 JIT 编译出的 SM120 内核是否与 cu13 版逐位一致、`torch 2.10.0+cu128` 与 `quack 0.6.5` 的运行时兼容、以及该虚拟环境在驱动 570.86.10 上的首次编译与数值输出。这三点只能靠实机验证，本轮未触碰任何 GPU。

## 验证

以下检查仅使用 CPU，无需 CUDA、钱包或矿池。默认命令使用 Python 标准库检查合成任务。单元测试用内存字节流和模拟内核检查收发顺序及两种架构分派。

```bash
cargo test --locked -p tominer-daemon --bin tominer fp8::
python3 -B -m unittest discover -s fp8 -v
target/release/tominer fp8
```

使用 `--verify FILE` 可离线验证一份保存的 Gateway `submitPlainProof` 参数。输入 JSON 顶层为 `mining_job` 和 `plain_proof`，证明采用官方 Base64 编码，最大文件 8 MiB。此模式仅需要 Python 和相应版本的 `pearl_mining` 扩展。它验证给定任务和份额难度下的普通证明，不判断链头和矿池账单。

```bash
PY="$HOME/pearl-v4-cu13/.venv/bin/python"
target/release/tominer fp8 --python "$PY" --verify submission.json
```

获得设备使用许可后，可通过 `--self-test --gpu N` 对一张指定卡做离线验证。程序只用合成父块和宽松目标，最多执行 16 次矩阵乘，成功需同时通过官方 CPU 验证和序列化回放。未完成实卡自检前不应投入生产。

## 运行边界

显式提供 `--gateway-socket` 和本机绝对套接字路径才会请求真实工作。矿池和收款地址由调用方在独立的官方 Gateway 中配置。仅支持本地可信 Gateway。单进程单张可见 GPU，使用 `--gpu` 指定逻辑编号，`--steps N` 限制矩阵乘次数。Unix 上工作进程继承原 PID。该模式不经过原版多卡调度、看门狗或算力统计接口。

程序检查 76 字节候选头、108 字节父块和祖先链接。计算使用 4096 × 4096 的稠密输入，按设备选择 SM90 或 SM120，使用 4 × 128 的候选区域。B 侧按任务重建，A 侧每次更新。命中后复核目标、承诺及坐标，在 CPU 构造并验证 V4 证明，提交前再次读取任务。Gateway 返回 submitted 仅代表入队。网络异常不重放提交，协议不匹配或验证异常会退出。

现阶段每轮同步 GPU，未做吞吐优化。未验证实卡算力、长期稳定性、主网或特定矿池的接受率，原项目算力表不适用于此分支。

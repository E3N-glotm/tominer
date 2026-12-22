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
| `cu128` | CUDA 12.8 实验配置，使用独立目录和 PyTorch 2.10.0 cu128。覆盖了上游对 PyTorch 2.14、CUDA 13 和 CUTLASS DSL 的依赖要求，尚未验证 JIT 编译和数值兼容性；不能据此认定驱动 570.86.10 可以运行。 |

安装脚本不改系统驱动。依赖安装、模块导入和成功生成有效证明是三个独立的检查步骤。机器上没有指定虚拟环境时，传入 `--python` 选择解释器。Pearl 主分支的 FP8 grinding 与 jackpot 改动见 [PR 578](https://github.com/pearl-research-labs/pearl/pull/578)；本次核对过上述固定提交与主分支的 `batch_proof.rs`、`unpredictability.rs`、`jackpot_policy.rs` 和 `embedded_cache.rs`，对应文件的 Git blob SHA 一致。这不等于主网已启用 FP8。

### CUDA 12.8 原生内核移植状态

`fp8/cuda128/lottery_fold.cu` 是独立的 SM120 抽签消息折叠内核。输入必须是当前 V4 协议 4 × 128 区域在 **peel/unscale 之前** 的 FP32 累加器；输出每块 16 个小端 u32 字，供 keyed BLAKE3 与门槛比较。对应的 `fp8/cuda128_lottery.py` 提供 CPU 对照、PyTorch CUDA 张量封装和 CPU 端命中筛选。这份代码尚未接入 `worker.py` 的稠密挖矿流程。

在有 CUDA 12.8 nvcc 的 Linux 构建机上，可仅编译内核文件；此命令不运行 GPU：

```bash
bash fp8/cuda128/build.sh
```

开发机缺少 nvcc，目前只有官方 Rust 固定向量对应的 CPU 测试通过，CUDA 源码尚未编译。驱动 570 的完整可用路径仍需移植前量化、承诺哈希、噪声因子、FP8 量化与去噪、带原始累加器抽签和 BF16 peel 的混合 GEMM；当前 `prepare.sh cu128` 覆盖依赖版本不能替代这些原生内核。尤其不能把旧版 BPM 的 V4 16 × 32 FP8 实验核直接当成此 4 × 128 流程。上述各环节完成后还要在用户单独允许时做实卡位级对照与完整证明验证。H200 继续使用同一工程中的上游 SM90 路线，本次没有实卡验证。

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

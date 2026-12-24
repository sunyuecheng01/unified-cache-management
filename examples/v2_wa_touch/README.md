# 在 DeepSeek V4 上验证 UCM V2 的 WA 和 Touch

使用独立的 8 卡 Ascend 测试环境，模型为 DeepSeek-V4-Flash-0731-w8a8。
测试会清空该 vLLM 实例的 HBM 前缀缓存。请确保测试期间没有其他请求。
UCM 模式会开启 vLLM 开发接口，服务只绑定到回环地址。

## 准备容器

在当前分支的仓库根目录执行。建议将 `MODEL_PATH` 指向本地 SSD 上的模型目录。
如果已有容器和当前版本的 UCM，可以直接使用仓库中的 `examples/v2_wa_touch`。

```bash
export MODEL_PATH=/data/model/DeepSeek-V4-Flash-0731-w8a8
export NAME=syc-test
bash examples/v2_wa_touch/create_container.sh
git archive HEAD | docker exec -i "$NAME" bash -c 'mkdir -p /workspace/ucm-src && tar -xf - -C /workspace/ucm-src'
docker exec -it "$NAME" bash
```

容器脚本使用 Ascend Runtime，挂载指定模型和测试目录，保留 500 GiB 共享内存。
先确认 `npu-smi info` 能看到 8 张可用的卡。容器内按[源码构建指南](../../docs/docs-site/docs/zh/developer-guide/build_from_source.md)准备编译依赖并安装当前分支。

```bash
cd /workspace/ucm-src
PLATFORM=ascend python3 -m pip install -v -e . --no-build-isolation
cd /workspace/v2_wa_touch
```

## 启动与验证

`bash start_dsv4.sh original` 可单独复现原来的 800000 上下文、TP8、DSpark 7 的启动命令。它没有接入 UCM。
下面两个验证模式关闭投机解码，使用同样的模型和并行参数。可用 `MAX_MODEL_LEN` 和 `PORT` 覆盖默认值。
同一时刻只运行一个服务。终端 A 前台启动，终端 B 在同一容器的测试目录执行请求。

### 1. 记录基准输出

终端 A 执行 `bash start_dsv4.sh baseline`。健康检查通过后，在终端 B 执行以下命令。

```bash
cd /workspace/v2_wa_touch
curl -fsS http://127.0.0.1:8000/health
python3 verify_wa_touch.py --baseline-out /workspace/dsv4-baseline.json
```

基准文件包含 4 个请求的贪心解码 Token ID。记录完成后在终端 A 用 Ctrl+C 停止基准服务，等待显存释放。若只检查命中和热度，可跳过这一步，并从下面的命令移除 `--baseline`。

### 2. 启动 UCM V2

终端 A 从测试目录执行。首次运行使用全新的 POSIX 目录。重复测试请复制配置，修改 `storage_backends`，通过 `UCM_CONFIG_FILE` 指定新配置，并同步调整验证命令的 `--root`。

```bash
mkdir -p /workspace/wa-touch-cache
bash start_dsv4.sh ucm 2>&1 | tee /workspace/dsv4-ucm.log
```

终端 B 检查实际 chunk 大小和组号。选取持久化的 FA 组和有效窗口长度大于 0 的 WA 组。
若终端日志中缺少 UCM 记录，请将 `--log` 指向能看到调度器 `UCM request ... matched` 的单个 INFO 日志文件。

```bash
curl -fsS http://127.0.0.1:8000/health
grep -E 'UCM group=|UCM scheduler store initialized' /workspace/dsv4-ucm.log
```

### 3. 运行测试

下面假定 FA 组号为 0、WA 组号为 1。请按上一步日志替换，有多个组时可写成 `--fa 0 2 --wa 1 3`。

```bash
python3 verify_wa_touch.py \
    --url http://127.0.0.1:8000 --model dsv4 --chunk 512 \
    --fa 0 --wa 1 --root /workspace/wa-touch-cache \
    --log /workspace/dsv4-ucm.log --reset-hbm --repeat-hbm \
    --baseline /workspace/dsv4-baseline.json
```

首次请求有 2050 个 Token，确保在一个 prefill 步内覆盖 4 个完整 chunk。
每次探测保留前 N 个 chunk，替换最后两个重算 Token。启动参数中的 vLLM block 大小为 128，UCM chunk 大小为 512。

| 检查项 | 预期结果 |
| --- | --- |
| DUMP | 每个观察到的 FA、WA 分片都有 4 个不同边界的稳定 POSIX 文件 |
| MATCH | 清空 HBM 后，外部命中依次为 512、1024、1536、2048，HBM 命中为 0 |
| MTIME | 命中前 N 个 chunk 时，仅 FA 1 至 N 和 WA 第 N 个边界的文件修改时间变新 |
| HBM 重复请求 | 第 4 个请求直接重放时 HBM 命中 2048，外部命中 0，热度更新范围不变 |
| 输出 | 每次生成的 Token ID 与基准一致，若有差异需排查数值波动和 WA 恢复 |

脚本轮询异步落盘和 Touch 结果。慢盘可增大 `--timeout`。测试只适用于单个存储目录、仅含 FA 和 WA 的持久化组。它通过命中和输出检查恢复效果，无法直接统计实际加载的 WA 数量。如需核对调度计划，可在 `UCMConnectorScheduler._prepare_load_plan` 记录 `plan.restore_policy` 与 `plan.token_starts.tolist()`。命中 1024 Token 时，FA 应为 `[0, 512]`，WA 应为 `[512]`。

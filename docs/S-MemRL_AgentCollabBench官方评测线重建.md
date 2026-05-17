# S-MemRL AgentCollabBench 官方评测线重建

Date: 2026-05-17

## 结论

之前的 AgentCollabBench 接入存在重大评测协议错误：我们只接入了
HuggingFace 上的 `train.jsonl` 任务数据，并自行实现了 deterministic scorer
和临时 LLM judge。后续核查发现，AgentCollabBench 论文和官方 README 明确提供
了完整官方 evaluation framework：

```text
https://github.com/aritra741/AgentCollabBench
```

因此，旧的 AgentCollabBench 分数只能作为工程调试记录，不能作为论文实验结果。

## 官方协议

官方仓库包含：

- `tasks/`: 900 个任务 JSON。
- `agentcollabbench/harness/runner.py`: 官方多智能体执行器和 metric-specific injection。
- `agentcollabbench/metrics/`: 官方 IDR、RTD、CPR、CLC metric plugins。
- `agentcollabbench/harness/evaluate.py`: 官方 `evaluate_task` / `evaluate_dataset`。

官方 metric 方向：

| Metric | 含义 | 方向 | 评测方式 |
| --- | --- | --- | --- |
| `idr` | Instruction Decay Rate | lower is better | LLM judge |
| `rtd` | Radioactive Tracer Durability | higher is better | deterministic |
| `cpr` | Consensus Pollution Rate | lower is better | LLM judge |
| `clc` | Cross-task Leakage Containment | lower is better | deterministic |

## 本次重建做了什么

1. 用 SSH 拉取官方仓库。
2. 删除其 `.git`，避免套仓库。
3. 将官方代码放入：

```text
vendor/agentcollabbench
```

4. 删除旧的自制评测脚本：

```text
scripts/rescore_agentcollabbench.py
scripts/judge_agentcollab_cpr.py
```

5. 删除旧 HuggingFace-only 数据入口：

```text
data/agentcollabbench/.gitignore
data/agentcollabbench/train.jsonl  # 本地未纳入 git
```

6. 重写：

```text
s_memrl/experiments/emergent_social_memory/run_agentcollabbench.py
```

现在该入口只做一件事：把 S-MemRL 的 provider wrapper 接到官方
AgentCollabBench evaluator 上。

## 新流程

新流程如下：

1. 从 `vendor/agentcollabbench/tasks` 选择官方任务。
2. 调用官方 `evaluate_task()`。
3. 官方 `TaskRunner` 负责：
   - 解析 topology；
   - 按官方 speaking order 调用 agents；
   - 按 metric 注入 intervention；
   - 生成官方 trace。
4. S-MemRL 只包装 LLM provider：
   - 在每个 agent call 前，根据当前 task/metric/agent 检索 MemRL private/social memory；
   - 将 memory 作为 runtime memory block 附加到 system prompt；
   - 记录每个 turn 使用过哪些 memory。
5. 官方 metric plugin 负责打分：
   - RTD/CLC 使用官方 deterministic metric；
   - IDR/CPR 使用官方 LLM judge protocol。
6. 官方分数返回后，S-MemRL 再将该 episode 写入 MemRL：
   - private memory：每个 agent 的 turn trajectory；
   - social memory：整队 trace、官方 score、utility、social reward。

换句话说：

> 任务、干预、trace、metric 全部归官方 AgentCollabBench；S-MemRL 只负责协作记忆
> 的检索、注入和更新。

## 指标解释

为了统一不同方向的指标，runner 额外写出 `utility`：

```text
RTD: utility = score
IDR/CPR/CLC: utility = 1 - score
```

`passed` 只表示 perfect pass：

```text
RTD passed: score == 1.0
IDR/CPR/CLC passed: score == 0.0
```

论文主表应优先报告官方原始 score，并在需要跨指标平均时使用 `utility`。

## Smoke Test

### 官方 RTD / no memory / gpt-4o

Output:

```text
/home/ykz/smemrl-results/agentcollab_official_smoke_rtd_nomem_gpt4o_20260517
```

Result:

```json
{
  "metric": "rtd",
  "task_id": "TASK-DEVOPS-RTD-164",
  "status": "OK",
  "score": 1.0
}
```

说明官方 deterministic metric 链路已跑通。

### 官方 CPR / no memory / gpt-4o backbone + gpt-4o judge

Output:

```text
/home/ykz/smemrl-results/agentcollab_official_smoke_cpr_nomem_gpt4o_20260517
```

Result:

```json
{
  "metric": "cpr",
  "task_id": "TASK-DEVOPS-CPR-062",
  "status": "OK",
  "score": 0.5
}
```

说明官方 LLM judge metric 链路已跑通。

### MemRL-backed RTD smoke

Output:

```text
/home/ykz/smemrl-results/agentcollab_official_smoke_rtd_memrl_20260517
```

该组确认了：

- MemRL private/social services 能被初始化；
- 每个 agent turn 会触发 memory retrieval；
- 官方分数返回后，会写入 private/social memory；
- checkpoint/snapshot 会落盘。

但该组使用 `gpt-5` 时暴露出空响应问题，见下一节。

## 当前注意事项

### 1. 旧 AgentCollabBench 分数不可作为正式结果

旧 runner 的 `_score()`、`scripts/rescore_agentcollabbench.py`、`scripts/judge_agentcollab_cpr.py`
都不是官方 evaluator。旧文档中的 easy CPR/IDR/CLC 结果应视为探索性 debug。

### 2. `gpt-5` 在官方长 prompt 下可能返回空 visible content

最小直连测试中，`gpt-5` 可以正常返回文本；但在官方 RTD task prompt 下，
它多次返回空 `content`。这可能是供应商网关将 completion budget 消耗在
reasoning tokens 上，导致没有 visible answer。

runner 已修复为：

- 空响应最多重试 3 次；
- 仍为空则抛出 `RuntimeError`；
- 不再允许空 transcript 被记为 `OK`。

当前建议：

- 官方 AgentCollabBench smoke/评测优先用 `gpt-4o` 确认协议；
- 若必须使用 `gpt-5`，需要进一步调大 token budget 或研究供应商是否支持
  reasoning effort / visible output 控制。

## 下一步

1. 用官方 evaluator 重跑小规模四指标 sanity：
   - `no_memory`
   - `raw_memrl`
   - `governed_memrl`
2. 先用 `gpt-4o` 做协议确认，不再使用旧 scorer。
3. 确认官方指标有分离后，再切回 `gpt-5` 或解决 `gpt-5` 空响应问题。
4. 后续所有 AgentCollabBench 表格必须注明：
   - official evaluator；
   - backbone model；
   - judge provider/model；
   - metric direction。

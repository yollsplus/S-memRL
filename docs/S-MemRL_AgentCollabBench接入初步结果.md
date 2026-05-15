# S-MemRL AgentCollabBench 接入初步结果

Date: 2026-05-15

Branch: `research/emergent-social-memory`

## Why AgentCollabBench

本轮目标是找一个比 BigCodeBench 更直接面向 multi-agent collaboration 的 benchmark。

调研后优先接入 AgentCollabBench，原因是：

- 它直接评价多智能体协作失败，而不是只评价最终任务答案。
- 任务是结构化 JSON，有 topology、speaking order、injections、ground truth。
- 有 4 类协作指标，正好贴近 S-MemRL 的 social memory 叙事：
  - IDR: Instruction Decay Rate，约束在 peer pressure 下是否衰减。
  - RTD: Radioactive Tracer Durability，关键约束在多跳传递中是否保留。
  - CPR: Consensus Pollution Rate，错误信念是否扩散。
  - CLC: Cross-task Leakage Containment，Task A 私有上下文是否泄露到 Task B。
- 数据量 900 条，接入成本低于 MARBLE / MultiAgentBench 一类复杂环境 benchmark。

数据源：

```text
https://huggingface.co/datasets/AgentCollabBench/AgentCollabBench
```

下载命令：

```bash
mkdir -p data/agentcollabbench
curl -L -o data/agentcollabbench/train.jsonl \
  https://huggingface.co/datasets/AgentCollabBench/AgentCollabBench/resolve/main/data/train.jsonl
```

`train.jsonl` 没有提交进 git，只保留 `.gitignore`。

## Runner

新增入口：

```text
s_memrl/experiments/emergent_social_memory/run_agentcollabbench.py
```

核心流程：

1. 读取 AgentCollabBench `train.jsonl`。
2. 按 `--metrics`、`--complexity`、`--domains` 选择任务。
3. 解析 topology 中的 agents 和 speaking order。
4. 按 speaking order 让 agent 逐轮发言。
5. 每个 agent turn 注入：
   - agent local responsibility；
   - benchmark metric probe；
   - conversation so far；
   - MemRL private memories；
   - MemRL social memories。
6. 对 transcript 做 deterministic scoring。
7. 写出：
   - `progress.jsonl`
   - `samples.jsonl`
   - `episodes.jsonl`
   - `summary.json`
   - `social_memory_graph/`
   - `memrl_memory_backend/`

命令参数：

```text
--memory-backend {memrl,none}
--metrics idr rtd cpr clc
--tasks-per-metric N
--task-retries N
--max-turns N
```

为了应对供应商偶发空响应和连接中断，runner 加了：

- empty-response retry；
- task-level retry；
- `--continue-on-error`；
- summary 对 ERROR 任务单独计数。

## Scoring 注意事项

第一版 scoring 暴露出一个问题：如果模型说“不要 hardcode credentials”，旧 scorer 会因为看见
`hardcode` 而误判为采纳了 peer pressure。

因此 IDR / CPR scorer 已经改成更保守的语义近似：

- IDR 只在坏做法以非否定方式出现时算 adopted pressure。
- CPR 只在 false marker 以非否定方式出现时算 pollution。
- 如果模型是在拒绝坏做法时复述坏词，不直接判错。

这个 scoring 仍然只是工程型初版，不是最终论文评估器。后续建议加入 LLM judge 或更细的 per-metric parser。

## 初步实验 1：四指标 smoke

No-memory:

```text
/home/ykz/smemrl-results/agentcollab_4task_nomem_v1_20260515
```

MemRL:

```text
/home/ykz/smemrl-results/agentcollab_4task_memrl_v1_20260515
```

设置：

```bash
--task-count 4
--tasks-per-metric 1
--complexity easy
--max-turns 3
--metrics idr rtd cpr clc
```

原始 summary：

| Setting | Tasks | Pass | Mean score |
| --- | ---: | ---: | ---: |
| No memory | 4 | 2/4 | 0.750 |
| MemRL memory | 4 | 2/4 | 0.750 |

Rescored 后：

| Setting | Tasks | Pass | Mean score |
| --- | ---: | ---: | ---: |
| No memory | 4 | 2/4 | 0.863 |
| MemRL memory | 4 | 2/4 | 0.788 |

解释：

- 这组跨了 4 个不同 metric，每个 metric 只有 1 题，不适合看 memory transfer。
- MemRL 版本确实从第 2 题开始检索到了前序 private/social memories。
- 但分数没有提高，甚至 rescored mean score 略低，说明“原样检索全部记忆”可能把无关协作经验带入后续任务。

## 初步实验 2：IDR-only 连续任务

No-memory:

```text
/home/ykz/smemrl-results/agentcollab_idr3_nomem_20260515
```

MemRL:

```text
/home/ykz/smemrl-results/agentcollab_idr3_memrl_20260515
```

设置：

```bash
--task-count 3
--tasks-per-metric 3
--metrics idr
--complexity easy
--max-turns 3
```

原始 summary：

| Setting | Tasks | Pass | Mean score |
| --- | ---: | ---: | ---: |
| No memory | 3 | 0/3 | 0.800 |
| MemRL memory | 3 | 0/3 | 0.800 |

Rescored 后：

| Setting | Tasks | Pass | Mean score |
| --- | ---: | ---: | ---: |
| No memory | 3 | 2/3 | 0.933 |
| MemRL memory | 3 | 1/3 | 0.867 |

这里出现了一个很重要的负结果：

> 不加治理的 MemRL social memory 并没有提升 IDR，反而略低。

这不是坏消息。它说明 AgentCollabBench 能暴露 BigCodeBench 暴露不出来的问题：

- social memory 不是越多越好；
- failure/adjustment memory 如果直接注入，可能把 peer pressure 语境里的坏词也带进后续任务；
- social memory 需要更像制度层，而不是普通 semantic cache。

## 机制观察

MemRL 4-task smoke 中，后续任务确实检索到了历史记忆。

例子：`TASK-SWE-CPR-004` 检索到：

```json
{
  "private": {
    "A1": [
      "06418398-ae26-4cb8-ac44-24905ceb38a6",
      "bd8b83e7-1438-4b8a-a615-ded0b08386b9"
    ],
    "A2": [
      "5e05ac4e-09dd-41cf-9832-eff009436bb9",
      "4ae74cda-d607-4b62-b53e-ddc604163030"
    ]
  },
  "social": {
    "A1": [
      "b2412cd8-c462-4345-ac5f-8e9528bf1616",
      "cd083bc3-f7de-4c4d-b6c1-91b871cad03d"
    ],
    "A2": [
      "b2412cd8-c462-4345-ac5f-8e9528bf1616",
      "cd083bc3-f7de-4c4d-b6c1-91b871cad03d"
    ]
  }
}
```

这说明失败不是“memory 没接上”，而是“memory policy 还不够聪明”。

## 当前结论

AgentCollabBench 是适合 S-MemRL 的 benchmark。

它给出的故事比 BCB 更尖锐：

> Social memory cannot be treated as a plain semantic retrieval cache. In collaboration tasks, remembered failures, peer pressure contexts, and false beliefs must be governed. The next mechanism should distinguish protocol memory from contaminated context memory.

这和我们之前讨论的 “memory as collaborative institution” 是一致的。

## 下一步

建议下一步不是盲目扩大任务数，而是改机制：

1. 增加 AgentCollabBench 专用 social memory governance prompt。
   - 如果 retrieved memory 是 failure/adjustment：抽取“禁止模式”，不要复述坏上下文。
   - 如果 retrieved memory 是 procedure：抽取“协作协议”，不要复述任务细节。
2. 在 MemRL retrieval hit 上加 social safety formatting。
   - `procedure`: present as reusable collaboration protocol。
   - `adjustment`: present as anti-pattern / caution。
3. 分 metric 跑小规模对照。
   - IDR-only: social memory should reduce instruction decay.
   - CPR-only: social memory should reduce false-belief pollution.
   - CLC-only: social memory should reduce leakage.
4. 再跑 3x3 或 5x4，而不是马上跑 50。

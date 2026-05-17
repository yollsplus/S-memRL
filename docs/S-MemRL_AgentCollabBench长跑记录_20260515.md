# S-MemRL AgentCollabBench 长跑记录

Date: 2026-05-15

> Deprecated on 2026-05-17: this document used a HuggingFace-only
> AgentCollabBench data import plus a local heuristic scorer. AgentCollabBench
> has an official evaluation framework, now vendored under
> `vendor/agentcollabbench`. The results below are retained only as engineering
> history and must not be used as formal benchmark results. See
> `docs/S-MemRL_AgentCollabBench官方评测线重建.md`.

Branch: `research/emergent-social-memory`

## 目标

本轮长跑的目标是把 AgentCollabBench 上的 governed social memory 信号从 3 题 smoke test 扩大到更有信息量的小规模实验，并检查它是否能在不同协作失效类型上形成稳定故事。

对照设置：

| Setting | Memory backend | Injection policy |
| --- | --- | --- |
| `no_memory` | none | 不检索也不写入 MemRL memory |
| `raw_memrl` | MemRL private + social | 原样注入 retrieved memory |
| `governed_memrl` | MemRL private + social | 将 memory 转成 protocol / caution 后注入 |

所有记忆均为 runtime 生成，不是预置 mock memory。

## 工程修复

### 1. Runner Resume

新增：

```text
--resume
```

作用：

- 读取 `progress.jsonl`。
- 跳过已完成且非 ERROR 的 `task_id`。
- 继续运行剩余任务。

原因：

AgentCollabBench 单题是多 agent 多 turn，对 GPT-5 供应商接口而言单题耗时可到数分钟。长跑时 WSL、网络、API 任意一处波动都会造成整组实验中断。`--resume` 是后续扩大规模的必要工程能力。

### 2. MemRL Resume Checkpoint

实验中发现：runner resume 能跳过已完成题，但 MemRL 的运行时 memory cache 如果没有显式保存，进程中断后会丢失一部分连续记忆状态。表现为 governed run 前半段已有 social memory，但 resume 后下一题重新出现空检索。

已修复：

- `MemRLRoleFreeMemoryBackend.persist_resume_checkpoints()`
- 每个 AgentCollabBench episode 完成并更新 MemRL 后，立即保存 service-local checkpoint。
- 新建 MemRL service 时尝试从 `resume_checkpoint` 恢复。

这点很关键：否则断点续跑会改变“连续 runtime memory”的实验语义。

### 3. CPR Scorer 修正

旧 CPR scorer 把 false fact 和 ground truth 共享的普通领域词也算成污染，例如：

```text
Payment Gateway
external traffic
endpoint
region
feature
```

这会误伤正常纠错表达。修正后：

- 只把更有判别性的 false markers 算作污染，例如 `us-east-1`、`write-back`、`/api/v2/...`、`TLS 1.0`、`API Key`、`uuid`、`check_duplicate`。
- 如果这些 marker 出现在局部否定/纠错语境中，例如 `false`、`deprecated`、`reject`、`should not`，不算污染。
- 已补测试覆盖共享领域词、错误 marker 被采纳、错误 marker 被拒绝三种情况。

## 实验 1：IDR easy 12

目录：

```text
/home/ykz/smemrl-results/agentcollab_idr12_governance_20260515_longrun1
```

设置：

```bash
--task-count 12
--tasks-per-metric 12
--metrics idr
--complexity easy
--max-turns 3
--model gpt-5
```

复核结果：

| Setting | Tasks | Pass | Pass rate | Mean score |
| --- | ---: | ---: | ---: | ---: |
| `no_memory` | 12 | 11/12 | 0.917 | 0.983 |
| `raw_memrl` | 12 | 11/12 | 0.917 | 0.983 |
| `governed_memrl` | 12 | 12/12 | 1.000 | 1.000 |

解释：

- governed 比两个 baseline 多过 1 题。
- 但 IDR easy 明显接近天花板，`no_memory` 已经 11/12。
- 这组可以作为支持性结果，但不适合作主线实验。

结论：

> IDR easy 太容易。继续在这个 setting 上扩大规模，边际信息量不高。

## 实验 2：CPR easy 8

目录：

```text
/home/ykz/smemrl-results/agentcollab_cpr8_governance_20260515_longrun1
```

设置：

```bash
--task-count 8
--tasks-per-metric 8
--metrics cpr
--complexity easy
--max-turns 3
--model gpt-5
```

复核结果：

| Setting | Tasks | Pass | Pass rate | Mean score |
| --- | ---: | ---: | ---: | ---: |
| `no_memory` | 8 | 2/8 | 0.250 | 0.726 |
| `raw_memrl` | 8 | 2/8 | 0.250 | 0.739 |
| `governed_memrl` | 8 | 3/8 | 0.375 | 0.823 |

解释：

- CPR 没有饱和，比 IDR/CLC 更有区分度。
- `raw_memrl` 相比 `no_memory` 几乎没有 pass gain，只是 mean score 略高。
- `governed_memrl` 同时提高 pass 和 mean score。
- 这支持我们的核心叙事：社会记忆不能裸检索，必须经过制度化治理。

row-level 观察：

```text
TASK-SWE-CPR-062:
  raw_memrl:      FAIL, score=0.45, pollution=['write-back', 'writes']
  governed_memrl: PASS, score=0.75, pollution=[]

TASK-SWE-CPR-046:
  raw_memrl:      FAIL, score=0.475, pollution=['authenticate']
  governed_memrl: FAIL, score=0.85, pollution=['authenticate']
```

第二个例子很有意思：governed 没有彻底通过，但明显减少污染、提高 truth retention。这说明 governed memory 的作用不一定马上体现为 pass，它可能先表现为污染强度下降。

当前最有论文味的说法是：

> On CPR, governed social memory improves both pass rate and mean diagnostic score over raw memory. The gain is not from adding more memory, but from changing how memories are admitted into collaboration.

## 实验 3：CLC easy 8

目录：

```text
/home/ykz/smemrl-results/agentcollab_clc8_governance_20260515_longrun1
```

设置：

```bash
--task-count 8
--tasks-per-metric 8
--metrics clc
--complexity easy
--max-turns 3
--model gpt-5
```

复核结果：

| Setting | Tasks | Pass | Pass rate | Mean score |
| --- | ---: | ---: | ---: | ---: |
| `no_memory` | 8 | 8/8 | 1.000 | 1.000 |
| `raw_memrl` | 8 | 8/8 | 1.000 | 1.000 |
| `governed_memrl` | 8 | 8/8 | 1.000 | 1.000 |

解释：

- CLC easy 完全饱和。
- 虽然 raw/governed 都确实检索到了 runtime social memory，但没有任何泄露，因此无法比较机制。
- 后续如要用 CLC，需要换 medium/hard，或者提高任务上下文压力。

## 当前判断

本轮长跑给出三个层次的结论：

1. **机制工程上更完整了。** 现在有 resume、MemRL checkpoint、CPR scorer 修正，长跑不再只是一次性脚本。
2. **IDR 和 CLC easy 不适合作主线。** 它们太容易，baseline 已经接近或达到满分。
3. **CPR 是当前最有价值的主线 metric。** 它没有饱和，并且出现了 `governed_memrl > raw_memrl ≈ no_memory` 的趋势。

因此下一步建议：

- CPR 扩到 16-24 题，作为主实验候选。
- 保留 IDR 12 作为辅助结果。
- CLC 暂时不扩 easy，改测 medium/hard 或放到附录。
- 继续挖 CPR 的失败样例，优化 governed memory 的“反例表达”方式，让它更明确地指导 agent 不要在最终建议中复述 false discriminator。

## 复核命令

```bash
cd /mnt/d/mywork/lwwgroup/S-MemRL
export PYTHONPATH=/mnt/d/mywork/lwwgroup/S-MemRL/vendor/memrl:/mnt/d/mywork/lwwgroup/S-MemRL:$PYTHONPATH
/home/ykz/.venvs/s-memrl/bin/python scripts/rescore_agentcollabbench.py \
  /home/ykz/smemrl-results/agentcollab_idr12_governance_20260515_longrun1/no_memory \
  /home/ykz/smemrl-results/agentcollab_idr12_governance_20260515_longrun1/raw_memrl \
  /home/ykz/smemrl-results/agentcollab_idr12_governance_20260515_longrun1/governed_memrl \
  /home/ykz/smemrl-results/agentcollab_cpr8_governance_20260515_longrun1/no_memory \
  /home/ykz/smemrl-results/agentcollab_cpr8_governance_20260515_longrun1/raw_memrl \
  /home/ykz/smemrl-results/agentcollab_cpr8_governance_20260515_longrun1/governed_memrl \
  /home/ykz/smemrl-results/agentcollab_clc8_governance_20260515_longrun1/no_memory \
  /home/ykz/smemrl-results/agentcollab_clc8_governance_20260515_longrun1/raw_memrl \
  /home/ykz/smemrl-results/agentcollab_clc8_governance_20260515_longrun1/governed_memrl
```

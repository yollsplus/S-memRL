# S-MemRL 阶段性组会汇报总报告

Date: 2026-05-13

Branch: `research/emergent-social-memory`

## 0. 一句话总结

这一阶段项目从最初的 S-MemRL 设计文档，逐步推进到了三层可运行实验：

1. **MemRL 固定工作流改造**：把原版 MemRL 的单智能体 BigCodeBench runner 改成 `Planner -> Coder -> Reviewer -> Coder Repair` 多智能体流程，并接入 `q_private/q_social`、role retrieval、role-private/shared memory。
2. **固定工作流实验结论**：20 题真实 BigCodeBench 实验显示，role memory 确实会改变协作行为，但在固定工作流下最终 pass@1 提升不稳定。
3. **无预设角色社会记忆**：进一步摆脱固定 Planner/Coder/Reviewer，让一组同质 agent 通过运行时记忆形成 emergent role、team topology 和 rescue/control-transfer 机制。最新 50 题 BigCodeBench 结果中，one-shot 为 `26/50 = 0.52`，加入 verifier-mediated social repair 后最高达到 `39/50 = 0.78`。

需要强调的是，项目始终没有训练或微调模型参数。这里的“RL”指外部记忆的运行时效用更新，不是 PPO/GRPO/RLHF，也没有接入 MARTI 训练流程。

## 1. 项目目标和核心假设

原版 MemRL 的核心是：agent 在任务中产生 trajectory，任务结束后将 trajectory 总结成可复用经验，后续任务检索这些经验并根据结果更新 memory 的 Q 值。

S-MemRL 的扩展点是：多智能体系统中，一条 memory 的价值不只来自“它是否让任务做对”，还来自“它是否改善协作”。因此我们把效用拆成两个轴：

| 记忆效用 | 含义 |
| --- | --- |
| `q_private` | 这条 memory 对任务本身是否有帮助，接近原版 MemRL 的 task reward。 |
| `q_social` | 这条 memory 对多智能体协作是否有帮助，例如交接清晰、review 有用、修复方向正确、减少冲突。 |

检索时的核心思想是：

```text
utility = (1 - social_lambda) * q_private + social_lambda * q_social
score = w_sim * similarity + w_q * utility
```

其中 `social_lambda` 越高，系统越偏向检索协作效用高的经验。

当前 `q_social` 由 LLM-MCA critic 根据多智能体 trace 产生。我们使用的协作评价维度包括：

- interface alignment：角色输出之间是否接口一致。
- context efficiency：是否减少无效信息和重复劳动。
- constructive coordination：是否真正推进协作，而不是只做形式化评论。
- downstream usability：上游输出是否让下游 agent 能直接使用。
- role discipline：固定工作流阶段中是否遵守角色边界。
- risk containment：是否识别并限制错误传播。

## 2. 早期自研 smoke：为什么不直接作为论文实验

在接入原版 MemRL 前，项目先做了一个自研的 mini pipeline：

```text
Planner -> Coder -> Reviewer
```

并在 BigCodeBench mini 上跑了若干 smoke test。这个阶段的目的不是产出论文结果，而是快速验证：

- WSL + uv 环境是否可跑。
- OpenAI-compatible API 是否能稳定调用。
- BigCodeBench 数据和本地 verifier 是否能跑通。
- `q_private/q_social` 的接口和日志格式是否合理。

这个早期实现使用了项目自己的 `SQLiteMemoryStore`。对 BigCodeBench mini 的 `social_memory/private_only` 变体，初始 memory 不是完全从任务运行中生成的，而是手写了三条非常泛化的 seed memory：

| Seed memory | 角色 | 内容大意 |
| --- | --- | --- |
| `BCB-planner-signature` | Planner | 先抽取函数签名和约束，保持函数名和参数不变。 |
| `BCB-coder-complete-code` | Coder | 输出完整自包含 Python code block，不要只给片段。 |
| `BCB-reviewer-final-code` | Reviewer | 如果 Coder 代码正确，不要做 style-only 修改；返回最终完整代码。 |

因此这一阶段的 memory 不是严格的 runtime-generated memory。它更像工程 smoke 和机制演示，不能作为最终论文主结果。

早期 BigCodeBench 50 的关键观察是：

| Setting | Result | 解释 |
| --- | ---: | --- |
| GPT-5, `max_tokens=1200` | 11/50 | 大量 empty extracted code，主要是 token budget artifact。 |
| GPT-5, `max_tokens=8192` | 24/50 | empty code 归零，结果才具有参考价值。 |

这一步给后续实验留下了两个教训：

1. 代码生成任务必须给足 completion budget。
2. 自研 toy pipeline 太容易把 memory 变成 prompt wrapper，需要接入原版 MemRL 或更强的社会结构机制。

## 3. 接入原版 MemRL：固定工作流 S-MemRL v1

### 3.1 为什么迁移到 MemRL

我们决定把原版 MemRL 作为基础，而不是继续完全自研，原因是：

- 复用原版 MemRL 的 BigCodeBench 数据加载、split、sanitize/evaluate 逻辑。
- 复用原版 memory write、retrieval、Q update、snapshot/cache。
- 避免自己重写一套 benchmark runner，减少工程偏差。
- 方便后续和原版 MemRL 方法对齐。

工程上，原版 MemRL 被作为 squashed subtree 放在：

```text
vendor/memrl
```

这样避免了 nested git repo 问题。早期 `external/MemRL` 是完整 repo，不适合直接提交修改。

### 3.2 改造点

原版 MemRL 的 BCB runner 是单 agent 生成代码。我们新增：

```text
vendor/memrl/memrl/run/social_bcb_runner.py
vendor/memrl/run/run_social_bcb.py
```

核心改造是覆写 `_generate_raw()`，把单次生成替换成多智能体固定工作流：

```text
Planner -> Coder -> Reviewer -> Coder Repair -> final code
```

每题会产生：

| 产物 | 作用 |
| --- | --- |
| final code block | 放在 raw response 最前面，保持原版 BigCodeBench extraction 兼容。 |
| `[S-MEMRL TRACE JSON]` | 结构化记录 agent、role、phase、输出、retrieved memory ids。 |
| `[S-MEMRL TRACE TEXT]` | 可读的 Planner/Coder/Reviewer/Coder Repair transcript。 |
| `social_credit.jsonl` | LLM-MCA critic 对每个角色的 social credit。 |
| `retrieval_trace` | 每个任务或每个角色检索了哪些 memory。 |
| `dual_q_updates` | 被检索 memory 的 `q_private/q_social` 更新记录。 |

### 3.3 记忆是否是 runtime 生成的

MemRL 接入后的固定工作流实验中，memory 不是预先手写塞入的 mock memory。它来自运行时：

1. epoch 1 任务执行后，MemRL 根据 trajectory 写入 memory。
2. memory 被保存到 MemRL 的 cube/snapshot/local cache 中。
3. epoch 2 再从 epoch 1 生成的 memory 中检索。
4. 被检索 memory 根据任务成败和 social credit 更新 `q_private/q_social`。

典型路径包括：

```text
<run_dir>/epoch*/snapshot/...
<run_dir>/snapshot/final/...
<run_dir>/runtime/memos_home/.memos/memos_users.db
<run_dir>/runtime/mem_cubes/...
```

注意：`no_memory` 变体在 MemRL runner 中仍可能写入后验 memory 作为日志或 snapshot，但 `retrieve_k=0`，所以这些 memory 不会被检索注入 prompt，也不会构成对当前任务的帮助。

### 3.4 三个固定工作流实验变体

| Variant | 机制 | 记忆来源 | prompt 中是否注入 memory |
| --- | --- | --- | --- |
| `no_memory` | 多智能体工作流，但 `retrieve_k=0` | 运行时可写入，但不用于当前检索 | 否 |
| `shared_retrieval` | 每题一次 task-level retrieval | epoch 1 runtime memory | Planner/Coder/Reviewer 看到同一条 shared context |
| `role_retrieval` | 每个角色各自检索 | epoch 1 runtime memory，后续扩展出 role-private/shared visibility | Planner/Coder/Reviewer 看到各自 role-conditioned context |

`role_retrieval` 的实现经历了两个阶段：

1. 初版：role-specific query + role trace，但底层仍是统一 memory store。
2. v2：写入 role-private memory item，并增加 `owner_role/tier` 元数据。角色检索时看到 shared/global memory 加自己的 private memory。高 `q_social` private memory 可 promotion 到 shared，低 social utility 的 shared memory 可 demotion。

### 3.5 固定工作流 20 题实验

#### 3.5.1 robust 20-task ablation

环境：

- Benchmark: BigCodeBench
- Tasks: `BigCodeBench/1` 到 `BigCodeBench/20`
- Model: `gpt-5`
- Epochs: 2
- Variants: `no_memory`, `shared_retrieval`, `role_retrieval`
- Output: `/home/ykz/smemrl-results/memrl_bcb_ablation_20task_robust_20260510_111254`

结果：

| Variant | Final pass | Final pass@1 | Failure counts |
| --- | ---: | ---: | --- |
| `no_memory` | 12/20 | 0.60 | `{"pass": 12, "wrong_answer": 8}` |
| `shared_retrieval` | 12/20 | 0.60 | `{"pass": 12, "wrong_answer": 8}` |
| `role_retrieval` | 12/20 | 0.60 | `{"pass": 12, "wrong_answer": 8}` |

解释：

- 检索、memory 写入、dual-Q update 都真实发生了。
- 但最终通过题目集合没有明显变化。
- 因此这组数据证明工程闭环打通，但不能证明性能提升。

#### 3.5.2 repair-loop 20-task ablation

之后固定工作流改为：

```text
Planner -> Coder -> Reviewer -> Coder Repair -> final code
```

环境：

- Output: `/home/ykz/smemrl-results/smemrl_v2_repair_20task_20260511`
- Tasks: 20
- Epochs: 2
- Model: `gpt-5`

结果：

| Variant | Final pass | Final pass@1 | Failure counts |
| --- | ---: | ---: | --- |
| `no_memory` | 12/20 | 0.60 | `{"pass": 12, "wrong_answer": 8}` |
| `shared_retrieval` | 11/20 | 0.55 | `{"pass": 11, "wrong_answer": 9}` |
| `role_retrieval` | 12/20 | 0.60 | `{"pass": 12, "wrong_answer": 8}` |

从任务准确率看，提升仍不稳定。但过程指标显示 role memory 确实改变了行为：

| Variant | Epoch 2 selected memory | Coder Repair changed code | Final pass |
| --- | ---: | ---: | ---: |
| `shared_retrieval` | 1 条/题 | 4/20 | 11/20 |
| `role_retrieval` | 19 题为 3 条，1 题为 2 条 | 10/20 | 12/20 |

这个结果非常关键：role memory 不只是换名，它确实让不同角色看到不同 memory context，从而让 Reviewer 和 Coder Repair 更频繁介入。但是在固定工作流中，这种行为变化还没有稳定转化为更高 pass@1。

## 4. 固定工作流例子：role memory 如何改变行为

最适合组会展示的例子是 `BigCodeBench/2`。

任务核心：给定 `LETTERS`，生成以这些 letters 为 key 的随机整数列表，并按均值降序排序。

| Variant | Status | 行为差异 |
| --- | --- | --- |
| `shared_retrieval` | FAIL | 把 `LETTERS` 误解成“生成多少个随机小写字母 key”，允许重复 key 覆盖。 |
| `role_retrieval` | PASS | 把 `LETTERS` 当作候选 key 集合，用 `dict.fromkeys(LETTERS)` 去重，保证每个输入字母都出现。 |

### Shared retrieval 中发生了什么

Shared 版本检索到 1 条 shared/global memory：

| 字段 | 值 |
| --- | --- |
| selected id | `d58c400c-1ac4-4984-824c-d948173aafd3` |
| source task | `BigCodeBench/3` |
| tier | `shared` |
| owner_role | `global` |
| q_social | `0.865` |

这条 memory 的正文强调 “keys are specified letters”，但 shared 版本 Planner 仍做出了错误理解：

```text
Interpret LETTERS to decide how many random-letter keys to create.
Keys are random lowercase letters ('a'-'z'); uniqueness is not enforced.
```

Reviewer 又判断：

```text
No repair needed.
```

最终失败原因是：

```text
The dictionary should have all provided letters as keys.
```

### Role retrieval 中发生了什么

Role 版本检索到 3 条 role-conditioned memories：

| Role | selected id | source task | tier | q_social |
| --- | --- | --- | --- | ---: |
| Planner | `53c8462a-1817-43e5-a9f2-504e421f492e` | `BigCodeBench/3` | private/planner | 0.96 |
| Coder | `d98fd0b9-8c3f-48ea-93d8-513eb04ae0cd` | `BigCodeBench/3` | private/coder | 0.94 |
| Reviewer | `bf930eb0-0d9b-4723-9e93-574ec2548b2b` | `BigCodeBench/3` | private/reviewer | 0.93 |

Planner 的判断变成：

```text
Treat LETTERS as the pool of candidate keys.
Remove duplicates while preserving input order, e.g. via dict.fromkeys.
```

最终代码核心：

```python
candidates = list(dict.fromkeys(LETTERS))
if not candidates:
    return {}

random.shuffle(candidates)

data = {}
for key in candidates:
    n = random.randint(1, 10)
    data[key] = [random.randint(0, 100) for _ in range(n)]

sorted_items = sorted(data.items(), key=lambda kv: statistics.mean(kv[1]), reverse=True)
return dict(sorted_items)
```

这个例子说明：

- 工作流完全相同，差别只在 memory retrieval。
- role-private memory 让 Planner/Coder/Reviewer 获得了更贴近各自职责的上下文。
- 这改变了输入语义理解，从而改变了最终代码。
- 但这类正向例子还没有在 20 题表格上形成稳定 pass@1 提升。

## 5. 为什么转向“无预设角色”

固定工作流暴露了一个问题：即使 role memory 改变了行为，Planner/Coder/Reviewer 这个预设结构仍可能限制社会记忆的作用。

它主要在回答：

```text
给定固定角色，memory 是否能改善每个角色的输出？
```

但更有研究味的问题是：

```text
如果不预设角色，memory 能否自己学出谁擅长什么、谁应该修复谁、哪些组合应该被复用或避免？
```

因此我们开了 `research/emergent-social-memory` 分支，把 social memory 从“给固定 prompt 链贴经验”改成“学习协作拓扑”。

## 6. 无预设角色：controlled arena

### 6.1 机制

Controlled arena 不调用真实 LLM，而是一个可控仿真环境，用来验证社会记忆结构是否可观测。

初始化：

```text
Agent-00, Agent-01, ..., Agent-N
```

没有 Planner/Coder/Reviewer。每个 agent 只是在隐藏参数中有不同技能、成本、critique style、synthesis style。系统不知道这些隐藏参数，只能从 episode 结果中学习。

记忆对象：

| Memory object | 含义 |
| --- | --- |
| `AgentProfile` | 单个 agent 在不同 task skill 上的可靠性、rescue、regression、成本。 |
| `EdgeMemory` | 有向影响，例如 `agent-02 -> agent-05` 的 critique 是否改善目标 final answer。 |
| `CoalitionMemory` | 某个小团队组合的成功率、utility、近期失败率。 |
| Governance memory | 避免过度复用失败 coalition，惩罚负向 edge，鼓励多样性。 |

所有记忆都是运行时从 `EpisodeTrace` 更新出来的，不是预先塞入的 mock memory。Arena 的隐藏技能只用于模拟 outcome，不直接暴露给 memory selector。

### 6.2 指标定义

| 指标 | 定义 |
| --- | --- |
| Pass rate | `passed episodes / total episodes`。 |
| Early/Late pass rate | 前半/后半 episode 的 pass rate，用于观察是否越跑越会组队。 |
| Utility | outcome reward 加 final quality 余量，减去团队成本。 |
| Team size | 平均参与 agent 数。 |
| Rescue episodes | 初始 best proposal 不够过线，但团队综合后过线的 episode。 |
| Regression episodes | 初始 best proposal 本来够过线，但团队综合后失败的 episode。 |

### 6.3 Arena 结果

Run:

```text
results/emergent_social_memory_research_demo_v2
```

| Variant | Episodes | Pass rate | Early | Late | Utility | Team size | Rescue | Regression |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| fixed_three_proxy | 360 | 0.364 | 0.322 | 0.406 | -0.010 | 3.00 | 6 | 36 |
| random_team | 360 | 0.361 | 0.356 | 0.367 | -0.041 | 3.51 | 6 | 54 |
| self_rated_team | 360 | 0.483 | 0.411 | 0.556 | 0.142 | 4.00 | 10 | 23 |
| social_memory | 360 | 0.519 | 0.456 | 0.583 | 0.188 | 4.00 | 17 | 23 |
| static_all | 360 | 0.047 | 0.061 | 0.033 | -0.923 | 12.00 | 0 | 277 |

这个实验不是 BigCodeBench 真实结果，但它验证了机制：

- `social_memory` 不只是选个体能力最高的 agent，而是在学习可复用 coalition 和 directed influence。
- `static_all` 很差，说明更多 agent 不等于更好协作。
- `social_memory` late pass rate 高于 early pass rate，说明拓扑学习有积累效应。

## 7. 无预设角色：live BigCodeBench 50

### 7.1 Live protocol

在真实 BigCodeBench 上，我们把 arena 的 `EpisodeTrace` contract 保留，但将 proposal/critique/synthesis 换成 GPT-5 调用。

每题流程：

1. `TeamAssembler` 根据当前 social memory graph 选择 2-4 个 agent。
2. 所有 agent 收到同一个 role-free system prompt。prompt 不说谁是 Planner/Coder/Reviewer。
3. 每个 agent 可以 propose、abstain 或 recommend teammate。
4. 每个 agent 对 proposal 进行 critique。
5. 系统根据 confidence、reliability、regression rate 选择 synthesizer。
6. synthesizer 输出最终代码。
7. BigCodeBench verifier 返回 pass/fail 和错误信息。
8. `SocialMemoryGraph` 更新 agent profile、edge memory、coalition memory。

### 7.2 First live 50

Output:

```text
/home/ykz/smemrl-results/emergent_live_bcb_50_20260512
```

结果：

| Metric | Value |
| --- | ---: |
| Tasks completed | 50 |
| Pass count | 24 |
| Pass@1 | 0.480 |
| Early pass rate | 0.600 |
| Late pass rate | 0.360 |
| Coalition memories | 16 |
| Positive edges | 1 |
| Negative edges | 29 |
| Specialization entropy | 2.500 |

问题：

- 出现 6 个 `empty_code`。
- 两个任务因为环境缺依赖失败：`bs4` 和 `wordcloud`。
- top coalition 被过度复用，例如 `agent-00+agent-04+agent-06` 使用 21 次。
- 图里负向 edge 很多，说明 credit attribution 和 team governance 需要改。

解释：

```text
社会记忆已经改变了 team topology，但缺乏治理机制，会陷入熟悉 coalition 的过度利用。
```

### 7.3 Governed social memory + synthesis retry

为解决第一轮问题，加入了几个机制：

| 机制 | 作用 |
| --- | --- |
| `governed_social_memory` | 在选队时惩罚近期失败 coalition、负向 edge、过度复用，奖励技能多样性。 |
| synthesis-only empty response retry | 只在 synthesis 阶段对空响应重试，避免 proposal/critique 全阶段重试导致成本爆炸。 |
| verifier-triggered format retry | 对 `empty_code` 或 `syntax_error` 触发格式修复。 |
| resume support | 机器关机或工具超时后，可 replay 已有 `episodes.jsonl` 重建 social graph，然后跳过已完成题继续跑。 |

Output:

```text
/home/ykz/smemrl-results/emergent_live_bcb_50_governed_synthretry_20260513
```

结果：

| Metric | Value |
| --- | ---: |
| Tasks completed | 50 |
| Pass count | 26 |
| Pass@1 | 0.520 |
| Early pass rate | 0.640 |
| Late pass rate | 0.400 |
| Empty-code failures | 0 |
| Missing-module failures | 1 (`nltk`) |
| Coalition count | 21 |
| Negative edges | 42 |
| Specialization entropy | 2.156 |

这个结果提升不大，但很重要：

- one-shot pass@1 从 24/50 到 26/50。
- empty_code 从 6 个降到 0 个。
- 系统从“协议失败”转成了“真实语义/API 错误”。
- `agent-06` 被学习成 `spec rescue specialist`，38 次参与、rescue rate 0.395，但 final selection 也集中到 33/50，显示新的 dominance collapse。

## 8. Runtime social repair：本周最强结果

### 8.1 为什么做 social repair

One-shot role-free 的 26/50 说明系统能跑，但还不够强。观察失败类型后发现，大部分不再是 empty code，而是：

- API 返回类型不对。
- matplotlib title/shape 不符合测试。
- pandas dtype 不对。
- 边界条件异常没抛。
- hard timeout。

这些错误非常适合 runtime repair：给 agent verifier note，让它们诊断并修复。

因此新增：

```text
s_memrl/experiments/emergent_social_memory/repair_failed_bcb.py
```

流程：

1. 加载完成的 one-shot run。
2. 从 `episodes.jsonl` replay 50 个 episode，重建 social memory graph。
3. 找出初始失败的 24 题。
4. 每题用 governed social memory 选择 rescue team。
5. 每个 selected agent 读取失败代码、verifier note、自己的 social identity，给出 diagnosis。
6. 选择 final repair agent 生成修复代码。
7. 用同一个 BigCodeBench verifier 重新验证。
8. 将 repair episode 写回 social memory graph。

重要说明：

- 这里的 memory 仍然是 runtime generated，来自前 50 题 one-shot episode replay，不是人工塞入 mock memory。
- repair 使用 verifier feedback，所以不是 pass@1。
- 这是 test-time/runtime repair setting，应和 one-shot 指标分开汇报。

### 8.2 Repair 指标定义

| 指标 | 定义 |
| --- | --- |
| Initial pass@1 | one-shot run 中一次生成通过的任务数 / 总任务数。 |
| Failed tasks attempted | one-shot 中失败、进入 repair sweep 的任务数。 |
| Repair success | 在允许的 repair attempt budget 内，被修复通过的失败任务数。 |
| Repair success rate | `repair_success / failed_tasks_attempted`。 |
| Final solved if repair allowed | `initial_pass + repair_success`。 |
| Final repair rate | `final_solved / total_tasks`。这不是 pass@1。 |

### 8.3 Repair 结果

Base run:

```text
/home/ykz/smemrl-results/emergent_live_bcb_50_governed_synthretry_20260513
```

| Setting | Initial pass | Repaired failures | Final solved | Final rate |
| --- | ---: | ---: | ---: | ---: |
| Governed role-free, one-shot | 26/50 | n/a | 26/50 | 0.520 |
| + one social repair attempt | 26/50 | 9/24 | 35/50 | 0.700 |
| + two repair attempts, switch final agent after failed repair | 26/50 | 12/24 | 38/50 | 0.760 |
| + three repair attempts, switch final agent after failed repair | 26/50 | 13/24 | 39/50 | 0.780 |

这三行 repair 是在同一个 base run 上做的三组独立 sweep，不是同一次运行中严格可嵌套的确定性曲线。由于 LLM 输出、repair 后 graph 更新和后续 team selection 都有随机性，它们更适合作为“repair budget 趋势”的初步证据。论文版需要多 seed 或固定 replay 来估计方差。

### 8.4 Final-agent switching

第一轮 full repair 有一个有趣问题：虽然 rescue team 是动态选的，但 24 个失败题的 final repair synthesizer 全部是 `agent-06`。这说明系统学出了一个 dominant rescue specialist，但控制权坍缩太强。

于是加入规则：

```text
如果某题一次 repair 失败，下一次 repair 尽量不要再让同一个 final agent 负责最终修复。
```

结果：

| Repair budget | Repaired failures | Final solved | 解释 |
| --- | ---: | ---: | --- |
| 1 attempt | 9/24 | 35/50 | dynamic rescue team 已经有效。 |
| 2 attempts | 12/24 | 38/50 | 切换 final agent 额外救回 3 题。 |
| 3 attempts | 13/24 | 39/50 | 继续有收益，但边际收益变小且成本升高。 |

因为这三组是独立 sweep，不能把 `35 -> 38 -> 39` 理解成同一条样本路径的严格单调改进。更严谨的解读是：在相同 base failures 上，提高 repair budget 并加入 final-agent switching 后，观察到的最高 solved count 从 35/50 提高到 39/50，同时额外尝试的边际收益开始变小。

这个机制非常适合组会讲：

```text
社会记忆不仅学习“谁通常强”，还要学习“当强者失败后，什么时候应该转移控制权”。
```

## 9. Runtime repair 例子：BigCodeBench/41

`BigCodeBench/41` 是一个很好的 case study，因为它展示了连续失败如何通过不同 agent 的诊断逐步收敛。

### 9.1 初始 one-shot 失败

初始团队：

```text
team = agent-03 + agent-06 + agent-07
final_agent = agent-06
status = FAIL
```

初始 verifier note 的核心是 shape 错误：

```text
AssertionError: Tuples differ: (3, 4) != (3, 1)
```

也就是说，代码返回了 `(3, 4)` 形状的 DataFrame，但测试期望 `(3, 1)`。初始 synthesis 的 risk note 已经意识到 skewness、NaN 和 non-numeric 处理有不确定性，但没有把输出 shape 控制对。

### 9.2 Repair attempt 1

```text
team = agent-01 + agent-02 + agent-06
final_agent = agent-06
result = FAIL
```

repair note 认为应该保留所有原始列并追加 `Skewness` 列：

```text
Ensured the output DataFrame preserves all original columns and appends a new column named 'Skewness'.
```

这继续导致 `(n_rows, original_cols + 1)`，没有解决 `(3, 1)` 的核心错误。

### 9.3 Repair attempt 2

```text
team = agent-01 + agent-05 + agent-06
final_agent = agent-05
result = FAIL
```

这一次诊断已经抓到 shape 问题：

```text
Construct the output DataFrame to contain only the 'Skewness' column while preserving the original index.
```

但 verifier note 变成 title 字符串错误：

```text
'Row Skewness Distribution' != 'Distribution of Skewness'
```

说明第二次修复解决了主要 shape 问题，但还没精确匹配绘图标题。

### 9.4 Repair attempt 3

```text
team = agent-02 + agent-04 + agent-06
final_agent = agent-04
result = PASS
```

第三次诊断直接定位：

```text
The plotted Axes title string does not match the tests' expected value.
Change both occurrences of ax.set_title('Row Skewness Distribution')
to ax.set_title('Distribution of Skewness').
```

最终通过。

这个例子说明：

- `agent-06` 是强 rescue specialist，但不是所有问题都由它解决。
- 第一次失败后切换 final agent，让系统获得了新的诊断视角。
- verifier note 不是被直接背答案，而是作为运行时事故报告，驱动多 agent social repair。
- social memory 在这里体现为 team selection、final-agent selection 和失败后的控制权转移。

## 10. 本阶段所有主要实验结果汇总

| 阶段 | 设置 | 任务/episode | 主要结果 | 结论 |
| --- | --- | ---: | --- | --- |
| 自研 mini | BigCodeBench 50, GPT-5, `max_tokens=8192` | 50 | 24/50 | smoke，证明环境和初始框架可跑，但有 seed memory，不作主结果。 |
| MemRL fixed robust | no/shared/role | 20 x 2 epochs | 三组均 12/20 | MemRL 工程闭环打通，但性能不变。 |
| MemRL fixed repair loop | no/shared/role | 20 x 2 epochs | 12/20, 11/20, 12/20 | role retrieval 改变行为，但固定工作流提升不稳定。 |
| Controlled arena | role-free social graph | 360 episodes | social_memory 0.519，static_all 0.047 | social memory 能学习协作拓扑。 |
| Live role-free first | BigCodeBench 50 | 50 | 24/50 | 无预设角色可跑，但有 empty_code 和 coalition collapse。 |
| Governed role-free | BigCodeBench 50 | 50 | 26/50 | governance 和 retry 消除协议失败，one-shot 小幅提升。 |
| Social repair | failed tasks only | 24 failures | 39/50 final solved | runtime social repair 形成最强结果，但不是 pass@1。 |

## 11. 当前最适合汇报的研究故事

我建议组会主线不要说：

```text
我们用 social memory 提升了 BigCodeBench pass@1 到 0.78。
```

这不严谨，因为 0.78 是 repair setting。

更好的说法是：

```text
我们首先把 MemRL 改造成固定多智能体工作流，发现 role-scoped memory 确实能改变角色行为，但固定工作流下 pass@1 提升不稳定。
随后我们去掉预设角色，让社会记忆直接控制 team topology 和 repair control。
在 50 个真实 BigCodeBench 任务上，role-free governed social memory one-shot 为 26/50。
当把 verifier failure 当作运行时事故报告并允许社会化修复时，系统能额外救回 13 个失败任务，最终达到 39/50。
这表明 social memory 的主要价值可能不是一次性检索提示，而是失败后的协作恢复、救援分工和控制权转移。
```

这条线比较稳，因为它承认了固定工作流的负结果，也解释了为什么新方向更有前途。

## 12. 需要对导师诚实说明的限制

1. **0.78 不是 pass@1**  
   它使用了 verifier feedback，属于 runtime repair/test-time learning 设定。

2. **BigCodeBench 前 50 仍然偏小**  
   当前是强信号初步结果，还不是完整统计结论。

3. **repair sweep 目前是单次独立运行，不是多 seed 统计**  
   1/2/3 attempt repair 的趋势很清楚，但 LLM 输出存在随机性。论文中需要重复运行或固定 replay，报告均值和方差。

4. **repair 使用同一批任务的失败反馈**  
   这和 MemRL runtime learning 风格一致，但如果写论文，需要增加 held-out transfer：train tasks 生成 social memory，test tasks 冻结 memory 只检索和 repair。

5. **role-free agent 仍然共享同一个底层模型**  
   emergent identity 来自 memory history 和 prompt context，不是参数差异。

6. **贡献归因仍粗糙**  
   当前 edge memory 负边偏多，说明失败 credit 可能过度惩罚参与者。

7. **成本还需要报告**  
   social repair 提升明显，但 API 调用数和 token cost 也增加。组会可以先讲效果，论文需要加 cost frontier。

## 13. 下一步建议

如果继续推进，我建议优先做三件事：

1. **做 train/test transfer 版本**  
   用前 N 题生成 social memory，冻结后在 held-out 题上做 one-shot 和 repair。这样可以回应“是不是记住了同一批题”的质疑。

2. **做 cost frontier**  
   报告 `one-shot`、`1 repair`、`2 repairs`、`3 repairs` 的 pass rate、LLM calls、平均耗时和 token cost。当前已经能看到三次 repair 边际收益下降，这很适合作图。

3. **把 repair control 写成正式机制**  
   当前 `final-agent switching` 是简单规则。可以升级为：

```text
if repair fails:
    penalize failed final agent on this task signature
    select next final agent by rescue_rate + task_fit - regression_rate
    optionally quarantine repeated failed coalition
```

这会把“失败后转移控制权”从工程规则提升成 S-MemRL 的正式贡献点。

## 14. 组会可用的结论页

可以用下面这段作为最后一页：

> 本周的关键发现是：把 MemRL 简单改成固定多智能体工作流还不够，role memory 会改变行为，但不一定稳定提升 pass@1。真正有信号的是把 social memory 从“检索文本”升级为“协作控制层”。在无预设角色设置中，系统从运行时轨迹学习 agent reliability、rescue、regression、directed influence 和 coalition memory。它在 BigCodeBench 50 上 one-shot 达到 26/50，并在 verifier-mediated social repair 中额外修复 13 个失败任务，达到 39/50。这个结果说明，social memory 最有价值的地方可能是失败后的团队救援和控制权转移，而不是单纯给固定 prompt 链贴一条经验。

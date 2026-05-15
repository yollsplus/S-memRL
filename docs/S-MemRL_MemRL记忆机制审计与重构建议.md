# S-MemRL MemRL 记忆机制审计与重构建议

Date: 2026-05-15

Branch: `research/emergent-social-memory`

## 结论

当前 role-free 线已经实现了一个可运行的 social memory lifecycle，但它还不应被视为最终成品机制。

核心问题不是“有没有 private/shared 字段”，而是：

1. memory build 没有完全使用原版 MemRL 的 trajectory proceduralization；
2. retrieval 没有完全使用原版 MemRL 的 `retrieve_query` / similarity-Q hybrid path；
3. q update 没有完全使用原版 MemRL 的 `update_values` / `add_memories` 闭环；
4. `q_social` 当前仍偏粗糙，主要由 verifier outcome 或简单 social signal 驱动，而不是稳定的 MemRL-style value memory。

因此，下一步建议不要继续扩大当前自研 lightweight memory store，而是把底层 memory learning 交回 MemRL。S-MemRL 只负责多智能体协作编排、社会关系建模、团队选择、角色/agent 权限和 trace 结构化。

## 原版 MemRL 的最低闭环

审计对象：

```text
external/MemRL
```

核心文件：

```text
external/MemRL/memrl/service/memory_service.py
external/MemRL/memrl/service/builders.py
external/MemRL/memrl/service/retrievers.py
external/MemRL/memrl/service/updater.py
external/MemRL/memrl/service/value_driven.py
external/MemRL/memrl/run/bcb_runner.py
```

原版 BCB 的实际流程：

1. `retrieve_query(prompt, k, threshold)`
   - 从 `dict_memory/query_embeddings/MemOS` 中检索候选；
   - 使用 similarity + Q 混合打分；
   - 返回 selected memory IDs 和 candidates。

2. agent 根据 memory context 生成答案。

3. verifier 评估答案。

4. `update_values(successes, retrieved_ids_list)`
   - 对被检索 memory 的 `q_value` 做 RL-style 更新；
   - reward 来自任务成功/失败。

5. `add_memories(...)`
   - 根据 task description、trajectory、success、retrieved IDs 写入新 memory；
   - 使用 `BuildStrategy.PROCEDURALIZATION` 时，会调用 LLM 把 trajectory 转成 high-level script；
   - 使用 `UpdateStrategy.ADJUSTMENT` 时，失败会生成 reflection/adjustment memory。

这条链才是 MemRL 的核心：

```text
trajectory -> proceduralization/reflection memory -> retrieve_query -> q_value update -> add/update memory
```

## 当前 Role-Free 实现的问题

当前 `s_memrl/emergent/social_memory_system.py` 做到了：

- private/shared visibility；
- `q_private/q_social` 字段；
- promotion/demotion/quarantine；
- runtime-generated memory；
- runner prompt 注入和 verifier 后更新。

但它没有达到 MemRL 的最低语义强度：

| 模块 | 当前实现 | 问题 |
| --- | --- | --- |
| Build | 模板生成 `transactive_success` / `failure_reflection` | 没有使用 MemRL proceduralization prompt，总结质量弱 |
| Retrieve | task signature + dual-Q 排序 | 没有使用 MemRL vector retrieval / query embeddings / similarity-Q hybrid |
| Update | 自写 EMA | 没有使用 MemRL `update_values` 的统一 q update 路径 |
| Add/update | 自写 dict/list memory | 没有使用 MemOS/MemCube 存储和 snapshot |
| q_social | verifier/social signal proxy | 不够接近原版 RL memory update 语义 |
| Recovery | export 有，但 load/roundtrip 不完整 | repair sweep 可能不能恢复真实 memory state |

所以，如果直接跑大 bench，会出现一个危险：

> 我们报告的是 S-MemRL，但底层 memory learning 不是 MemRL，只是一个外观相似的轻量 memory cache。

这个风险必须先修。

## 推荐重构：双 MemRL 服务

最稳的路线是把 private memory 和 social memory 都交给 MemRL，只是用两个服务实例承载不同 reward 语义。

```text
S-MemRL orchestrator
  |
  |-- Private MemRL service(s)
  |     - 记 agent 自己的任务经验
  |     - q_value ~= private/task utility
  |     - reward = verifier pass/fail 或 agent-local reward
  |
  |-- Social MemRL service
        - 记团队协作、交接、审查、修复、控制转移经验
        - q_value ~= social utility
        - reward = LLM-MCA social critic / institutional outcome
```

这样做的好处：

- 两套 memory 都使用原版 MemRL 的 `build/retrieve/update/add`；
- 不需要我们自写 `q_private/q_social` 更新逻辑；
- `q_private` 可以解释为 private service 的 `q_value`；
- `q_social` 可以解释为 social service 的 `q_value`；
- S-MemRL 的创新点回到协作编排，而不是重写 MemRL。

## 具体数据流

### 1. Private MemRL

粒度：每个 agent 一个 private memory namespace。

可选实现：

- 每个 agent 一个 MemRL `user_id`；
- 或一个 MemRL service，但 metadata 中标记 `owner_agent` 并在 retrieval 前过滤。

推荐先用每个 agent 一个 user/cube，隔离最清晰。

Build input:

```text
task_description = current task prompt
trajectory = this agent's proposal / critique / synthesis turn + verifier result
success = task passed or agent-local success proxy
retrieved_memory_ids = private memories retrieved for this agent
```

Update:

```text
private_service.update_values([task_success], [retrieved_private_ids])
private_service.add_memories(...)
```

### 2. Social MemRL

粒度：团队共享一个 social memory namespace。

Build input:

```text
task_description =
  task prompt
  + social situation key
  + failure type / handoff type / coalition signature

trajectory =
  structured multi-agent trace:
  - selected team
  - proposals
  - critiques
  - final synthesizer
  - retrieved private/social memories
  - verifier result
  - repair/control-transfer events
  - critic social credit

success =
  social outcome, not necessarily task pass:
  e.g. useful handoff, successful repair, avoided failed authority,
       high average social credit, or verifier-mediated recovery
```

Update:

```text
social_service.update_values([social_reward], [retrieved_social_ids])
social_service.add_memories(...)
```

这等价于“开一个改造过用途的 MemRL 负责 social”。它可以先不改 MemRL 内核，只是改变输入 trajectory 和 reward 定义。

## q_private / q_social 的新解释

不再在自研 memory item 上维护两个 Q。

改成：

```text
q_private = private MemRL selected memory q_value
q_social  = social MemRL selected memory q_value
```

最终给 agent 的 prompt 可以合并两类 retrieval：

```text
[Private Memory from your own past experience]
...

[Social Memory from team collaboration history]
...
```

团队选择也可以用两者：

```text
agent_score = graph_fit + private_memory_fit + social_authority_fit
team_score  = coalition_graph_fit + social_memory_fit - harmful_history_penalty
```

## 与 vendored MemRL 的关系

当前 `vendor/memrl` 已经有一些 S-MemRL 改造：

- `update_dual_q_values`
- `q_private/q_social`
- `s_memrl_memory_tier`
- role-private memory 写入
- social critic for fixed workflow

但如果目标是“短期内让机制稳”，不建议继续依赖自研 role-free `SocialMemorySystem`。

更好的做法：

1. 保留 vendored MemRL 的这些改造作为参考和 fixed workflow baseline；
2. role-free 新主线引入 MemRL adapter；
3. adapter 内部调用 MemRL 的 `retrieve_query / update_values / add_memories`；
4. private/social 分别用 MemRL service 管理；
5. S-MemRL 外层只做 orchestration 和 social graph。

## 最小可实施版本

短期不必一口气改完整系统。建议先做一个 `MemRLSocialMemoryBackend`：

```text
s_memrl/emergent/memrl_backend.py
```

接口：

```python
retrieve_private(agent_id, task_prompt) -> list[MemoryHit]
retrieve_social(task_prompt, social_context) -> list[MemoryHit]
update_private(agent_id, task_prompt, trajectory, success, retrieved_ids)
update_social(task_prompt, social_trace, social_reward, retrieved_ids)
export_snapshots(output_dir)
```

内部：

- 初始化一个 private MemRL service per agent；
- 初始化一个 social MemRL service for team；
- 所有写入调用 MemRL `add_memories`；
- 所有 Q 更新调用 MemRL `update_values`；
- 所有检索调用 MemRL `retrieve_query`。

现有 `SocialMemoryGraph` 继续保留，负责：

- agent reliability；
- edge synergy；
- coalition utility；
- team selection；
- repair control transfer。

现有 `InstitutionalMemory` 可降级为 social trace formatter/advice helper，不再承担底层 memory learning。

## Bench 前必须完成的检查

在跑正式 bench 前，至少要看到：

1. private MemRL 的 `social_memories` 不再是自写 JSON，而是 MemOS/MemCube snapshot；
2. social MemRL 的 memories 是由 multi-agent trajectory proceduralized 出来的；
3. 检索日志里能区分：
   - private retrieved IDs；
   - social retrieved IDs；
   - selected memory q_value；
   - similarity；
4. 每个 task 后有：
   - private `update_values`；
   - social `update_values`；
   - private `add_memories`；
   - social `add_memories`；
5. held-out test 默认冻结 memory writes；
6. repair/test-time learning 必须单独标注，不能混入 pass@1。

## 推荐下一步

暂停扩大 bench。

先实现 `MemRLSocialMemoryBackend`，并跑一个很小的 smoke：

```text
2 train tasks + 1 held-out task
```

验收标准不是 pass rate，而是：

- private/social 两个 MemRL service 都有 memory 写入；
- memory 内容包含 MemRL proceduralized script；
- retrieval 使用 MemRL `retrieve_query`；
- q update 使用 MemRL `update_values`；
- role-free prompt 中注入的是 MemRL retrieval 结果；
- exported artifacts 能从 MemRL snapshot 恢复。

只有这个 smoke 过了，才值得跑 20/50 task BCB bench。

# SkillMAS 对 S-MemRL 的启发

本文档用于把 SkillMAS 论文中的方法启发迁移到 S-MemRL 项目。注意：这里的判断基于 `D:\虚拟C盘\论文合集\skillma.pdf` 的原论文内容，而不是当前 `D:\虚拟C盘\复现项目\skillmas` 里的临时复现代码。

## 一句话结论

SkillMAS 对 S-MemRL 最有价值的启发不是“也做一个多智能体框架”，而是把 S-MemRL 从普通 memory retrieval 推进为：

> 基于已验证执行证据，对 memory 的真实贡献、role/retrieval 结构的边界，以及二者的协同关系进行信用分配和门控更新。

换句话说，S-MemRL 当前的问题不应只表述为“memory 有没有用”，而应表述为：

> 什么样的 procedural memory 表示、证据筛选和角色化检索结构，才能避免负迁移并产生可迁移帮助？

## SkillMAS 原论文的核心机制

SkillMAS 论文关注的是 post-deployment specialization 中的 adaptation decoupling：skill evolution 和 MAS restructuring 经常被分开优化，但二者实际上互相改变对方的运行条件。技能库变大后，固定 MAS 结构会面临更多 routing/selection/context pressure；而 MAS 结构改变后，如果没有匹配的技能内容，新结构也可能空转。

论文的关键设计是让多个适应模块共享同一个 verified-trace evidence surface：

- Utility Learning：从已验证执行轨迹中更新 Skill Utility 和 Executor Utility。
- Retained Evidence：只保留对后续更新有价值的轨迹证据，而不是把所有历史都塞进后续模块。
- Bounded Skill Evolution：对技能做 create/refine/prune/hold/no-op，但每轮每个相关 skill cluster 最多一次操作，避免技能库无界膨胀。
- Evidence-Gated MAS Restructuring：只有 retained evidence 和 Executor Utility 同时表明存在结构性 mismatch 时，才 add/merge/remove/modify executor，每轮最多一次结构更新。

论文强调：它的贡献不是单独发明 skill evolution 或 MAS restructuring，而是把二者放到同一份验证证据下面协调更新。

## 对 S-MemRL 的直接启发

### 1. 从 retrieved memory 转向 effective memory

SkillMAS 区分 selected skill 和 actually used skill。迁移到 S-MemRL 后，也应该区分：

- retrieved memory：向量检索/混合检索拿到了；
- injected memory：实际放进 prompt；
- used memory：生成结果里真的体现了它的操作；
- effective memory：使用后任务通过或 replay 中带来帮助。

S-MemRL 的信用更新不要给“被检索到”的 memory 自动加分。更合理的是只给 `used + pass` 或 replay 证明有帮助的 memory 加强奖励；对 `retrieved/injected 但未用` 的 memory 不应涨分；对 `used + fail` 或 replay 中 HURT 的 memory 应降权、标记风险或进入 refine。

这能直接缓解当前项目里 observed 的问题：clean procedural memory 能被检索到，但仍因操作方向错配造成负迁移。

### 2. 建立 retained evidence pool，而不是无限 memory 池

SkillMAS 不把所有轨迹都拿去更新后续模块，而是筛 retained evidence。S-MemRL 可以借鉴成一个证据池，只保留高信息量案例：

- reusable success：成功且可抽象为 procedural rule；
- repeated failure：同类任务反复失败；
- near miss：差一点通过，说明局部修复可能有效；
- retrieval-execution mismatch：检索到了 memory，但生成没有使用、用错，或导致 HURT；
- operation mismatch：表面相似但 input source/output target/main operation 不一致。

这比“每个 PASS 都写 procedural memory”更稳，也能让 memory 数量增长和质量控制有依据。

### 3. Memory evolution 需要有界

SkillMAS 的 bounded skill evolution 很适合迁移到 S-MemRL。建议 S-MemRL 对每个 memory cluster 或 operation-signature cluster 每轮最多执行一次：

- create：从 reusable success 生成新 memory；
- refine：根据 HURT/near miss 收紧 applicability；
- prune：删除长期低效或重复 memory；
- hold：放进验证池，等更多证据；
- no-op：证据不足时不更新。

这能防止 procedural memory 因短期偶然结果快速膨胀，也能让 operation signature 的改进成为 representation-level 更新，而不是不断打 benchmark-specific 补丁。

### 4. Role/retrieval policy 也应证据门控更新

SkillMAS 的 MAS restructuring 对 S-MemRL 的对应物不是一定要新增 agent，而是 role/retrieval policy 的边界调整。例如：

- 哪些 role 可以看哪些 memory；
- shared/private memory 是否提升或降级；
- coder 是否能看 planner 的经验；
- retrieval threshold、reranker、applicability verifier 是否切换；
- memory ownership 是否按 task family/operation signature 重新分配。

关键原则是：不要因为一次失败就改 role 结构。只有当 retained evidence 显示同类错配反复出现，并且 memory utility/role utility 指向结构性问题时，才修改 role/retrieval 边界。

这和 S-MemRL 当前路线很契合：项目已经发现 embedding-only retrieval 不能可靠区分 URL download、local file read、CSV generation、filename cleanup 等操作方向。下一步不应写死 URL/glob gate，而应让 operation signature + verifier/reranker 成为 evidence-gated 的结构更新。

## 可迁移实验：SkillMAS 式移植压力测试

SkillMAS Table 2 是一个 ALFWorld-only transplant stress test。原论文明确说它不是 protocol-matched causal factorization，而是机制压力测试，用来观察 skill evolution 和 MAS organization mismatch 是否会伤害性能。

S-MemRL 可以设计同构实验：

| Variant | Memory | Role/retrieval policy | 目的 |
|---|---|---|---|
| Full S-MemRL | final memory | final role/retrieval | 完整系统 |
| Memory only | final memory | seed role/retrieval | 测最终 memory 在初始结构下是否过载/错配 |
| Role only | seed memory | final role/retrieval | 测结构变化没有匹配 memory 内容时是否空转 |
| Seed baseline | seed memory | seed role/retrieval | 初始基线 |

如果 Full 明显优于其他三组，就能支持一个更强的结论：

> S-MemRL 的提升不是单纯来自“多了一些 memory”，而是来自 memory representation 与 role/retrieval policy 的协同演化。

如果 Memory only 低于 baseline，说明最终 memory 在旧检索结构下造成 selection/application overload。  
如果 Role only 低于 baseline，说明角色/检索结构没有匹配的 procedural memory 内容时会空转。  
如果 Full 没有优势，则说明当前 memory evolution 和 role/retrieval update 还没有形成协同，需要回到证据池和 utility 更新机制检查。

## 和当前 S-MemRL 状态的连接

当前 S-MemRL 已经有几个基础能力：

- provenance 可追踪：可以知道 memory 来自哪个 task/status/type/role；
- counterfactual replay：可以比较 no_memory/original/shuffled/LOO；
- clean procedural memory 写入：不再只是源 task spec；
- threshold 参数透传已修；
- 已观察到 clean memory 仍可能因 operation mismatch 造成负迁移；
- operation signature schema 正在成为主线。

SkillMAS 给出的补强方向是：

1. 不只记录 memory 是否被检索，而要记录是否被使用、是否有效；
2. 不把全部 PASS 经验写入长期记忆，而是先进入 retained evidence/validation pool；
3. 用 utility 和 replay 结果驱动 create/refine/prune/hold；
4. 用 evidence gate 决定是否调整 role/retrieval policy；
5. 用 transplant stress test 证明 memory 与 role/retrieval 的协同，而不是只报 pass@1。

## 下一步代码怎么改

### A. 增加 memory 使用证据字段

在 replay 和正式运行结果中，为每条 selected memory 增加：

- `retrieved`: 是否被检索；
- `injected`: 是否进入 prompt；
- `used_by_generation`: 生成代码/解释是否体现该 memory；
- `outcome`: PASS/FAIL；
- `counterfactual_effect`: HELP/HURT/NEUTRAL/UNKNOWN；
- `operation_match`: MATCH/MISMATCH/UNCERTAIN；
- `evidence_type`: reusable_success / repeated_failure / near_miss / retrieval_execution_mismatch。

`used_by_generation` 初期可以用 LLM verifier 或轻量规则近似，不要把它等同于 injected。

### B. 建立 retained evidence builder

新增类似：

```text
s_memrl/evidence/retention.py
```

输入 replay/epoch traces，输出 retained evidence。第一版规则可以很简单：

- PASS 且 replay HELP -> reusable_success；
- FAIL 且 LOO/paired replay 指向某条 memory -> retrieval_execution_mismatch；
- 同一 operation signature 下多次 FAIL -> repeated_failure；
- 原始结果接近通过但关键断言失败 -> near_miss。

### C. 给 procedural memory 加 utility 表

可以维护：

```text
memory_utility[(memory_id, operation_signature)] -> q
role_utility[(role, operation_signature)] -> q
```

更新逻辑借鉴 SkillMAS 的 Monte Carlo 增量更新：

```text
Q_new = Q_old + alpha * (R - Q_old)
alpha = 1 / (1 + N)
```

但 R 不必只等于 PASS/FAIL，可以先用：

- HELP: 1.0
- NEUTRAL: 0.5
- HURT: 0.0
- UNKNOWN: 不更新

关键是只更新 actually used/effective 的 memory，而不是所有 retrieved memory。

### D. 把 operation signature 作为 refine 的核心对象

当前 schema 建议保留：

```text
Condition
Input source
Output target
Main operation
Required APIs
Action
Do not apply when
Evidence
Risk
```

当 retained evidence 显示 HURT 时，不要第一反应删除 memory，而是优先 refine：

- 收紧 `Input source`；
- 明确 `Output target`；
- 修改 `Do not apply when`；
- 标注 `Risk`；
- 拆分过宽的 memory。

这对应 SkillMAS 的 bounded skill evolution。

### E. 做 S-MemRL transplant stress test

实现一个脚本，例如：

```text
s_memrl/experiments/transplant_stress_test/run.py
```

输入：

- seed checkpoint；
- final checkpoint；
- eval task set；
- replay/eval runner。

输出四组：

```text
full_s_memrl
memory_only
role_only
seed_baseline
```

并记录：

- pass@1；
- HELP/HURT/NEUTRAL；
- selected memory 数；
- used memory 数；
- operation mismatch 数；
- 每个 role 的 memory utility。

## 写报告时的推荐表述

可以这样讲：

> Inspired by SkillMAS, we treat social memory adaptation and role-aware retrieval policy adaptation as coupled targets driven by a shared verified-evidence surface. S-MemRL therefore should not reward all retrieved memories equally; instead, it should assign credit only to memories that are actually used and verified as helpful, retain high-value evidence such as reusable successes and retrieval-execution mismatches, and update memory representations and role/retrieval boundaries under evidence-gated rules.

中文版本：

> 受 SkillMAS 启发，我们把 S-MemRL 中的社会记忆演化和角色化检索策略视为耦合适应目标。系统不应给所有被检索到的记忆分配信用，而应基于已验证执行证据，只奖励真正被使用且有帮助的记忆；同时保留可复用成功、近失败、检索-执行错配等高价值证据，用于有界地更新 memory 表示和角色检索边界。

## 最重要的边界

不要把 SkillMAS 的 Table 2 当成严格因果证明。原论文自己也说明它是 ALFWorld-only mechanism stress test，不是完全控制变量的因果分解。迁移到 S-MemRL 时也应这样表述：

> transplant stress test 用来检测 memory 与 role/retrieval policy 的 mismatch 和 overload，不直接声称精确分解每个模块的因果贡献。

这个边界写清楚，反而会让报告更可信。

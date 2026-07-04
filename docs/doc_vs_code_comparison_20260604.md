# S-MemRL 文档与代码一致性对照报告

> 生成时间：2026-06-04  
> 范围：`docs/` 全部 9 份文档 vs `s_memrl/` + `vendor/memrl/` 核心代码
> 原则：只比照，不修改

---

## 符号说明

| 符号 | 含义 |
|:----:|------|
| ✅ | 完全匹配 |
| ⚠️ | 部分匹配，存在偏差 |
| ❌ | 有明确规格但未实现 |
| ➕ | 代码有但文档未覆盖的扩展 |

---

## 一、记忆架构

### 1.1 数据表设计

| 来源 | 规格 | 对照 |
|:----:|------|:----:|
| **文档** (§4 工程实施指南) | 单表 `memories`，字段包含 id/memory_type/content/embedding/task_description/trajectory/success/q_value/role/visibility/created_at/updated_at | ❌ |
| **文档** (§5 项目落地准备) | 推荐架构：`q_private/q_social/agent_role/memory_tier/source_agent_id/social_tags` | ✅ |
| **代码** `s_memrl/memory/store.py` | 4 表 (planner_private, coder_private, reviewer_private, shared)，SQLite | ⚠️ |
| **代码** `memory_service.py`  | 单 dict_memory + metadata 字段 (s_memrl_memory_tier, s_memrl_owner_role) | ✅ |

**分析**：
- 文档 §4 说的单表设计并未被 `store.py` 采用（改为 4 表），但 `memory_service.py` 在逻辑上等价于单表——所有记忆在同一 dict 中，通过 metadata 做角色/可见性过滤。
- `store.py` 仅用于 toy_collab 路径，主实验走 `memory_service.py`，因此实际不一致的是 toy_collab 路径。

### 1.2 MemoryItem Schema

| 来源 | 规格 | 对照 |
|:----:|------|:----:|
| **文档** (§3.1 工程实施指南，原始) | 无 `procedural`/`memory_type` 字段 | ⚠️ |
| **代码** `store.py` | 已添加 `procedural TEXT DEFAULT ''` 和 `memory_type TEXT DEFAULT 'episodic'` | ✅ (P1 修复后) |
| **代码** `memory_service.py` | metadata 中支持 `procedural`、`memory_type`、`q_private`、`q_social` | ✅ |

**分析**：文档写于原始设计阶段，`procedural` 和 `memory_type` 是后续 Bug 1 修复中加入的。代码领先于文档。

---

## 二、SWA-Retrieval 公式与参数

### 2.1 检索公式

| 来源 | 公式 | 对照 |
|:----:|------|:----:|
| **文档** (§5 工程实施指南) | `score = (1-alpha)*sim + alpha*((1-λ)*q_private + λ*q_social)` | ⚠️ |
| **代码** `memory_service.py:1710` | `score = sim_z * w_sim + q_z * w_q`，其中 `q = _dual_q_utility()` | ✅ |

公式在数学上等价（Z-norm 后线性加权），但参数化方式不同：
- 文档用单参数 `alpha` 控制 sim vs utility 的权重（`alpha=0.45`）
- 代码用 `weight_sim=0.5` 和 `weight_q=0.5` 分别控制

**偏差**：文档的 `alpha` 参数化没有直接映射到代码中的 `weight_sim`/`weight_q`。功能等价但配置不同。

### 2.2 Dual-Q Utility

| 来源 | 公式 | 对照 |
|:----:|------|:----:|
| **文档** (§5 工程实施指南) | `utility = (1-λ)*q_private + λ*q_social` | ✅ |
| **代码** `_dual_q_utility()` | `(1.0 - social_lambda) * q_private + social_lambda * q_social` | ✅ |

### 2.3 默认参数对比

| 参数 | 文档 (§5.2) | 代码/配置 | 对照 |
|:----:|:-----------:|:---------:|:----:|
| `top_k` | 3 | `k_retrieve=5`, `topk=5` | ⚠️ 实验用 `--retrieve_k` 覆盖 |
| `alpha` (sim-utility 权重) | 0.45 | `weight_sim=0.5`, `weight_q=0.5` | ⚠️ 参数化不同 |
| `social_lambda_initial` | 0.2 | `social_lambda=0.5` (static) | ❌ 静态值不匹配 |
| `social_lambda_max` | 0.85 | 0.85 (scheduler 中有) | ✅ |
| `q_floor` | -0.8 | `q_min_threshold=-0.8` | ✅ |
| `epsilon` | 0.05 | `epsilon=0.1` | ⚠️ 文档 0.05，代码 0.1 |
| `lr` (Q 更新学习率) | 0.3 | `alpha=0.3` | ✅ |
| 成功率奖励 | — | `success_reward=1.0`, `failure_reward=-1.0` | ➕ 代码补充 |
| `sim_norm_mean` | — | 0.31 | ➕ 代码补充 |
| `sim_norm_std` | — | 0.10 | ➕ 代码补充 |

---

## 三、Lambda Scheduler（工程实施指南 §6）

| 来源 | 规格 | 对照 |
|:----:|------|:----:|
| **文档** (§6 工程实施指南) | 动态调度器：根据 phase/token_ratio/conflict_count 调整 λ，范围 [0.2, 0.85] | ❌ |
| **代码** `lambda_scheduler.py` | **代码存在**：LambdaScheduler dataclass，支持 mode="dynamic" 和 mode="fixed" | ✅ 实现 |
| **代码** 调用方 | `_dual_q_utility()` 直接从 `rl_config.social_lambda` 读静态值 0.5 | ❌ **未接入** |

**关键发现**：LambdaScheduler 的代码已经写好（含 dynamic 计算逻辑），但 retrieval 链路从未调用它。`social_lambda` 在配置中是固定值 0.5，记忆服务中也没有导入或调用 LambdaScheduler。

---

## 四、Critic 模块（工程实施指南 §8 + 项目落地准备 §6.2）

### 4.1 Critic 输入

| 来源 | 规格 | 对照 |
|:----:|------|:----:|
| **文档** | 输入：multi-agent trajectory，包含 agent_id/role/prompt/response/verifier_result/token_usage | ⚠️ |
| **代码** `_build_critic_payload()` | 包含 task(task_id/prompt), verification(status/error/score), retrieval(trace/selected_ids), trajectory(schema/agents/final_code) | ✅ 基本匹配 |
| 但：prompt 含 truncation (3000 chars)，agents 也 truncation | — | ➕ 安全截断（文档未指定） |

### 4.2 Critic 输出

| 来源 | 规格 | 对照 |
|:----:|------|:----:|
| **文档** (项目落地准备 §6.2) | `{"Agent_Planner": {"r_private": 0.3, "r_social": 0.8}}` — 同时输出 r_private 和 r_social | ⚠️ |
| **文档** (工程实施指南 §8) | 输出 schema 含 r_social, subscores(6维), rationale | ✅ 匹配 |
| **代码** `prompts.py` | 输出 schema: agents → r_social, subscores(interface_alignment/context_efficiency/constructive_coordination/downstream_usability/role_discipline/risk_containment), rationale | ✅ |
| **代码** 实际使用 | `r_private` 来自 pass/fail，不是来自 critic | ⚠️ |

**偏差**：项目落地准备文档显示 critic 同时输出 `r_private` 和 `r_social`，但当前实现中 `r_private = 1.0 if PASS else -1.0` 来自任务结果，critic 只输出 `r_social`。prompts.py 的输出 schema 也没有 `r_private` 字段。这是文档和代码之间的设计演化。

### 4.3 Rubric 权重

| 维度 | 权重 | 来源 |
|:----:|:----:|:----|
| interface_alignment | 0.30 | ✅ 文档+代码匹配 |
| context_efficiency | 0.20 | ✅ |
| constructive_coordination | 0.20 | ✅ |
| downstream_usability | 0.15 | ✅ |
| role_discipline | 0.10 | ✅ |
| risk_containment | 0.05 | ✅ |

---

## 五、Q 值更新与记忆晋升（工程实施指南 §9）

### 5.1 EMA 更新

| 来源 | 规格 | 对照 |
|:----:|------|:----:|
| **文档** | `new = old + lr * (reward - old)`，lr=0.3 | ✅ |
| **代码** `_update_single_dual_q()` | `new = (1-lr)*old + lr*reward`，`lr_private=alpha(0.3)`, `lr_social=alpha(0.3)` | ✅ 等价 |

### 5.2 Promotion/Demotion 规则

| 来源 | 规格 | 对照 |
|:----:|------|:----:|
| **文档** (§9) | `q_social>=0.75` + `visits>=3` → SHARED；`q_social<=-0.4` → PRIVATE | ✅ |
| **代码** `_update_single_dual_q()` | `promote_threshold=0.75`, `promote_min_visits=3`, `demote_threshold=-0.4` | ✅ |
| **文档** | 提及但未详细定义的规则：`q_private` 是否参与晋升决策 | ➖ 文档说部分 |
| **代码** | promotion 只看 `q_social` + visits；demotion 只看 `q_social` | ✅ |

### 5.3 社交奖励分配

| 来源 | 规格 | 对照 |
|:----:|------|:----:|
| **文档** (§1.2/迁移说明) | 社交奖励应按"谁检索了这条记忆"归属，非全局平均 | ✅ |
| **代码** `_after_task_evaluated()` | 通过 `mem_to_agent` mapping 实现 per-agent per-memory 奖励分配 | ✅ (Bug 4 修复) |
| **代码** role retrieval 路径 | 通过 `_role_memory_social_rewards()` 提取角色级奖励 | ✅ |

---

## 六、Agent Prompt 格式（工程实施指南 §7）

| 来源 | 规格 | 对照 |
|:----:|------|:----:|
| **文档** (§7) | 格式：Scope / Private utility / Social utility / Experience 四段 | ⚠️ |
| **代码** `_format_memory_context()` | 格式：`## Memory i [OUTCOME]`, `Task:`, `Type:`, `Procedural rule:`, `Context (for reference):` | ⚠️ 有偏差 |

**偏差**：文档设计的四段结构是抽象概念（Scope/Private utility/Social utility/Experience），代码实际输出的是更具体的层级格式（Task/Type/Procedural rule/Context）。功能上等价——都呈现了记忆的来源、内容、和执行结果——但格式和字段名不同。

另外，代码 `_format_memory_context` 中第 190-196 行有重复代码：
```python
procedural = meta.get("procedural", "")
memory_type = meta.get("memory_type", "episodic")

# P1 FIX: 读取 procedural 字段
procedural = meta.get("procedural", "")
memory_type = meta.get("memory_type", "episodic")
```
这是已知的代码气味，还没有修复。

---

## 七、多智能体流程

### 7.1 Rollout 结构

| 来源 | 规格 | 对照 |
|:----:|------|:----:|
| **文档** (§3/迁移说明/阶段性总结) | `Planner → Coder → Reviewer → Coder Repair → final code` | ✅ |
| **代码** `social_bcb_runner.py` | 4-agent rollout: planner → coder → reviewer → coder_repair | ✅ |

### 7.2 Repair Loop

| 来源 | 规格 | 对照 |
|:----:|------|:----:|
| **文档** (本次工作记录) | Reviewer CRITICAL RULES：禁止 style-only，修复功能 bug 才执行 | ✅ |
| **代码** `should_skip_repair()` | PASS/UNCERTAIN → skip；FAIL 且有修复 → 执行 | ✅ (Bug 7 修复) |
| **代码** `parse_reviewer_output()` | JSON 解析 verdict/issue_category/required_fixes/rationale | ✅ |

### 7.3 角色检索

| 来源 | 规格 | 对照 |
|:----:|------|:----:|
| **文档** (迁移说明/实验记录) | Planner/Coder/Reviewer 各自构造 role-specific query | ✅ |
| **代码** `_retrieve_memory_for_generation()` | 按 ROLE_RETRIEVAL_SPECS 调用 role-specific retrieval | ✅ |
| **文档** | 当前"还不是完整的角色私有记忆池"（阶段性总结） | ✅ 与代码一致 |
| **代码** | 底层是统一 memory store + metadata 过滤 | ✅ |

---

## 八、代码中有但文档未覆盖的扩展 (➕)

### 8.1 SocialBCBRunner 配置项
- `enable_role_retrieval` / `enable_social_critic` / `enable_repair_loop` 三开关
- `critic_model` / `critic_temperature` / `critic_max_retries` / `critic_max_tokens`

### 8.2 MemoryService 增强
- `use_z_score_normalization` 开关（Z-norm 控制）
- `_q_cache` 机制（Q 值缓存，减少重复计算）
- `dedup_by_task_id`（LLB 专用去重）
- `sim_norm_mean` / `sim_norm_std` 预计算统计量

### 8.3 实验基础设施
- `VariantSpec` dataclass + `--variants` 多变体并行
- `--snapshot-path` 快照加载
- `--continue-on-error` / `--skip-existing` 容错机制
- 过程指标：repair success rate, social score distribution

---

## 九、文档中有但代码未实现的规格 (❌)

### 9.1 Lambda Scheduler 未接入
**最严重的未实现项**。`lambda_scheduler.py` 的代码存在且完整，但：
- `_dual_q_utility()` 直接读 `rl_config.social_lambda`（静态 0.5）
- 没有任何模块导入或调用 `LambdaScheduler`
- 实验中无法通过配置启用动态 λ

### 9.2 Toy Collab 实验路径未完整
- **文档** (§10 工程实施指南)：设计了三个实验 A(合成)/B(Toy)/C(小规模代码)
- **代码**：B(Toy) 使用独立的 SQLiteMemoryStore（4 表），不和主实验共享记忆基础设施
- 代码中的 toy_collab 路径和文档中描述的 toy 实验衔接程度存疑

### 9.3 完整论文级 Train/Test Split
- **文档** (阶段性总结 §7.4)：建议 train tasks 写 memory，held-out test tasks 只检索
- **代码**：当前所有实验在同一个 task set 上多 epoch 运行，没有真正的 train/test split 机制（虽然有 `--snapshot-path` 可以加载预训练快照）

---

## 十、总结：关键偏差优先级

| 优先级 | 偏差 | 影响 | 修复难度 |
|:------:|------|:----:|:--------:|
| **P0** | Lambda Scheduler 代码存在但未接入 retrieval 链路 | 社交学习系数永远是 0.5，无法动态调整 | 低 — 在 `_dual_q_utility()` 中实例化并调用即可 |
| **P1** | 文档 alpha 参数化与代码 weight_sim/weight_q 不匹配 | 配置理解困难，文档和代码的默认值可能不对齐 | 低 — 文档对齐或代码加别名 |
| **P2** | 文档 critic schema 含 r_private，代码不含 | 纯文档过时问题 | 低 — 更新文档 |
| **P2** | Prompt 格式（文档四段式 vs 代码层级式）不一致 | 功能等价，但文档不是代码的准确描述 | 低 — 更新文档 |
| **P3** | 代码 `_format_memory_context` 有重复行 | 无功能影响，代码气味 | 极低 |
| **P3** | Toy collab 路径使用独立 SQLite 4 表（vs 文档单表） | 仅 toy 路径受影响 | 低 |
| **不考虑** | 参数默认值差异 (epsilon 0.05 vs 0.1, top_k 3 vs 5) | 属于实验配置选择，非实现偏差 | — |

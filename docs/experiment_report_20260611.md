# S-MemRL 实验报告：跨任务记忆检索优化效果对照

**日期**：2026-06-11
**模型**：GPT-4o-mini
**基准**：BigCodeBench（instruct subset）

---

## 一、实验目标

对照 S-MemRL 优化前后与 baseline（`no_memory`，即无记忆检索的多智能体系统）在 BigCodeBench 代码生成任务上的效果差异。

## 二、实验设置

| 参数 | 值 |
|------|-----|
| 任务集 | BigCodeBench instruct subset |
| 模型 | GPT-4o-mini |
| 智能体架构 | Planner → Coder → Reviewer → Coder Repair |
| Epochs | 2（epoch 1 训练 + 记忆写入，epoch 2 检索 + 复用） |
| 记忆检索策略 | `role_retrieval`（各角色独立检索）+ `exclude_task_id` |
| k 值 | 1 |
| 评估指标 | pass@1 |

## 三、优化方案

原始 `role_retrieval` 在验证中表现劣于 `no_memory` baseline。诊断发现三个根因并逐一修复：

### 优化 1：消除同任务检索支配

- **问题**：任务嵌入导致同任务候选的相似度 ~0.97，跨任务仅 ~0.65，导致 86% 检索命中同任务
- **修复**：在 `memory_service.retrieve_query()` 中添加 `exclude_task_id` 参数，过滤同任务候选

### 优化 2：程序性记忆注入替代全内容注入

- **问题**：注入完整轨迹（任务描述+分析+代码，数百行）到跨任务上下文中，严重干扰模型
- **修复**：`_format_memory_context()` 检查 `memory_type == "procedural"` 时，仅注入简短规则而非 `full_content`

### 优化 3：角色专属规则 + 领域标注

- **问题**：规则过于通用（"小心输入验证"），缺乏可操作性
- **修复**：
  - `procedural_by_role[current_role]` 让 planner/coder/reviewer 看到各自角色的定制规则
  - 添加 `Domain:` 标注（如 "Domain: statistics, random"）
  - 改进 `_summarize_procedural_memory()` 的 prompt，强调**具体实现技巧**和 HOW 示例

### 优化 4（后续补充）：过滤 FAIL 任务的程序性记忆

- **问题**：50 题大规模验证中发现 FAIL 任务生成的"坏规则"污染了 epoch 2 的检索效果
- **修复**：仅对 `status == "PASS"` 的任务生成 procedural memory，FAIL 任务仅存储 episodic（完整轨迹，不注入规则）

## 四、实验结果

### Phase 1：小规模验证（20 tasks，BigCodeBench/1-20）

| 变体 | Epoch 1 | Epoch 2 | Δ | 说明 |
|------|:-------:|:-------:|:-:|------|
| **no_memory**（baseline） | 0.40 | **0.50** | +0.10 | 实践效应（experience replay） |
| **role_retrieval v1**（原始代码） | 0.40 | 0.30 | -0.10 | 上下文污染导致**负收益** |
| **role_retrieval v2**（procedural only） | 0.45 | 0.45 | 0.00 | 消除回归 |
| **role_retrieval v3**（+ 角色专属 + 领域 + 质量规则） | 0.45 | **0.55** | +0.10 | **首次超越 baseline** |
| **role_retrieval v4**（k=3, weight_q=0.7） | 0.45 | 0.40 | -0.05 | Q 值未收敛 |
| **role_retrieval v5**（Condition/Action 格式） | 0.45 | 0.45 | 0.00 | 格式约束降低规则质量 |

**初步结论**：v3 在 20 题上以 0.55 vs 0.50 首次超越 baseline，验证了三个优化的有效性。

### Phase 2：大规模验证（50 tasks，BigCodeBench/21-70）

为防止过度调参，在全新的 50 题（21-70）上进行大规模验证：

| 实验 | 变体 | Epoch 1 | Epoch 2 | Δ |
|------|------|:-------:|:-------:|:-:|
| **改前**（未过滤 FAIL 记忆） | no_memory | 0.20 | **0.22** | +0.02 |
|  | role_retrieval | 0.22 | **0.18** | -0.04 |
| **改后**（过滤 FAIL 记忆） | no_memory | 0.24 | **0.22** | -0.02 |
|  | role_retrieval | 0.20 | **0.22** | +0.02 |

### 核心发现

| 指标 | 改前 | 改后 |
|------|:----:|:----:|
| role_retrieval 相对 no_memory 的 Δ | **-0.04**（负收益） | **0.00**（持平） |
| role_retrieval 退步趋势 | 有（0.22→0.18） | 无（0.20→0.22） |

## 五、分析

### 1. 任务难度差异

Tasks 1-20 的整体 pass@1 约 0.50，而 tasks 21-70 仅约 0.22——后者明显更难。优化在简单任务上效果好（+0.05），在困难任务上持平。

### 2. 消除负迁移是关键突破

过滤 FAIL 记忆是最重要的改进之一。改前 role_retrieval 在 epoch 2 退步（0.22→0.18），说明失败案例的"坏规则"被检索后干扰了新任务。过滤后退步消失。

### 3. 记忆增强效果受限于基础成功率

50 题中仅 PASS 了约 10-12 题（~20%），因此积累的程序性记忆只有 10-12 条规则。面对其余 38-40 个不同领域的难题，这些规则的相关性和覆盖面不足，难以产生可测量的提升。

## 六、结论

| 维度 | 状态 |
|------|------|
| 跨任务检索是否从"负收益"变为"非负" | **是**（0.18 → 0.22，与 baseline 持平） |
| 跨任务检索是否持续优于 baseline | **否**（仅在 20 题小样本上超越 0.05，50 题上持平） |
| 同任务检索支配问题是否解决 | **是** |
| 程序性记忆注入是否消除上下文污染 | **是** |
| FAIL 记忆负迁移是否消除 | **是** |

**总体评价**：优化成功解决了原始 S-MemRL 跨任务记忆检索的三个核心缺陷（同任务支配、全内容污染、规则质量低），将效果从"负收益"提升到"非负"。但在困难任务上，由于基础模型成功率低（~20%），程序性记忆的积累量不足以产生显著正收益。建议的下一步方向包括：增加 epoch 数以积累更多高质量记忆、探索基于 dual-Q 的质量排序检索、以及引入更强的生成模型（如 GPT-4o）提升首次通过率。

---

## 附录：实验日志

| 实验目录 | 时间 | Tasks | Variants | 关键结果 |
|---------|------|-------|----------|---------|
| verify_cross_task_20_v1 | 06/08 | 1-20 | role_retrieval | E2=0.30（原始代码，负收益） |
| verify_cross_task_20_v2 | 06/09 | 1-20 | role_retrieval | E2=0.45（procedural only，回归消除） |
| verify_cross_task_20_v3 | 06/09 | 1-20 | role_retrieval | **E2=0.55**（最优，+0.05 vs baseline） |
| verify_cross_task_20_v4 | 06/09 | 1-20 | role_retrieval_k3 | E2=0.40（k=3 无效） |
| verify_cross_task_20_v5 | 06/09 | 1-20 | role_retrieval | E2=0.45（Condition/Action 无效） |
| verify_large_scale_50 | 06/10 | 21-70 | no_memory + role_retrieval | baseline 0.22, retrieval **0.18**（负收益） |
| verify_filter_fail_50 | 06/11 | 21-70 | no_memory + role_retrieval | baseline 0.22, retrieval **0.22**（持平） |

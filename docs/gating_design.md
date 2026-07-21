# S-MemRL Gating/Reranking 设计方案

## 基于 3 个案例的证据总结

### /310 — 正向匹配案例（gating 应保留）

| 维度 | 分析 |
|------|------|
| 任务 | 生成 CSV（写文件） |
| 规则来源 | planner(写DataFrame→CSV)、coder(存DataFrame→CSV)、reviewer(SQLite参数化) |
| original vs no_memory | **67% vs 0%** — 显著帮助 |
| LOO | planner 删除后 0%，coder/reviewer 删除后 33% |
| 因果强度 | **中高** — planner 规则是主要贡献者，三条同时存在时效果最好 |
| 为何匹配 | 操作方向和目标完全一致（写 CSV），规则补充了错误处理（目录检查、类型验证） |
| 为何无害 | reviewer 规则虽然不相关（SQLite），但不与任务契约冲突，所以不干扰 |

### /96 — 强负向组合干扰案例（gating 应拦截）

| 维度 | 分析 |
|------|------|
| 任务 | 读本地 CSV 文件，数单词词频 |
| 规则来源 | 全部三条来自 BigCodeBench/999（从 URL 下载 CSV 并检查列存在） |
| original vs no_memory | **33% vs 100%** — 显著伤害 |
| LOO | 删除任一角色后均恢复至 **100%** |
| 因果强度 | **高** — 三条规则完全重复，每条单独都在制造同等干扰 |
| 伤害机制 | 规则核心是"下载→验证列存在"，目标不需要下载也不需要列检查。规则诱导了不必要 import、不合理操作方向 |
| 错配特征 | ① **操作方向冲突**：下载≠本地读取 ② **输入来源冲突**：URL 文件≠本地文件 ③ **重复惩罚**：三条完全相同 |

### /939 — 负向错配案例（gating 应拦截，但角色归因较弱）

| 维度 | 分析 |
|------|------|
| 任务 | 删除文件名中的特殊字符/标点/空格 |
| 规则来源 | 全部三条来自 BigCodeBench/380（按扩展名整理文件到子目录） |
| original vs no_memory | **0% vs 67%** — 显著伤害 |
| LOO | planner(0%)、reviewer(0%)、coder(**33%**) |
| 因果强度 | **中** — coder 规则是可疑的主要传递路径，但 LOO 恢复不稳定 |
| 伤害机制 | 规则教"拆分文件名和扩展名"，而目标要"删除所有特殊字符"。original 代码用了 os.path.splitext → 只清理文件名部分 → 扩展名中特殊字符残留 → 测试失败 |
| 错配特征 | ① **目标不变量冲突**：保留扩展名 vs 删除所有特殊字符 ② **操作方向冲突**：按扩展名整理 vs 字符清洗 |

---

## Gating 设计：两阶段过滤

### 第一阶段：Contradiction Gate（硬过滤）

基于检索时任务 prompt 和规则文本，检测以下明确冲突。**命中任意一条即拒绝该规则**。

| # | 规则 | 检测方法 | 依据 |
|:-|------|---------|------|
| 1 | **操作方向冲突** | 任务 prompt 包含"read/local/open"，规则包含"download/url/request" → 拒绝；反之亦然 | /96 证据 |
| 2 | **输入来源冲突** | 任务 prompt 包含"local/file/path"，规则包含"URL/http/api" → 拒绝；反之亦然 | /96 证据 |
| 3 | **目标不变量冲突** | 任务 prompt 包含"remove/delete/strip" + "character/punctuation"，规则包含"extension/splitext/suffix" → 拒绝 | /939 证据 |
| 4 | **输出类型冲突** | 规则引入的类型转换（int→str、column check、format change）不在任务契约中 → 拒绝 | 通用原则 |
| 5 | **API 不兼容** | 规则建议的 API（urlretrieve、sqlite3.connect、pd.read_sql）不服务于目标操作 → 拒绝 | /939 splitext 案例 |

### 第二阶段：Applicability Reranker（软排序）

通过冲突门后，对每条规则按以下维度评分。每角色最多注入 1 条最高分规则。无规则通过时 abstain（不注入）。

| 维度 | 权重 | 评分方法 |
|:-----|:----:|---------|
| **域匹配** | 0.25 | 规则来源 libs 与目标 libs 的 Jaccard 相似度（基于 libs metadata） |
| **动词匹配** | 0.20 | 规则 Action 中的核心动词（read/write/filter/sort）与目标 prompt 的语义一致性 |
| **结构兼容** | 0.20 | 规则涉及的数据结构（DataFrame/list/dict/file）与目标输出契约匹配 |
| **具体性** | 0.15 | Action 包含具体 API 名（如 glob.glob、csv.reader）而非泛化描述 |
| **重复惩罚** | 0.10 | 相同 rule_hash / source_task_id 在多个角色中出现时，仅保留最匹配角色的版本 |
| **不确定性** | 0.10 | Condition 是否包含足够明确的适用条件；条件越宽泛匹配分越低 |

### 第三阶段：Abstain

经前两阶段后，若某角色没有任何规则得分 > 阈值(如 0.3)，则不注入。**宁可不注入，也不注入错误规则。**

---

## 验证方案

在 replay 层模拟 gating：手动对 /310、/96、/939 应用两阶段过滤，确认：

```
保留 /310 的收益（original 67% 应维持或提升）
恢复 /96 的 baseline（original 33% → 应接近 no_memory 100%）
恢复 /939 的 baseline（original 0% → 应接近 no_memory 67%）
```

若三题均满足，再将 gating 接入主检索流程。

---

## 三案例证据强度标注

| 案例 | 标签 | 证据强度 | 关键支撑 |
|:----|:----|:--------:|---------|
| /310 | 正向匹配 | 中高 | original > no_memory，LOO planner 归因清晰 |
| /96 | 强负向组合干扰 | 高 | original < no_memory，LOO 任一角色均恢复，三条重复规则|
| /939 | 负向错配 | 中 | original < no_memory，coder 规则是疑因但 LOO 恢复不稳定|

---

## 后续路线图

```
正负案例机制抽取 ✅
→ 总结可检测的错配特征 ✅
→ 设计 gating/reranking ✅ (本文件)
→ replay 层模拟验证
→ 接入主检索流程
→ 再改 summarizer（事实抽取+反事实审查）
```

# S-MemRL 项目状态总览

---

## 一、解决的问题（已修复的 Bug）

### 1. 同任务检索支配（Fix 1）
- **现象**：86% 的检索命中同一 task，跨任务检索 ≈ 0
- **根因**：task embedding 相似度 ~0.97（同任务）vs ~0.65（跨任务）
- **修复**：`memory_service.py` 添加 `exclude_task_id` 参数，检索后过滤同任务候选
- **文件**：`vendor/memrl/memrl/service/memory_service.py`

### 2. 全内容注入污染（Fix 2）
- **现象**：注入完整轨迹（任务描述+分析+代码，数百行）到跨任务上下文中，严重干扰模型
- **修复**：`_format_memory_context()` 检查 `memory_type == "procedural"` 时，仅注入简短规则而非 `full_content`
- **文件**：`vendor/memrl/memrl/run/bcb_runner.py`

### 3. 规则质量低 + 角色不分（Fix 3 + 4）
- **现象**：规则太泛（"小心输入验证"），所有角色看到相同规则
- **修复**：
  - `procedural_by_role[current_role]` 角色专属规则
  - `Domain:` 领域标注
  - `_summarize_procedural_memory()` prompt 强调具体 HOW 示例
- **文件**：`vendor/memrl/memrl/run/bcb_runner.py` + `social_bcb_runner.py`

### 4. FAIL 记忆负迁移（Fix 5）
- **现象**：FAIL 任务生成的"坏规则"污染 epoch 2 检索
- **修复**：仅 `status == "PASS"` 才生成 procedural memory
- **文件**：`vendor/memrl/memrl/run/social_bcb_runner.py:780`

### 5. Reviewer 漏报 ModuleNotFoundError（Fix 6）
- **现象**：Quick Check 发现模块缺失，Reviewer 说 PASS → 强制 override，浪费一次调用
- **修复**：Quick Check 发现 hard failure 时直接跳过 Reviewer
- **文件**：`vendor/memrl/memrl/run/social_bcb_runner.py`（刚改的）

### 6. Social Critic 评分无区分度（Fix 7）
- **现象**：`r_social` 集中在 0.3000/0.3750/0.5250 少数几个值
- **修复**：`r_social` 从 subscores 按 rubric 权重加权计算，维度改为代码相关
- **文件**：`s_memrl/credit/parser.py` + `rubric.py` + `prompts.py`

### 7. P0 历史修复（之前已完成）
- Reviewer 输出 JSON 结构化 + style-only 过滤
- Coder Self-Check 自适应参数生成（inspect 签名分析）
- Quick Check 发现失败但 Reviewer 说 PASS → 强制 FAIL
- 角色记忆可见性隔离（planner/coder/reviewer 互不可见私有记忆）
- Dual-Q 更新按 agent 分组
- Stale 进程检测（1800s 超时自动 kill）
- `dedup_by_task_id` + `epsilon-greedy` 采样

---

## 二、Promotion/Demotion 机制（代码已实现，主路径运行中）

| 概念 | 状态 |
|------|:----:|
| `social_lambda` 混合 q_private + q_social | ✅ 实际生效 |
| utility = (1-λ)·q_private + λ·q_social | ✅ 在 `_dual_q_utility()` 中 |
| score = w_sim·sim + w_q·utility | ✅ hybrid scoring 使用中 |
| 高 q_social 的 private → shared | ✅ 在 `_update_single_dual_q()` 中 |
| 低 q_social 的 shared → private | ✅ 同上 |

---

## 三、实验结果汇总

### 实验 1：20 题（1-20）小规模验证

| Variant | Epoch 1 | Epoch 2 | Δ |
|---------|:-------:|:-------:|:-:|
| no_memory | 0.40 | **0.50** | +0.10 |
| role_retrieval v1（原始代码） | 0.40 | 0.30 | -0.10 |
| role_retrieval v2（procedural only） | 0.45 | 0.45 | 0.00 |
| **role_retrieval v3（最佳）** | 0.45 | **0.55** | +0.10 |
| role_retrieval v4（k=3） | 0.45 | 0.40 | -0.05 |

### 实验 2：50 题（21-70）大规模验证

| Variant | Epoch 1 | Epoch 2 | Δ |
|---------|:-------:|:-------:|:-:|
| no_memory | 0.20 | 0.22 | +0.02 |
| role_retrieval（改前，未滤 FAIL） | 0.22 | **0.18** | -0.04 |
| role_retrieval（改后，滤 FAIL） | 0.20 | **0.22** | +0.02 |

### 实验 3：领域平衡 60 题（15 域 × 4 题）

| 模型 | Critic | Variant | Epoch 1 | Epoch 2 | Δ |
|------|--------|---------|:-------:|:-------:|:-:|
| 4o-mini | 旧协作维度 | no_memory | 0.45 | 0.38 | -0.07 |
|  |  | role_retrieval | 0.35 | 0.33 | -0.02 |
| 4o-mini | 新代码维度 | no_memory | 0.37 | **0.40** | +0.03 |
|  |  | role_retrieval | 0.35 | 0.32 | -0.03 |
| gpt-4o | 新代码维度 | no_memory | 0.37 | 0.38 | +0.01 |
|  |  | role_retrieval | 0.38 | 0.37 | -0.01 |

### 核心发现

1. **记忆检索从"负收益"修到"持平"** — 改前 -0.04，改后 0.00
2. **瓶颈是 base model 能力，不是记忆机制** — 60 题只有 ~22 PASS（~35%），procedural memory 不够覆盖剩余领域
3. **API 代理疑似不区分模型** — gpt-4o 和 4o-mini 结果几乎一样
4. **Critic 评分区分度已改善** — subscores 加权产生连续值，不再是固定模式
5. **Reviewer 在 ModuleNotFoundError 上无用** — 9 次 override 中 7 次是 import 失败

---

## 四、技术栈

`social_bcb_runner.py` — 多智能体生成流水线替换
`bcb_runner.py` — base class（评估循环、记忆写入）
`memory_service.py` — 向量检索 + hybrid scoring + promotion/demotion
`store.py` — SQLite 存储（dual-Q、角色可见性、tier）
`updater.py` — 信用更新 + promotion/demotion
`parser.py` + `rubric.py` + `prompts.py` — Social Critic

---

## 五、下一步待办

### 优先级 1：真正验证模型效果
- [ ] 确认 API 代理是否真的区分 gpt-4o 和 4o-mini（试 `gpt-4.1` 或 `qwen3-coder-480b`）
- [ ] 用更强模型跑领域平衡 60 题，看 role_retrieval 是否能超过 no_memory

### 优先级 2：增加 epoch 数
- [ ] 跑 3-5 epoch 让 procedural memory 充分积累
- [ ] 观察 Dual-Q 值是否逐渐收敛

### 优先级 3：检索策略改进
- [ ] **跨角色检索**（coder 也能看到 planner 的规则）
- [ ] **自适应 epsilon**（epoch 1 多探索，epoch 2+ 少探索）
- [ ] **Hybrid query**（task prompt + agent output 做 query）

### 优先级 4：实验设计
- [ ] 按领域分组更多任务（从 15 域 × 4 题扩展到 20 域 × 5 题）
- [ ] 检查是否有足够依赖库支持（`ModuleNotFoundError` 问题）

### 优先级 5：工程优化
- [ ] 安装 PyTorch（CPU-only）消除 HuggingFace tokenizer 回退警告
- [ ] 提交所有代码到 GitHub

---

## 六、当前实验运行目录

| 目录 | 状态 |
|------|:----:|
| `verify_cross_task_20_v3` | 最佳结果（0.55） |
| `verify_filter_fail_50` | 验证过滤 FAIL 有效 |
| `verify_domain_balanced_60` | 领域平衡 60 题（4o-mini 旧 critic） |
| `verify_domain_critic_fix` | 领域平衡 60 题（4o-mini 新 critic） |
| `verify_gpt4o_60` | 领域平衡 60 题（gpt-4o 新 critic） |

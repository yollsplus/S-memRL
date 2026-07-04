# `social_bcb_runner.py` 逐段解析

**文件路径**：`vendor/memrl/memrl/run/social_bcb_runner.py`
**总行数**：约 1285 行
**核心功能**：多智能体协作代码生成 + 角色独立记忆检索 + 社会信用评分

---

## 一、文件头与导入（line 1-27）

```python
"""
S-MemRL BigCodeBench runner.
This runner keeps the original MemRL BigCodeBench training/evaluation loop intact
and only replaces the single-agent code generation step with a lightweight
Planner -> Coder -> Reviewer rollout. ...
"""
```

### 作用
文件开头的一段文档字符串，说明这个 runner 的设计哲学：**不碰 base class 的训练/评估/记忆读写循环**，只替换"单智能体写代码"这一步为多智能体协作。

### 导入分析（line 11-20）

| 导入 | 来源 | 用途 |
|------|------|------|
| `json`, `logging`, `re` | Python 标准库 | JSON 解析、日志、正则匹配 |
| `dataclass` | Python 标准库 | 定义 ReviewerVerdict 等数据结构 |
| `Dict, List, Optional` | typing | 类型注解 |
| `extract_code_from_response` | `bcb_adapter` | 从 LLM 返回中提取 ```python 代码块 |
| `BCBRunner, DEFAULT_SYSTEM_PROMPT` | `bcb_runner.py` | 继承 base class |

### 常量（line 25-27）

```python
SOCIAL_TRACE_SCHEMA = "s_memrl.social_bcb_trace.v1"
SOCIAL_TRACE_JSON_MARKER = "[S-MEMRL TRACE JSON]"
SOCIAL_TRACE_TEXT_MARKER = "[S-MEMRL TRACE TEXT]"
```

两个 MARKER 用于在 LLM 的原始输出中标记 JSON trace 的位置：生成时在代码后面插入 `[S-MEMRL TRACE JSON]\n{...json...}\n[S-MEMRL TRACE TEXT]`，事后用 extract 函数解析。

---

## 二、角色检索配置 ROLE_RETRIEVAL_SPECS（line 29-42）

```python
ROLE_RETRIEVAL_SPECS = {
    "planner": {
        "role": "Planner",
        "focus": "planning constraints, edge cases, task decomposition, and implementation risks",
    },
    "coder": {
        "role": "Coder",
        "focus": "implementation patterns, imports, APIs, data structures, and code pitfalls",
    },
    "reviewer": {
        "role": "Reviewer",
        "focus": "verification, hidden tests, exception behavior, and correction patterns",
    },
}
```

### 作用
定义了三个角色的检索配置。`agent_id`（planner/coder/reviewer）作为 key：

- **`role`**：显示用的角色名（大写）
- **`focus`**：检索 query 的后缀，决定这个角色检索时偏重什么类型的记忆

**机制**：检索时每个角色用自己的 prompt + focus 拼成 query，所以同一个 task，planner 搜到的是架构相关的记忆，coder 搜到的是实现技巧，reviewer 搜到的是测试验证相关的记忆。

---

## 三、系统提示词 SOCIAL_SYSTEM_PROMPT（line 45-56）

```python
SOCIAL_SYSTEM_PROMPT = (
    DEFAULT_SYSTEM_PROMPT
    + """
S-MemRL multi-agent protocol:
- Planner extracts constraints, edge cases, and implementation risks.
- Coder implements the complete solution using the Planner's plan.
- Reviewer checks the Coder's solution and gives actionable repair feedback.
- Coder Repair applies the Reviewer feedback and returns the final code.
- The final answer must preserve the required function signature exactly.
"""
)
```

### 作用
在 base class 的 `DEFAULT_SYSTEM_PROMPT` 后面追加了多智能体协议说明。这个 prompt 会在每个 agent 的 system prompt 最前面出现，让 LLM 理解整体协作流程。

为什么每个 agent 都要看到这个？因为 LLM 是无状态的，每个 agent 的 `_call_role()` 都是独立的 API 调用，需要让模型知道整个协作架构。

---

## 四、各角色 Prompt（line 59-126）

### 4.1 PLANNER_PROMPT（line 59-72）

```python
PLANNER_PROMPT = """You are the Planner in a multi-agent coding team.
Read the BigCodeBench task and produce a compact implementation plan.
...
Return concise bullet points only."""
```

**产出**：bullet points 格式的实现计划
**内容要求**：函数签名、import、常量、返回类型、异常行为、edge cases、预期的 hidden test 类型

### 4.2 CODER_PROMPT（line 75-82）

```python
CODER_PROMPT = """You are the Coder in a multi-agent coding team.
Use the Planner's notes to write the complete Python solution...
Return exactly one fenced ```python code block and no prose."""
```

**产出**：一个 ` ```python ` 代码块
**约束**：保留函数签名、import、常量、异常行为

### 4.3 REVIEWER_PROMPT（line 88-116）

```python
REVIEWER_PROMPT = """You are the Reviewer in a multi-agent coding team.
Your job: catch functional bugs that cause test failures. NOT to improve code style.
CRITICAL RULES:
1. NEVER propose style-only changes
2. NEVER change deterministic or mock-sensitive behavior
3. ONLY flag issues that would cause a test to FAIL
4. When you DO find a bug, propose the MINIMAL concrete fix
5. If uncertain, DO NOT mention it
Output format — strict JSON:
{ "verdict": "PASS" | "FAIL" | "UNCERTAIN", ... }
"""
```

**这是整个文件里最重要的 prompt 设计**。核心原则：

- **禁止 style-only 修改**：Reviewer 倾向于提"改变量名"、"加类型注解"等风格建议，P0 bug 修复加了这条禁令
- **禁止改动确定性行为**：比如把 `random.seed(0)` 改成 `random.Random(0)` 会改变输出分布，导致 hidden test 失败
- **结构化 JSON 输出**：不再是自由文本，而是 `{verdict, issue_category, required_fixes, rationale}` 格式

### 4.4 CODER_REPAIR_PROMPT（line 119-126）

```python
CODER_REPAIR_PROMPT = """You are the Coder Repair agent...
Revise the Coder's solution using the Planner notes and Reviewer feedback.
Return exactly one fenced ```python code block and no prose."""
```

仅在 Reviewer 判定 FAIL 时触发，输入包含 task、planner notes、原始代码、reviewer 反馈。

---

## 五、Reviewer 输出解析（line 129-232）

### 5.1 ReviewerVerdict 数据结构（line 132-139）

```python
@dataclass(frozen=True)
class ReviewerVerdict:
    verdict: str          # "PASS" | "FAIL" | "UNCERTAIN"
    issue_category: str   # "logic_error" | "interface_contract" | ...
    required_fixes: List[str]  # 需要修复的具体描述
    rationale: str        # 一句话理由
    final_answer: str     # 传给 repair agent 的文本
    raw_output: str       # 原始输出（保留用于日志）
```

使用 `frozen=True` 确保不可变，这个数据结构会在多个函数间传递。

### 5.2 parse_reviewer_output()（line 142-219）

```python
def parse_reviewer_output(raw: str) -> ReviewerVerdict:
```

#### 解析流程

```
原始输出
  ├─ 空输出 → verdict="UNCERTAIN"
  ├─ 尝试提取 ```json ... ``` 块
  │   └─ 成功 → json.loads()
  ├─ 尝试提取 { ... } 块
  │   └─ 成功 → json.loads()
  ├─ 尝试旧版自由文本匹配
  │   ├─ "no repair needed" → verdict="PASS"
  │   └─ 其他 → verdict="UNCERTAIN"
  └─ 全部失败 → verdict="UNCERTAIN"
```

#### 关键逻辑：verdict 到 final_answer 的映射

| verdict | required_fixes | final_answer |
|---------|---------------|-------------|
| PASS | 空 | "No repair needed" |
| FAIL | 有 fix | `required_fixes[0]`（取第一个 fix） |
| FAIL | 空 | `f"FAIL: {rationale}"`（用评审理由） |
| UNCERTAIN | — | "No repair needed" |

**设计意图**：当 Reviewer 说 FAIL 但没有提供具体 fix 时，直接把 rationale 作为 repair 的输入。这样虽然 fix 不精确，但至少 repair agent 知道问题方向。

### 5.3 should_skip_repair()（line 222-232）

```python
def should_skip_repair(verdict: ReviewerVerdict) -> bool:
    if verdict.verdict in {"PASS", "UNCERTAIN"}:
        return True
    style_only_categories = {"format", "style_only", "documentation"}
    if verdict.issue_category in style_only_categories:
        return True
    return False
```

**决定是否需要触发 Coder Repair 步骤**。跳过 repair 的条件：
1. Reviewer 说 PASS 或 UNCERTAIN
2. issue_category 是风格类的（format/style_only/documentation）

---

## 六、SocialBCBRunner 类（line 235-949）

### 6.1 类定义与 \_\_init\_\_()（line 235-264）

```python
class SocialBCBRunner(BCBRunner):
```

**继承关系**：`BCBRunner`（base class）→ `SocialBCBRunner`

#### 新增的状态

| 变量 | 类型 | 用途 |
|------|------|------|
| `enable_social_critic` | bool | 是否启用 LLM-MCA 社会信用评分 |
| `social_critic` | LLMMCACritic | 社会信用评分器 |
| `critic_model/temperature/max_tokens` | — | social critic 的推理参数 |
| `enable_role_retrieval` | bool | 是否启用角色独立检索 |
| `enable_repair_loop` | bool | 是否启用 Repair 步骤 |
| `_active_role_memory_contexts` | `Dict[str, str]` | 当前 task 各角色的记忆上下文（实例变量，每次 `_retrieve_memory_for_generation` 重置） |
| `_active_role_retrievals` | `Dict[str, Dict]` | 当前 task 各角色的检索记录 |

#### 初始化流程

```python
def __init__(self, ..., **kwargs):
    # 1. 保存所有 social 配置
    self.enable_social_critic = bool(enable_social_critic)
    ...
    # 2. 初始化角色记忆缓存
    self._active_role_memory_contexts = {}
    self._active_role_retrievals = {}
    # 3. 设置默认系统提示词
    kwargs.setdefault("system_prompt", SOCIAL_SYSTEM_PROMPT)
    # 4. 调用父类 __init__
    super().__init__(**kwargs)
    # 5. 如果有需要，创建默认 social critic
    if self.enable_social_critic and self.social_critic is None:
        self.social_critic = self._build_default_social_critic()
```

---

## 七、角色独立检索（line 266-366）——核心功能

### 7.1 \_retrieve_memory_for_generation()（line 266-366）

这是 SocialBCBRunner 和 BCBRunner 最大的区别。base class 只有一次检索，这里是**三次检索**：

```python
def _retrieve_memory_for_generation(self, prompt, task_id=None):
    # 清空上一轮的缓存
    self._active_role_memory_contexts = {}
    self._active_role_retrievals = {}

    # 如果不启用角色检索 → 退回 base class 的共享检索
    if not self.enable_role_retrieval:
        return super()._retrieve_memory_for_generation(prompt, task_id=task_id)

    # 遍历三个角色
    for agent_id, spec in ROLE_RETRIEVAL_SPECS.items():
        role = spec["role"]
        role_query = self._role_retrieval_query(prompt, role, spec["focus"])

        # 调用 memory_service 做向量检索
        ret = self.mem.retrieve_query(
            role_query, k=self.retrieve_k,
            role=agent_id, exclude_task_id=task_id,
        )
        selected_mems = ret["selected"]

        # 格式化为角色专属上下文
        role_context = self._format_memory_context(selected_mems, current_role=agent_id)
        self._active_role_memory_contexts[agent_id] = role_context

    # 合并所有角色的 ID 列表等返回
    return {"selected_ids": ..., "memory_context": ..., "retrieval_trace": ...}
```

#### 为什么需要三次检索而不是一次？

因为不同角色的记忆是**角色可见性隔离**的。planner 私有记忆只有 planner 能看到。如果只做一次共享检索，planner 的记忆可能被 coder 看到（不合适），或者 coder 的记忆被 planner 看到（也不需要）。

#### exclude_task_id 的作用

```python
ret = self.mem.retrieve_query(..., exclude_task_id=task_id)
```

这是我们的核心修复之一。去掉同 task 的记忆，确保检索到的都是**跨任务**经验。

### 7.2 TypeErrror fallback（line 302-303）

```python
try:
    ret = self.mem.retrieve_query(..., exclude_task_id=task_id)
except TypeError:
    ret = self.mem.retrieve_query(role_query, k=self.retrieve_k, threshold=threshold)
```

兼容旧版 memory_service（没有 exclude_task_id 参数）。

### 7.3 \_role_memory_context()（line 460-461）

```python
def _role_memory_context(self, agent_id: str, *, fallback: str) -> str:
    return self._active_role_memory_contexts.get(agent_id) or fallback
```

从缓存中取某个角色的记忆上下文。如果该角色没有检索到记忆，fallback 到传入的通用 memory_context（base class 的共享检索结果）。

### 7.4 \_role_retrieval_query()（line 463-472）

```python
@staticmethod
def _role_retrieval_query(prompt, *, role, focus):
    return "\n\n".join([
        prompt,
        "[S-MemRL ROLE RETRIEVAL]",
        f"Role: {role}",
        f"Retrieve memories useful for: {focus}.",
    ])
```

**构造检索 query**：task prompt + 角色标记 + 检索焦点。

planner 的 query 举例：
```
[BigCodeBench task description]

[S-MemRL ROLE RETRIEVAL]
Role: Planner
Retrieve memories useful for: planning constraints, edge cases, task decomposition, and implementation risks.
```

因为 query 包含 task prompt，所以相似度计算能找到**任务类型相似**的记忆。加上角色焦点后，即使两个任务很相似，planner 和 coder 检索到的记忆侧重点也不同。

---

## 八、多智能体生成流水线（line 371-472）

### 8.1 \_generate_raw()（line 371-458）

这是整个流水线的核心编排器：

```
prompt → planner（含 planner 记忆）
  ↓ plan
coder（含 coder 记忆）
  ↓ code
Coder Self-Check（快速编译检查）
  ↓ code + test_results
reviewer（含 reviewer 记忆）
  ↓ verdict (JSON)
判断是否触发 repair
  ├─ PASS/UNCERTAIN → 直接输出
  └─ FAIL → coder_repair（含 coder 记忆）
```

#### Step 1：Planner 生成（line 372-376）

```python
planner_output = self._call_role(
    role_system_prompt=PLANNER_PROMPT,
    user_content=prompt,
    memory_context=self._role_memory_context("planner", fallback=memory_context),
)
```

- system prompt = DEFAULT_SYSTEM_PROMPT + SOCIAL_SYSTEM_PROMPT + PLANNER_PROMPT + planner 的记忆上下文
- user content = task prompt

#### Step 2：Coder 生成（line 377-381）

```python
coder_output = self._call_role(
    role_system_prompt=CODER_PROMPT,
    user_content=self._compose_coder_input(prompt, planner_output),
    memory_context=self._role_memory_context("coder", fallback=memory_context),
)
```

- user content = task + planner notes（见 `_compose_coder_input` line 507-515）

#### Step 3：Coder Self-Check（line 383-392）

```python
coder_code = extract_code_from_response(coder_output)
test_results = {}
if coder_code:
    test_results = self._run_quick_checks(coder_code)
```

编译代码 + 尝试调用函数，看是否有语法错误或运行时崩溃。这个结果会传给 Reviewer。

#### Step 4：Reviewer 评审（line 394-401）

```python
reviewer_raw = self._call_role(
    role_system_prompt=REVIEWER_PROMPT,
    user_content=self._compose_reviewer_input(prompt, planner_output, coder_output, test_results),
    memory_context=self._role_memory_context("reviewer", fallback=memory_context),
)
reviewer_verdict = parse_reviewer_output(reviewer_raw)
```

User content 包含 task + plan + code + quick check 结果。

#### Step 5：强制 FAIL override（line 404-417）

```python
if test_results.get("failures") and reviewer_verdict.verdict == "PASS":
    # Quick check 发现了失败，但 Reviewer 说 PASS
    # 强制改成 FAIL（Reviewer 漏报）
    reviewer_verdict = ReviewerVerdict(
        verdict="FAIL", issue_category="logic_error",
        required_fixes=test_results["failures"],
        ...
    )
```

**设计意图**：P1.5 bug 修复。Quick check 是确定性检查（编译报错、函数调用崩溃），比 LLM Reviewer 更可靠。如果 Reviewer 说 PASS 但 quick check 报错，说明 Reviewer 漏检了，强制覆盖。

#### Step 6：条件性 Repair（line 428-440）

```python
if self.enable_repair_loop and not should_skip_repair(reviewer_verdict):
    repair_output = self._call_role(
        role_system_prompt=CODER_REPAIR_PROMPT,
        user_content=self._compose_repair_input(prompt, planner_output, coder_output, reviewer_verdict.final_answer),
        memory_context=self._role_memory_context("coder", fallback=memory_context),
    )
```

Repair 的输入包含：task + plan + 原始代码 + Reviewer 反馈。注意 repair 也是用 coder 的记忆上下文。

### 8.2 _call_role()（line 474-504）

```python
def _call_role(self, *, role_system_prompt, user_content, memory_context):
    system_parts = []
    if self.system_prompt:
        system_parts.append(self.system_prompt)        # 全局系统提示
    if role_system_prompt:
        system_parts.append(role_system_prompt)        # 角色提示
    if memory_context:
        system_parts.append(memory_context)             # 检索到的记忆

    messages = [
        {"role": "system", "content": "\n\n".join(system_parts)},
        {"role": "user", "content": user_content},
    ]
    return self.llm.generate(messages, ...) or ""
```

**system prompt 的叠加顺序**：

```
DEFAULT_SYSTEM_PROMPT
+ SOCIAL_SYSTEM_PROMPT（多智能体协议）
+ 角色专属 prompt（Planner/Coder/Reviewer）
+ 检索到的记忆上下文（如果有）
```

---

## 九、输入组装函数（line 506-558）

### 9.1 _compose_coder_input()（line 507-515）

```python
[TASK]
{task prompt}

[PLANNER NOTES]
{planner output}
```

### 9.2 _compose_reviewer_input()（line 517-539）

```python
[TASK]
{task prompt}

[PLANNER NOTES]
{planner output}

[CODER SOLUTION]
{coder output}

[QUICK CHECK FAILURES]      ← 如有失败
- failure 1
- failure 2
```

### 9.3 _compose_repair_input()（line 540-558）

```python
[TASK]
{task prompt}

[PLANNER NOTES]
{planner output}

[ORIGINAL CODER SOLUTION]
{coder output}

[REVIEWER FEEDBACK]
{reviewer_verdict.final_answer}
```

---

## 十、Trace 组装（line 560-615）

### 10.1 _compose_trace_response()（line 563-615）

```python
def _compose_trace_response(*, final_code, planner_output, coder_output, 
                              reviewer_output, repair_output, 
                              role_retrievals, reviewer_verdict, test_results):
    trace = build_social_trace_payload(...)
    
    return "\n\n".join([
        "```python\n" + final_code.strip() + "\n```",     # 最终代码
        "[S-MEMRL TRACE JSON]",                            # JSON trace 标记
        json.dumps(trace),                                 # trace 的 JSON 表示
        "[S-MEMRL TRACE TEXT]",                            # 文本 trace 标记
        "[PLANNER]", planner_output,                       # 各 agent 的输出
        "[CODER]", coder_output,
        quick_check_section,                               # quick check 结果
        "[REVIEWER]", reviewer_output,
        "[CODER REPAIR]", repair_output,
    ])
```

**为什么需要 JSON + 文本双份 trace？**
- **JSON 版本**：事后需要解析 agent 输出做 Dual-Q 更新，JSON 方便程序处理
- **文本版本**：这些文本也会被写入记忆（作为 trajectory），后续检索到后给 LLM 看，需要可读性

Quick Check 结果放在 REVIEWER 前面，和 `_compose_reviewer_input` 的顺序一致。

---

## 十一、事后处理 \_after_task_evaluated()（line 617-840）

这是 BCB 官方评估完成后调用的回调函数，由 base class 的评估循环调用。

### 11.1 函数签名

```python
def _after_task_evaluated(self, *, task, prompt, raw_response, code, 
                           eval_res, selected_ids, ..., epoch, phase):
```

注意 `eval_res` 包含 **BCB 官方 hidden test 的评估结果**（不是 quick check）。

### 11.2 提取 trace + 准备记录（line 631-657）

```python
trace = extract_social_trace_payload(raw_response)
task_id = str(task.get("task_id", "unknown"))
expected_agent_ids = [
    str(agent.get("agent_id"))
    for agent in trace.get("agents", [])
    if isinstance(agent, dict) and agent.get("agent_id")
]
```

从 LLM 的原始响应中提取 JSON trace，拿到四个 agent 的信息（planner/coder/reviewer/coder_repair）。

### 11.3 Social Critic 评分（line 659-702）

```python
critic_result = self.social_critic.evaluate(
    self._build_critic_payload(task=task, prompt=prompt, code=code, 
                                eval_res=eval_res, ..., trace=trace),
    expected_agent_ids,
)
# 得到每个 agent 的 r_social（协作质量评分，0~1 之间）
social_rewards[agent_id] = r_social
```

**什么是 Social Critic？** 一个 LLM（默认和生成模型相同）专门评估协作质量：
- planner 的 plan 是否清晰、准确？
- coder 是否正确实现了 plan？
- reviewer 是否有用？
- coder_repair 是否正确修复了问题？

每个 agent 得到一个 `r_social` 分数（float），存储在 `record["agents"]` 中。

### 11.4 Dual-Q 更新（line 709-776）

这是记忆增强学习（MemRL）的核心——用任务的执行结果来更新记忆的 Q 值。

#### 奖励计算

```python
private_reward = 1.0 if eval_res.get("status") == "PASS" else -1.0
```

Dual-Q = 两个维度的 Q 值：
- **q_private**：任务是否通过（PASS=+1, FAIL=-1）
- **q_social**：协作质量评分（social critic 的输出）

#### 两条更新路径

**路径 A：按 agent 分组更新（line 714-732）**

当有 role_memory_rewards（即本次检索到了角色记忆）时，按 agent_id 分组，每个记忆得到该 agent 的 social reward：

```
planner 的记忆 → planner 的 r_social
coder 的记忆 → coder 的 r_social
reviewer 的记忆 → reviewer 的 r_social
```

**路径 B：批量更新（line 733-775）**

没有 role_memory_rewards 时，用 `_active_role_retrievals` 构建 memory_id → agent_id 映射，逐条更新。

**EMA 更新公式**：

```python
q_private = (1 - lr) * q_private + lr * r_private   # lr = 0.3 默认
q_social  = (1 - lr) * q_social  + lr * r_social
```

这意味着如果一条记忆连续被检索到并帮助任务 PASS，它的 q_private 会逐渐升高，后续更容易被选中。

### 11.5 程序性记忆生成（line 778-840）——我们的修改点

```python
# --- Generate procedural memory summaries (only for PASS tasks) ---
procedural_by_role: Dict[str, str] = {}
if eval_res.get("status") == "PASS":
    for agent_entry in trace.get("agents", []):
        agent_id = str(agent_entry.get("agent_id", ""))
        if agent_id not in ROLE_RETRIEVAL_SPECS:
            continue
        summary = self._summarize_procedural_memory(
            task=task, trace=trace, role=agent_entry.get("role", agent_id),
        )
        if summary and summary.strip():
            procedural_by_role[agent_id] = summary.strip()
```

**关键修改**：`if eval_res.get("status") == "PASS"` 是我们加的过滤条件。FAIL 任务不生成 procedural memory，防止"坏规则"污染后续检索。

**为什么只存 PASS？** 失败的经验已经作为 episodic（完整轨迹）存入记忆了，但不会变成可检索的规则。这样 epoch 2 检索到的规则都是来自成功案例的可操作经验。

### 11.6 返回的 metadata（line 805-838）

```python
return {
    "sample": {
        "social_trace_schema": trace.get("schema"),
        "social_credit_avg": avg_social,
        "social_credit": social_rewards,
        "dual_q_updates": dual_q_updates,
        "role_retrieval": trace.get("role_retrieval", {}),
    },
    "metadata": {
        "memory_type": "procedural" if primary_procedural else "episodic",
        "procedural": primary_procedural,               # coder 的规则（作为主字段）
        "procedural_by_role": procedural_by_role,        # 三个角色的规则
        "q_private": private_reward,
        "q_social": avg_social,
        "s_memrl_role_memories": [...],                  # 各角色私有轨迹
        # ...
    },
    "logs": {"social_credit": record},
}
```

这些 metadata 最终会传给 `memory_service.add_memories()` 存储在记忆库中。其中：

| 字段 | 作用 |
|------|------|
| `memory_type` | "procedural" 或 "episodic"，决定 injection 行为 |
| `procedural` | 主要程序性规则（coder 的），在 `_format_memory_context()` 中使用 |
| `procedural_by_role` | 完整角色规则字典，用于角色专属上下文 |
| `s_memrl_role_memories` | 每个角色的私有轨迹，存入 SQLite 私有表用于角色可见性过滤 |
| `q_private/q_social` | 初始化 Q 值，启动记忆的 Dual-Q 学习周期 |

---

## 十二、程序性记忆生成引擎（line 841-888）

### 12.1 \_summarize_procedural_memory()（line 841-888）

```python
def _summarize_procedural_memory(self, task, trace, role):
```

这个函数用 LLM 把"成功完成任务的经验"浓缩成 1-2 句规则。

#### 输入提取（line 843-855）

```python
# 从 trace 中找到对应角色的输出
for agent in trace.get("agents", []):
    if agent.get("role") == role:
        agent_output = agent.get("output", "")
        break

# 从 trace 中提取 reviewer 的判定
verdict = trace.get("reviewer_verdict", {}).get("verdict", "unknown")
```

#### Prompt 设计（line 857-883）

```
You are a {role} agent. Summarize the key lesson from this task
as a concise, actionable procedural rule for future similar tasks.

Task: {task prompt[:500]}
Your output: {agent output[:1000]}
Verdict: {verdict}

Write a 1-2 sentence rule that:
- Describes a specific technique, pattern, or invariant
- Can be directly applied to code or planning in a different task
- Avoids mentioning the specific task details

Good examples (include HOW, not just WHAT):
"Before converting input elements with int(), wrap in try/except..."
"If a task requires both starting and terminating a system process, 
 always use psutil.process_iter with a name match loop..."

Bad examples (too vague or too specific):
"Be careful with input validation." (vague, no technique)
"Use int(x) for T1 list." (ties to specific task variables)
```

**Prompt 设计的关键点**（我们迭代过两版）：

1. **500/1000 token 截断**：防止 task prompt 太长超出上下文
2. **Good/bad examples**：few-shot 让 LLM 理解我们想要什么类型的规则
3. **强调 HOW 而不是 WHAT**：这是最大的改进点。v1 prompt 说"写 1-2 句建议" → LLM 输出"注意输入验证"。v2 加了好例子 → LLM 输出"用 try/except 包裹 int() 转换"

#### 调用 LLM 生成（line 885-888）

```python
messages = [{"role": "user", "content": prompt}]
response = self.llm.generate(messages=messages, max_tokens=200)
return response or ""
```

`max_tokens=200` 限制输出长度，保证规则简洁。

#### 生成的规则示例

```
good: "When computing statistics over a sliding window, use collections.deque 
       with maxlen to maintain the window and update running stats incrementally."

bad:  "Be careful with input validation."
```

---

## 十三、Social Critic（line 890-949）

### 13.1 _build_default_social_critic()（line 890-902）

```python
def _build_default_social_critic(self):
    from s_memrl.credit import LLMMCACritic
    return LLMMCACritic(
        _MemRLCriticChatClient(self.llm, max_tokens=self.critic_max_tokens),
        model=self.critic_model or self.model_name,
        temperature=self.critic_temperature,
        max_retries=self.critic_max_retries,
    )
```

**注意**：社会信用评估使用**和生成模型相同的 LLM 实例**（`self.llm`），包装成 `_MemRLCriticChatClient`。这意味着 GPT-4o-mini 既写代码也做协作质量评估。

### 13.2 _extra_run_config()（line 904-914）

把 social 相关的配置写入 run_config.json，用于实验记录。

### 13.3 _build_critic_payload()（line 916-949）

```python
def _build_critic_payload(self, *, task, prompt, code, eval_res, 
                           selected_ids, retrieval_trace, trace):
    return {
        "task": {"task_id": task.get("task_id"), "prompt": truncate(prompt, 3000)},
        "verification": {"status": eval_res.get("status"), "score": 1.0 if PASS else 0.0},
        "retrieval": {"selected_memory_ids": selected_ids, "trace": retrieval_trace},
        "trajectory": {"agents": truncate_agents(trace.get("agents", [])), "final_code_preview": truncate(code, 1500)},
    }
```

构造给 social critic 的评估输入，包含 task 信息、hidden test 结果、检索记录和 agent 轨迹。所有文本截断到安全长度。

---

## 十四、Coder Self-Check（line 957-1079）

### 14.1 _run_quick_checks()（line 957-1079）

```python
def _run_quick_checks(self, code: str) -> Dict[str, Any]:
```

这是一个**不做 hidden test 的轻量级代码验证**，在 Reviewer 之前运行。

#### 检查流程

```
1. 编译检查 → SyntaxError?
2. exec(code) 加载函数
3. inspect 函数签名 → 生成适配的测试参数
   ├─ 有类型注解 → 根据注解生成 (int→0, list→[], str→"")
   ├─ 无类型注解 → 尝试 [](空列表)、0、""、{}、object()
4. 调用函数看是否 crash
   ├─ 不 crash → checks[] 记录
   └─ crash → failures[] 记录
```

#### 自适应参数生成（line 992-1067）

```python
import inspect
sig = inspect.signature(func)
params = list(sig.parameters.values())

for param in params:
    if param.annotation is int:    test_args.append(0)
    elif param.annotation is str:  test_args.append("")
    elif param.annotation is list: test_args.append([])
    elif "list" in str(param.annotation): test_args.append([])
    # ...
```

这是 P1.5 修复的内容。原来只是 `func([])`，但如果函数参数是 `int` 或 `str` 类型，传 `[]` 会直接 TypeError，掩盖了真正的逻辑错误。现在通过 inspect 分析函数签名，生成匹配的参数类型。

---

## 十五、工具函数（line 1081-1285）

### 15.1 build_social_trace_payload()（line 1081-1135）

```python
def build_social_trace_payload(*, final_code, planner_output, coder_output,
                                reviewer_output, repair_output, ...):
```

构造一个标准化的 JSON trace 结构，包含：
- schema 版本号
- 四个 agent 的输入输出（注意 `coder_repair` 单独作为一个 agent）
- reviewer_verdict（包含 verdict、issue_category、fix 数量、是否需要 repair）
- 角色检索记录（role_retrieval）

### 15.2 extract_social_trace_payload()（line 1138-1153）

```python
def extract_social_trace_payload(raw_response: str):
    marker_index = raw_response.find(SOCIAL_TRACE_JSON_MARKER)
    # 从 MARKER 后面取第一行 JSON 解析
    ...
```

和 `_compose_trace_response` 配合使用——在那个函数里我们插入了 `[S-MEMRL TRACE JSON]\n{...}\n`，这个函数就把它解析回来。

### 15.3 _truncate_for_critic()（line 1156-1160）

```python
def _truncate_for_critic(value, *, limit):
    text = str(value or "")
    return text if len(text) <= limit else text[:limit] + "\n[...truncated for critic...]"
```

截断工具，给 social critic 的输入做长度限制（prompt 3000、code 1500、agent output 2500）。

### 15.4 _truncate_agents_for_critic()（line 1163-1180）

遍历 agent 列表，把每个 agent 的 output 截断到 2500 token。

### 15.5 _role_memory_social_rewards()（line 1183-1202）

```python
def _role_memory_social_rewards(role_retrieval, social_rewards):
    # 遍历每个角色的检索记录
    for agent_id, retrieval in role_retrieval.items():
        # 把该角色的 social reward 分配给该角色检索到的所有记忆
        for mem_id in retrieval["selected_ids"]:
            memory_rewards[mem_id].append(social_rewards[agent_id])
```

一个映射函数：构建 memory_id → [该记忆被哪些角色检索到 → 这些角色的 social reward 列表]。

**结果示例**：
```python
{
    "mem_123": [0.525, 0.375],  # planner 和 coder 都检索到了这条记忆
    "mem_456": [0.300],          # 只有 reviewer 检索到了
}
```

这些 reward 会被 `update_dual_q_values()` 用来更新每个记忆的 `q_social`。

### 15.6 _role_private_memories_from_trace()（line 1205-1247）

```python
def _role_private_memories_from_trace(*, task_id, trace, social_rewards, private_reward):
```

从 trace 中提取每个角色的私有记忆。每个角色的私有记忆包含：
- `agent_id` 和 `owner_role`：用于角色可见性过滤
- `task_id`：用于 exclude_task_id 去重
- `trajectory`：该角色的完整输入输出文本
- `q_private` 和 `q_social`：初始化 Q 值

这些私有记忆会存入 SQLite 的私有表（planner_private/coder_private/reviewer_private），其他角色检索时不可见。

### 15.7 _MemRLCriticChatClient（line 1250-1285）

```python
class _MemRLCriticChatClient:
    def chat(self, messages, *, model=None, temperature=None, max_tokens=None):
        kwargs = {"temperature": 0.0, "max_tokens": self.max_tokens, ...}
        content = self.llm.generate(messages=messages, **kwargs) or ""
        return _CriticChatResponse(content=content, model=..., usage={})
```

**为什么需要这个包装类？** social critic (`LLMMCACritic`) 需要一个 `chat(messages, model, temperature, max_tokens)` 接口，但我们用的是 MemRL 的 `llm.generate(messages, temperature, max_tokens)` 接口。这个适配器做了接口转换。

注意 temperature 固定为 0.0（确定性评估），即使生成代码时使用更高的 temperature。

---

## 十六、完整数据流

### 一次 task 执行全流程

```
用户 → task prompt
  ↓
BCBRunner.run()
  ├─ load_bcb_data() → 加载所有 task
  ├─ split_dataset() → 训练/验证集划分
  ├─ _run_one_epoch()
  │   │
  │   for each task:
  │   ├─ _retrieve_memory_for_generation(prompt, task_id)    【多态】
  │   │   └─ SocialBCBRunner: 三次检索（planner/coder/reviewer）
  │   │       └─ memory_service.retrieve_query() → 向量检索 + hybrid score + role filter
  │   │
  │   ├─ _generate_raw(prompt, memory_context)               【多态】
  │   │   └─ SocialBCBRunner:
  │   │       ├─ planner _call_role() → plan
  │   │       ├─ coder _call_role() → code
  │   │       ├─ _run_quick_checks() → test_results
  │   │       ├─ reviewer _call_role() → JSON verdict
  │   │       ├─ 条件性: coder_repair _call_role() → repair
  │   │       └─ _compose_trace_response() → final_code + JSON trace
  │   │
  │   ├─ _evaluate_one(task, code) → BCB hidden test → eval_res
  │   │
  │   ├─ _after_task_evaluated(eval_res, ...)                【多态】
  │   │   └─ SocialBCBRunner:
  │   │       ├─ social_critic.evaluate() → 各 agent 协作评分
  │   │       ├─ Dual-Q update（按 agent 分组）
  │   │       └─ procedural memory 生成（仅 PASS 任务）
  │   │
  │   └─ add_memories() → 写入记忆库（SQLite + Qdrant）
  │
  └─ 返回 epoch 结果（pass@1, samples.jsonl）
```

### 角色检索的数据流

```
                         ┌─────────────────┐
                         │  task prompt     │
                         └────────┬────────┘
                                  │
           ┌──────────────────────┼──────────────────────┐
           ▼                      ▼                      ▼
   planner 拼接 focus     coder 拼接 focus      reviewer 拼接 focus
           │                      │                      │
           ▼                      ▼                      ▼
   memory_service           memory_service          memory_service
   .retrieve_query()        .retrieve_query()       .retrieve_query()
   (role=planner)           (role=coder)            (role=reviewer)
           │                      │                      │
           ▼                      ▼                      ▼
   _format_memory_context   _format_memory_context   _format_memory_context
   (current_role=planner)   (current_role=coder)     (current_role=reviewer)
           │                      │                      │
           ▼                      ▼                      ▼
   存入缓存                  存入缓存                 存入缓存
   _active_role_              _active_role_            _active_role_
   memory_contexts            memory_contexts          memory_contexts
   ["planner"] = ...          ["coder"] = ...          ["reviewer"] = ...
           │                      │                      │
           │  plan 生成时使用      │  code 生成时使用     │  review 时使用
           └──────────────────────┼──────────────────────┘
                                  │
                           _generate_raw() 遍历调用
                           _role_memory_context(agent_id)
```

---

## 十七、关键设计决策总结

| 决策 | 为什么 |
|------|--------|
| **继承 BCBRunner 而非重写** | 保留评估循环、记忆写入、checkpoint 等基础设施，只替换生成和检索 |
| **三次检索而非一次** | 角色可见性隔离，planner 看不到 coder 的私有记忆，反之亦然 |
| **`_active_role_memory_contexts` 实例变量** | 检索和生成在不同方法中，需要暂存检索结果 |
| **Reviewer JSON 输出** | 结构化解析比自由文本更可靠，能精确提取 verdict 和 fix |
| **Coder Self-Check 强制覆盖** | 确定性检查比 LLM 评审更可靠，防止漏报 |
| **仅 PASS 任务生成 procedural memory** | 防止失败案例的"坏规则"污染检索（我们的修改） |
| **Dual-Q 按 agent 分组更新** | 不同角色关注不同维度，planner 的 q_social 应该由 planner 的协作质量决定 |
| **Social Critic 用 LLM 评估协作** | 不需要人工标注协作质量，自动评估每个 agent 的贡献 |

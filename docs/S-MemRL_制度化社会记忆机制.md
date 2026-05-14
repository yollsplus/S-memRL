# S-MemRL 制度化社会记忆机制

Date: 2026-05-14

## Motivation

BCB repair 实验暴露了一个关键风险：如果只看最终 solved count，social repair 很容易被解释成“多给 GPT-5 几次机会”。为了让故事回到社会记忆本身，需要把 repair 从外部 retry 规则提升成团队制度：

```text
failure incident -> institutional memory -> repair team / final authority / protocol guidance
```

也就是说，系统不只记住“这题怎么写”，而是记住：

- 谁刚刚主导失败了；
- 哪个团队组合刚刚失败了；
- 谁曾经救回过类似失败；
- 哪种修复协议对类似失败有效；
- 下一次失败时应该转移给谁、避开谁、采用什么检查范式。

## New Objects

Implemented in:

```text
s_memrl/emergent/institutional_memory.py
```

| Object | Meaning |
| --- | --- |
| `FailureIncident` | 一次协作失败事件，包含 task signature、failure type、failed team、failed final agent、repair outcome。 |
| `ProtocolMemory` | 某类失败的程序性修复记忆，记录成功/失败 rescuers、teams、repair notes。 |
| `TransactiveAgentMemory` | 每个 role-free agent 在不同 failure type 下的 rescue success/failure/failed authority。 |
| `InstitutionalAdvice` | 给下一次 repair 的建议：failure type、avoid agents、avoid teams、preferred final agents、protocol guidance。 |

## Failure Typing

`categorize_failure()` 将 verifier note 映射为可复用的 failure type：

```text
empty_code
syntax_error
timeout
missing_module
dtype_contract
plot_contract
shape_contract
exception_contract
assertion_mismatch
runtime_error
wrong_answer
```

这些 type 不是为了替代 verifier，而是为了让团队制度能跨任务迁移。例如 `BigCodeBench/41` 里的 DataFrame shape 错误和另一个任务的 shape 错误，可以共享“先修输出形状，再修细节”的 protocol memory。

## Integration

Integrated into:

```text
s_memrl/experiments/emergent_social_memory/repair_failed_bcb.py
s_memrl/experiments/emergent_social_memory/run_transfer_bcb.py
```

Repair loop 现在会：

1. 对 one-shot failure 调用 `record_one_shot_failure()`。
2. 每次 repair 前调用 `advice()`。
3. 将 advice 注入 diagnosis/synthesis prompt：
   - `avoid_final_agents`
   - `preferred_final_agents`
   - `institutional_protocol_guidance`
4. final agent selection 优先选择 advice 中的 successful rescuers。
5. repair 后调用 `record_repair_attempt()`。
6. 导出 `institutional_memory/`：
   - `incidents.json`
   - `protocols.json`
   - `transactive_agents.json`

## Current Status

This is now implemented and smoke-tested offline.

Verification:

```bash
python -m pytest tests/test_institutional_memory.py -q
```

Result:

```text
2 passed
```

Full WSL project test:

```bash
/home/ykz/.venvs/s-memrl/bin/python -m pytest -q
```

Result:

```text
72 passed
```

Windows full pytest still fails in vendored MemRL test collection if `memos` is not installed in the Windows Python environment. The WSL uv/venv environment is the canonical experiment environment.

## Next Experiment

The next BCB experiment should not simply rerun the old repair loop. It should compare:

| Method | Meaning |
| --- | --- |
| self-repair | Same final agent repairs its own failed answer. |
| random social repair | Random team/final agent repairs. |
| graph-only social repair | Uses `SocialMemoryGraph` team selection but no institutional advice. |
| institutional social repair | Uses incident/protocol/transactive memory advice. |

The cleanest protocol is to freeze a set of failed one-shot samples and replay the same failures through each repair policy. That reduces one-shot variance and directly tests whether institutional memory improves failure recovery.

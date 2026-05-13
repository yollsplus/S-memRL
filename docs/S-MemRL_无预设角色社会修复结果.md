# 无预设角色 Social Repair 结果

Date: 2026-05-13

Branch: `research/emergent-social-memory`

Base run:

```text
/home/ykz/smemrl-results/emergent_live_bcb_50_governed_synthretry_20260513
```

Repair outputs:

```text
/home/ykz/smemrl-results/emergent_live_bcb_50_governed_synthretry_20260513/social_repair_full
/home/ykz/smemrl-results/emergent_live_bcb_50_governed_synthretry_20260513/social_repair_2attempt_altfinal
/home/ykz/smemrl-results/emergent_live_bcb_50_governed_synthretry_20260513/social_repair_3attempt_altfinal
```

Figure:

![Role-free social memory BCB50 results](assets/social_repair_bcb50.svg)

## Core Result

| Setting | Initial pass | Repaired failures | Final solved | Final rate |
| --- | ---: | ---: | ---: | ---: |
| Governed role-free, one-shot | 26/50 | n/a | 26/50 | 0.520 |
| + one social repair attempt | 26/50 | 9/24 | 35/50 | 0.700 |
| + two repair attempts, switch final agent after failed repair | 26/50 | 12/24 | 38/50 | 0.760 |
| + three repair attempts, switch final agent after failed repair | 26/50 | 13/24 | 39/50 | 0.780 |

This should not be reported as pass@1. The clean claim is:

> In a verifier-mediated runtime setting, role-free social memory turns a
> 26/50 one-shot solve rate into 39/50 after at most three social repair
> attempts on initially failed tasks.

## Why This Is Interesting

The earlier one-shot result was useful but flat:

- Governed social memory with synthesis retry completed 50/50.
- It reached 26/50 pass@1.
- It removed the earlier empty-code failure mode.
- It still failed many semantic/API tasks.

The repair sweep changes the story. Instead of treating social memory only as
pre-task retrieval, it treats social memory as a runtime governance structure:

1. Load the completed one-shot run.
2. Reconstruct the learned social memory graph from `episodes.jsonl`.
3. For each failed task, select a rescue team with governed social memory.
4. Ask each selected role-free agent to diagnose the verifier failure.
5. Let a final repair agent synthesize a patched answer.
6. Verify the repaired answer with the same BigCodeBench checker.
7. Write the repair outcome back into the social memory graph.

This is closer to the project thesis: social memory is not just a vector store of
task hints. It is a learned social control layer that decides who should repair,
who should defer, and when control should move away from a previously failed
agent.

## Mechanistic Evidence

The first full repair sweep used dynamic teams, but all 24 final repair
synthesis turns still collapsed to `agent-06`.

```text
one-attempt repair:
initial pass: 26/50
repair success: 9/24
final solved: 35/50
final repair synthesizer: agent-06 for 24/24 failures
```

This exposed a useful problem: even when team selection is dynamic, final
control can collapse to one remembered rescue specialist.

The next version added a control-transfer rule:

- if a repair attempt fails, the next attempt avoids the failed final agent
  whenever the rescue team has another candidate.

That produced:

```text
two-attempt alternate-final repair:
initial pass: 26/50
repair success: 12/24
final solved: 38/50
final repair synthesizers: agent-06, agent-03, agent-02, agent-04
```

Two tasks were solved only after switching final repair control:

| Task | Second-attempt team | Second final agent | Result |
| --- | --- | --- | --- |
| `BigCodeBench/31` | `agent-02+agent-03+agent-06` | `agent-03` | PASS |
| `BigCodeBench/41` | `agent-04+agent-06+agent-07` | `agent-04` | PASS |

This gives us a concrete story for group meeting:

> Social memory first discovers a dominant rescue specialist, but an additional
> social governance rule can detect failed dominance and transfer control to
> another emergent agent. The gain from 35/50 to 38/50 comes specifically from
> this control-transfer mechanism.

A separate three-attempt run reached 39/50. Its third-attempt rescues were:

| Task | Third-attempt team | Third final agent | Result |
| --- | --- | --- | --- |
| `BigCodeBench/10` | `agent-02+agent-05+agent-06` | `agent-05` | PASS |
| `BigCodeBench/29` | `agent-01+agent-02+agent-06` | `agent-01` | PASS |
| `BigCodeBench/31` | `agent-01+agent-05+agent-06` | `agent-05` | PASS |
| `BigCodeBench/41` | `agent-02+agent-04+agent-06` | `agent-04` | PASS |

The important pattern is diminishing returns:

| Repair budget | Repaired failures | Final solved |
| --- | ---: | ---: |
| 1 attempt | 9/24 | 35/50 |
| 2 attempts | 12/24 | 38/50 |
| 3 attempts | 13/24 | 39/50 |

So the strong operating point is probably two attempts. The third attempt is
useful as evidence that extra retries keep helping a little, but the cost grows
quickly.

## Commands

One-attempt repair:

```bash
cd /mnt/d/mywork/lwwgroup/S-MemRL
export PYTHONPATH=/mnt/d/mywork/lwwgroup/S-MemRL/vendor/memrl:/mnt/d/mywork/lwwgroup/S-MemRL:$PYTHONPATH
export OPENAI_BASE_URL=https://az.gptplus5.com/v1
export OPENAI_API_KEY=...
export S_MEMRL_CHAT_MODEL=gpt-5
/home/ykz/.venvs/s-memrl/bin/python -u \
  -m s_memrl.experiments.emergent_social_memory.repair_failed_bcb \
  /home/ykz/smemrl-results/emergent_live_bcb_50_governed_synthretry_20260513 \
  --output /home/ykz/smemrl-results/emergent_live_bcb_50_governed_synthretry_20260513/social_repair_full \
  --repair-attempts 1 \
  --model gpt-5
```

Two-attempt repair with alternate final synthesizer:

```bash
cd /mnt/d/mywork/lwwgroup/S-MemRL
export PYTHONPATH=/mnt/d/mywork/lwwgroup/S-MemRL/vendor/memrl:/mnt/d/mywork/lwwgroup/S-MemRL:$PYTHONPATH
export OPENAI_BASE_URL=https://az.gptplus5.com/v1
export OPENAI_API_KEY=...
export S_MEMRL_CHAT_MODEL=gpt-5
/home/ykz/.venvs/s-memrl/bin/python -u \
  -m s_memrl.experiments.emergent_social_memory.repair_failed_bcb \
  /home/ykz/smemrl-results/emergent_live_bcb_50_governed_synthretry_20260513 \
  --output /home/ykz/smemrl-results/emergent_live_bcb_50_governed_synthretry_20260513/social_repair_2attempt_altfinal \
  --repair-attempts 2 \
  --model gpt-5
```

Three-attempt repair with alternate final synthesizer:

```bash
cd /mnt/d/mywork/lwwgroup/S-MemRL
export PYTHONPATH=/mnt/d/mywork/lwwgroup/S-MemRL/vendor/memrl:/mnt/d/mywork/lwwgroup/S-MemRL:$PYTHONPATH
export OPENAI_BASE_URL=https://az.gptplus5.com/v1
export OPENAI_API_KEY=...
export S_MEMRL_CHAT_MODEL=gpt-5
/home/ykz/.venvs/s-memrl/bin/python -u \
  -m s_memrl.experiments.emergent_social_memory.repair_failed_bcb \
  /home/ykz/smemrl-results/emergent_live_bcb_50_governed_synthretry_20260513 \
  --output /home/ykz/smemrl-results/emergent_live_bcb_50_governed_synthretry_20260513/social_repair_3attempt_altfinal \
  --repair-attempts 3 \
  --model gpt-5
```

## Interpretation

This is now a stronger research direction than the earlier fixed workflow
ablation.

The current paper-shaped claim could be:

> Predefined multi-agent roles are not necessary for useful collaboration
> memory. Starting from identical role-free agents, the system can learn social
> identities, rescue specialists, harmful collaborations, and control-transfer
> policies. On 50 live BigCodeBench tasks, one-shot governed social memory
> solves 26/50; allowing verifier-mediated social repair raises the solved count
> to 39/50.

Important caveat:

- The 0.78 number uses verifier feedback from failed attempts. It belongs to a
  runtime repair or test-time learning setting, not a strict one-shot pass@1
  setting.

That caveat is not fatal. It may actually be the better story for S-MemRL:
social memory matters most when agents must recover from failure together.

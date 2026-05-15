# S-MemRL 社会记忆生命周期整备记录

Date: 2026-05-15

Branch: `research/emergent-social-memory`

## Why This Change Was Needed

上一阶段 role-free 实验已经能展示“无预设角色的协作涌现”和 social repair 的效果，但机制上还有一个硬伤：

- fixed workflow 的 vendored MemRL 已经实现了 role-private/shared memory、dual-Q utility、promotion/demotion；
- role-free 侧主要依赖 `SocialMemoryGraph` 学 agent/edge/coalition 能力，以及 `InstitutionalMemory` 记录 repair 事件；
- 也就是说，role-free 侧讲了 private/shared/promotion/demotion 的研究故事，但还没有一个通用的 memory lifecycle 层。

这次整备的目标是把 role-free 侧补成真正的 MemRL-style Build/Retrieve/Update/Lifecycle 系统。

## Alignment With Original MemRL

参考对象：

```text
vendor/memrl/memrl/service/memory_service.py
```

原版/改造版 MemRL 的关键机制：

| MemRL concept | Original implementation | Role-free implementation |
| --- | --- | --- |
| Build | trajectory -> procedural memory | `SocialMemorySystem.remember_episode()` and `observe_event()` turn traces/events into social memories |
| Retrieve | similarity + Q utility | `retrieve()` ranks visible memories by dual-Q utility plus task-signature bonus |
| Private/shared visibility | `s_memrl_memory_tier`, `s_memrl_owner_role` | `tier`, `owner_agent`; private visible only to owner, shared visible to all |
| Dual-Q | `q_private`, `q_social`, `social_lambda` | same fields and utility formula |
| Update | EMA update of `q_private/q_social` | `update_memory_values()` uses EMA with lifecycle policy |
| Promotion | private -> shared when `q_social` passes threshold | same rule |
| Demotion | shared -> private when social value is harmful | same rule |
| Harm control | not explicit in original role workflow | added `quarantined` tier for repeatedly harmful social memories |

Dual-Q utility is:

```text
utility = (1 - social_lambda) * q_private + social_lambda * q_social
```

The important conceptual distinction is:

- `q_private`: whether the memory helps its owner agent.
- `q_social`: whether exposing or following the memory helps the team.

This lets a memory be useful privately but not yet safe to broadcast; it also lets a once-shared memory be demoted or quarantined if it repeatedly harms collaboration.

## New Implementation

Main file:

```text
s_memrl/emergent/social_memory_system.py
```

New objects:

| Object | Purpose |
| --- | --- |
| `CollaborationEvent` | A typed event for success, failure, repair, regression, handoff, etc. |
| `SocialMemoryItem` | A role-free textual/procedural memory with `tier`, `owner_agent`, `q_private`, `q_social`, visits, type, and task signature. |
| `RetrievedSocialMemory` | Prompt-safe view of a retrieved memory. |
| `MemoryLifecyclePolicy` | Thresholds and learning rates for dual-Q update, promotion, demotion, quarantine. |
| `LifecycleDecision` | Auditable record that a memory was promoted, demoted, or quarantined. |
| `SocialMemorySystem` | The unified Build/Retrieve/Update/Lifecycle layer. |

The previous components remain important:

- `SocialMemoryGraph`: learns agent reliability, rescue rate, regression rate, directed influence edges, coalition utility.
- `InstitutionalMemory`: records failures, repair protocols, and authority transfer advice.
- `SocialMemorySystem`: now wraps both and adds MemRL-like textual memory lifecycle.

## Integration Points

Role-free live protocol now accepts an optional `memory_system`:

```text
s_memrl/emergent/live_protocol.py
```

During each task:

1. Team selection still uses `TeamAssembler` and `SocialMemoryGraph`.
2. Each selected agent receives its learned identity summary.
3. The identity summary now includes `retrieved_social_memories`.
4. Retrieved memory IDs are stored in `trace.memory_snapshot`.
5. After verifier feedback, used memory IDs receive dual-Q updates.
6. Successful/failed episodes build new social memory items.
7. Lifecycle decisions are exported as auditable artifacts.

The live and transfer runners now instantiate and export the system:

```text
s_memrl/experiments/emergent_social_memory/run_live_bcb.py
s_memrl/experiments/emergent_social_memory/run_transfer_bcb.py
s_memrl/experiments/emergent_social_memory/repair_failed_bcb.py
```

Export directories now include:

```text
social_memory_system/social_memories.json
social_memory_system/collaboration_events.json
social_memory_system/lifecycle_decisions.json
social_memory_system/summary.json
social_memory_system/graph/
social_memory_system/institutional_memory/
```

## Mechanism Smoke Evaluation

Command:

```bash
python -m s_memrl.experiments.emergent_social_memory.run_lifecycle_smoke \
  --output results/social_memory_lifecycle_smoke_dev
```

This offline test constructs two protocol memories:

1. A helpful private memory owned by `agent-00`.
2. A harmful shared memory owned by `agent-01`.

Then it simulates repeated social feedback:

- the private memory helps other agents three times;
- the shared memory causes collaboration regression twice.

Observed result:

| Check | Before lifecycle | After lifecycle |
| --- | ---: | ---: |
| Peer can see helpful private memory | `False` | `True` |
| Peer can see harmful shared memory | `True` | `False` |

Lifecycle decisions:

| Memory | Decision | Reason |
| --- | --- | --- |
| `smem-000000` | private -> shared | `q_social_threshold` |
| `smem-000001` | shared -> private | `q_social_threshold` |
| `smem-000001` | private -> quarantined | `harmful_social_reward` |

This is the key sanity check: the system no longer merely logs nice collaboration concepts. It changes which memories future agents can see.

## Live BigCodeBench Integration Smoke

Command:

```bash
cd /mnt/d/mywork/lwwgroup/S-MemRL
export PYTHONPATH=/mnt/d/mywork/lwwgroup/S-MemRL/vendor/memrl:/mnt/d/mywork/lwwgroup/S-MemRL:$PYTHONPATH
export OPENAI_BASE_URL=https://az.gptplus5.com/v1
export OPENAI_API_KEY=...
/home/ykz/.venvs/s-memrl/bin/python -u \
  -m s_memrl.experiments.emergent_social_memory.run_transfer_bcb \
  --output /home/ykz/smemrl-results/lifecycle_transfer_bcb_2x1_smoke_20260515 \
  --train-count 2 \
  --test-count 1 \
  --train-offset 1 \
  --repair-attempts 0 \
  --min-team-size 2 \
  --max-team-size 2 \
  --seed 516 \
  --model gpt-5
```

Result:

| Phase | Tasks | Pass |
| --- | ---: | ---: |
| Train | 2 | 1 |
| Held-out test | 1 | 1 |

Social memory system summary:

```json
{
  "event_count": 2,
  "memory_count": 2,
  "memory_types": {
    "failure_reflection": 1,
    "transactive_success": 1
  },
  "tiers": {
    "private": 2
  },
  "institutional": {
    "incident_count": 1,
    "protocol_count": 1,
    "transactive_agent_count": 1
  },
  "lifecycle_actions": {}
}
```

Interpretation:

- This was not a score-seeking run; it was a real-LLM integration smoke.
- The two memories were generated from live BigCodeBench verifier feedback during runtime.
- No lifecycle action is expected at this size because promotion/demotion requires repeated social evidence.
- The important pass condition is that the real runner now exports `social_memory_system/` artifacts and the held-out phase can run with the system enabled.

An interrupted larger run also completed the train phase:

```text
/home/ykz/smemrl-results/lifecycle_transfer_bcb_5x5_20260515
```

Observed before interruption:

- train: 5/5 completed, 4/5 pass;
- test: 4/5 completed before the tool-side timeout/termination;
- train export contained 5 runtime-generated private social memories.

This larger run should not be reported as a finished experiment, but it is useful evidence that the integration path works beyond a single toy case.

## Tests

Added:

```text
tests/test_social_memory_system.py
```

Covered behavior:

- private memory is visible only to its owner;
- shared memory is visible to peers;
- dual-Q retrieval uses the lifecycle memory values;
- positive social reward promotes private memory to shared;
- negative social reward demotes and quarantines harmful shared memory;
- `CollaborationEvent` updates institutional repair advice;
- `RoleFreeLiveOrchestrator` injects retrieved memories and updates their Q values after verifier feedback.

Local verification:

```text
7 passed
```

## What This Enables Next

The next BigCodeBench run should be treated as a new mechanism generation, not just another repair retry:

1. Run train/test transfer with `SocialMemorySystem` enabled.
2. Confirm exported `social_memories.json` contains runtime-generated memories, not mock seeds.
3. Inspect `lifecycle_decisions.json` to see whether useful private experiences become shared.
4. Compare held-out one-shot and repair results against prior role-free baseline.
5. In analysis, report not only solved count but also memory lifecycle metrics:
   - number of private memories built;
   - number of shared memories built;
   - promotions;
   - demotions;
   - quarantines;
   - retrieved memory IDs per agent turn;
   - whether promoted memories are later retrieved by non-owner agents.

This gives the project a cleaner story:

> S-MemRL is not just a team-selection graph and not just extra repair attempts. It is a social memory lifecycle: private experiences can become team institutions, harmful shared habits can be demoted, and future role-free agents actually receive different memories because of runtime social feedback.

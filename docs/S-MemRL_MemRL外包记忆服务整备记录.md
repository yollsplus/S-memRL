# S-MemRL MemRL 外包记忆服务整备记录

Date: 2026-05-15

Branch: `research/emergent-social-memory`

## 目标

这次改动把 role-free 协作系统里的底层 memory service 从自写的轻量
`SocialMemorySystem` 切换为可选的 MemRL backend。

新的职责边界是：

- S-MemRL 保留 role-free multi-agent orchestration、team selection、social graph、repair/control-transfer 等协作逻辑。
- MemRL 负责 long-term memory 的 build / retrieve / Q update / add memory。
- 旧的 `SocialMemorySystem` 保留为 `--memory-backend lifecycle` 对照和离线机制实验，不再作为默认成品路径。

## 新增 Backend

主文件：

```text
s_memrl/emergent/memrl_backend.py
```

实现使用现有的 `vendor/memrl`，没有复制 `external/MemRL`，因此没有引入新的嵌套 git 仓库。
当前检查结果是 `vendor/memrl/.git` 不存在。

核心对象：

```text
MemRLRoleFreeMemoryBackend
```

它内部维护两类 MemRL service：

- private MemRL service: 每个 agent 一个 namespace，用于记录该 agent 自己的 proposal / critique / synthesis 经验。
- social MemRL service: 全队共享一个 namespace，用于记录团队协作、交接、修复、authority transfer 等 social trajectory。

它调用的是 vendored MemRL 的原生接口：

```text
retrieve_query(...)
update_values(...) / update_value(...)
add_memories(...)
save_checkpoint_snapshot(...)
```

所以现在 private/social memory 不再只是我们自己写的 JSON cache，而是通过 MemRL 的 proceduralization / retrieval / value-driven update 路径来管理。

## Runtime 数据流

在 `RoleFreeLiveOrchestrator` 中，每个 agent 的 identity summary 现在可以注入两类 MemRL 检索结果：

```json
{
  "memrl_private_memories": [...],
  "memrl_social_memories": [...]
}
```

每次 phase 都会按当前上下文检索：

- proposal: `phase=proposal team=...`
- critique: `phase=critique proposal_agents=...`
- synthesis: `phase=synthesis proposal_agents=... critique_agents=...`
- format retry / social repair: 带 verifier note 的 repair context

验证器返回后：

1. `SocialMemoryGraph.remember_episode(trace)` 更新 agent/edge/coalition 关系。
2. `MemRLRoleFreeMemoryBackend.update_from_episode(...)` 写回 private 和 social MemRL service。
3. private service 使用 task pass/fail 更新该 agent 检索到的 private memory。
4. social service 使用 social reward 更新全队检索到的 social memory。
5. 两类 service 都调用 `add_memories(...)`，由 MemRL 根据 trajectory 生成新 memory。

## Runner 入口

两个主 BigCodeBench runner 已加入：

```text
--memory-backend {memrl,lifecycle,none}
--memrl-embedding-model text-embedding-3-large
--memrl-retrieve-threshold 0.0
```

默认值是：

```text
--memory-backend memrl
```

也就是说后续正式 bench 默认走 MemRL-backed memory service。

`run_live_bcb.py` 和 `run_transfer_bcb.py` 都会导出：

```text
memrl_memory_backend/
train_memrl_memory_backend/
final_memrl_memory_backend/
post_repair_memrl_memory_backend/
```

其中包含 backend events 和 MemRL checkpoint snapshots。

## 需要注意的限制

`--resume` 时，如果使用 `--memory-backend memrl`，当前只 replay 关系图，不会从旧的
`samples.jsonl` 反向重建 MemRL memory。原因是 MemRL 的写入需要完整 phase turns 和 trajectory
上下文，而旧 trace 不一定完整保留。正式实验建议新开 output directory。

standalone `repair_failed_bcb.py` 仍然默认使用旧 lifecycle memory replay source run；但它的 repair
prompt 已经能通过 orchestrator 注入 MemRL memory。后续如果 repair sweep 也要作为主线入口，可以再给它补同样的 `--memory-backend memrl`。

## 验证

已加入 fake service 单元测试，验证：

- MemRL backend 的 private/social retrieve 能返回 prompt-safe memory hit。
- role-free orchestrator 会把 `memrl_private_memories` 和 `memrl_social_memories` 注入 agent prompt。
- verifier 后会调用 private 和 social service 的 update/add 路径。
- trace 里会记录检索到的 MemRL private/social memory IDs。
- backend 能导出 snapshot events。

命令：

```bash
python -m pytest tests/test_memrl_backend.py tests/test_social_memory_system.py -q
python -m compileall -q s_memrl
```

结果：

```text
7 passed
compileall passed
```

入口检查需要 vendored MemRL 在 `PYTHONPATH`：

```powershell
$env:PYTHONPATH='vendor/memrl;.'
python -m s_memrl.experiments.emergent_social_memory.run_live_bcb --help
python -m s_memrl.experiments.emergent_social_memory.run_transfer_bcb --help
```

## 真实 Smoke 结果

### 1. Transfer smoke

Run:

```text
/home/ykz/smemrl-results/memrl_backend_transfer_smoke_20260515_sync
```

Command shape:

```bash
/home/ykz/.venvs/s-memrl/bin/python -u \
  -m s_memrl.experiments.emergent_social_memory.run_transfer_bcb \
  --output /home/ykz/smemrl-results/memrl_backend_transfer_smoke_20260515_sync \
  --memory-backend memrl \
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

Backend summary:

```json
{
  "backend": "memrl",
  "event_count": 17,
  "retrieve_events": 15,
  "update_events": 2,
  "private_services_initialized": ["agent-00", "agent-02", "agent-07"],
  "social_service_initialized": true
}
```

Important trace evidence:

- `BigCodeBench/1` had empty retrieval, as expected for the first task.
- `BigCodeBench/2` retrieved private memories for `agent-00` and `agent-07`, and the shared social memory from task 1.
- held-out `BigCodeBench/3` retrieved two private memories for `agent-00` and two social memories for both selected agents.

So the smoke confirms:

```text
runtime trajectory -> MemRL add_memories -> later retrieve_query -> prompt injection
```

The exported MemRL snapshots include:

```text
final_memrl_memory_backend/private/agent-00/snapshot/final/
final_memrl_memory_backend/private/agent-02/snapshot/final/
final_memrl_memory_backend/private/agent-07/snapshot/final/
final_memrl_memory_backend/social/snapshot/final/
```

`mem_cache.json` contains MemRL-generated `procedure` and `adjustment` memories. The stored `memory` field is still the task/social retrieval key, while the richer procedural/reflection content is in metadata `full_content`. Retrieval formatting now prefers `metadata.full_content` when available, so future agent prompts receive the MemRL-generated script/reflection rather than only the original task key.

### 2. Social Q cache persistence fix

During the first smoke, private Q updates persisted correctly, but social Q updates had a subtle issue:

- `update_value(...)` returned the expected social Q update, e.g. `-0.15`;
- the exported social `q_cache.json` still showed `0.0`.

Root cause:

- MemRL `update_values(...)` updates both the underlying textual memory metadata and the service `_q_cache`;
- MemRL `update_value(...)` updates the memory metadata but does not update service `_q_cache`;
- our social path uses float rewards, so it used `update_value(...)` instead of boolean `update_values(...)`.

Fix:

```text
_update_float_reward(...) now writes the returned Q value back into service._q_cache.
```

Validation run:

```text
/home/ykz/smemrl-results/memrl_backend_qcache_smoke_20260515
```

Resulting social Q cache:

```json
{
  "9d905371-02ed-42d0-88ea-edbbafc6abe1": -0.15
}
```

This closes an important gap: `q_social` is now not only computed during the run, but persisted into MemRL snapshot artifacts.

## 下一步 Smoke

建议明天先跑一个真实 MemRL-backed smoke：

```bash
cd /mnt/d/mywork/lwwgroup/S-MemRL
export PYTHONPATH=/mnt/d/mywork/lwwgroup/S-MemRL/vendor/memrl:/mnt/d/mywork/lwwgroup/S-MemRL:$PYTHONPATH
export OPENAI_BASE_URL=https://az.gptplus5.com/v1
export OPENAI_API_KEY=...
export S_MEMRL_CHAT_MODEL=gpt-5
/home/ykz/.venvs/s-memrl/bin/python -u \
  -m s_memrl.experiments.emergent_social_memory.run_transfer_bcb \
  --output /home/ykz/smemrl-results/memrl_backend_transfer_smoke_20260516 \
  --memory-backend memrl \
  --train-count 2 \
  --test-count 1 \
  --train-offset 1 \
  --repair-attempts 0 \
  --min-team-size 2 \
  --max-team-size 2 \
  --seed 516 \
  --model gpt-5
```

这次 smoke 的验收标准不是 pass rate，而是：

- `train_memrl_memory_backend/social` 有 snapshot。
- `train_memrl_memory_backend/private/<agent>` 有 snapshot。
- `memrl_backend_events.json` 里有 retrieve 和 update event。
- `episodes.jsonl` 的 `memory_snapshot` 里有 `retrieved_memrl_private_memories` 和 `retrieved_memrl_social_memories` 字段。
- MemRL service 的 `add_memories` 没有异常。

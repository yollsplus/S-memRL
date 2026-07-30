# Structural Credit Phase-0 Protocol

This document freezes the data and logging contract before the expanded scope-drift screen.

## Evidence unit

The evidence unit is a `memory_id ? target_task_id ? scope` replay block.
Repeated rollouts are repeated measurements inside that block; they are not independent target tasks.

## Frozen manifest

Before generation, create a JSON manifest with one row per memory-target pair:

```json
{
  "memory_id": "uuid",
  "source_task_id": "BigCodeBench/123",
  "target_task_id": "BigCodeBench/456",
  "split": "evidence",
  "stratum": "similar"
}
```

A target may appear in exactly one split and may not equal the memory source task.
`stratum` is `similar`, `hard_negative`, or `random`; target sampling is frozen at
approximately 60% / 20% / 20% within each split.

Validate before launching replay:

```bash
python s_memrl/experiments/structural_scope_replay/validate_phase0_manifest.py \
  results/structural_credit_phase0_manifest.json
```

## Scope semantics

`no_memory` has no candidate memory in the generation context. `revoked` retains
the candidate in the memory store but rejects it through scope state. Both must
have empty `roles_injected`; only `revoked` records
`candidate_present=true` and `scope_rejected_reason=scope_revoked`.

## Replay blocking

All conditions in a memory-target-repeat block use the same requested generation
seed. Condition execution order is deterministically randomized and recorded in
`condition_order`, avoiding a fixed provider-time/order bias.

## Screening and confirmation

Three repeats are a high-recall screen only. A `|shared-private| >= 1/3`
difference nominates a pair for independent 10-repeat confirmation. Report the
nomination count and confirmation rate. Confirmed pairs are private-positive,
shared-positive, both-harmful, neutral, or inconclusive; uncertain pairs are not
forced into a policy label.

## Evaluation firewall

Evidence and structural-policy updates use only the evidence split. The main
evaluation freezes the learned policy and uses held-out eval targets. Oracle
scope labels, if reported, must come from independent replay runs.

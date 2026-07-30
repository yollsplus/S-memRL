# Structural Credit Pilot Notes - 2026-07-21

## Purpose

This pilot tests whether a procedural memory's observed utility changes when its visibility scope changes. The goal is not yet to prove a full structural-credit policy improves end-to-end performance. The goal is to establish the prerequisite phenomenon:

> Memory utility is not an intrinsic property of the memory alone; it depends on the role/scope structure through which the memory is exposed.

## Setup

Base snapshot:

```text
results/verify_clean_memory_3tasks_e2_thr0_real2/role_retrieval/bigcodebench_eval/instruct_full/social_memory/20260712_184405_gpt-4o-mini_social-rl-on
```

Replay tool:

```text
s_memrl/experiments/structural_scope_replay/replay_scope.py
```

Conditions:

```text
no_memory
private_original_role
shared_all_roles
revoked
```

Each focused case was run with 10 repeats.

## Focused Results

### Case 1: 6c1795c6 on BigCodeBench/722

```text
no_memory              4/10
private_original_role  9/10
revoked                8/10
shared_all_roles       1/10
```

Interpretation: the memory is strongly beneficial when kept in its owner-private role, but harmful when broadcast to all roles. This is a clean example of scope-induced utility inversion.

### Case 2: c48c7d53 on BigCodeBench/395

```text
no_memory              6/10
private_original_role  9/10
revoked                7/10
shared_all_roles       3/10
```

Interpretation: the same pattern repeats on a different memory/task pair. Owner-private visibility improves over baseline, while all-role sharing degrades performance.

## Preliminary Claim

These two focused 10x replays support the feasibility claim that memory promotion from private to shared is a structural action with its own credit signal. It cannot be reduced to "more memory is better" or "retrieved memory is useful."

## Important Caveat

`revoked` is not perfectly identical to `no_memory` in the observed runs. This likely reflects backend nondeterminism, condition ordering effects, or API variance. Therefore, the strongest claim should be based on the stable contrast:

```text
private_original_role >> shared_all_roles
```

not on `revoked > no_memory`.

## Next Step

Run the offline analyzer:

```bash
python s_memrl/experiments/structural_scope_replay/analyze_scope.py \
  results/scope_replay_focus_6c_722_10x/all_results.jsonl \
  results/scope_replay_focus_c48_395_10x/all_results.jsonl \
  --output results/structural_scope_analysis_20260721
```

Then search for at least one `shared_all_roles > private_original_role` case. This is needed to show structural credit is not merely a conservative demotion filter.

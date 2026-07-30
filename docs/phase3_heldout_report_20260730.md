# S-MemRL Phase-3 Held-out Structural Scope Report

Date: 2026-07-30

## 1. Research question

Phase-3 tested whether a scope decision learned from confirmed evidence targets
can be frozen as a persistent property of a canonical procedural memory and
generalize to unseen target tasks.

The frozen action space was:

- `PRIVATE`: inject only into the owner role;
- `SHARE`: inject into planner, coder, and reviewer;
- `HOLD`: conservatively execute as `PRIVATE`.

The policy was frozen before opening the held-out evaluation set. Its SHA256
was:

```text
3f820111f84d3f72d491f4ea530c253a177eb7b4520ea79778aff40c82a051b4
```

## 2. Evaluation protocol

- 17 held-out memory-target rows;
- 9 independent source-task clusters;
- 3 replay arms: `no_memory`, `private_original_role`,
  `shared_all_roles`;
- 10 repeats per row and arm;
- 510 valid replay outcomes;
- zero infrastructure `ERROR` rows in the final merged artifact.

One row, `V037`, was executed with one-condition-per-process isolation after
QdrantLocal exclusive-lock failures. The original prompt, memory, target,
condition order, evaluation configuration, and generation seeds were
preserved. This was an execution isolation change, not an experimental
condition change.

Because the API proxy did not guarantee byte-identical same-seed outputs,
individual rollouts were not treated as strictly deterministic paired samples.
Primary uncertainty summaries use source-task clusters rather than treating
510 rollouts as 510 independent tasks.

## 3. Primary held-out result

| System | Rollout pass rate | Source-macro pass rate |
|---|---:|---:|
| No memory / REVOKE | **48.2%** | **51.1%** |
| All private | 46.5% | 48.9% |
| All shared | 44.7% | 45.0% |
| Frozen evidence-guided policy | 45.3% | 45.6% |

The frozen evidence-guided policy:

- was 2.9 points below no-memory on rollout micro average;
- was 5.6 points below no-memory on source-macro average;
- was 1.2 points below all-private on rollout micro average;
- was only 0.6 points above all-shared;
- had cluster-bootstrap intervals crossing zero in every reported comparison.

Therefore Phase-3 does **not** support a claim that the frozen persistent scope
policy improves held-out task performance.

## 4. Offline diagnostic result

The following post-hoc upper bounds were computed only to measure remaining
scope-selection headroom. They are not deployable-policy results.

| System | Rollout micro | Source macro | Macro delta vs REVOKE |
|---|---:|---:|---:|
| REVOKE | 48.2% | 51.1% | +0.0% |
| Frozen policy | 45.3% | 45.6% | -5.6% |
| Source-level oracle | 51.2% | 53.9% | +2.8% |
| Target-level oracle | 52.4% | 55.0% | +3.9% |

Additional diagnostics:

- row-level frozen-policy/oracle agreement: 70.6%;
- source-level frozen-policy/oracle agreement: 55.6%;
- strict REVOKE-optimal held-out rows: 4/17;
- directional evidence sources: 6;
- held-out direction reversals: 3/6;
- multi-target sources with no common best action: 1.

Even the optimistic target-level oracle has only 3.9 source-macro points of
headroom over no-memory on this evaluation set. Scope selection alone is
therefore unlikely to produce a large aggregate gain under the current memory
quality and benchmark configuration.

## 5. Failure decomposition

| Source | Frozen action | No memory | Private | Shared | Held-out best | Regret | Reversal |
|---|---|---:|---:|---:|---|---:|---|
| BigCodeBench/1027 | PRIVATE | 55% | 65% | 55% | PRIVATE | 0% | — |
| BigCodeBench/1080 | SHARE | 55% | 50% | 60% | SHARE | 0% | No |
| BigCodeBench/192 | PRIVATE | 80% | 85% | 80% | PRIVATE | 0% | — |
| BigCodeBench/525 | SHARE | 5% | 0% | 0% | REVOKE | 5% | No |
| BigCodeBench/658 | PRIVATE | 0% | 0% | 0% | Tie | 0% | — |
| BigCodeBench/666 | PRIVATE | 20% | 5% | 10% | REVOKE | 15% | Yes |
| BigCodeBench/688 | PRIVATE | 95% | 95% | 100% | SHARE | 5% | Yes |
| BigCodeBench/691 | PRIVATE | 50% | 50% | 50% | Tie | 0% | No |
| BigCodeBench/770 | SHARE | 100% | 90% | 50% | REVOKE | 50% | Yes |

`BigCodeBench/770` is the largest single failure: evidence supported sharing,
but unseen targets strongly preferred revocation. This row cannot be removed
or relabeled after seeing the held-out result.

## 6. Supported and unsupported claims

Supported:

1. Procedural memory visibility scope can materially change multi-agent code
   generation outcomes.
2. Scope effects are bidirectional: sharing can help or harm.
3. A scope decision is not reliably a persistent intrinsic property of the
   source memory.
4. Current scope utility is conditional on the memory-target-role
   interaction.
5. Revocation/abstention must be a first-class policy action.

Not supported:

1. The frozen evidence-guided policy improves held-out pass rate.
2. A per-memory permanent `PRIVATE`/`SHARE` assignment generalizes.
3. Scope selection alone is sufficient to make the current memory system beat
   no-memory by a large margin.
4. The 510 rollouts are independent task samples.
5. The API proxy provides strict deterministic same-seed counterfactuals.

## 7. Decision

The persistent per-memory policy is rejected as the main method.

The next method, if pursued, must use:

```text
(memory operation signature, target operation signature, role, uncertainty)
    -> REVOKE / PRIVATE / SHARE
```

However, a new large API experiment is not authorized by the current oracle
headroom. The project first needs either:

1. a setting with demonstrably larger memory-governance headroom; or
2. improved procedural memory quality/applicability so that useful memories
   exist often enough for scope selection to matter.

The current 17 held-out rows are diagnostic-only for all subsequent method
development.


# Phase-4 Preregistration: Target-Conditioned Three-Way Memory Governance

Status: draft; no Phase-4 held-out API evaluation should start until the
go/no-go gate below is met.

## 1. Motivation

Phase-3 rejected the hypothesis that scope is a persistent property of a
procedural memory. It also found that no-memory outperformed all observed
memory-injection systems, while the post-hoc target oracle had only +3.9
source-macro points of headroom over no-memory.

Phase-4 therefore separates two decisions:

1. whether a memory should be injected at all;
2. if injected, which roles should see it.

## 2. Action space

For every retrieved memory-target pair, the policy chooses exactly one action:

- `REVOKE`: do not inject the candidate memory;
- `PRIVATE`: inject only into the canonical owner role;
- `SHARE`: inject into planner, coder, and reviewer.

`REVOKE` is the fail-closed default under uncertainty.

## 3. Policy inputs

Only benchmark-agnostic, outcome-blind inputs are permitted at decision time:

- memory `Condition`;
- memory `Input source`;
- memory `Output target`;
- memory `Main operation`;
- memory `Required APIs`;
- memory `Do not apply when`;
- target prompt-derived input/output/operation/API signature;
- canonical owner role;
- evidence count and uncertainty available before the target outcome.

Forbidden inputs:

- BigCodeBench task ID as a predictive feature;
- held-out PASS/FAIL outcomes;
- manually written URL/CSV/glob benchmark-specific rules;
- target-specific patches written after inspecting evaluation outcomes.

## 4. Data separation

The following Phase-3 artifacts are diagnostic-only:

```text
results/phase3_heldout_eval_10x_complete
results/phase3_heldout_eval_10x_analysis
```

They must not be used to fit thresholds or train the Phase-4 selector.

Phase-4 requires:

1. a new development target pool selected without outcomes;
2. source-disjoint or source-cluster-aware validation;
3. a new untouched final evaluation pool;
4. immutable manifests and hashes before replay outcomes are opened.

## 5. Stage A: headroom gate

Before training a selector, run three-arm replay on a new development pool and
compute:

- REVOKE baseline;
- PRIVATE baseline;
- SHARE baseline;
- source-level oracle;
- target-level oracle;
- strict REVOKE-optimal fraction;
- number of source clusters with a non-REVOKE beneficial action.

Proceed to selector development only if all conditions hold:

1. target-oracle source-macro gain over REVOKE is at least 5 percentage points;
2. at least four independent source clusters contain a beneficial memory
   action;
3. both `PRIVATE` and `SHARE` are optimal for at least two non-identical
   memory-target rows;
4. infrastructure `ERROR` rate is zero after allowed reruns.

Current Phase-3 diagnostic result fails condition 1: +3.9 points.

## 6. Stage B: selector feasibility

Start with interpretable baselines, not a complex learned gate:

1. always REVOKE;
2. always PRIVATE;
3. always SHARE;
4. exact operation-signature match;
5. signature compatibility plus uncertainty-based REVOKE;
6. optional simple calibrated classifier after sufficient development data.

Evaluation must use leave-one-source-task-out validation.

Proceed to a new held-out experiment only if the selector:

1. reduces regret relative to always REVOKE by at least 2 source-macro points;
2. does not increase the harmful-injection rate;
3. retains at least half of the development oracle headroom;
4. has stable action calibration across source folds.

## 7. Stage C: untouched evaluation

Freeze:

- selector code;
- feature schema;
- thresholds/model parameters;
- target manifest;
- source manifest;
- random seed schedule;
- all SHA256 hashes.

Then compare:

```text
REVOKE
PRIVATE
SHARE
target-conditioned governance
```

Primary unit: source-task cluster.

Primary metrics:

- source-macro pass rate;
- delta versus REVOKE;
- harmful-injection rate;
- action coverage;
- regret versus descriptive oracle;
- cluster-bootstrap interval.

## 8. Interpretation rules

Positive result:

> Target-conditioned structural credit recovers a meaningful fraction of
> scope oracle headroom without increasing harmful injection.

Negative result:

> Under the current procedural memory quality and benchmark, scope governance
> has limited achievable headroom; memory applicability/quality is the primary
> bottleneck.

No post-hoc deletion of reversing sources or targets is permitted.


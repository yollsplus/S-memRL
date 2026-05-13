# Role-Free Social Memory Live BigCodeBench 50 Result

Date: 2026-05-12 and 2026-05-13

Branch: `research/emergent-social-memory`

Output:

```text
/home/ykz/smemrl-results/emergent_live_bcb_50_20260512
/home/ykz/smemrl-results/emergent_live_bcb_50_governed_synthretry_20260513
```

Latest repair analysis:

```text
docs/S-MemRL_无预设角色社会修复结果.md
```

## Latest Headline

The best current result is no longer the first one-shot run. The strongest
story is the governed role-free run plus runtime social repair:

| Setting | Solved | Rate |
| --- | ---: | ---: |
| First role-free live run | 24/50 | 0.480 |
| Governed one-shot with synthesis retry | 26/50 | 0.520 |
| Governed + one social repair attempt | 35/50 | 0.700 |
| Governed + two repair attempts with final-agent switching | 38/50 | 0.760 |
| Governed + three repair attempts with final-agent switching | 39/50 | 0.780 |

The 0.780 number is not pass@1; it is a verifier-mediated runtime repair
setting. The pass@1 result remains 26/50 for the latest governed run.

Command:

```bash
cd /mnt/d/mywork/lwwgroup/S-MemRL
export PYTHONPATH=/mnt/d/mywork/lwwgroup/S-MemRL/vendor/memrl:/mnt/d/mywork/lwwgroup/S-MemRL
export OPENAI_BASE_URL="https://az.gptplus5.com/v1"
export OPENAI_API_KEY="..."
export S_MEMRL_CHAT_MODEL="gpt-5"
/home/ykz/.venvs/s-memrl/bin/python -u \
  -m s_memrl.experiments.emergent_social_memory.run_live_bcb \
  --output /home/ykz/smemrl-results/emergent_live_bcb_50_20260512 \
  --task-count 50 \
  --task-offset 1 \
  --agent-count 8 \
  --min-team-size 2 \
  --max-team-size 4 \
  --seed 61 \
  --model gpt-5 \
  --continue-on-error
```

## Result

| Metric | Value |
| --- | ---: |
| Tasks completed | 50 |
| Pass count | 24 |
| Pass@1 | 0.480 |
| Early pass rate, first 25 | 0.600 |
| Late pass rate, last 25 | 0.360 |
| Mean team size | 3.04 |
| Coalition memories | 16 |
| Positive influence edges | 1 |
| Negative influence edges | 29 |
| Specialization entropy | 2.500 |

No API-level 401, 429, or timeout failure was observed during the run.

## Important Anomalies

Two tasks failed because the WSL experiment environment lacked optional
BigCodeBench task dependencies:

- `BigCodeBench/32`: `No module named 'bs4'`
- `BigCodeBench/34`: `No module named 'wordcloud'`

Both dependencies were installed into the WSL venv after being observed, and
the dependency list was updated on this branch.

Several tasks failed with `empty_code`:

- `BigCodeBench/13`
- `BigCodeBench/15`
- `BigCodeBench/31`
- `BigCodeBench/36`
- `BigCodeBench/37`
- `BigCodeBench/39`

This is a real protocol issue, not a benchmark issue. The live role-free JSON
schema asks the synthesizer to put complete code in `final_answer`, but some
responses either omitted code or placed unusable non-code content there. The
next runner version should use a stricter synthesis prompt and a fallback code
extraction path over the full raw response.

## Social Memory Behavior

The run did not merely sample random teams. It learned and reused coalitions:

- `team:agent-00+agent-04+agent-06`: 21 uses, 11 successes, 10 failures
- `team:agent-02+agent-03+agent-04`: 6 uses, 3 successes, 3 failures
- `team:agent-00+agent-02+agent-04`: 4 uses, 2 successes, 2 failures

The most active learned agent was `agent-04`:

- 37 attempts
- 18 successes, 19 failures
- 13 rescue attributions
- emergent label: `repair generalist`

This is promising because an emergent social identity appeared without assigning
fixed roles. However, the graph also learned many negative directed edges:

- 29 negative edges
- only 1 positive edge
- mean regression rate: 0.466

This suggests the current contribution attribution is too harsh or too coarse:
many participants in failed episodes are treated as regressors, so the influence
graph becomes mostly negative.

## Interpretation

This run is useful, but not yet a positive paper result.

The good news:

- A fully role-free live multi-agent BigCodeBench pipeline now runs end to end.
- It completes 50 real tasks with GPT-5 and official BigCodeBench evaluation.
- It produces inspectable social artifacts: agent profiles, edge memory,
  coalition memory, traces, samples, SVG dashboard, and summary files.
- It forms emergent identities and repeated coalitions.

The uncomfortable but valuable news:

- Performance declined in the second half of the run.
- The team selector over-exploited familiar coalitions.
- Negative edge memory dominated the graph.
- The synthesis protocol sometimes failed to emit code.

The best research reading is:

> Social memory is powerful enough to shape team topology, but the first live
> version lacks governance. It remembers collaboration structure, yet it does
> not yet know when to distrust a familiar coalition or force exploration.

## Next Fixes

1. Add an anti-collapse rule to `TeamAssembler`: penalize coalitions whose recent
   window is below their long-run Q, and require at least one exploratory agent
   when negative edges dominate.
2. Split contribution attribution into proposal, critique, and synthesis credit
   instead of assigning broad failure credit to all selected agents.
3. Harden synthesis output: require `final_answer` to be a fenced Python block,
   and fallback to raw-response code extraction if JSON content is malformed.
4. Re-run the same 50 tasks with the improved governance policy, then compare:
   pass@1, late pass rate, negative-edge ratio, coalition concentration, and
   empty-code count.

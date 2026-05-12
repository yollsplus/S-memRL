# Role-Free Emergent Social Memory: Preliminary Arena Result

This branch adds a new research path where agents are not initialized as
Planner/Coder/Reviewer. They begin as a role-free population, and social memory
learns:

- which agents are competent under which task signatures
- which directed agent-agent influence edges are helpful or harmful
- which small coalitions recur successfully
- when adding more agents hurts because of cost and interference

## Run

```powershell
python -m s_memrl.experiments.emergent_social_memory.run `
  --output results/emergent_social_memory_research_demo_v2 `
  --episodes 360 `
  --agent-count 12 `
  --min-team-size 2 `
  --max-team-size 5 `
  --seed 23
```

Artifacts:

- `results/emergent_social_memory_research_demo_v2/summary.md`
- `results/emergent_social_memory_research_demo_v2/dashboard.svg`
- `results/emergent_social_memory_research_demo_v2/metrics.csv`
- `results/emergent_social_memory_research_demo_v2/*/agent_profiles.csv`
- `results/emergent_social_memory_research_demo_v2/*/edge_memory.csv`
- `results/emergent_social_memory_research_demo_v2/*/coalition_memory.csv`

## Main Result

| Variant | Episodes | Pass Rate | Early | Late | Utility | Team Size | Cost | Rescue Episodes | Regression Episodes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| fixed_three_proxy | 360 | 0.364 | 0.322 | 0.406 | -0.010 | 3.00 | 2.98 | 6 | 36 |
| random_team | 360 | 0.361 | 0.356 | 0.367 | -0.041 | 3.51 | 3.88 | 6 | 54 |
| self_rated_team | 360 | 0.483 | 0.411 | 0.556 | 0.142 | 4.00 | 4.46 | 10 | 23 |
| social_memory | 360 | 0.519 | 0.456 | 0.583 | 0.188 | 4.00 | 4.71 | 17 | 23 |
| static_all | 360 | 0.047 | 0.061 | 0.033 | -0.923 | 12.00 | 13.30 | 0 | 277 |

## Why This Is Interesting

The signal is not merely that `social_memory` has the highest average pass rate.
The more useful story is structural:

- `social_memory` improves from `0.456` early pass rate to `0.583` late pass rate.
- It produces more rescue episodes than self-rated individual selection
  (`17` vs `10`) without increasing regression episodes.
- `static_all` is dramatically worse, which supports the claim that collaboration
  topology matters; more agents are not automatically better.
- The learned graph has fewer coalitions than random selection (`47` vs `292`),
  meaning the system is concentrating around reusable team structures rather
  than sampling arbitrary groups.
- The strongest learned edges are repeated directed influences, for example
  `agent-09 -> agent-06`, `agent-09 -> agent-08`, and `agent-02 -> agent-06`.

## Current Interpretation

This is not yet a real BigCodeBench/LLM result. It is a controlled research
arena that makes the intended mechanism observable:

> social memory should learn who should collaborate with whom, not just which
> textual memory should be pasted into a fixed prompt.

That makes it a useful next foundation because it gives us quantitative
artifacts to inspect before spending API budget on live role-free agents.

## Next High-Risk, High-Upside Step

Replace the hidden arena proposal/critique simulator with actual LLM calls while
keeping the same `EpisodeTrace` contract:

1. Use a role-free pool of 6-10 identical base-prompt agents.
2. Ask each selected agent to self-propose a contribution, critique peers, or
   abstain.
3. Let the social memory graph pick the next team instead of a fixed workflow.
4. Run on BigCodeBench or a collaborative coding subset.
5. Compare against fixed Planner/Coder/Reviewer under a matched LLM-call budget.

The key paper figure would then be a real learned influence graph, not only a
pass-rate table.


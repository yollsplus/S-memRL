# S-MemRL vNext: Emergent Social Memory Without Predefined Roles

This branch treats social memory as a learned collaboration structure rather
than as extra text retrieved into a fixed Planner/Coder/Reviewer workflow.

## Core Hypothesis

The useful unit of memory in multi-agent systems is not only "what worked on a
past task", but also "who tends to help whom, under which task conditions, and
through what kind of intervention".

Fixed-role S-MemRL can show whether role-scoped memories influence a pipeline.
It cannot fully test whether memory itself can create specialization. The next
research question is therefore:

> Can a pool of initially role-free agents develop reusable social structure
> purely from private histories, peer influence, and task-conditioned team
> selection?

## Design Shift

The previous system initializes the social graph by prompt design:

```text
Planner -> Coder -> Reviewer -> Coder Repair
```

The new system initializes only a population:

```text
Agent-00, Agent-01, ..., Agent-N
```

Every agent has the same base action space:

- propose a solution
- critique another proposal
- repair or synthesize a final answer
- abstain if its remembered competence is low
- recommend another agent if memory says that pair works well

Roles are not prompt labels. They are post-hoc clusters inferred from behavior
and memory:

- "API mechanic"
- "edge-case skeptic"
- "spec guardian"
- "overconfident refactorer"
- "rescue specialist"
- "low-cost generalist"

## Memory Objects

The branch uses four kinds of memory.

| Memory object | Meaning | Example |
| --- | --- | --- |
| Agent memory | Task-conditioned competence and habits of one agent | `Agent-03 is strong on parsing and weak on numeric edge cases.` |
| Edge memory | Directed collaboration effect from one agent to another | `Agent-02 critiques often improve Agent-05 final answers on filesystem tasks.` |
| Coalition memory | A reusable small-team pattern | `Agent-01 + Agent-04 + Agent-07 works well on API-heavy tasks.` |
| Governance memory | Rules about when collaboration hurts | `Do not add a style-only reviewer on strict signature tasks.` |

This turns "social memory" into a transactive memory system: the team learns
who knows what, who corrects whom, and when extra discussion is worth the cost.

## Experimental Story

The first non-toy story should not ask whether memory beats no memory on a tiny
BigCodeBench subset. It should ask whether social memory changes the topology
of collaboration in a measurable way.

Recommended figures:

1. **Accuracy/utility over episodes**: dynamic social memory vs random team,
   self-rated team, static all-agent team, and fixed 3-role team.
2. **Team cost frontier**: pass rate or utility vs number of LLM calls.
3. **Influence graph**: directed edge weights showing who improves whom.
4. **Emergent role map**: agent clusters inferred from behavior, not assigned
   by prompt.
5. **Rescue/regression matrix**: which agents turn failing drafts into passing
   outcomes and which agents introduce harmful changes.
6. **Memory lifecycle**: promotion, decay, quarantine, and reuse counts for
   social memories.

## Why This Can Become a Paper Story

The negative result from fixed-role BigCodeBench is not fatal. It suggests that
fixed workflow memory is too weak or too narrow: memory affected behavior but
not reliably enough to improve final accuracy. That is useful because it pushes
the project toward a sharper claim:

> Social memory is valuable when it controls team formation and interaction
> topology, not merely when it is pasted into a fixed prompt chain.

This branch therefore prioritizes topology, attribution, and emergent
specialization.

## Implementation Target

The implementation in this branch is a research scaffold, not a polished
product. It should produce rich artifacts quickly:

- episode-level JSONL traces
- agent profile tables
- edge influence tables
- coalition reuse tables
- SVG graphs and heatmaps
- a Markdown report suitable for group meeting discussion

The code deliberately keeps the arena pluggable. BigCodeBench, OS tasks,
collaborative synthetic tasks, or live LLM agent runs can all feed the same
social-memory graph as long as they emit:

- task descriptor
- participating agents
- proposals/critiques/final answer
- outcome
- pairwise contribution signals

## Live Protocol

The branch also defines a live LLM protocol in
`s_memrl.emergent.live_protocol.RoleFreeLiveOrchestrator`.

The live protocol keeps the same population-level idea:

1. `TeamAssembler` selects agents from the social-memory graph.
2. Every selected agent receives the same role-free system prompt.
3. Each agent may propose, abstain, or recommend another teammate.
4. Agents then critique peer proposals.
5. A synthesizer is chosen by confidence plus remembered reliability.
6. A verifier, when available, converts the final answer into pass/fail.
7. The result updates `AgentProfile`, `EdgeMemory`, and `CoalitionMemory`.

This is the bridge from the controlled arena to real BigCodeBench or OS-style
experiments. The crucial constraint is that the prompt never assigns fixed
roles; agents only see learned social identity summaries.

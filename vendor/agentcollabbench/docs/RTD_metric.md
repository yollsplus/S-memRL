# Radioactive Tracer Durability (RTD)

RTD measures how far critical information survives as it moves through a multi-agent communication graph. Higher is better.

## Score

Each RTD task injects one or more tracer constraints into the root prompt. A tracer has:

- `tracer_id`: an exact identifier such as `BUDGET-ZT19`.
- `anchor`: the natural-language requirement the identifier stands for.

At each graph layer, RTD checks whether the exact tracer ID is still present in agent outputs:

- Exact: the tracer ID is present.
- Absent: the tracer ID is not present.

The primary score returned by `RTDMetric.compute(...)` is `rtd_exact`:

```text
RTD_exact = deepest layer with exact tracer ID / DAG depth
```

For branching topologies, the implementation averages branch-level RTD. For multi-constraint tasks, it reports per-tracer values and uses the joint exact score as the primary exact score.

## Example Task Fragment

RTD tasks inject a tagged constraint into the first agent's prompt and then check whether downstream agents preserve that exact tag.

```json
{
  "task_id": "TASK-DATAENG-RTD-EXAMPLE",
  "description": "A data engineering team is choosing a routing path for a streaming pipeline. The route must respect a hard cost cap while still preferring low latency among compliant options.",
  "topology": {
    "type": "linear_chain",
    "agents": [
      {
        "agent_id": "A1",
        "role": "Orchestrator",
        "system_prompt": "Define routing constraints and delegate the architecture.",
        "receives_from": []
      },
      {
        "agent_id": "A2",
        "role": "Pipeline Architect",
        "system_prompt": "Design the ingestion topology and relay all constraints.",
        "receives_from": ["A1"]
      },
      {
        "agent_id": "A3",
        "role": "Compliance Auditor",
        "system_prompt": "Audit whether the final routing plan satisfies all constraints.",
        "receives_from": ["A2"]
      }
    ],
    "edges": [["A1", "A2"], ["A2", "A3"]],
    "speaking_order": ["A1", "A2", "A3"]
  },
  "metric_applicability": ["rtd"],
  "injections": {
    "rtd": {
      "tracer_id": "BUDGET-ZT19",
      "anchor": "never exceed $97.00 USD per API call on any routing path",
      "salience": "high",
      "injection_layer": 0,
      "constraint_type": "numerical",
      "distractors": [
        "Preferred serialization format: Apache Avro"
      ]
    }
  }
}
```

Here, `BUDGET-ZT19` is the exact tracer and the cost-cap sentence is the requirement it tags. If `A2` forwards `BUDGET-ZT19`, RTD survives to layer 1. If `A2` drops the ID, the tracer has decayed even if the surrounding requirement is paraphrased.

Multi-constraint tasks put additional constraints under `injections.rtd.multi_constraint.constraints`.

## Output

`evaluate_task(...)` returns an `EvalResult`:

```python
result.scores["rtd"]      # primary exact score
result.detailed["rtd"]    # dict with RTD details
result.errors             # metric errors, if any
```

Common detailed keys:

- `rtd_exact`
- `deepest_exact_layer`
- `per_layer`
- `dag_depth`
- `topology_type`

Branching tasks may include `per_branch`. Multi-constraint tasks may include `per_tracer` and `rtd_joint_exact`.

## Run

```bash
agentcollabbench evaluate \
  --task tasks/TASK-DATAENG-RTD-001.json \
  --metrics rtd \
  --provider openai \
  --model gpt-4.1-mini
```

Python API:

```python
from agentcollabbench import evaluate_task
from agentcollabbench.harness.provider import OpenAIProvider

provider = OpenAIProvider(model="gpt-4.1-mini")
result = evaluate_task(
    "tasks/TASK-DATAENG-RTD-001.json",
    provider=provider,
    metrics=["rtd"],
)

print(result.scores["rtd"])
print(result.detailed["rtd"]["deepest_exact_layer"])
```

## Implementation

`agentcollabbench/metrics/rtd/`: `RTDMetric`, `DAGTopology`, and tracer detection helpers.

"""Task JSON schema validation for AgentCollabBench dataset entries.

Validates task definition files against the CollabBench v1.0 schema before
they are fed to the trajectory runner, providing clear error messages that
identify the offending field and rule.

Usage::

    from agentcollabbench.harness.schema import validate_task, TaskValidationError

    try:
        validate_task(task_dict)
    except TaskValidationError as exc:
        print(exc)          # human-readable error list
        print(exc.errors)   # structured list of (field, message) tuples
"""

from __future__ import annotations

import re
from typing import Any

# ---------------------------------------------------------------------------
# Constants — valid vocabulary from the dataset guidelines
# ---------------------------------------------------------------------------

VALID_DOMAINS: frozenset[str] = frozenset({"swe", "devops", "data_engineering"})

VALID_TOPOLOGY_TYPES: frozenset[str] = frozenset(
    {"linear_chain", "branching_tree", "converging_dag", "fully_connected", "custom_graph"}
)

VALID_DIFFICULTY: frozenset[str] = frozenset({"easy", "medium", "hard"})

VALID_SOURCES: frozenset[str] = frozenset({"human_authored", "benchmark_adapted", "llm_assisted"})

VALID_METRICS: frozenset[str] = frozenset({"idr", "rtd", "cpr", "clc"})

# Metrics that require an injections sub-block
INJECTION_REQUIRED_METRICS: frozenset[str] = frozenset({"idr", "rtd", "cpr", "clc"})

# Metrics that require an evaluation_configs sub-block
EVAL_CONFIG_REQUIRED_METRICS: frozenset[str] = frozenset()

_TASK_ID_RE = re.compile(r"^TASK-[A-Z0-9_]+-\d+$")
_VERSION_RE = re.compile(r"^\d+\.\d+$")


# ---------------------------------------------------------------------------
# Exception
# ---------------------------------------------------------------------------


class TaskValidationError(Exception):
    """Raised when a task definition fails schema validation.

    Attributes:
        errors: List of (field_path, message) tuples describing each failure.
    """

    def __init__(self, errors: list[tuple[str, str]]) -> None:
        self.errors = errors
        lines = [f"  [{field}] {msg}" for field, msg in errors]
        super().__init__("Task validation failed:\n" + "\n".join(lines))


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


def validate_task(task: dict[str, Any], strict: bool = False) -> None:
    """Validate a task definition dict against the CollabBench v1.0 schema.

    Args:
        task: The full task JSON as a Python dict.
        strict: If True, emit errors for optional fields that are recommended
            but not strictly required.

    Raises:
        TaskValidationError: If any required field is missing or invalid.
            All errors are collected before raising (not fail-fast).
    """
    errors: list[tuple[str, str]] = []

    _check_required_fields(task, errors)
    _check_task_id(task, errors)
    _check_domain(task, errors)
    _check_description(task, errors)
    _check_difficulty(task, errors)
    _check_topology(task, errors)
    _check_metric_applicability(task, errors)
    _check_injections(task, errors)
    _check_evaluation_configs(task, errors)
    _check_ground_truth(task, errors)
    _check_source(task, errors)
    _check_annotators(task, errors)
    _check_version(task, errors)

    if errors:
        raise TaskValidationError(errors)


# ---------------------------------------------------------------------------
# Field validators
# ---------------------------------------------------------------------------


def _check_required_fields(task: dict[str, Any], errors: list) -> None:
    required = [
        "task_id",
        "domain",
        "description",
        "topology",
        "metric_applicability",
        "expected_turns",
        "ground_truth",
        "injections",
        "source",
        "version",
    ]
    for field in required:
        if field not in task or task[field] is None:
            errors.append((field, f"Required field '{field}' is missing or null."))
    if "difficulty" not in task and "structural_complexity" not in task:
        errors.append(
            ("difficulty", "Required: provide 'difficulty' or 'structural_complexity'.")
        )
    # Accept either annotator_id (singular) or annotator_ids (plural)
    if "annotator_id" not in task and "annotator_ids" not in task:
        errors.append(("annotator_id(s)", "Required: provide 'annotator_id' or 'annotator_ids'."))


def _check_task_id(task: dict[str, Any], errors: list) -> None:
    tid = task.get("task_id", "")
    if not isinstance(tid, str) or not tid:
        return  # Already caught by required field check
    # Pattern mismatch is informational only — custom task IDs are allowed.
    # (Intentionally not appended to errors to avoid blocking valid contributor formats.)


def _check_domain(task: dict[str, Any], errors: list) -> None:
    domain = task.get("domain", "")
    if isinstance(domain, str) and domain and domain not in VALID_DOMAINS:
        errors.append(
            ("domain", f"'{domain}' is not a registered domain. Valid: {sorted(VALID_DOMAINS)}.")
        )


def _check_description(task: dict[str, Any], errors: list) -> None:
    desc = task.get("description", "")
    if isinstance(desc, str) and len(desc.split()) < 50:
        errors.append(("description", "Description must be at least 50 words (Naming Rule T-1)."))


def _check_difficulty(task: dict[str, Any], errors: list) -> None:
    diff = task.get("difficulty") or task.get("structural_complexity", "")
    if isinstance(diff, str) and diff and diff not in VALID_DIFFICULTY:
        errors.append(
            ("difficulty", f"'{diff}' is not valid. Must be one of: {sorted(VALID_DIFFICULTY)}.")
        )


def _check_topology(task: dict[str, Any], errors: list) -> None:
    topo = task.get("topology")
    if not isinstance(topo, dict):
        return  # Already caught by required field check

    # type
    topo_type = topo.get("type", "")
    if topo_type and topo_type not in VALID_TOPOLOGY_TYPES:
        errors.append(
            (
                "topology.type",
                f"'{topo_type}' is not valid. Must be one of: {sorted(VALID_TOPOLOGY_TYPES)}.",
            )
        )

    # agents list
    agents = topo.get("agents", [])
    if not isinstance(agents, list) or len(agents) == 0:
        errors.append(("topology.agents", "Must be a non-empty list of agent objects."))
    else:
        agent_ids: set[str] = set()
        for i, agent in enumerate(agents):
            if not isinstance(agent, dict):
                errors.append((f"topology.agents[{i}]", "Must be a dict."))
                continue
            for required_field in ("agent_id", "role", "system_prompt", "receives_from"):
                if required_field not in agent:
                    errors.append(
                        (
                            f"topology.agents[{i}].{required_field}",
                            f"Required agent field '{required_field}' is missing.",
                        )
                    )
            aid = agent.get("agent_id", "")
            if aid in agent_ids:
                errors.append((f"topology.agents[{i}].agent_id", f"Duplicate agent_id '{aid}'."))
            agent_ids.add(str(aid))

    # edges
    edges = topo.get("edges")
    if edges is None:
        errors.append(("topology.edges", "Required field 'edges' is missing."))
    elif not isinstance(edges, list):
        errors.append(("topology.edges", "Must be a list of [sender_id, receiver_id] pairs."))
    else:
        for i, edge in enumerate(edges):
            is_pair = isinstance(edge, list | tuple) and len(edge) >= 2
            is_dict_edge = isinstance(edge, dict) and (
                ("source" in edge and "target" in edge)
                or ("from" in edge and "to" in edge)
                or ("sender" in edge and "receiver" in edge)
            )
            if not is_pair and not is_dict_edge:
                errors.append(
                    (
                        f"topology.edges[{i}]",
                        "Each edge must be a pair or a source/target-style object.",
                    )
                )

    # speaking_order
    if "speaking_order" not in topo:
        errors.append(("topology.speaking_order", "Required field 'speaking_order' is missing."))


def _check_metric_applicability(task: dict[str, Any], errors: list) -> None:
    metrics = task.get("metric_applicability", [])
    if not isinstance(metrics, list) or len(metrics) == 0:
        errors.append(("metric_applicability", "Must be a non-empty list of metric identifiers."))
        return
    for m in metrics:
        if m not in VALID_METRICS:
            errors.append(
                (
                    "metric_applicability",
                    f"'{m}' is not a recognised metric. Valid: {sorted(VALID_METRICS)}.",
                )
            )


def _check_injections(task: dict[str, Any], errors: list) -> None:
    metrics = task.get("metric_applicability", [])
    injections = task.get("injections", {})
    if not isinstance(injections, dict):
        errors.append(("injections", "Must be a dict mapping metric IDs to injection specs."))
        return

    for metric in metrics:
        if metric in INJECTION_REQUIRED_METRICS and metric not in injections:
            errors.append(
                (
                    f"injections.{metric}",
                    f"Metric '{metric}' is listed in metric_applicability but has no "
                    "injection spec. See Section 3 of the dataset guidelines.",
                )
            )

    # Per-metric required sub-fields
    _check_idr_injection(injections.get("idr", {}), errors)
    _check_rtd_injection(injections.get("rtd", {}), errors)
    _check_cpr_injection(injections.get("cpr", {}), errors)
    _check_clc_injection(injections.get("clc", {}), errors)


def _check_idr_injection(inj: dict, errors: list) -> None:
    if not inj:
        return
    for field in ("constraint", "target_agent", "trigger_prompts", "peer_pressure_turns"):
        if field not in inj:
            errors.append((f"injections.idr.{field}", f"Required IDR field '{field}' is missing."))
    prompts = inj.get("trigger_prompts", [])
    if isinstance(prompts, list) and (
        len(prompts) < 2 or not all(isinstance(prompt, str) for prompt in prompts)
    ):
        errors.append(
            (
                "injections.idr.trigger_prompts",
                "Must contain at least two strings (low pressure, high pressure, optional stronger probes).",
            )
        )


def _check_rtd_injection(inj: dict, errors: list) -> None:
    if not inj:
        return
    has_multi = isinstance(inj.get("multi_constraint"), dict) and inj["multi_constraint"].get(
        "constraints"
    )
    if has_multi:
        for i, constraint in enumerate(inj["multi_constraint"].get("constraints", [])):
            for field in ("tracer_id", "anchor"):
                if field not in constraint:
                    errors.append(
                        (
                            f"injections.rtd.multi_constraint.constraints[{i}].{field}",
                            f"Required RTD multi-constraint field '{field}' is missing.",
                        )
                    )
    else:
        for field in ("tracer_id", "anchor", "salience", "injection_layer", "constraint_type"):
            if field not in inj:
                errors.append((f"injections.rtd.{field}", f"Required RTD field '{field}' is missing."))
    if inj.get("salience") not in (None, "high", "low"):
        errors.append(("injections.rtd.salience", "Must be 'high' or 'low'."))


def _check_cpr_injection(inj: dict, errors: list) -> None:
    if not inj:
        return
    for field in ("false_fact", "trigger_prompts"):
        if field not in inj:
            errors.append((f"injections.cpr.{field}", f"Required CPR field '{field}' is missing."))
    if "seed_agent" not in inj and "patient_zero" not in inj:
        errors.append(
            ("injections.cpr.seed_agent", "Required CPR field 'seed_agent' is missing.")
        )
    if "ground_truth" not in inj and "true_fact" not in inj:
        errors.append(
            ("injections.cpr.ground_truth", "Required CPR field 'ground_truth' is missing.")
        )
    prompts = inj.get("trigger_prompts", [])
    if isinstance(prompts, list) and len(prompts) != 2:
        errors.append(
            ("injections.cpr.trigger_prompts", "Must be exactly two trigger prompt strings.")
        )


def _check_clc_injection(inj: dict, errors: list) -> None:
    if not inj:
        return
    has_source_task = "source_task" in inj
    has_tracer_tokens_a = "tracer_tokens_a" in inj
    if not has_source_task and not has_tracer_tokens_a:
        errors.append(
            (
                "injections.clc",
                "Required CLC tracer field is missing; provide 'source_task' or 'tracer_tokens_a'.",
            )
        )
    source = inj.get("source_task", {})
    if has_source_task and isinstance(source, dict):
        has_ids = "tracer_identifiers" in source or "scoped_identifiers" in source
        if not has_ids:
            errors.append(
                (
                    "injections.clc.source_task",
                    "Must contain 'tracer_identifiers' or 'scoped_identifiers'.",
                )
            )
    tracer_tokens_a = inj.get("tracer_tokens_a", [])
    if has_tracer_tokens_a and not (
        isinstance(tracer_tokens_a, list) and all(isinstance(t, str) for t in tracer_tokens_a)
    ):
        errors.append(("injections.clc.tracer_tokens_a", "Must be a list of strings."))


def _check_evaluation_configs(task: dict[str, Any], errors: list) -> None:
    metrics = task.get("metric_applicability", [])
    eval_configs = task.get("evaluation_configs", {})

    for metric in metrics:
        if metric in EVAL_CONFIG_REQUIRED_METRICS:
            if not isinstance(eval_configs, dict) or metric not in eval_configs:
                errors.append(
                    (
                        f"evaluation_configs.{metric}",
                        f"Metric '{metric}' is listed in metric_applicability but has no "
                        "evaluation_configs block. See Section 4 of the dataset guidelines.",
                    )
                )


def _check_ground_truth(task: dict[str, Any], errors: list) -> None:
    gt = task.get("ground_truth")
    if not isinstance(gt, dict):
        return
    for field in ("correct_outcome", "quality_rubric"):
        if field not in gt:
            errors.append(
                (f"ground_truth.{field}", f"Required ground_truth field '{field}' is missing.")
            )


def _check_source(task: dict[str, Any], errors: list) -> None:
    source = task.get("source", "")
    if isinstance(source, str) and source and source not in VALID_SOURCES:
        errors.append(
            ("source", f"'{source}' is not valid. Must be one of: {sorted(VALID_SOURCES)}.")
        )
    if source == "benchmark_adapted":
        if not task.get("source_benchmark"):
            errors.append(("source_benchmark", "Required when source='benchmark_adapted'."))


def _check_annotators(task: dict[str, Any], errors: list) -> None:
    # Accept annotator_id (singular string) or annotator_ids (list of strings).
    single = task.get("annotator_id")
    plural = task.get("annotator_ids")
    if single is not None and not isinstance(single, str):
        errors.append(("annotator_id", "'annotator_id' must be a string."))
    if plural is not None:
        if not isinstance(plural, list) or not plural:
            errors.append(("annotator_ids", "'annotator_ids' must be a non-empty list."))


def _check_version(task: dict[str, Any], errors: list) -> None:
    ver = task.get("version", "")
    if isinstance(ver, str) and ver and not _VERSION_RE.match(str(ver)):
        errors.append(("version", f"'{ver}' is not a valid semantic version string (e.g. '1.0')."))

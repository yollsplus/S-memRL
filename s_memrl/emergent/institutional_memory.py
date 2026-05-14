from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable
import json
import re

from .schema import TaskDescriptor, coalition_id


@dataclass
class FailureIncident:
    """A remembered collaboration failure, not just a task failure."""

    task_id: str
    task_signature: str
    failure_type: str
    verifier_note: str
    failed_team: tuple[str, ...]
    failed_final_agent: str
    phase: str = "one_shot"
    repaired_by: str | None = None
    repair_team: tuple[str, ...] = field(default_factory=tuple)
    repair_protocol: str = ""
    repaired: bool = False

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["failed_team"] = list(self.failed_team)
        data["repair_team"] = list(self.repair_team)
        return data


@dataclass
class ProtocolMemory:
    """Procedural social memory for how the team should respond to a failure."""

    failure_type: str
    task_signature: str
    successful_repairs: int = 0
    failed_repairs: int = 0
    successful_rescuers: Counter[str] = field(default_factory=Counter)
    successful_teams: Counter[str] = field(default_factory=Counter)
    failed_rescuers: Counter[str] = field(default_factory=Counter)
    failed_teams: Counter[str] = field(default_factory=Counter)
    repair_notes: list[str] = field(default_factory=list)

    @property
    def success_rate(self) -> float:
        total = self.successful_repairs + self.failed_repairs
        return self.successful_repairs / total if total else 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "failure_type": self.failure_type,
            "task_signature": self.task_signature,
            "successful_repairs": self.successful_repairs,
            "failed_repairs": self.failed_repairs,
            "success_rate": self.success_rate,
            "successful_rescuers": dict(self.successful_rescuers),
            "successful_teams": dict(self.successful_teams),
            "failed_rescuers": dict(self.failed_rescuers),
            "failed_teams": dict(self.failed_teams),
            "repair_notes": self.repair_notes[-8:],
        }


@dataclass
class TransactiveAgentMemory:
    """Memory of what an initially role-free agent is trusted to do socially."""

    agent_id: str
    rescue_successes: Counter[str] = field(default_factory=Counter)
    rescue_failures: Counter[str] = field(default_factory=Counter)
    failed_authority: Counter[str] = field(default_factory=Counter)

    def authority_score(self, failure_type: str) -> float:
        success = self.rescue_successes[failure_type]
        failure = self.rescue_failures[failure_type] + self.failed_authority[failure_type]
        return (success + 1.0) / (success + failure + 2.0)

    def to_dict(self) -> dict[str, Any]:
        failure_types = set(self.rescue_successes) | set(self.rescue_failures) | set(self.failed_authority)
        return {
            "agent_id": self.agent_id,
            "rescue_successes": dict(self.rescue_successes),
            "rescue_failures": dict(self.rescue_failures),
            "failed_authority": dict(self.failed_authority),
            "authority_scores": {
                failure_type: self.authority_score(failure_type) for failure_type in sorted(failure_types)
            },
        }


@dataclass(frozen=True)
class InstitutionalAdvice:
    failure_type: str
    avoid_final_agents: set[str]
    avoid_agent_sets: list[set[str]]
    preferred_final_agents: list[str]
    protocol_guidance: list[str]
    rationale: list[str]

    def to_dict(self) -> dict[str, Any]:
        return {
            "failure_type": self.failure_type,
            "avoid_final_agents": sorted(self.avoid_final_agents),
            "avoid_agent_sets": [sorted(agent_set) for agent_set in self.avoid_agent_sets],
            "preferred_final_agents": self.preferred_final_agents,
            "protocol_guidance": self.protocol_guidance,
            "rationale": self.rationale,
        }


class InstitutionalMemory:
    """Social memory as team infrastructure.

    This layer remembers incidents, repair protocols, and authority transfer.
    It is intentionally separate from semantic/task memories: its purpose is to
    answer "how should the team organize after this failure?" rather than
    "what is the solution to this task?".
    """

    def __init__(self) -> None:
        self.incidents: list[FailureIncident] = []
        self.protocols: dict[tuple[str, str], ProtocolMemory] = {}
        self.transactive: dict[str, TransactiveAgentMemory] = {}

    def record_one_shot_failure(
        self,
        *,
        task: TaskDescriptor,
        verifier_note: str,
        failed_team: Iterable[str],
        failed_final_agent: str,
        phase: str = "one_shot",
    ) -> FailureIncident:
        failure_type = categorize_failure(verifier_note)
        incident = FailureIncident(
            task_id=task.task_id,
            task_signature=task.signature(),
            failure_type=failure_type,
            verifier_note=_shorten(verifier_note, 1000),
            failed_team=tuple(sorted(failed_team)),
            failed_final_agent=failed_final_agent,
            phase=phase,
        )
        self.incidents.append(incident)
        if failed_final_agent:
            self._agent(failed_final_agent).failed_authority[failure_type] += 1
        protocol = self._protocol(failure_type, task.signature())
        if incident.failed_team:
            protocol.failed_teams[coalition_id(incident.failed_team)] += 1
        if failed_final_agent:
            protocol.failed_rescuers[failed_final_agent] += 1
        return incident

    def record_repair_attempt(
        self,
        *,
        task: TaskDescriptor,
        previous_verifier_note: str,
        repair_verifier_note: str,
        repair_team: Iterable[str],
        final_agent: str,
        passed: bool,
        repair_notes: str = "",
    ) -> None:
        failure_type = categorize_failure(previous_verifier_note)
        team = tuple(sorted(repair_team))
        protocol = self._protocol(failure_type, task.signature())
        agent_memory = self._agent(final_agent)
        if passed:
            protocol.successful_repairs += 1
            protocol.successful_rescuers[final_agent] += 1
            protocol.successful_teams[coalition_id(team)] += 1
            agent_memory.rescue_successes[failure_type] += 1
            note = _shorten(repair_notes or infer_protocol_note(repair_verifier_note), 500)
            if note:
                protocol.repair_notes.append(note)
            for incident in reversed(self.incidents):
                if incident.task_id == task.task_id and not incident.repaired:
                    incident.repaired = True
                    incident.repaired_by = final_agent
                    incident.repair_team = team
                    incident.repair_protocol = note
                    break
        else:
            protocol.failed_repairs += 1
            protocol.failed_rescuers[final_agent] += 1
            protocol.failed_teams[coalition_id(team)] += 1
            agent_memory.rescue_failures[failure_type] += 1
            if final_agent:
                agent_memory.failed_authority[categorize_failure(repair_verifier_note)] += 1

    def advice(
        self,
        *,
        task: TaskDescriptor,
        verifier_note: str,
        current_failed_team: Iterable[str] = (),
        current_failed_final_agent: str = "",
    ) -> InstitutionalAdvice:
        failure_type = categorize_failure(verifier_note)
        task_signature = task.signature()
        relevant_protocols = self._rank_protocols(failure_type, task_signature)
        avoid_final_agents: set[str] = set()
        avoid_agent_sets: list[set[str]] = []
        rationale: list[str] = []

        if current_failed_final_agent:
            avoid_final_agents.add(current_failed_final_agent)
            rationale.append(f"avoid current failed final agent {current_failed_final_agent}")
        current_team = set(current_failed_team)
        if current_team:
            avoid_agent_sets.append(current_team)
            rationale.append(f"avoid current failed coalition {coalition_id(tuple(sorted(current_team)))}")

        for incident in self.incidents:
            same_failure = incident.failure_type == failure_type
            same_signature = incident.task_signature == task_signature
            if same_failure or same_signature:
                if incident.failed_final_agent:
                    avoid_final_agents.add(incident.failed_final_agent)
                if incident.failed_team:
                    avoid_agent_sets.append(set(incident.failed_team))

        preferred_scores: Counter[str] = Counter()
        protocol_guidance: list[str] = []
        for protocol in relevant_protocols:
            weight = 2.0 if protocol.task_signature == task_signature else 1.0
            for agent_id, count in protocol.successful_rescuers.items():
                preferred_scores[agent_id] += weight * count
            for note in protocol.repair_notes[-3:]:
                if note and note not in protocol_guidance:
                    protocol_guidance.append(note)

        for agent_id, memory in self.transactive.items():
            score = memory.authority_score(failure_type)
            if memory.rescue_successes[failure_type] > 0 and score >= 0.5:
                preferred_scores[agent_id] += score

        preferred = [
            agent_id
            for agent_id, _ in preferred_scores.most_common()
            if agent_id not in avoid_final_agents
        ]
        if preferred:
            rationale.append("prefer agents with prior successful rescue authority")
        if protocol_guidance:
            rationale.append("reuse prior successful repair protocol guidance")

        return InstitutionalAdvice(
            failure_type=failure_type,
            avoid_final_agents=avoid_final_agents,
            avoid_agent_sets=_dedupe_agent_sets(avoid_agent_sets),
            preferred_final_agents=preferred,
            protocol_guidance=protocol_guidance[:5],
            rationale=rationale,
        )

    def export(self, output_dir: Path) -> None:
        output_dir.mkdir(parents=True, exist_ok=True)
        _write_json(output_dir / "incidents.json", [incident.to_dict() for incident in self.incidents])
        _write_json(
            output_dir / "protocols.json",
            [protocol.to_dict() for protocol in self.protocols.values()],
        )
        _write_json(
            output_dir / "transactive_agents.json",
            [memory.to_dict() for memory in self.transactive.values()],
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "incidents": [incident.to_dict() for incident in self.incidents],
            "protocols": [protocol.to_dict() for protocol in self.protocols.values()],
            "transactive_agents": [memory.to_dict() for memory in self.transactive.values()],
        }

    def _protocol(self, failure_type: str, task_signature: str) -> ProtocolMemory:
        key = (failure_type, task_signature)
        if key not in self.protocols:
            self.protocols[key] = ProtocolMemory(
                failure_type=failure_type,
                task_signature=task_signature,
            )
        return self.protocols[key]

    def _agent(self, agent_id: str) -> TransactiveAgentMemory:
        if agent_id not in self.transactive:
            self.transactive[agent_id] = TransactiveAgentMemory(agent_id=agent_id)
        return self.transactive[agent_id]

    def _rank_protocols(self, failure_type: str, task_signature: str) -> list[ProtocolMemory]:
        protocols = [
            protocol
            for protocol in self.protocols.values()
            if protocol.failure_type == failure_type or protocol.task_signature == task_signature
        ]
        return sorted(
            protocols,
            key=lambda protocol: (
                protocol.failure_type == failure_type,
                protocol.task_signature == task_signature,
                protocol.success_rate,
                protocol.successful_repairs,
            ),
            reverse=True,
        )


def categorize_failure(verifier_note: str) -> str:
    note = str(verifier_note or "").lower()
    if "empty_code" in note:
        return "empty_code"
    if "syntax_error" in note or "syntaxerror" in note:
        return "syntax_error"
    if "hard_timeout" in note or "timeout" in note:
        return "timeout"
    if "no module named" in note:
        return "missing_module"
    if "dtype" in note or "datetime64" in note:
        return "dtype_contract"
    if (
        "title" in note
        or "xlabel" in note
        or "ylabel" in note
        or "distribution" in note
        or "axes" in note
    ):
        return "plot_contract"
    if "tuples differ" in note or "shape" in note:
        return "shape_contract"
    if "not raised" in note or "valueerror" in note or "typeerror" in note:
        return "exception_contract"
    if "assertionerror" in note:
        return "assertion_mismatch"
    if "runtime_error" in note or "traceback" in note:
        return "runtime_error"
    return "wrong_answer"


def infer_protocol_note(verifier_note: str) -> str:
    failure_type = categorize_failure(verifier_note)
    defaults = {
        "shape_contract": "Repair the output shape first; preserve only columns or axes required by tests.",
        "plot_contract": "Match plotting titles, labels, axes shape, and returned objects exactly.",
        "dtype_contract": "Repair dtype conversions explicitly and validate datetime/numeric dtypes.",
        "exception_contract": "Repair exception behavior before optimizing normal-case output.",
        "timeout": "Replace unbounded or quadratic behavior with bounded logic before semantic tweaks.",
        "empty_code": "Return one complete fenced Python code block before semantic repair.",
        "syntax_error": "Fix parseable executable code before semantic repair.",
    }
    return defaults.get(failure_type, "Use verifier evidence to repair the narrowest failing contract.")


def _dedupe_agent_sets(agent_sets: list[set[str]]) -> list[set[str]]:
    seen: set[tuple[str, ...]] = set()
    result = []
    for agent_set in agent_sets:
        key = tuple(sorted(agent_set))
        if key and key not in seen:
            result.append(set(key))
            seen.add(key)
    return result


def _shorten(value: str, limit: int) -> str:
    value = str(value or "").replace("\r\n", "\n")
    return value if len(value) <= limit else value[: limit - 3] + "..."


def _write_json(path: Path, payload: object) -> None:
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True), encoding="utf-8")

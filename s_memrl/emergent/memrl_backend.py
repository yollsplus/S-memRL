from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable
import json
import os

from .schema import EpisodeTrace, TaskDescriptor


@dataclass(frozen=True)
class MemRLMemoryHit:
    memory_id: str
    content: str
    source: str
    owner_agent: str = ""
    similarity: float = 0.0
    q_value: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_prompt_dict(self) -> dict[str, Any]:
        return {
            "memory_id": self.memory_id,
            "source": self.source,
            "owner_agent": self.owner_agent,
            "similarity": round(float(self.similarity), 4),
            "q_value": round(float(self.q_value), 4),
            "content": self.content,
        }

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class MemRLBackendConfig:
    output_dir: Path
    model: str
    base_url: str
    api_key: str
    embedding_model: str = "text-embedding-3-large"
    retrieve_k: int = 5
    retrieve_threshold: float = 0.0
    build_strategy: str = "proceduralization"
    retrieve_strategy: str = "query"
    update_strategy: str = "adjustment"
    max_keywords: int = 8
    memory_confidence: float = 100.0
    add_similarity_threshold: float = 0.9
    alpha: float = 0.3
    epsilon: float = 0.1
    topk: int = 5
    weight_sim: float = 0.5
    weight_q: float = 0.5
    num_workers: int = 1


class MemRLRoleFreeMemoryBackend:
    """MemRL-backed private/social memory for role-free S-MemRL.

    This class deliberately does not reimplement memory learning. It adapts
    role-free multi-agent traces into MemRL's native API:

    - retrieve_query() for private and social retrieval
    - update_values()/update_value() for Q updates
    - add_memories() for proceduralized memory construction

    S-MemRL remains responsible for orchestration and relationship modeling.
    MemRL remains responsible for memory build/retrieve/update.
    """

    def __init__(
        self,
        *,
        agent_ids: Iterable[str],
        private_service_factory: Callable[[str], Any],
        social_service_factory: Callable[[], Any],
        retrieve_k: int = 5,
        retrieve_threshold: float = 0.0,
    ) -> None:
        self.agent_ids = tuple(agent_ids)
        self._private_service_factory = private_service_factory
        self._social_service_factory = social_service_factory
        self.retrieve_k = int(retrieve_k)
        self.retrieve_threshold = float(retrieve_threshold)
        self._private_services: dict[str, Any] = {}
        self._social_service: Any | None = None
        self.events: list[dict[str, Any]] = []

    @classmethod
    def from_env(
        cls,
        *,
        agent_ids: Iterable[str],
        output_dir: Path,
        model: str,
        base_url: str | None = None,
        api_key: str | None = None,
        embedding_model: str = "text-embedding-3-large",
        retrieve_k: int = 5,
        retrieve_threshold: float = 0.0,
    ) -> "MemRLRoleFreeMemoryBackend":
        key = api_key or os.getenv("OPENAI_API_KEY")
        if not key:
            raise ValueError("OPENAI_API_KEY is required for MemRL memory backend")
        cfg = MemRLBackendConfig(
            output_dir=output_dir,
            model=model,
            base_url=base_url or os.getenv("OPENAI_BASE_URL", "https://az.gptplus5.com/v1"),
            api_key=key,
            embedding_model=embedding_model,
            retrieve_k=retrieve_k,
            retrieve_threshold=retrieve_threshold,
        )
        factory = _MemRLServiceFactory(cfg)
        return cls(
            agent_ids=tuple(agent_ids),
            private_service_factory=factory.private_service,
            social_service_factory=factory.social_service,
            retrieve_k=retrieve_k,
            retrieve_threshold=retrieve_threshold,
        )

    def retrieve_for_agent(
        self,
        *,
        agent_id: str,
        task_prompt: str,
        task: TaskDescriptor,
        social_context: str = "",
    ) -> tuple[list[MemRLMemoryHit], list[MemRLMemoryHit]]:
        private_hits = self.retrieve_private(agent_id=agent_id, query=task_prompt)
        social_query = _social_query(task_prompt=task_prompt, task=task, social_context=social_context)
        social_hits = self.retrieve_social(query=social_query)
        self.events.append(
            {
                "type": "retrieve",
                "agent_id": agent_id,
                "task_id": task.task_id,
                "private_ids": [hit.memory_id for hit in private_hits],
                "social_ids": [hit.memory_id for hit in social_hits],
            }
        )
        return private_hits, social_hits

    def retrieve_private(self, *, agent_id: str, query: str) -> list[MemRLMemoryHit]:
        service = self._private_service(agent_id)
        return _retrieve_from_service(
            service,
            query=query,
            k=self.retrieve_k,
            threshold=self.retrieve_threshold,
            source="private_memrl",
            owner_agent=agent_id,
        )

    def retrieve_social(self, *, query: str) -> list[MemRLMemoryHit]:
        return _retrieve_from_service(
            self._social(),
            query=query,
            k=self.retrieve_k,
            threshold=self.retrieve_threshold,
            source="social_memrl",
            owner_agent="team",
        )

    def update_from_episode(
        self,
        *,
        trace: EpisodeTrace,
        task_prompt: str,
        verifier_note: str,
        proposal_turns: Iterable[Any],
        critique_turns: Iterable[Any],
        synthesis_turn: Any,
        private_retrieved_ids: dict[str, list[str]],
        social_retrieved_ids: dict[str, list[str]],
    ) -> dict[str, Any]:
        private_results: dict[str, Any] = {}
        for agent_id in trace.selected_agents:
            trajectory = _agent_trajectory(
                agent_id=agent_id,
                trace=trace,
                verifier_note=verifier_note,
                proposal_turns=proposal_turns,
                critique_turns=critique_turns,
                synthesis_turn=synthesis_turn,
            )
            retrieved_ids = private_retrieved_ids.get(agent_id, [])
            private_results[agent_id] = self.update_private(
                agent_id=agent_id,
                task_prompt=task_prompt,
                trajectory=trajectory,
                success=trace.passed,
                retrieved_ids=retrieved_ids,
                metadata={
                    "task_id": trace.task.task_id,
                    "source_benchmark": "bigcodebench_role_free_private",
                    "owner_agent": agent_id,
                    "coalition_id": trace.coalition_id,
                    "final_agent": trace.final_agent,
                    "success": bool(trace.passed),
                },
            )

        social_ids = sorted({mid for ids in social_retrieved_ids.values() for mid in ids})
        social_reward = _social_reward_from_trace(trace)
        social_result = self.update_social(
            task_prompt=_social_query(
                task_prompt=task_prompt,
                task=trace.task,
                social_context=f"team={'+'.join(trace.selected_agents)} final={trace.final_agent}",
            ),
            trajectory=_social_trajectory(
                trace=trace,
                verifier_note=verifier_note,
                proposal_turns=proposal_turns,
                critique_turns=critique_turns,
                synthesis_turn=synthesis_turn,
                social_reward=social_reward,
            ),
            social_reward=social_reward,
            retrieved_ids=social_ids,
            metadata={
                "task_id": trace.task.task_id,
                "source_benchmark": "bigcodebench_role_free_social",
                "coalition_id": trace.coalition_id,
                "final_agent": trace.final_agent,
                "success": bool(social_reward > 0),
                "task_success": bool(trace.passed),
                "social_reward": float(social_reward),
            },
        )
        event = {
            "type": "update",
            "task_id": trace.task.task_id,
            "passed": trace.passed,
            "private": private_results,
            "social": social_result,
        }
        self.events.append(event)
        return event

    def update_private(
        self,
        *,
        agent_id: str,
        task_prompt: str,
        trajectory: str,
        success: bool,
        retrieved_ids: list[str],
        metadata: dict[str, Any],
    ) -> dict[str, Any]:
        service = self._private_service(agent_id)
        q_updates = _update_bool_reward(service, success=success, retrieved_ids=retrieved_ids)
        add_result = _add_memory(
            service,
            task_description=task_prompt,
            trajectory=trajectory,
            success=success,
            retrieved_ids=retrieved_ids,
            metadata=metadata,
        )
        return {"q_updates": q_updates, "add_result": add_result}

    def update_social(
        self,
        *,
        task_prompt: str,
        trajectory: str,
        social_reward: float,
        retrieved_ids: list[str],
        metadata: dict[str, Any],
    ) -> dict[str, Any]:
        service = self._social()
        q_updates = _update_float_reward(service, reward=social_reward, retrieved_ids=retrieved_ids)
        add_result = _add_memory(
            service,
            task_description=task_prompt,
            trajectory=trajectory,
            success=social_reward > 0,
            retrieved_ids=retrieved_ids,
            metadata=metadata,
        )
        return {"q_updates": q_updates, "add_result": add_result, "social_reward": social_reward}

    def export_snapshots(self, output_dir: Path) -> None:
        output_dir.mkdir(parents=True, exist_ok=True)
        _write_json(output_dir / "memrl_backend_events.json", self.events)
        for agent_id, service in self._private_services.items():
            _snapshot_service(service, output_dir / "private" / agent_id)
        if self._social_service is not None:
            _snapshot_service(self._social_service, output_dir / "social")

    def persist_resume_checkpoints(self) -> None:
        """Persist service-local MemRL checkpoints for crash-safe resume."""

        for service in self._private_services.values():
            _save_resume_checkpoint(service)
        if self._social_service is not None:
            _save_resume_checkpoint(self._social_service)

    def summary(self) -> dict[str, Any]:
        return {
            "backend": "memrl",
            "private_services_initialized": sorted(self._private_services),
            "social_service_initialized": self._social_service is not None,
            "event_count": len(self.events),
            "retrieve_events": sum(1 for event in self.events if event.get("type") == "retrieve"),
            "update_events": sum(1 for event in self.events if event.get("type") == "update"),
        }

    def _private_service(self, agent_id: str) -> Any:
        if agent_id not in self._private_services:
            self._private_services[agent_id] = self._private_service_factory(agent_id)
        return self._private_services[agent_id]

    def _social(self) -> Any:
        if self._social_service is None:
            self._social_service = self._social_service_factory()
        return self._social_service


class _MemRLServiceFactory:
    def __init__(self, cfg: MemRLBackendConfig) -> None:
        self.cfg = cfg
        self.root = Path(cfg.output_dir).expanduser().resolve() / "memrl_backend"
        self.root.mkdir(parents=True, exist_ok=True)

    def private_service(self, agent_id: str) -> Any:
        return self._create_service(user_id=f"s_memrl_private_{_safe_id(agent_id)}")

    def social_service(self) -> Any:
        return self._create_service(user_id="s_memrl_social_team")

    def _create_service(self, *, user_id: str) -> Any:
        from memrl.providers.embedding import OpenAIEmbedder
        from memrl.providers.llm import OpenAILLM
        from memrl.service.memory_service import MemoryService
        from memrl.service.strategies import BuildStrategy, RetrieveStrategy, StrategyConfiguration, UpdateStrategy
        from memrl.service.value_driven import RLConfig

        service_dir = self.root / user_id
        service_dir.mkdir(parents=True, exist_ok=True)
        mos_config_path = _write_mos_config(
            service_dir,
            api_key=self.cfg.api_key,
            base_url=self.cfg.base_url,
            model=self.cfg.model,
            embedding_model=self.cfg.embedding_model,
        )
        token_dir = service_dir / "token_usage"
        llm = OpenAILLM(
            api_key=self.cfg.api_key,
            base_url=self.cfg.base_url,
            model=self.cfg.model,
            default_temperature=0.0,
            default_max_tokens=4096,
            token_log_dir=str(token_dir),
        )
        embedder = OpenAIEmbedder(
            api_key=self.cfg.api_key,
            base_url=self.cfg.base_url,
            model=self.cfg.embedding_model,
            token_log_dir=str(token_dir),
        )
        rl_config = RLConfig(
            epsilon=self.cfg.epsilon,
            alpha=self.cfg.alpha,
            topk=self.cfg.topk,
            weight_sim=self.cfg.weight_sim,
            weight_q=self.cfg.weight_q,
            success_reward=1.0,
            failure_reward=-1.0,
            q_init_pos=0.0,
            q_init_neg=0.0,
        )
        service = MemoryService(
            mos_config_path=str(mos_config_path),
            llm_provider=llm,
            embedding_provider=embedder,
            strategy_config=StrategyConfiguration(
                BuildStrategy(self.cfg.build_strategy),
                RetrieveStrategy(self.cfg.retrieve_strategy),
                UpdateStrategy(self.cfg.update_strategy),
            ),
            user_id=user_id,
            num_workers=self.cfg.num_workers,
            max_keywords=self.cfg.max_keywords,
            memory_confidence=self.cfg.memory_confidence,
            add_similarity_threshold=self.cfg.add_similarity_threshold,
            enable_value_driven=True,
            rl_config=rl_config,
            db_max_concurrency=1,
            use_z_score_normalization=True,
        )
        checkpoint_root = service_dir / "resume_checkpoint"
        setattr(service, "_s_memrl_checkpoint_root", str(checkpoint_root))
        _load_resume_checkpoint(service, checkpoint_root)
        return service


def _retrieve_from_service(
    service: Any,
    *,
    query: str,
    k: int,
    threshold: float,
    source: str,
    owner_agent: str,
) -> list[MemRLMemoryHit]:
    ret = service.retrieve_query(query, k=k, threshold=threshold)
    result = ret[0] if isinstance(ret, tuple) else ret
    selected = (result or {}).get("selected", []) if result else []
    if not isinstance(selected, list):
        selected = []
    hits = []
    for item in selected:
        if not isinstance(item, dict):
            continue
        metadata = _meta_to_dict(item.get("metadata"))
        memory_id = str(item.get("memory_id") or item.get("id") or "")
        if not memory_id:
            continue
        hits.append(
            MemRLMemoryHit(
                memory_id=memory_id,
                content=str(metadata.get("full_content") or item.get("content") or ""),
                source=source,
                owner_agent=owner_agent,
                similarity=float(item.get("similarity", 0.0) or 0.0),
                q_value=float(item.get("q_estimate", metadata.get("q_value", 0.0)) or 0.0),
                metadata=metadata,
            )
        )
    return hits


def _update_bool_reward(service: Any, *, success: bool, retrieved_ids: list[str]) -> Any:
    if not retrieved_ids:
        return {}
    if hasattr(service, "update_values"):
        return service.update_values([float(bool(success))], [retrieved_ids])
    return {
        memory_id: service.update_value(memory_id, 1.0 if success else -1.0)
        for memory_id in retrieved_ids
        if hasattr(service, "update_value")
    }


def _update_float_reward(service: Any, *, reward: float, retrieved_ids: list[str]) -> Any:
    if not retrieved_ids:
        return {}
    if hasattr(service, "update_value"):
        results = {}
        for memory_id in retrieved_ids:
            new_q = service.update_value(memory_id, float(reward))
            results[memory_id] = new_q
            if new_q is not None and hasattr(service, "_q_cache"):
                service._q_cache[memory_id] = float(new_q)
        return results
    return service.update_values([float(reward > 0)], [retrieved_ids])


def _add_memory(
    service: Any,
    *,
    task_description: str,
    trajectory: str,
    success: bool,
    retrieved_ids: list[str],
    metadata: dict[str, Any],
) -> Any:
    return service.add_memories(
        task_descriptions=[task_description],
        trajectories=[trajectory],
        successes=[bool(success)],
        retrieved_memory_ids_list=[list(retrieved_ids)],
        metadatas=[metadata],
    )


def _agent_trajectory(
    *,
    agent_id: str,
    trace: EpisodeTrace,
    verifier_note: str,
    proposal_turns: Iterable[Any],
    critique_turns: Iterable[Any],
    synthesis_turn: Any,
) -> str:
    proposal = _turn_payload_for_agent(proposal_turns, agent_id)
    critique = _turn_payload_for_agent(critique_turns, agent_id)
    return json.dumps(
        {
            "type": "role_free_private_agent_trajectory",
            "agent_id": agent_id,
            "task": trace.task.to_dict(),
            "selected_agents": list(trace.selected_agents),
            "final_agent": trace.final_agent,
            "passed": trace.passed,
            "utility": trace.utility,
            "proposal": proposal,
            "critique": critique,
            "synthesis_if_final": _compact_turn(synthesis_turn) if getattr(synthesis_turn, "agent_id", "") == agent_id else None,
            "verifier_note": verifier_note,
        },
        ensure_ascii=False,
        sort_keys=True,
    )


def _social_trajectory(
    *,
    trace: EpisodeTrace,
    verifier_note: str,
    proposal_turns: Iterable[Any],
    critique_turns: Iterable[Any],
    synthesis_turn: Any,
    social_reward: float,
) -> str:
    return json.dumps(
        {
            "type": "role_free_social_team_trajectory",
            "task": trace.task.to_dict(),
            "selected_agents": list(trace.selected_agents),
            "final_agent": trace.final_agent,
            "passed": trace.passed,
            "utility": trace.utility,
            "social_reward": social_reward,
            "coalition_id": trace.coalition_id,
            "rationale": trace.rationale,
            "proposals": [_compact_turn(turn) for turn in proposal_turns],
            "critiques": [_compact_turn(turn) for turn in critique_turns],
            "synthesis": _compact_turn(synthesis_turn),
            "verifier_note": verifier_note,
        },
        ensure_ascii=False,
        sort_keys=True,
    )


def _social_reward_from_trace(trace: EpisodeTrace) -> float:
    if trace.passed:
        return 1.0
    regressions = sum(1 for item in trace.contributions if item.regressed)
    rescue_count = sum(1 for item in trace.contributions if item.rescued)
    return max(-1.0, -0.35 - 0.15 * regressions + 0.1 * rescue_count)


def _social_query(*, task_prompt: str, task: TaskDescriptor, social_context: str) -> str:
    return "\n\n".join(
        [
            task_prompt,
            "[S-MemRL SOCIAL RETRIEVAL KEY]",
            f"Task signature: {task.signature()}",
            f"Family: {task.family}",
            social_context.strip(),
        ]
    ).strip()


def _turn_payload_for_agent(turns: Iterable[Any], agent_id: str) -> dict[str, Any] | None:
    for turn in turns:
        if getattr(turn, "agent_id", "") == agent_id:
            return _compact_turn(turn)
    return None


def _compact_turn(turn: Any) -> dict[str, Any]:
    payload = getattr(turn, "payload", {})
    return {
        "agent_id": getattr(turn, "agent_id", ""),
        "phase": getattr(turn, "phase", ""),
        "confidence": float(turn.confidence()) if hasattr(turn, "confidence") else 0.0,
        "payload": payload,
    }


def _snapshot_service(service: Any, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    try:
        meta = service.save_checkpoint_snapshot(str(output_dir), ckpt_id="final")
        _write_json(output_dir / "snapshot_meta_written.json", meta)
    except Exception as exc:
        _write_json(output_dir / "snapshot_error.json", {"error": str(exc)})


def _save_resume_checkpoint(service: Any) -> None:
    checkpoint_root = getattr(service, "_s_memrl_checkpoint_root", None)
    if not checkpoint_root or not hasattr(service, "save_checkpoint_snapshot"):
        return
    try:
        service.save_checkpoint_snapshot(str(checkpoint_root), ckpt_id="1")
    except Exception:
        return


def _load_resume_checkpoint(service: Any, checkpoint_root: Path) -> None:
    snapshot_root = checkpoint_root / "snapshot"
    if not snapshot_root.exists() or not hasattr(service, "load_checkpoint_snapshot"):
        return
    try:
        service.load_checkpoint_snapshot(str(snapshot_root))
    except Exception:
        return


def _write_mos_config(
    service_dir: Path,
    *,
    api_key: str,
    base_url: str,
    model: str,
    embedding_model: str,
) -> Path:
    service_dir.mkdir(parents=True, exist_ok=True)
    qdrant_dir = service_dir / "qdrant"
    qdrant_dir.mkdir(parents=True, exist_ok=True)
    config = {
        "user_id": "memp_user",
        "chat_model": {
            "backend": "openai",
            "config": {
                "model_name_or_path": model,
                "api_key": api_key,
                "api_base": base_url,
            },
        },
        "mem_reader": {
            "backend": "simple_struct",
            "config": {
                "llm": {
                    "backend": "openai",
                    "config": {
                        "model_name_or_path": model,
                        "api_key": api_key,
                        "api_base": base_url,
                    },
                },
                "embedder": {
                    "backend": "universal_api",
                    "config": {
                        "provider": "openai",
                        "model_name_or_path": embedding_model,
                        "api_key": api_key,
                        "base_url": base_url,
                    },
                },
                "chunker": {"backend": "sentence", "config": {"chunk_size": 500}},
            },
        },
        "user_manager": {
            "backend": "sqlite",
            "config": {"db_path": str(service_dir / "users.db")},
        },
        "top_k": 5,
    }
    path = service_dir / "mos_config.json"
    path.write_text(json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8")
    return path


def _meta_to_dict(meta: Any) -> dict[str, Any]:
    if meta is None:
        return {}
    if isinstance(meta, dict):
        return dict(meta)
    try:
        if hasattr(meta, "model_extra") and meta.model_extra:
            return dict(meta.model_extra)
    except Exception:
        pass
    try:
        if hasattr(meta, "model_dump"):
            return dict(meta.model_dump())
    except Exception:
        pass
    try:
        return dict(getattr(meta, "__dict__", {}))
    except Exception:
        return {}


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True), encoding="utf-8")


def _safe_id(value: str) -> str:
    return "".join(ch if ch.isalnum() else "_" for ch in str(value))

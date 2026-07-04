from __future__ import annotations

from pathlib import Path
import sys

import pytest

from s_memrl.credit.parser import AgentCredit, CriticParseResult


VENDORED_MEMRL = Path(__file__).resolve().parents[1] / "vendor" / "memrl"
if str(VENDORED_MEMRL) not in sys.path:
    sys.path.insert(0, str(VENDORED_MEMRL))

from memrl.bigcodebench_eval.bcb_adapter import extract_code_from_response
from memrl.configs.config import MempConfig
from memrl.run.bcb_runner import BCBSelection
from memrl.run.social_bcb_runner import (
    SOCIAL_TRACE_JSON_MARKER,
    SOCIAL_TRACE_TEXT_MARKER,
    SocialBCBRunner,
    extract_social_trace_payload,
)
from memrl.service.memory_service import _dual_q_utility, _s_memrl_visible_to_role
from run.run_social_bcb import resolve_output_root, resolve_runtime_root


class _FakeLLM:
    def generate(self, messages, **kwargs):  # noqa: ANN001, ANN003
        system = messages[0]["content"]
        if "You are the Planner" in system:
            return "- preserve the signature\n- return one"
        if "Coder Repair agent" in system:
            return "```python\ndef task_func():\n    return 1\n```"
        if "You are the Coder" in system:
            return "```python\ndef task_func():\n    return 0\n```"
        if "You are the Reviewer" in system:
            return "- The implementation returns 0 but the plan requires returning 1."
        raise AssertionError("unexpected role prompt")


class _CapturingFakeLLM(_FakeLLM):
    def __init__(self):
        self.system_messages = []

    def generate(self, messages, **kwargs):  # noqa: ANN001, ANN003
        self.system_messages.append(messages[0]["content"])
        return super().generate(messages, **kwargs)


class _FakeSocialCritic:
    def evaluate(self, payload, expected_agent_ids):  # noqa: ANN001
        assert payload["trajectory"]["schema"] == "s_memrl.social_bcb_trace.v1"
        assert expected_agent_ids == ["planner", "coder", "reviewer", "coder_repair"]
        return CriticParseResult(
            agents={
                "planner": AgentCredit(agent_id="planner", r_social=0.2),
                "coder": AgentCredit(agent_id="coder", r_social=0.4),
                "reviewer": AgentCredit(agent_id="reviewer", r_social=0.6),
                "coder_repair": AgentCredit(agent_id="coder_repair", r_social=0.8),
            }
        )


class _FakeDualQMemory:
    def __init__(self):
        self.calls = []

    def update_dual_q_values(self, **kwargs):  # noqa: ANN003
        self.calls.append(kwargs)
        return {
            memory_id: {"q_private": 0.3, "q_social": kwargs["r_social"]}
            for memory_id in kwargs["retrieved_ids"]
        }


class _FakeRoleRetrievalMemory:
    def __init__(self):
        self.roles = []

    def retrieve_query(
        self,
        query,
        k,
        threshold,
        role=None,
        exclude_task_id=None,
        memory_type=None,
    ):  # noqa: ANN001
        self.roles.append(role)
        assert exclude_task_id == ""
        assert memory_type == "procedural"
        if "Role: Planner" in query:
            mem_id = "P1"
            content = "planner should preserve signature and edge cases"
        elif "Role: Coder" in query:
            mem_id = "C1"
            content = "coder should use collections.Counter"
        elif "Role: Reviewer" in query:
            mem_id = "R1"
            content = "reviewer should check ValueError behavior"
        else:
            mem_id = "S1"
            content = "shared memory"
        return (
            {
                "selected": [
                    {
                        "memory_id": mem_id,
                        "content": content,
                        "metadata": {"outcome": "success"},
                    }
                ],
                "simmax": 0.9,
            },
            [(query, 0.9)],
        )


def test_social_bcb_runner_returns_final_code_block_first(tmp_path: Path):
    runner = SocialBCBRunner(
        root=VENDORED_MEMRL,
        selection=BCBSelection(),
        llm=_FakeLLM(),
        memory_service=None,
        output_dir=str(tmp_path),
        model_name="fake",
        retrieve_k=0,
        bcb_repo=str(VENDORED_MEMRL / "3rdparty" / "bigcodebench-main"),
    )

    raw = runner._generate_raw("Write task_func.", memory_context="")

    assert extract_code_from_response(raw) == "def task_func():\n    return 1"
    assert SOCIAL_TRACE_JSON_MARKER in raw
    assert SOCIAL_TRACE_TEXT_MARKER in raw
    assert "[PLANNER]" in raw
    assert "[CODER]" in raw
    assert "[REVIEWER]" in raw
    assert "[CODER REPAIR]" in raw

    trace = extract_social_trace_payload(raw)
    assert trace["schema"] == "s_memrl.social_bcb_trace.v1"
    assert trace["final_code_present"] is True
    assert [agent["agent_id"] for agent in trace["agents"]] == [
        "planner",
        "coder",
        "reviewer",
        "coder_repair",
    ]
    assert trace["agents"][1]["phase"] == "implementation"
    assert trace["agents"][3]["phase"] == "repair"


def test_social_bcb_uses_role_specific_retrieval_contexts(tmp_path: Path):
    llm = _CapturingFakeLLM()
    memory = _FakeRoleRetrievalMemory()
    runner = SocialBCBRunner(
        root=VENDORED_MEMRL,
        selection=BCBSelection(),
        llm=llm,
        memory_service=memory,
        output_dir=str(tmp_path),
        model_name="fake",
        retrieve_k=1,
        bcb_repo=str(VENDORED_MEMRL / "3rdparty" / "bigcodebench-main"),
        enable_social_critic=False,
    )

    retrieval = runner._retrieve_memory_for_generation("Write task_func.")
    raw = runner._generate_raw(
        "Write task_func.",
        memory_context=retrieval["memory_context"],
    )
    trace = extract_social_trace_payload(raw)

    assert retrieval["selected_ids"] == ["P1", "C1", "R1"]
    assert [
        item["selected_id"] for item in retrieval["selected_memory_map"]
    ] == ["P1", "C1", "R1"]
    assert retrieval["selected_memory_map"][0] == {
        "selected_id": "P1",
        "memory_type": "unknown",
        "source_task_id": None,
        "source_status": "unknown",
    }
    assert retrieval["retrieval_trace"]["mode"] == "role_retrieve_query"
    assert memory.roles == ["planner", "coder", "reviewer"]
    assert trace["role_retrieval"]["planner"]["selected_ids"] == ["P1"]
    assert trace["agents"][1]["retrieval"]["selected_ids"] == ["C1"]
    assert "Role-specific memory for Planner" in llm.system_messages[0]
    assert "Role-specific memory for Coder" not in llm.system_messages[0]
    assert "Role-specific memory for Coder" in llm.system_messages[1]
    assert "Role-specific memory for Reviewer" in llm.system_messages[2]
    assert "Role-specific memory for Coder" in llm.system_messages[3]


def test_social_bcb_hook_logs_social_credit(tmp_path: Path):
    memory = _FakeDualQMemory()
    runner = SocialBCBRunner(
        root=VENDORED_MEMRL,
        selection=BCBSelection(),
        llm=_FakeLLM(),
        memory_service=memory,
        output_dir=str(tmp_path),
        model_name="fake",
        retrieve_k=0,
        bcb_repo=str(VENDORED_MEMRL / "3rdparty" / "bigcodebench-main"),
        social_critic=_FakeSocialCritic(),
    )
    raw = runner._generate_raw("Write task_func.", memory_context="")

    extra = runner._after_task_evaluated(
        task={"task_id": "BigCodeBench/1", "entry_point": "task_func"},
        prompt="Write task_func.",
        raw_response=raw,
        code=extract_code_from_response(raw),
        eval_res={"status": "PASS"},
        selected_ids=["M1"],
        retrieved_topk_queries=None,
        retrieval_trace={"retrieved_count": 1},
        epoch=1,
        phase="train",
    )

    assert extra["sample"]["social_credit_avg"] == pytest.approx(0.5)
    assert extra["metadata"]["social_credit_by_agent"]["reviewer"] == 0.6
    assert extra["metadata"]["social_credit_by_agent"]["coder_repair"] == 0.8
    assert extra["metadata"]["q_axes_version"] == "s_memrl.dual_q.v1"
    assert extra["metadata"]["q_private"] == 1.0
    assert extra["metadata"]["q_social"] == pytest.approx(0.5)
    assert extra["metadata"]["s_memrl_memory_tier"] == "shared"
    assert extra["metadata"]["s_memrl_owner_role"] == "global"
    role_memories = extra["metadata"]["s_memrl_role_memories"]
    assert [item["owner_role"] for item in role_memories] == ["planner", "coder", "reviewer"]
    assert role_memories[0]["q_social"] == pytest.approx(0.2)
    assert "Role output:" in role_memories[1]["trajectory"]
    assert extra["sample"]["dual_q_updates"]["M1"]["q_social"] == pytest.approx(0.5)
    assert len(memory.calls) == 1
    assert memory.calls[0]["retrieved_ids"] == ["M1"]
    assert memory.calls[0]["r_private"] == 1.0
    assert memory.calls[0]["r_social"] == pytest.approx(0.5)
    assert memory.calls[0]["source"] == "s_memrl_social_bcb_task"
    log = extra["logs"]["social_credit"]
    assert log["task_id"] == "BigCodeBench/1"
    assert [agent["agent_id"] for agent in log["agents"]] == [
        "planner",
        "coder",
        "reviewer",
        "coder_repair",
    ]
    assert log["dual_q_updates"]["M1"]["q_private"] == pytest.approx(0.3)


def test_social_bcb_failed_task_does_not_create_role_private_memories(tmp_path: Path):
    runner = SocialBCBRunner(
        root=VENDORED_MEMRL,
        selection=BCBSelection(),
        llm=_FakeLLM(),
        memory_service=None,
        output_dir=str(tmp_path),
        model_name="fake",
        retrieve_k=0,
        bcb_repo=str(VENDORED_MEMRL / "3rdparty" / "bigcodebench-main"),
        enable_social_critic=False,
    )
    raw = runner._generate_raw("Write task_func.", memory_context="")

    extra = runner._after_task_evaluated(
        task={"task_id": "BigCodeBench/failed", "entry_point": "task_func"},
        prompt="Write task_func.",
        raw_response=raw,
        code=extract_code_from_response(raw),
        eval_res={"status": "FAIL", "error": "wrong answer"},
        selected_ids=[],
        retrieved_topk_queries=None,
        retrieval_trace={"retrieved_count": 0},
        epoch=1,
        phase="train",
    )

    assert extra["metadata"]["memory_type"] == "episodic"
    assert extra["metadata"]["s_memrl_role_memories"] == []


def test_social_bcb_hook_uses_role_retrieval_for_dual_q_updates(tmp_path: Path):
    memory = _FakeDualQMemory()
    runner = SocialBCBRunner(
        root=VENDORED_MEMRL,
        selection=BCBSelection(),
        llm=_FakeLLM(),
        memory_service=memory,
        output_dir=str(tmp_path),
        model_name="fake",
        retrieve_k=0,
        bcb_repo=str(VENDORED_MEMRL / "3rdparty" / "bigcodebench-main"),
        social_critic=_FakeSocialCritic(),
    )
    runner._active_role_retrievals = {
        "planner": {"selected_ids": ["M1"]},
        "coder": {"selected_ids": ["M1"]},
        "reviewer": {"selected_ids": ["M2"]},
    }
    raw = runner._generate_raw("Write task_func.", memory_context="")

    extra = runner._after_task_evaluated(
        task={"task_id": "BigCodeBench/1", "entry_point": "task_func"},
        prompt="Write task_func.",
        raw_response=raw,
        code=extract_code_from_response(raw),
        eval_res={"status": "PASS"},
        selected_ids=["M1", "M2"],
        retrieved_topk_queries=None,
        retrieval_trace={"retrieved_count": 2},
        epoch=1,
        phase="train",
    )

    assert memory.calls[0]["retrieved_ids"] == ["M1"]
    assert memory.calls[0]["r_social"] == pytest.approx(0.3)
    assert memory.calls[0]["source"] == "s_memrl_social_bcb_role_task"
    assert memory.calls[1]["retrieved_ids"] == ["M2"]
    assert memory.calls[1]["r_social"] == pytest.approx(0.6)
    assert extra["sample"]["dual_q_updates"]["M2"]["q_social"] == pytest.approx(0.6)


def test_social_bcb_extra_run_config_records_critic_settings(tmp_path: Path):
    runner = SocialBCBRunner(
        root=VENDORED_MEMRL,
        selection=BCBSelection(),
        llm=_FakeLLM(),
        memory_service=None,
        output_dir=str(tmp_path),
        model_name="fake",
        retrieve_k=0,
        bcb_repo=str(VENDORED_MEMRL / "3rdparty" / "bigcodebench-main"),
        enable_social_critic=False,
        critic_model="critic-fake",
        critic_max_tokens=4321,
    )

    cfg = runner._extra_run_config()

    assert cfg["social_trace_schema"] == "s_memrl.social_bcb_trace.v1"
    assert cfg["enable_social_critic"] is False
    assert cfg["critic_model"] == "critic-fake"
    assert cfg["critic_max_tokens"] == 4321
    assert cfg["enable_role_retrieval"] is True
    assert cfg["enable_repair_loop"] is True


def test_vendored_memrl_config_expands_environment(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://example.test/v1")
    monkeypatch.setenv("S_MEMRL_CHAT_MODEL", "gpt-test")

    cfg = MempConfig.from_yaml(str(VENDORED_MEMRL / "configs" / "social_bcb_config.yaml"))

    assert cfg.llm.api_key == "test-key"
    assert cfg.llm.base_url == "https://example.test/v1"
    assert cfg.llm.model == "gpt-test"
    assert cfg.embedding.api_key == "test-key"
    assert cfg.rl_config.use_dual_q is True
    assert cfg.rl_config.social_lambda == pytest.approx(0.5)


def test_dual_q_utility_uses_social_lambda():
    class Cfg:
        use_dual_q = True
        social_lambda = 0.75

    utility = _dual_q_utility(
        {"q_private": 0.2, "q_social": 1.0},
        q_value=-0.5,
        rl_config=Cfg(),
    )

    assert utility == pytest.approx(0.8)


def test_dual_q_utility_preserves_q_value_when_disabled():
    class Cfg:
        use_dual_q = False
        social_lambda = 1.0

    assert _dual_q_utility(
        {"q_private": 0.2, "q_social": 1.0},
        q_value=-0.5,
        rl_config=Cfg(),
    ) == pytest.approx(-0.5)


def test_s_memrl_role_private_visibility_filter():
    assert _s_memrl_visible_to_role({}, None) is True
    assert _s_memrl_visible_to_role(
        {"s_memrl_memory_tier": "shared", "s_memrl_owner_role": "planner"},
        None,
    ) is True
    assert _s_memrl_visible_to_role(
        {"s_memrl_memory_tier": "private", "s_memrl_owner_role": "planner"},
        "planner",
    ) is True
    assert _s_memrl_visible_to_role(
        {"s_memrl_memory_tier": "private", "s_memrl_owner_role": "planner"},
        "coder",
    ) is False
    assert _s_memrl_visible_to_role(
        {"s_memrl_memory_tier": "private", "s_memrl_owner_role": "planner"},
        None,
    ) is False


def test_social_bcb_default_output_uses_native_wsl_home(monkeypatch):
    monkeypatch.setenv("WSL_DISTRO_NAME", "Ubuntu-22.04")
    monkeypatch.delenv("S_MEMRL_OUTPUT_DIR", raising=False)
    monkeypatch.setattr(Path, "home", lambda: Path("/home/ykz"))

    out_root = resolve_output_root(
        cli_output_dir=None,
        config_output_dir="./results",
        repo_root=Path("/mnt/d/mywork/lwwgroup/S-MemRL/vendor/memrl"),
    )

    assert out_root == Path("/home/ykz/smemrl-results")


def test_social_bcb_explicit_output_dir_wins(monkeypatch, tmp_path: Path):
    monkeypatch.setenv("WSL_DISTRO_NAME", "Ubuntu-22.04")
    monkeypatch.setenv("S_MEMRL_OUTPUT_DIR", "/home/ykz/from-env")

    explicit = tmp_path / "explicit"
    out_root = resolve_output_root(
        cli_output_dir=str(explicit),
        config_output_dir="./results",
        repo_root=Path("/mnt/d/mywork/lwwgroup/S-MemRL/vendor/memrl"),
    )

    assert out_root == explicit.resolve()


def test_social_bcb_env_output_dir_wins_over_default(monkeypatch):
    monkeypatch.setenv("WSL_DISTRO_NAME", "Ubuntu-22.04")
    monkeypatch.setenv("S_MEMRL_OUTPUT_DIR", "/home/ykz/from-env")

    out_root = resolve_output_root(
        cli_output_dir=None,
        config_output_dir="./results",
        repo_root=Path("/mnt/d/mywork/lwwgroup/S-MemRL/vendor/memrl"),
    )

    assert out_root == Path("/home/ykz/from-env")


def test_social_bcb_runtime_root_lives_under_run_dir():
    run_dir = Path("/home/ykz/smemrl-results/bigcodebench_eval/run")

    assert resolve_runtime_root(run_dir) == run_dir / "runtime"

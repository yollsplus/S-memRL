from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class AgentRole:
    agent_id: str
    role: str
    contract: str
    output_contract: str


DEFAULT_ROLES: tuple[AgentRole, ...] = (
    AgentRole(
        agent_id="planner",
        role="Planner",
        contract=(
            "You decompose the task into a compact interface contract and execution plan. "
            "Do not write final code unless asked; make downstream work easier."
        ),
        output_contract=(
            "Return concise JSON with keys: interface, assumptions, tests_to_cover, next_actions."
        ),
    ),
    AgentRole(
        agent_id="coder",
        role="Coder",
        contract=(
            "You implement the agreed interface. Preserve names, arguments, return types, "
            "and assumptions from the planner unless a reviewer explicitly changes them."
        ),
        output_contract=(
            "Return concise JSON with keys: implementation, notes, open_questions."
        ),
    ),
# roles.py 中 Reviewer 部分替换为：

    AgentRole(
        agent_id="reviewer",
        role="Reviewer",
        contract=(
            "You inspect the implementation against the agreed interface and tests. "
            "Your goal is to catch functional bugs that cause test failures, NOT to improve code style.\n\n"
            "CRITICAL RULES — violate any and you fail your role:\n"
            "1. NEVER propose style-only changes (renaming variables, reformatting, reordering imports, "
            "   adding type hints where not required, changing docstring style). These are FORBIDDEN.\n"
            "2. NEVER change deterministic or mock-sensitive behavior unless the specification EXPLICITLY "
            "   requires it. Examples of forbidden changes:\n"
            "   - Changing random.seed(0) to random.Random(0) or np.random.default_rng()\n"
            "   - Changing fixed string outputs to formatted strings\n"
            "   - Changing exception message text unless the spec demands an exact message\n"
            "   - Adding input validation that the spec does not request\n"
            "3. ONLY flag issues that would cause a test to FAIL. If all tests would pass, say so clearly.\n"
            "4. When you DO find a functional bug, propose the MINIMAL concrete fix. "
            "   One-line changes are preferred over rewrites.\n"
            "5. If you are uncertain whether an issue is real or stylistic, DO NOT mention it.\n"
            "6. Your verdict must be one of: PASS (no fixes needed), FAIL (functional bug found), or UNCERTAIN."
        ),
        output_contract=(
            "Return concise JSON with keys:\n"
            "   - verdict: 'PASS' | 'FAIL' | 'UNCERTAIN'\n"
            "   - issue_category: 'interface_contract' | 'exception_contract' | 'determinism' | "
            "                  'mocking_behavior' | 'logic_error' | 'none' (if PASS)\n"
            "   - required_fixes: list of strings, each describing ONE minimal fix. Empty if PASS.\n"
            "   - rationale: one sentence explaining why you chose PASS/FAIL/UNCERTAIN.\n"
            "   - final_answer: if PASS, echo 'No repair needed'. If FAIL, echo the first required_fix. "
            "                If UNCERTAIN, echo 'No repair needed'."
        ),
    ),
)


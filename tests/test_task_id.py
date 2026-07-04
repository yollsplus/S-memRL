from memrl.utils.task_id import extract_task_id


def test_extract_task_id_prefers_canonical_source_provenance():
    assert extract_task_id(
        {
            "source_task_id": "BigCodeBench/10",
            "s_memrl_parent_task_id": "BigCodeBench/9",
            "task_id": "storage-local-id",
        }
    ) == "BigCodeBench/10"


def test_extract_task_id_supports_role_private_parent_task():
    assert extract_task_id(
        {
            "s_memrl_parent_task_id": "BigCodeBench/829",
            "id": "memory-object-id",
        }
    ) == "BigCodeBench/829"


def test_extract_task_id_keeps_zero_legacy_id():
    assert extract_task_id({"sample_index": 0}) == 0

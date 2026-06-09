from __future__ import annotations

from pathlib import Path
from typing import Iterable
import json
import sqlite3

from .schema import MemoryItem, MemoryTier, utc_now_iso


class SQLiteMemoryStore:
    """SQLite-backed memory store with 4 physically isolated pools."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @staticmethod
    def _pool_table(role: str, tier: MemoryTier | str) -> str:
        if hasattr(tier, "value"):
            tier_str = str(tier.value)
        else:
            tier_str = str(tier)
        tier_str = tier_str.strip().strip('"').strip("'").upper()
        if tier_str == "SHARED":
            return "shared"
        return f"{role.lower()}_private"

    def add(self, item: MemoryItem) -> None:
        table = self._pool_table(item.role, item.tier)
        with self._connect() as conn:
            conn.execute(
                f"""
                INSERT INTO {table} (
                    memory_id, role, intent, experience, procedural, memory_type,
                    q_private, q_social, tier,
                    source_task_id, source_agent_id, tags_json, metadata_json,
                    created_at, updated_at, visits
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                self._item_to_row(item),
            )

    def upsert(self, item: MemoryItem) -> None:
        table = self._pool_table(item.role, item.tier)
        with self._connect() as conn:
            conn.execute(
                f"""
                INSERT INTO {table} (
                    memory_id, role, intent, experience, procedural, memory_type,
                    q_private, q_social, tier,
                    source_task_id, source_agent_id, tags_json, metadata_json,
                    created_at, updated_at, visits
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(memory_id) DO UPDATE SET
                    role = excluded.role,
                    intent = excluded.intent,
                    experience = excluded.experience,
                    procedural = excluded.procedural,
                    memory_type = excluded.memory_type,
                    q_private = excluded.q_private,
                    q_social = excluded.q_social,
                    tier = excluded.tier,
                    source_task_id = excluded.source_task_id,
                    source_agent_id = excluded.source_agent_id,
                    tags_json = excluded.tags_json,
                    metadata_json = excluded.metadata_json,
                    updated_at = excluded.updated_at,
                    visits = excluded.visits
                """,
                self._item_to_row(item),
            )

    def get(self, memory_id: str) -> MemoryItem:
        with self._connect() as conn:
            for table in ["planner_private", "coder_private", "reviewer_private", "shared"]:
                row = conn.execute(
                    f"SELECT * FROM {table} WHERE memory_id = ?", (memory_id,)
                ).fetchone()
                if row is not None:
                    return self._row_to_item(row)
        raise KeyError(f"Memory not found: {memory_id}")

    def list_all(self) -> list[MemoryItem]:
        with self._connect() as conn:
            rows = conn.execute("""
                SELECT * FROM planner_private
                UNION ALL SELECT * FROM coder_private
                UNION ALL SELECT * FROM reviewer_private
                UNION ALL SELECT * FROM shared
                ORDER BY memory_id
            """).fetchall()
        return [self._row_to_item(row) for row in rows]

    def list_visible(self, role: str) -> list[MemoryItem]:
        private_table = f"{role.lower()}_private"
        with self._connect() as conn:
            rows = conn.execute(
                f"""
                SELECT * FROM {private_table}
                UNION ALL
                SELECT * FROM shared
                ORDER BY memory_id
                """
            ).fetchall()
        return [self._row_to_item(row) for row in rows]

    def update_q(
        self,
        memory_id: str,
        *,
        r_private: float | None = None,
        r_social: float | None = None,
        lr_private: float = 0.3,
        lr_social: float = 0.3,
    ) -> MemoryItem:
        with self._connect() as conn:
            current_table = None
            row = None
            for table in ["planner_private", "coder_private", "reviewer_private", "shared"]:
                row = conn.execute(
                    f"SELECT * FROM {table} WHERE memory_id = ?", (memory_id,)
                ).fetchone()
                if row is not None:
                    current_table = table
                    break

            if row is None or current_table is None:
                raise KeyError(f"Memory not found: {memory_id}")

            q_private = float(row["q_private"])
            q_social = float(row["q_social"])
            visits = int(row["visits"])
            role = str(row["role"])
            tier = str(row["tier"])

            if r_private is not None:
                q_private = _ema_update(q_private, r_private, lr_private)
            if r_social is not None:
                q_social = _ema_update(q_social, r_social, lr_social)
            visits += 1

            new_tier = tier
            target_table = current_table

            if tier == "PRIVATE" and visits >= 3 and q_social >= 0.75:
                new_tier = "SHARED"
                target_table = "shared"
            elif tier == "SHARED" and role != "global" and q_social <= -0.4:
                new_tier = "PRIVATE"
                target_table = f"{role.lower()}_private"

            if target_table != current_table:
                conn.execute(
                    f"DELETE FROM {current_table} WHERE memory_id = ?", (memory_id,)
                )
                conn.execute(
                    f"""
                    INSERT INTO {target_table} (
                        memory_id, role, intent, experience, procedural, memory_type,
                        q_private, q_social, tier,
                        source_task_id, source_agent_id, tags_json, metadata_json,
                        created_at, updated_at, visits
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        memory_id, role, row["intent"], row["experience"],
                        row["procedural"] if "procedural" in row.keys() else "", row["memory_type"] if "memory_type" in row.keys() else "episodic",
                        q_private, q_social, new_tier,
                        row["source_task_id"], row["source_agent_id"],
                        row["tags_json"], row["metadata_json"],
                        row["created_at"], row["updated_at"], visits,
                    ),
                )
            else:
                conn.execute(
                    f"""
                    UPDATE {current_table}
                    SET q_private = ?, q_social = ?, visits = ?, tier = ?, updated_at = ?
                    WHERE memory_id = ?
                    """,
                    (q_private, q_social, visits, new_tier, utc_now_iso(), memory_id),
                )

        return self.get(memory_id)

    def promote_shared(
        self,
        *,
        social_threshold: float,
        min_visits: int,
    ) -> list[MemoryItem]:
        promoted: list[MemoryItem] = []
        with self._connect() as conn:
            for table in ["planner_private", "coder_private", "reviewer_private"]:
                rows = conn.execute(
                    f"SELECT * FROM {table} WHERE tier = 'PRIVATE'"
                ).fetchall()
                for row in rows:
                    if row["q_social"] >= social_threshold and row["visits"] >= min_visits:
                        mem_id = row["memory_id"]
                        conn.execute(
                            f"DELETE FROM {table} WHERE memory_id = ?", (mem_id,)
                        )
                        conn.execute(
                            """
                            INSERT INTO shared (
                                memory_id, role, intent, experience, procedural, memory_type,
                                q_private, q_social, tier,
                                source_task_id, source_agent_id, tags_json, metadata_json,
                                created_at, updated_at, visits
                            )
                            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                            """,
                            (
                                mem_id, row["role"], row["intent"], row["experience"],
                                row["procedural"] if "procedural" in row.keys() else "", row["memory_type"] if "memory_type" in row.keys() else "episodic",
                                row["q_private"], row["q_social"], "SHARED",
                                row["source_task_id"], row["source_agent_id"],
                                row["tags_json"], row["metadata_json"],
                                row["created_at"], row["updated_at"], row["visits"],
                            ),
                        )
                        promoted.append(self._row_to_item(row))
        return promoted

    def demote_low_social(
        self,
        *,
        social_threshold: float,
        tag: str = "low_social_utility",
    ) -> list[MemoryItem]:
        demoted: list[MemoryItem] = []
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM shared WHERE role != 'global'"
            ).fetchall()
            for row in rows:
                if row["q_social"] <= social_threshold:
                    mem_id = row["memory_id"]
                    role = str(row["role"])
                    target_table = f"{role.lower()}_private"

                    conn.execute(
                        "DELETE FROM shared WHERE memory_id = ?", (mem_id,)
                    )

                    tags = json.loads(row["tags_json"])
                    if tag not in tags:
                        tags.append(tag)

                    conn.execute(
                        f"""
                        INSERT INTO {target_table} (
                            memory_id, role, intent, experience, procedural, memory_type,
                            q_private, q_social, tier,
                            source_task_id, source_agent_id, tags_json, metadata_json,
                            created_at, updated_at, visits
                        )
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            mem_id, role, row["intent"], row["experience"],
                            row["procedural"] if "procedural" in row.keys() else "", row["memory_type"] if "memory_type" in row.keys() else "episodic",
                            row["q_private"], row["q_social"], "PRIVATE",
                            row["source_task_id"], row["source_agent_id"],
                            json.dumps(tags), row["metadata_json"],
                            row["created_at"], row["updated_at"], row["visits"],
                        ),
                    )

                    item = self._row_to_item(row)
                    item.tier = "PRIVATE"
                    if tag not in item.tags:
                        item.tags.append(tag)
                    item.updated_at = utc_now_iso()
                    demoted.append(item)
        return demoted

    def export_jsonl_records(self) -> Iterable[dict]:
        for item in self.list_all():
            yield item.to_dict()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            for table in ["planner_private", "coder_private", "reviewer_private", "shared"]:
                conn.execute(
                    f"""
                    CREATE TABLE IF NOT EXISTS {table} (
                        memory_id TEXT PRIMARY KEY,
                        role TEXT NOT NULL,
                        intent TEXT NOT NULL,
                        experience TEXT NOT NULL,
                        q_private REAL NOT NULL DEFAULT 0.0,
                        q_social REAL NOT NULL DEFAULT 0.0,
                        procedural TEXT DEFAULT '',
                        memory_type TEXT DEFAULT 'episodic',
                        tier TEXT NOT NULL DEFAULT 'PRIVATE',
                        source_task_id TEXT,
                        source_agent_id TEXT,
                        tags_json TEXT NOT NULL DEFAULT '[]',
                        metadata_json TEXT NOT NULL DEFAULT '{{}}',
                        created_at TEXT NOT NULL,
                        updated_at TEXT NOT NULL,
                        visits INTEGER NOT NULL DEFAULT 0
                    )
                    """
                )
            # Migration: add columns for existing databases that were created
            # before the procedural/memory_type columns were added.
            for table in ["planner_private", "coder_private", "reviewer_private", "shared"]:
                for col_def in [
                    "procedural TEXT DEFAULT ''",
                    "memory_type TEXT DEFAULT 'episodic'",
                ]:
                    try:
                        conn.execute(f"ALTER TABLE {table} ADD COLUMN {col_def}")
                    except sqlite3.OperationalError:
                        pass  # Column already exists — safe to ignore

    @staticmethod
    def _item_to_row(item: MemoryItem) -> tuple:
        return (
            item.memory_id,
            item.role,
            item.intent,
            item.experience,
            item.procedural,
            item.memory_type,
            item.q_private,
            item.q_social,
            item.tier.value if hasattr(item.tier, "value") else str(item.tier),
            item.source_task_id,
            item.source_agent_id,
            json.dumps(item.tags, ensure_ascii=False),
            json.dumps(item.metadata, ensure_ascii=False, sort_keys=True),
            item.created_at,
            item.updated_at,
            item.visits,
        )

    @staticmethod
    def _row_to_item(row: sqlite3.Row) -> MemoryItem:
        return MemoryItem(
            memory_id=row["memory_id"],
            role=row["role"],
            intent=row["intent"],
            experience=row["experience"],
            procedural=row["procedural"] if "procedural" in row.keys() else "",
            memory_type=row["memory_type"] if "memory_type" in row.keys() else "episodic",
            q_private=row["q_private"],
            q_social=row["q_social"],
            tier=_coerce_tier(row["tier"]),
            source_task_id=row["source_task_id"],
            source_agent_id=row["source_agent_id"],
            tags=json.loads(row["tags_json"]),
            metadata=json.loads(row["metadata_json"]),
            created_at=row["created_at"],
            updated_at=row["updated_at"],
            visits=row["visits"],
        )


def _ema_update(old: float, reward: float, learning_rate: float) -> float:
    if not 0 <= learning_rate <= 1:
        raise ValueError("learning_rate must be in [0, 1]")
    return float(old) + float(learning_rate) * (float(reward) - float(old))


def _coerce_tier(value: str) -> MemoryTier:
    if value not in {"PRIVATE", "SHARED"}:
        raise ValueError(f"Invalid memory tier in database: {value}")
    return value  # type: ignore[return-value]

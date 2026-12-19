from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional


class StageStatus(str, Enum):
    PENDING = "PENDING"
    REJECTED = "REJECTED"
    INGESTED = "INGESTED"
    YOLOE_DONE = "YOLOE_DONE"
    GDINO_DONE = "GDINO_DONE"
    DETECTOR_C_DONE = "DETECTOR_C_DONE"
    FUSED = "FUSED"
    VERIFIED = "VERIFIED"
    SCORED = "SCORED"
    TIERED = "TIERED"
    EXPORTED = "EXPORTED"


SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS images (
    image_id TEXT PRIMARY KEY,
    file_path TEXT NOT NULL UNIQUE,
    group_id TEXT NOT NULL,
    width INTEGER,
    height INTEGER,
    status TEXT NOT NULL DEFAULT 'PENDING',
    export_hold INTEGER NOT NULL DEFAULT 0,
    hold_reason TEXT,
    reject_reason TEXT,
    cache_pointers TEXT NOT NULL DEFAULT '{}',
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS human_overrides (
    image_id TEXT PRIMARY KEY,
    reviewer TEXT,
    annotations_json TEXT NOT NULL,
    reviewed_at TEXT NOT NULL,
    FOREIGN KEY (image_id) REFERENCES images (image_id)
);

CREATE INDEX IF NOT EXISTS idx_images_status ON images (status);
CREATE INDEX IF NOT EXISTS idx_images_group ON images (group_id);
CREATE INDEX IF NOT EXISTS idx_images_hold ON images (export_hold);
"""


class StateManager:
    """Lightweight SQLite state tracker. Stores metadata, cache pointers, and human overrides only."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(self.db_path)
        self.conn.row_factory = sqlite3.Row
        self._init_db()

    def _init_db(self) -> None:
        self.conn.executescript(SCHEMA_SQL)
        self.conn.commit()

    @staticmethod
    def _now() -> str:
        return datetime.now(timezone.utc).isoformat()

    def register_image(
        self,
        image_id: str,
        file_path: str,
        group_id: str,
        width: Optional[int] = None,
        height: Optional[int] = None,
    ) -> None:
        self.conn.execute(
            """
            INSERT OR IGNORE INTO images (image_id, file_path, group_id, width, height, status, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (image_id, file_path, group_id, width, height, StageStatus.PENDING.value, self._now()),
        )
        self.conn.commit()

    def update_status(
        self,
        image_id: str,
        status: StageStatus,
        cache_key: Optional[str] = None,
        cache_path: Optional[str] = None,
        reject_reason: Optional[str] = None,
    ) -> None:
        row = self.conn.execute(
            "SELECT cache_pointers FROM images WHERE image_id = ?", (image_id,)
        ).fetchone()
        pointers: Dict[str, str] = json.loads(row["cache_pointers"]) if row else {}
        if cache_key and cache_path:
            pointers[cache_key] = cache_path

        self.conn.execute(
            """
            UPDATE images
            SET status = ?, cache_pointers = ?, reject_reason = COALESCE(?, reject_reason), updated_at = ?
            WHERE image_id = ?
            """,
            (status.value, json.dumps(pointers), reject_reason, self._now(), image_id),
        )
        self.conn.commit()

    def set_export_hold(self, image_id: str, hold: bool, reason: Optional[str] = None) -> None:
        """Marks an image as EXPORT_HOLD so partial label files are never exported."""
        self.conn.execute(
            """
            UPDATE images
            SET export_hold = ?, hold_reason = ?, updated_at = ?
            WHERE image_id = ?
            """,
            (1 if hold else 0, reason if hold else None, self._now(), image_id),
        )
        self.conn.commit()

    def save_human_override(
        self, image_id: str, annotations: Dict[str, Any], reviewer: str = "local"
    ) -> None:
        """Persists human review corrections and clears EXPORT_HOLD."""
        self.conn.execute(
            """
            INSERT INTO human_overrides (image_id, reviewer, annotations_json, reviewed_at)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(image_id) DO UPDATE SET
                reviewer = excluded.reviewer,
                annotations_json = excluded.annotations_json,
                reviewed_at = excluded.reviewed_at
            """,
            (image_id, reviewer, json.dumps(annotations), self._now()),
        )
        self.set_export_hold(image_id, hold=False)

    def get_by_status(self, status: StageStatus) -> List[Dict[str, Any]]:
        rows = self.conn.execute(
            "SELECT * FROM images WHERE status = ?", (status.value,)
        ).fetchall()
        return [dict(r) for r in rows]

    def get_exportable_images(self) -> List[Dict[str, Any]]:
        """Returns only TIERED images that are NOT on EXPORT_HOLD."""
        rows = self.conn.execute(
            "SELECT * FROM images WHERE status = ? AND export_hold = 0",
            (StageStatus.TIERED.value,),
        ).fetchall()
        return [dict(r) for r in rows]

    def get_stats(self) -> Dict[str, Any]:
        counts = {
            row["status"]: row["cnt"]
            for row in self.conn.execute(
                "SELECT status, COUNT(*) AS cnt FROM images GROUP BY status"
            ).fetchall()
        }
        held = self.conn.execute(
            "SELECT COUNT(*) AS cnt FROM images WHERE export_hold = 1"
        ).fetchone()["cnt"]
        reviewed = self.conn.execute(
            "SELECT COUNT(*) AS cnt FROM human_overrides"
        ).fetchone()["cnt"]
        return {"status_counts": counts, "export_hold_count": held, "human_reviewed_count": reviewed}

    def close(self) -> None:
        self.conn.close()

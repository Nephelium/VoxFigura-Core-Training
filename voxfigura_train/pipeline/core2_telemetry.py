"""Atomic live telemetry writer for VoxFigura Core 2.0 (Interspeech SOTA pipeline).

Maintains:
  - `experiments/m33_v2/outputs/core2_status.json`
  - `experiments/m33_v2/outputs/events_core2.jsonl`
  - `experiments/m33_v2/outputs/core_v2_reviews/`
so the upgraded zero-lag monitor (`http://127.0.0.1:8789/`) always reflects the active
stage (`D1..D4`, `T1..T4`, `E1`), current 4-expert debate state, Mini-Smoke verdict,
and live data generation / training progress.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import time
from typing import Any
from uuid import uuid4

ROOT = Path(__file__).resolve().parent
OUTPUTS_DIR = ROOT / "outputs"
STATUS_PATH = OUTPUTS_DIR / "core2_status.json"
EVENTS_PATH = OUTPUTS_DIR / "events_core2.jsonl"
REVIEWS_DIR = OUTPUTS_DIR / "core_v2_reviews"

DEFAULT_STAGE_DEFS: tuple[tuple[str, str], ...] = (
    ("D1", "D1 非等比多解剖 160h"),
    ("D2", "D2 单器官反事实 10h"),
    ("D3", "D3 去偏飞轮重构"),
    ("D4", "D4 PF35/物理契约缓存"),
    ("T1", "T1 Vox2Align+CC-PAL"),
    ("T2", "T2 IPA2Tract PF35+qTA"),
    ("T3", "T3 Vox2Tract双头+FiLM"),
    ("T4", "T4 Tract2Vox V5"),
    ("E1", "E1 四向真人基准与消融"),
)

DEFAULT_EXPERT_ROLES: tuple[str, ...] = (
    "语音学与三阶qTA/VTL物理",
    "深度学习与双头解耦架构",
    "红队对抗与边界审计",
    "代码工程与60s冒烟审计",
)


def _atomic_write_json(path: Path, obj: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.{os.getpid()}.{uuid4().hex[:8]}.tmp"
    text = json.dumps(obj, ensure_ascii=False, indent=2)
    tmp.write_text(text, encoding="utf-8")
    for _ in range(4):
        try:
            os.replace(tmp, path)
            return
        except OSError:
            time.sleep(0.05)
    try:
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink(missing_ok=True)


def load_core2_status() -> dict[str, Any]:
    if STATUS_PATH.is_file():
        try:
            data = json.loads(STATUS_PATH.read_text(encoding="utf-8"))
            if isinstance(data, dict) and "stages" in data:
                return data
        except Exception:
            pass
    return {
        "updated_at": time.time(),
        "mission": "VoxFigura Core 2.0 (Interspeech SOTA · 三阶临界阻尼 qTA + 多解剖双头)",
        "current_stage": "D1",
        "stage_title": "D1 · 3-DOF 非等比多解剖声道合成语料 (160 h)",
        "current_activity": "初始化 Core 2.0 执行总控与实时监看",
        "activity_state": "preparing",
        "stages": [
            {
                "id": sid,
                "label": lbl,
                "state": "now" if sid == "D1" else "pending",
                "pct": 0.0,
                "detail": "",
            }
            for sid, lbl in DEFAULT_STAGE_DEFS
        ],
        "review_gate": {
            "step_id": "D1",
            "round": 1,
            "verdict": "pending",
            "report_file": "step_d1_review.md",
            "experts": [
                {"role": r, "status": "pending", "summary": ""}
                for r in DEFAULT_EXPERT_ROLES
            ],
            "smoke": {"status": "pending", "summary": ""},
        },
        "active_datagen": {
            "step_id": "D1",
            "script": "generate_m33_nonuniform_anatomy.py",
            "status": "preparing",
            "hours_done": 0.0,
            "hours_target": 160.0,
            "shards_done": 0,
            "shards_target": 4924,
            "speakers_done": 0,
            "rate_h_per_h": 0.0,
            "eta_minutes": None,
            "reject_rate": 0.0,
            "out_dir": os.environ.get("VOXFIGURA_DATA_ROOT", "data") + "/shards_m33_nonuniform_v2",
        },
    }


def append_core2_event(text: str, *, level: str = "info", stage: str | None = None) -> None:
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    rec = {
        "time": round(time.time(), 3),
        "level": str(level),
        "stage": stage or "",
        "text": str(text),
    }
    with EVENTS_PATH.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def update_core2_status(
    *,
    current_stage: str | None = None,
    stage_title: str | None = None,
    current_activity: str | None = None,
    activity_state: str | None = None,
    stage_updates: dict[str, dict[str, Any]] | None = None,
    review_gate: dict[str, Any] | None = None,
    active_datagen: dict[str, Any] | None = None,
    event_text: str | None = None,
    event_level: str = "info",
) -> dict[str, Any]:
    """Read-modify-write `core2_status.json` atomically and optionally log an event."""
    data = load_core2_status()
    data["updated_at"] = round(time.time(), 3)
    if current_stage is not None:
        data["current_stage"] = current_stage
    if stage_title is not None:
        data["stage_title"] = stage_title
    if current_activity is not None:
        data["current_activity"] = current_activity
    if activity_state is not None:
        data["activity_state"] = activity_state

    if stage_updates:
        by_id = {st["id"]: st for st in data.get("stages", []) if isinstance(st, dict) and "id" in st}
        for sid, patch in stage_updates.items():
            if sid in by_id:
                by_id[sid].update(patch)
    elif current_stage is not None:
        seen_cur = False
        for st in data.get("stages", []):
            if st.get("id") == current_stage:
                st["state"] = "now" if activity_state != "completed" else "done"
                seen_cur = True
            elif not seen_cur and st.get("state") == "now":
                st["state"] = "done"

    if review_gate is not None:
        rg = dict(data.get("review_gate") or {})
        rg.update(review_gate)
        data["review_gate"] = rg

    if active_datagen is not None:
        dg = dict(data.get("active_datagen") or {})
        dg.update(active_datagen)
        data["active_datagen"] = dg

    REVIEWS_DIR.mkdir(parents=True, exist_ok=True)
    _atomic_write_json(STATUS_PATH, data)
    if event_text:
        append_core2_event(event_text, level=event_level, stage=data.get("current_stage"))
    return data


if __name__ == "__main__":
    st = update_core2_status(
        current_stage="D1",
        stage_title="D1 · 3-DOF 非等比多解剖 + 许毅三阶临界阻尼 qTA 语料 (160 h)",
        current_activity="更新 Core 2.0 总手册并部署零延迟监看台 (8789)",
        activity_state="preparing",
        event_text="Core 2.0 (Interspeech SOTA) 总控遥测已初始化",
    )
    print(json.dumps(st, ensure_ascii=False, indent=2))

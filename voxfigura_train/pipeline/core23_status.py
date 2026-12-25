"""Atomic status ledger & event feed CLI for VoxFigura Core 2.3 overnight campaign.

Writes (atomically with cross-process lock):
  - experiments/m33_v2/outputs/core23_status.json
  - experiments/m33_v2/outputs/events_core23.jsonl

CLI usage:
  python -B core23_status.py init [--force]
  python -B core23_status.py set --stage <id> --status <pending|running|verifying|done|failed> \
      [--owner <name>] [--note "<msg>"] [--ckpt-dir "<path>"] \
      [--metrics-file "<path>"] [--log-file "<path>"] [--gate-report "<path>"] \
      [--gate-pass <true|false|null>] [--gpu-owner "<name>"] \
      [--step <int>] [--total-steps <int>] [--eta-min <float>] [--metrics-json '<json>']
  python -B core23_status.py event --stage <id> --agent <name> --text "<msg>" [--level info|warn|pass|fail]
  python -B core23_status.py gpu --owner <name> [--stage <id>] [--note "<msg>"]
  python -B core23_status.py show
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import sys

# VoxFigura-Core-Training self-contained path bootstrap
from voxfigura_train.config import bootstrap_paths as _vf_bootstrap_paths
_vf_bootstrap_paths()
import tempfile
import time
from typing import Any, Iterator

if os.name == "nt":
    import msvcrt
else:
    import fcntl

ROOT = Path(__file__).resolve().parent
OUTPUTS_DIR = ROOT / "outputs"
STATUS_PATH = OUTPUTS_DIR / "core23_status.json"
EVENTS_PATH = OUTPUTS_DIR / "events_core23.jsonl"
LOCK_PATH = OUTPUTS_DIR / ".core23_status.lock"

VALID_STATUSES = ("pending", "running", "verifying", "done", "failed")
VALID_LEVELS = ("info", "warn", "pass", "fail")

STAGE_DEFINITIONS: tuple[dict[str, Any], ...] = (
    {
        "id": "P0_runtime",
        "order": 1,
        "phase": "Phase 0",
        "title": "Phase 0 零GPU运行时修补（WideF0 / 双端滑窗 / 韩语死槽 / KO_AP / 双端DSP钩子）",
        "short_title": "P0 运行时修补",
        "default_owner": "phase0-swarm",
        "depends_on": [],
        "requires_gpu": False,
        "default_ckpt_dir": "",
        "default_metrics_file": "",
        "default_gate_report": "",
        "default_target_steps": 0,
    },
    {
        "id": "P1A_text2prosody",
        "order": 2,
        "phase": "Phase 1A",
        "title": "Phase 1A Text2Prosody-Lite v3.1（去泄漏 + 标点 + 日语长音 + 剥离Expresso）",
        "short_title": "P1A Text2Prosody v3.1",
        "default_owner": "prosody-data-expert",
        "depends_on": ["P0_runtime"],
        "requires_gpu": True,
        "default_ckpt_dir": "outputs/checkpoints/text2prosody_m33_v23",
        "default_metrics_file": "outputs/metrics/text2prosody_core23.jsonl",
        "default_gate_report": "outputs/benchmarks/t5_v23_gate_report.json",
        "default_target_steps": 8000,
    },
    {
        "id": "P1B_vox2spk",
        "order": 3,
        "phase": "Phase 1B",
        "title": "Phase 1B Vox2Spk-Lite v3.4（11,317人清洗库 + 抗噪/混响/唱说配对）",
        "short_title": "P1B Vox2Spk v3.4",
        "default_owner": "inversion-expert",
        "depends_on": ["P0_runtime"],
        "requires_gpu": True,
        "default_ckpt_dir": "outputs/checkpoints/vox2spk_v3_4",
        "default_metrics_file": "outputs/metrics/vox2spk_v3_4.jsonl",
        "default_gate_report": "outputs/benchmarks/vox2spk_v3_4_gate_report.json",
        "default_target_steps": 20000,
    },
    {
        "id": "P1C_vox2align",
        "order": 4,
        "phase": "Phase 1C",
        "title": "Phase 1C Vox2Align-Lite v2.3（歌唱高音 + CCPAL修复 + 门禁修复）",
        "short_title": "P1C Vox2Align v2.3",
        "default_owner": "articulation-expert",
        "depends_on": ["P0_runtime"],
        "requires_gpu": True,
        "default_ckpt_dir": "outputs/checkpoints/vox2align_m33_v23",
        "default_metrics_file": "outputs/metrics/vox2align_core23.jsonl",
        "default_gate_report": "outputs/benchmarks/t1_v23_gate_report.json",
        "default_target_steps": 12000,
    },
    {
        "id": "P2_1_vox2tract",
        "order": 5,
        "phase": "Phase 2.1",
        "title": "Phase 2.1 Vox2Tract-Lite v23（歌唱高音 + 抗噪蒸馏 + VTLN + 部位平衡）",
        "short_title": "P2.1 Vox2Tract v23",
        "default_owner": "inversion-expert",
        "depends_on": ["P1B_vox2spk", "P1C_vox2align"],
        "requires_gpu": True,
        "default_ckpt_dir": "outputs/checkpoints/vox2tract_m33_v23",
        "default_metrics_file": "outputs/metrics/vox2tract_core23.jsonl",
        "default_gate_report": "outputs/benchmarks/t3_v23_gate_report.json",
        "default_target_steps": 12000,
    },
    {
        "id": "P2_2_flywheel",
        "order": 6,
        "phase": "Phase 2.2",
        "title": "Phase 2.2 重算教师缓存与 Core 2.3 飞轮（淘汰Core 1.0 JD2旧教师）",
        "short_title": "P2.2 Core 2.3 飞轮",
        "default_owner": "prosody-data-expert",
        "depends_on": ["P1B_vox2spk", "P1C_vox2align", "P2_1_vox2tract"],
        "requires_gpu": True,
        "default_ckpt_dir": "outputs/checkpoints/core23_flywheel",
        "default_metrics_file": "outputs/metrics/core23_flywheel.jsonl",
        "default_gate_report": "outputs/benchmarks/flywheel_v23_report.json",
        "default_target_steps": 0,
    },
    {
        "id": "P2_3A_tract2vox",
        "order": 7,
        "phase": "Phase 2.3A",
        "title": "Phase 2.3A Tract2Vox-Lite V5.1 Route A+（内部双路ASP_G解耦 + 歌唱/送气修复）",
        "short_title": "P2.3A Tract2Vox V5.1",
        "default_owner": "vocoder-expert",
        "depends_on": ["P2_2_flywheel"],
        "requires_gpu": True,
        "default_ckpt_dir": "outputs/checkpoints/tract2vox_m33_24k_hybrid_v51_core23",
        "default_metrics_file": "outputs/metrics/tract2vox_core23_v51.jsonl",
        "default_gate_report": "outputs/benchmarks/t4_v23_gate_report.json",
        "default_target_steps": 5000,
    },
    {
        "id": "P2_3B_ipa2tract",
        "order": 8,
        "phase": "Phase 2.3B",
        "title": "Phase 2.3B IPA2Tract-Lite v4.1（净化构型库 + 新教师缓存 + 歌唱/送气修复）",
        "short_title": "P2.3B IPA2Tract v4.1",
        "default_owner": "articulation-expert",
        "depends_on": ["P2_2_flywheel"],
        "requires_gpu": True,
        "default_ckpt_dir": "outputs/checkpoints/ipa2tract_m33_v23",
        "default_metrics_file": "outputs/metrics/ipa2tract_core23.jsonl",
        "default_gate_report": "outputs/benchmarks/t2_v23_gate_report.json",
        "default_target_steps": 8000,
    },
    {
        "id": "P2_4_e1_accept",
        "order": 9,
        "phase": "Phase 2.4",
        "title": "Phase 2.4 Core 2.3 Staging 终验与盲测 E1 A/B 试听包",
        "short_title": "P2.4 Staging & E1 盲测",
        "default_owner": "reviewer",
        "depends_on": [
            "P1A_text2prosody",
            "P1B_vox2spk",
            "P1C_vox2align",
            "P2_1_vox2tract",
            "P2_3A_tract2vox",
            "P2_3B_ipa2tract",
        ],
        "requires_gpu": True,
        "default_ckpt_dir": "outputs/staging_core23",
        "default_metrics_file": "",
        "default_gate_report": "outputs/benchmarks/core23_eval_results.json",
        "default_target_steps": 0,
    },
)

STAGE_IDS: tuple[str, ...] = tuple(s["id"] for s in STAGE_DEFINITIONS)
STAGE_DEF_BY_ID: dict[str, dict[str, Any]] = {s["id"]: s for s in STAGE_DEFINITIONS}

CORE23_EXP1_REF: dict[str, Any] = {
    "id": "core23_exp1",
    "title": "Core 2.3 Exp1 摸底试训（Tract2Vox V5 1500步参考）",
    "ckpt_dir": "outputs/checkpoints/tract2vox_m33_24k_hybrid_v5_core23_exp1",
    "metrics_file": "outputs/metrics/tract2vox_core23_exp1.jsonl",
    "ab_report": "outputs/core_v23_reviews/ab_report.json",
    "audio_dir": "outputs/core_v23_reviews",
    "note": "已有 Core 2.3 Exp1 摸底实验及 44 条 Core 2.2 vs Exp1 A/B 试听对，留作 Phase 2.3A V5.1 Route A+ 对比基线。",
}


@contextmanager
def _file_lock(lock_path: Path = LOCK_PATH, timeout_s: float = 15.0) -> Iterator[None]:
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    fh = lock_path.open("a+b")
    locked = False
    deadline = time.monotonic() + timeout_s
    try:
        while True:
            try:
                if os.name == "nt":
                    fh.seek(0)
                    msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                locked = True
                break
            except OSError:
                if time.monotonic() >= deadline:
                    raise TimeoutError(f"Timed out acquiring lock {lock_path}")
                time.sleep(0.03)
        yield
    finally:
        if locked:
            try:
                if os.name == "nt":
                    fh.seek(0)
                    msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
                else:
                    fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
            except OSError:
                pass
        fh.close()


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(raw)
            fh.flush()
            os.fsync(fh.fileno())
        last_err: OSError | None = None
        for attempt in range(12):
            try:
                os.replace(tmp_path, path)
                last_err = None
                break
            except PermissionError as exc:
                last_err = exc
                time.sleep(0.02 * (attempt + 1))
        if last_err is not None:
            raise last_err
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


def _build_initial_status(now: float | None = None) -> dict[str, Any]:
    ts = float(now if now is not None else time.time())
    stages: list[dict[str, Any]] = []
    for sdef in STAGE_DEFINITIONS:
        is_p0 = sdef["id"] == "P0_runtime"
        stages.append({
            "id": sdef["id"],
            "order": sdef["order"],
            "phase": sdef["phase"],
            "title": sdef["title"],
            "short_title": sdef["short_title"],
            "status": "running" if is_p0 else "pending",
            "owner": sdef["default_owner"],
            "depends_on": list(sdef["depends_on"]),
            "requires_gpu": bool(sdef["requires_gpu"]),
            "note": (
                "多专员并行推进 Phase 0 零GPU运行时修补（WideF0 / 双端滑窗 / 韩语紧音死槽 / KO_AP / 双端DSP钩子）"
                if is_p0
                else "等待前置阶段与 GPU 令牌"
            ),
            "ckpt_dir": sdef["default_ckpt_dir"],
            "metrics_file": sdef["default_metrics_file"],
            "log_file": "",
            "gate_report": sdef["default_gate_report"],
            "gate_pass": None,
            "step": 0,
            "total_steps": sdef["default_target_steps"],
            "eta_minutes": None,
            "metrics": {},
            "started_at": ts if is_p0 else None,
            "finished_at": None,
            "updated_at": ts,
        })
    return {
        "schema_version": 1,
        "campaign": "VoxFigura Core 2.3",
        "title": "VoxFigura Core 2.3 通宵升级与门禁战役",
        "created_at": ts,
        "updated_at": ts,
        "active_stage": "P0_runtime",
        "gpu_owner": "prosody-data-expert",
        "gpu_stage": "P1A_text2prosody",
        "gpu_note": "GPU-GRANT #1 已授予 prosody-data-expert（Phase 1A Text2Prosody v3.1）",
        "references": {
            "core23_exp1": dict(CORE23_EXP1_REF),
        },
        "stage_order": list(STAGE_IDS),
        "stages": stages,
    }


def _ensure_stage_schema(data: dict[str, Any], now: float) -> dict[str, Any]:
    """Ensure all 9 ordered DAG stages & reference links exist without clobbering state."""
    existing_by_id: dict[str, dict[str, Any]] = {}
    for st in data.get("stages") or []:
        if isinstance(st, dict) and st.get("id"):
            existing_by_id[str(st["id"])] = st
    fresh = _build_initial_status(now)
    merged_stages: list[dict[str, Any]] = []
    for base in fresh["stages"]:
        sid = base["id"]
        cur = existing_by_id.get(sid)
        if cur:
            merged = dict(base)
            merged.update(cur)
            merged["order"] = base["order"]
            merged["phase"] = base["phase"]
            merged["depends_on"] = list(base["depends_on"])
            merged_stages.append(merged)
        else:
            merged_stages.append(base)
    data["schema_version"] = 1
    data.setdefault("campaign", fresh["campaign"])
    data.setdefault("title", fresh["title"])
    data.setdefault("created_at", now)
    data["stage_order"] = list(STAGE_IDS)
    data["stages"] = merged_stages
    refs = dict(data.get("references") or {})
    refs.setdefault("core23_exp1", dict(CORE23_EXP1_REF))
    data["references"] = refs
    return data


def load_status(status_path: Path = STATUS_PATH) -> dict[str, Any] | None:
    try:
        obj = json.loads(status_path.read_text(encoding="utf-8"))
        return obj if isinstance(obj, dict) else None
    except (OSError, ValueError):
        return None


def init_status(*, force: bool = False, status_path: Path = STATUS_PATH) -> dict[str, Any]:
    with _file_lock():
        now = time.time()
        existing = load_status(status_path)
        if existing is not None and not force:
            data = _ensure_stage_schema(existing, now)
            data["updated_at"] = now
        else:
            data = _build_initial_status(now)
        _atomic_write_json(status_path, data)
        return data


def _parse_optional_bool(raw: str | None) -> bool | None | object:
    if raw is None:
        return _UNSET
    low = raw.strip().lower()
    if low in ("true", "1", "yes", "pass"):
        return True
    if low in ("false", "0", "no", "fail"):
        return False
    if low in ("null", "none", ""):
        return None
    raise ValueError(f"Invalid boolean value for --gate-pass: {raw!r}")


_UNSET = object()


def set_stage(
    stage_id: str,
    *,
    status: str | None = None,
    owner: str | None = None,
    note: str | None = None,
    ckpt_dir: str | None = None,
    metrics_file: str | None = None,
    log_file: str | None = None,
    gate_report: str | None = None,
    gate_pass: Any = _UNSET,
    gpu_owner: str | None = None,
    step: int | None = None,
    total_steps: int | None = None,
    eta_minutes: float | None = None,
    metrics: dict[str, Any] | None = None,
    status_path: Path = STATUS_PATH,
) -> dict[str, Any]:
    if stage_id not in STAGE_DEF_BY_ID:
        raise ValueError(f"Unknown stage {stage_id!r}. Allowed: {', '.join(STAGE_IDS)}")
    if status is not None and status not in VALID_STATUSES:
        raise ValueError(f"Invalid status {status!r}. Allowed: {', '.join(VALID_STATUSES)}")

    with _file_lock():
        now = time.time()
        existing = load_status(status_path)
        data = _ensure_stage_schema(existing, now) if existing else _build_initial_status(now)

        target: dict[str, Any] | None = None
        for st in data["stages"]:
            if st["id"] == stage_id:
                target = st
                break
        assert target is not None

        prev_status = target.get("status")
        if status is not None:
            target["status"] = status
            if status == "running" and target.get("started_at") is None:
                target["started_at"] = now
            if status in ("done", "failed"):
                target["finished_at"] = now
            elif status in ("pending", "running", "verifying") and prev_status in ("done", "failed"):
                target["finished_at"] = None
        if owner is not None:
            target["owner"] = owner
        if note is not None:
            target["note"] = note
        if ckpt_dir is not None:
            target["ckpt_dir"] = ckpt_dir
        if metrics_file is not None:
            target["metrics_file"] = metrics_file
        if log_file is not None:
            target["log_file"] = log_file
        if gate_report is not None:
            target["gate_report"] = gate_report
        if gate_pass is not _UNSET:
            target["gate_pass"] = gate_pass
        if step is not None:
            target["step"] = int(step)
        if total_steps is not None:
            target["total_steps"] = int(total_steps)
        if eta_minutes is not None:
            target["eta_minutes"] = float(eta_minutes)
        if metrics:
            cur_m = dict(target.get("metrics") or {})
            cur_m.update(metrics)
            target["metrics"] = cur_m

        target["updated_at"] = now

        if gpu_owner is not None:
            data["gpu_owner"] = gpu_owner
            if stage_id and target.get("requires_gpu"):
                data["gpu_stage"] = stage_id
        elif status == "running" and target.get("requires_gpu") and owner:
            data["gpu_owner"] = owner
            data["gpu_stage"] = stage_id

        # Recompute active_stage: prefer most recently updated running/verifying stage
        active_candidates = [
            st for st in data["stages"] if st.get("status") in ("running", "verifying")
        ]
        if active_candidates:
            active_candidates.sort(key=lambda s: float(s.get("updated_at") or 0.0), reverse=True)
            data["active_stage"] = active_candidates[0]["id"]
        else:
            pending = [st for st in data["stages"] if st.get("status") == "pending"]
            data["active_stage"] = pending[0]["id"] if pending else stage_id

        data["updated_at"] = now
        _atomic_write_json(status_path, data)
        return target


def set_gpu_owner(
    owner: str,
    *,
    stage_id: str | None = None,
    note: str | None = None,
    status_path: Path = STATUS_PATH,
) -> dict[str, Any]:
    if stage_id is not None and stage_id != "" and stage_id not in STAGE_DEF_BY_ID:
        raise ValueError(f"Unknown stage {stage_id!r}. Allowed: {', '.join(STAGE_IDS)}")
    with _file_lock():
        now = time.time()
        existing = load_status(status_path)
        data = _ensure_stage_schema(existing, now) if existing else _build_initial_status(now)
        data["gpu_owner"] = owner
        if stage_id is not None:
            data["gpu_stage"] = stage_id
        if note is not None:
            data["gpu_note"] = note
        data["updated_at"] = now
        _atomic_write_json(status_path, data)
        return {
            "gpu_owner": data.get("gpu_owner"),
            "gpu_stage": data.get("gpu_stage"),
            "gpu_note": data.get("gpu_note"),
            "updated_at": now,
        }


def append_event(
    stage_id: str,
    agent: str,
    text: str,
    *,
    level: str = "info",
    events_path: Path = EVENTS_PATH,
) -> dict[str, Any]:
    if level not in VALID_LEVELS:
        raise ValueError(f"Invalid level {level!r}. Allowed: {', '.join(VALID_LEVELS)}")
    record = {
        "time": time.time(),
        "stage": stage_id,
        "agent": agent,
        "level": level,
        "text": text,
    }
    line = (json.dumps(record, ensure_ascii=False) + "\n").encode("utf-8")
    with _file_lock():
        events_path.parent.mkdir(parents=True, exist_ok=True)
        with events_path.open("ab") as fh:
            fh.write(line)
            fh.flush()
            os.fsync(fh.fileno())
    return record


def _build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="VoxFigura Core 2.3 atomic status & event CLI",
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    p_init = sub.add_parser("init", help="Initialize core23_status.json with all 9 stages")
    p_init.add_argument("--force", action="store_true", help="Overwrite existing status file")

    p_set = sub.add_parser("set", help="Atomically update a Core 2.3 DAG stage")
    p_set.add_argument("--stage", required=True, choices=STAGE_IDS, help="Stage ID")
    p_set.add_argument("--status", choices=VALID_STATUSES, default=None, help="Stage status")
    p_set.add_argument("--owner", default=None, help="Responsible agent/owner")
    p_set.add_argument("--note", default=None, help="Status summary note")
    p_set.add_argument("--ckpt-dir", dest="ckpt_dir", default=None, help="Checkpoint directory path")
    p_set.add_argument("--metrics-file", dest="metrics_file", default=None, help="Metrics JSONL path")
    p_set.add_argument("--log-file", dest="log_file", default=None, help="Active log file path")
    p_set.add_argument("--gate-report", dest="gate_report", default=None, help="Gate benchmark JSON path")
    p_set.add_argument("--gate-pass", dest="gate_pass", default=None, help="true|false|null")
    p_set.add_argument("--gpu-owner", dest="gpu_owner", default=None, help="Update global GPU token owner")
    p_set.add_argument("--step", type=int, default=None, help="Current step")
    p_set.add_argument("--total-steps", dest="total_steps", type=int, default=None, help="Target total steps")
    p_set.add_argument("--eta-min", dest="eta_min", type=float, default=None, help="ETA in minutes")
    p_set.add_argument("--metrics-json", dest="metrics_json", default=None, help="JSON object of key metrics")

    p_ev = sub.add_parser("event", help="Append an event line to events_core23.jsonl")
    p_ev.add_argument("--stage", required=True, help="Stage ID or campaign tag")
    p_ev.add_argument("--agent", required=True, help="Agent name")
    p_ev.add_argument("--text", required=True, help="Event message")
    p_ev.add_argument("--level", choices=VALID_LEVELS, default="info", help="Event severity level")

    p_gpu = sub.add_parser("gpu", help="Update global RTX 5090 GPU token holder")
    p_gpu.add_argument("--owner", required=True, help="Current GPU holder agent or 'idle'")
    p_gpu.add_argument("--stage", default=None, help="Stage using the GPU")
    p_gpu.add_argument("--note", default=None, help="GPU grant note")

    p_show = sub.add_parser("show", help="Print current core23_status.json")
    p_show.add_argument("--json", action="store_true", dest="as_json", help="Print raw JSON")
    return p


def main(argv: list[str] | None = None) -> int:
    parser = _build_arg_parser()
    args = parser.parse_args(argv)

    if args.cmd == "init":
        data = init_status(force=bool(args.force))
        print(f"Initialized {STATUS_PATH} ({len(data['stages'])} stages, active={data['active_stage']})")
        return 0

    if args.cmd == "set":
        parsed_metrics = None
        if args.metrics_json:
            parsed_metrics = json.loads(args.metrics_json)
            if not isinstance(parsed_metrics, dict):
                raise ValueError("--metrics-json must decode to a JSON object")
        gp = _parse_optional_bool(args.gate_pass)
        st = set_stage(
            args.stage,
            status=args.status,
            owner=args.owner,
            note=args.note,
            ckpt_dir=args.ckpt_dir,
            metrics_file=args.metrics_file,
            log_file=args.log_file,
            gate_report=args.gate_report,
            gate_pass=gp,
            gpu_owner=args.gpu_owner,
            step=args.step,
            total_steps=args.total_steps,
            eta_minutes=args.eta_min,
            metrics=parsed_metrics,
        )
        print(json.dumps(st, ensure_ascii=False))
        return 0

    if args.cmd == "event":
        rec = append_event(args.stage, args.agent, args.text, level=args.level)
        print(json.dumps(rec, ensure_ascii=False))
        return 0

    if args.cmd == "gpu":
        res = set_gpu_owner(args.owner, stage_id=args.stage, note=args.note)
        print(json.dumps(res, ensure_ascii=False))
        return 0

    if args.cmd == "show":
        data = load_status()
        if data is None:
            print("core23_status.json not found. Run `init` first.", file=sys.stderr)
            return 1
        if args.as_json:
            print(json.dumps(data, ensure_ascii=False, indent=2))
        else:
            print(f"{data.get('title')} | active={data.get('active_stage')} | gpu={data.get('gpu_owner')} ({data.get('gpu_stage')})")
            for st in data.get("stages") or []:
                print(
                    f"  [{st.get('status'):9s}] {st.get('id'):18s} owner={str(st.get('owner') or '-'):20s} "
                    f"step={st.get('step', 0)}/{st.get('total_steps', 0)} | {st.get('note', '')}"
                )
        return 0

    return 2


if __name__ == "__main__":
    raise SystemExit(main())

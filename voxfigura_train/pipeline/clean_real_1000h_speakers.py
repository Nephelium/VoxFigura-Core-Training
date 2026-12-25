"""In-Place Speaker-ID Sanitizer & Canonicalizer for `real_1000h_shards` (532.59 h).

Fixes ALL audited speaker-label bugs without re-decoding any audio:
  A. Eliminates false-positive merges (different people under 1 ID):
     - UCLA 9 flat English/Mandarin zips -> parses exact subject ID from filename (normalizing month & day)
     - UCLA Bo/Yi ambiguous village_1/village_2 -> marks `unpaired:ucla_village:<utt_id>`
     - DoReCo -> maps verified non-dialogue solo files to `doreco:<var>:<spk>` via audited TSV; multi-speaker -> `unpaired:doreco:<utt_id>`
     - Jingju Part 1 & Part 3 (no singer label) -> `unpaired:opera:<utt_id>`
     - MUGEN / HFA overtone_laryngeal -> `unpaired:overtone:<utt_id>`
     - VocalSet `vs:unknown` -> `unpaired:vocalset:<utt_id>`
  B. Eliminates false-negative splits (same person under 2 IDs across v3.1 & 532h shards):
     - `exp:ex01..04` -> `expresso:ex01..04`
     - `vs:f1..m11` -> `vocalset:f1..m11`
     - `gtsinger:Chinese_ZH-Alto-1` -> `gtsinger:ZH-Alto-1`
     - `m4:opencpop` -> `m4:opencpop_f1`
     - `ar:studio01` -> `arabic:studio01`, `fa:studio01` -> `persian:studio01`
     - `ext:<src>:<spk>` -> `extra:<src>:<spk>` (and strips 8-digit recording date in Jingju Part 2 so SongRuoXuan / SunYuZhu merge cleanly!)
  C. Enforces normalized UCLA held-out benchmark exclusion (`lang.replace("_", "")`).
  D. Writes `clean_speaker_index.json` containing the verified speaker list (`clips >= 2`, zero uncertain/special styles) for Vox2Spk-v3.2!
"""
from __future__ import annotations

import collections
import csv
import gzip
import json
import os
from pathlib import Path
import re
import time
from typing import Any

import torch

ROOT = Path(__file__).resolve().parent
CORPUS_ROOT = Path(os.environ.get("M33_CORPUS_ROOT", os.environ.get("VOXFIGURA_DATA_ROOT", "data")))
SHARD_DIR = CORPUS_ROOT / "real_1000h_shards"
MANIFEST_PATH = SHARD_DIR / "manifest_real_1000h.json"
OUT_INDEX_PATH = SHARD_DIR / "clean_speaker_index.json"
MULTI_ROOT = Path(os.environ.get("VOXFIGURA_MULTILANG_CORPUS_ROOT", "data/external_corpora"))
MULTI_INDEX_TSV = MULTI_ROOT / "_标注核查" / "训练索引" / "韵律可配对.tsv.gz"
UCLA_BENCH_JSON = ROOT / "outputs" / "benchmarks" / "ucla_egg_bench.json"

_UCLA_FLAT_RE = re.compile(
    r"(?:^|_)(?:Eng_|Mand_)?([FM](?:\d{1,2}|[A-Za-z]))"
    r"(Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|"
    r"Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)"
    r"(\d{1,2})(?:_|$)",
    re.IGNORECASE,
)

_CHUNK_SUFFIX_RE = re.compile(r"_c\d{2,}$")


def _load_doreco_solo_map() -> dict[tuple[str, str], str]:
    """Map `(variety_lower, audio_stem)` -> `doreco:<var>:<spk>` ONLY for verified single-speaker non-dialogue files."""
    if not MULTI_INDEX_TSV.is_file():
        return {}
    file_spks: dict[tuple[str, str], set[str]] = collections.defaultdict(set)
    bad_files: set[tuple[str, str]] = set()
    with gzip.open(MULTI_INDEX_TSV, "rt", encoding="utf-8") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            if row.get("corpus") != "DoReCo":
                continue
            var = (row.get("variety") or "").strip().lower()
            stem = Path(row.get("audio") or "").stem
            if not var or not stem:
                continue
            note = (row.get("note") or "").lower()
            if "dialogue" in note or "conversation" in note or "bad" in note:
                bad_files.add((var, stem))
                continue
            spk = (row.get("speaker") or "").strip()
            if spk:
                file_spks[(var, stem)].add(spk)
    solo_map: dict[tuple[str, str], str] = {}
    for k, spks in file_spks.items():
        if k not in bad_files and len(spks) == 1:
            spk = next(iter(spks))
            solo_map[k] = f"doreco:{k[0]}:{spk.lower()}"
    return solo_map


def _load_ucla_heldout_norm() -> set[tuple[str, str]]:
    out: set[tuple[str, str]] = set()
    if UCLA_BENCH_JSON.is_file():
        bd = json.loads(UCLA_BENCH_JSON.read_text(encoding="utf-8"))
        for lg, spks in bd.get("heldout_speakers_exclude_from_train", {}).items():
            lg_n = lg.lower().replace("_", "")
            for s in spks:
                out.add((lg_n, s.lower().strip()))
    return out


def canonicalize_record_spk(
    src: str,
    raw_spk: str,
    utt_id: str,
    doreco_solo: dict[tuple[str, str], str],
    ucla_heldout: set[tuple[str, str]],
) -> str:
    s = str(raw_spk).strip()
    sl = s.lower()
    if sl.startswith("unpaired:"):
        return sl

    if src == "aishell3":
        return sl  # aishell3:ssb0005
    if src in ("ls_train-clean-100", "ls_train-clean-360"):
        return sl  # ls:103
    if src == "kespeech_clean":
        return sl  # ks:1016800
    if src == "esd":
        return sl  # esd:0001
    if src in ("jvs_ja", "jvs_val"):
        return sl  # jvs:jvs001
    if src == "seoul_ko":
        return sl  # seoul:s01
    if src == "jsut_ja":
        return "jsut:studio01"
    if src == "arabic_ar":
        return "arabic:studio01"
    if src == "persian_fa":
        return "persian:studio01"
    if src == "expresso":
        part = sl.split(":", 1)[-1]
        return f"expresso:{part}"
    if src == "vocalset":
        part = sl.split(":", 1)[-1]
        if part == "unknown" or not part:
            return f"unpaired:vocalset:{utt_id}"
        return f"vocalset:{part}"
    if src == "gtsinger":
        part = s.split(":", 1)[-1]
        # Strip leading `Chinese_` or `English_` so `Chinese_ZH-Alto-1` -> `gtsinger:zh-alto-1`
        part = re.sub(r"^(?:Chinese|English)_", "", part, flags=re.IGNORECASE)
        return f"gtsinger:{part.lower()}"
    if src == "m4_opencpop":
        part = sl.split(":", 1)[-1]
        if part == "opencpop":
            return "m4:opencpop_f1"
        return f"m4:{part}"
    if src == "ext_dubbing":
        if sl.startswith("ext:"):
            return "extra:" + sl[4:]
        return sl
    if src == "ext_opera":
        if "zenodo_1323561_jacrc_part1" in sl or "zenodo_1286350_jacrc_part3" in sl:
            return f"unpaired:opera:{utt_id}"
        # Jingju Part 2: merge same singer across recording dates (e.g. jj_20170408songruoxuan -> jj_songruoxuan)
        fixed = re.sub(r"jj_\d{8}([a-z]+)", r"jj_\1", sl)
        if fixed.startswith("ext:"):
            fixed = "extra:" + fixed[4:]
        return fixed
    if src == "ext_overtone_laryngeal":
        return f"unpaired:overtone:{utt_id}"
    if src == "doreco":
        if sl.count(":") >= 2:
            return sl
        var = sl.split(":")[1] if ":" in sl else ""
        # utt_id format: dr_<var>_<orig_stem>[_c00]
        pfx = f"dr_{var}_"
        stem = utt_id[len(pfx):] if utt_id.lower().startswith(pfx) else utt_id
        stem = _CHUNK_SUFFIX_RE.sub("", stem)
        hit = doreco_solo.get((var, stem))
        if hit:
            return hit
        return f"unpaired:doreco:{utt_id}"
    if src == "ucla_train":
        parts = sl.split(":")
        lg = parts[1] if len(parts) >= 2 else ""
        sp = parts[2] if len(parts) >= 3 else ""
        if lg in ("eng", "mand") and sp and not sp.endswith("_audio"):
            return f"ucla:{lg}:{sp}"
        # Ambiguous village_1 / village_2 folders in Bo & Yi
        if lg in ("bo", "yi"):
            return f"unpaired:ucla_village:{utt_id}"
        # Heldout check with normalized underscore removal
        if (lg.replace("_", ""), sp) in ucla_heldout:
            return f"unpaired:ucla_heldout:{utt_id}"
        # Flat English / Mandarin zips: parse genuine subject ID from utt_id!
        _flat_lgs = {
            "english_lrrh", "english_rainbow", "english_sure", "english_sweeps",
            "mandarin_lrrh", "mandarin_rainbow", "mandarin_shi", "mandarin_sweeps",
        }
        if sp.endswith("_audio") or lg in _flat_lgs:
            m = _UCLA_FLAT_RE.search(utt_id)
            if m:
                g_pre, g_mon, g_day = m.group(1).lower(), m.group(2)[:3].lower(), int(m.group(3))
                lang_tag = "eng" if lg.startswith("english") else "mand"
                return f"ucla:{lang_tag}:{g_pre}{g_mon}{g_day:02d}"
            return f"unpaired:ucla_flat:{utt_id}"
        return f"ucla:{lg}:{sp}"
    return sl


def is_eligible_for_vox2spk_v32(spk: str) -> bool:
    """Strict eligibility gate for Vox2Spk-v3.2 speaker training.

    Excludes:
      - Any uncertain/unpaired bucket (`unpaired:*`, `*_audio`, `*:unknown`, whole-language `doreco:<var>`)
      - Any special/stylized/archival vocalization (Peking opera `jacrc`/`opera`, overtone/laryngeal, Ainu folklore)
      - Ambiguous UCLA village speakers (`ucla:bo:*`, `ucla:yi:*`)
    """
    s = spk.strip().lower()
    if not s or s.startswith("unpaired:"):
        return False
    if s.endswith("_audio") or s.endswith(":unknown"):
        return False
    if s.startswith("doreco:") and s.count(":") < 2:
        return False
    for bad in ("jacrc", "opera", "overtone", "laryngeal", "ainu:", "ucla:bo:", "ucla:yi:", "ucla:bo_", "ucla:yi_"):
        if bad in s:
            return False
    return True


def _safe_torch_save_replace(obj: Any, dst: Path) -> None:
    tmp = dst.with_suffix(".clean_tmp")
    torch.save(obj, tmp, pickle_protocol=4)
    for attempt in range(25):
        try:
            os.replace(tmp, dst)
            return
        except PermissionError:
            time.sleep(0.05 * (1 + attempt // 5))
    os.replace(tmp, dst)


def main() -> None:
    t0 = time.perf_counter()
    man = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    doreco_solo = _load_doreco_solo_map()
    ucla_heldout = _load_ucla_heldout_norm()
    print(f"[Clean Speakers] Loaded DoReCo solo map ({len(doreco_solo)} files) & UCLA heldout ({len(ucla_heldout)} spks)", flush=True)

    spk_counts_train: dict[str, int] = collections.Counter()
    src_stats: dict[str, dict[str, Any]] = {}
    changed_shards = 0
    changed_recs = 0
    total_recs = 0

    for lane in ("lane_a_24k", "lane_b_16k", "val_jvs_24k"):
        shards = man["shards"].get(lane, [])
        for si, sh in enumerate(shards):
            p = Path(sh["path"])
            recs = torch.load(p, map_location="cpu", weights_only=False)
            dirty = False
            for r in recs:
                total_recs += 1
                src = str(r["source"])
                old_spk = str(r["spk_id"])
                new_spk = canonicalize_record_spk(src, old_spk, str(r["utt_id"]), doreco_solo, ucla_heldout)
                if new_spk != old_spk:
                    r["spk_id"] = new_spk
                    dirty = True
                    changed_recs += 1
                st = src_stats.setdefault(src, {"clips": 0, "unpaired": 0, "spks": set(), "v32_spks": set()})
                st["clips"] += 1
                if new_spk.startswith("unpaired:"):
                    st["unpaired"] += 1
                else:
                    st["spks"].add(new_spk)
                if lane != "val_jvs_24k" and is_eligible_for_vox2spk_v32(new_spk):
                    spk_counts_train[new_spk] += 1
                    st["v32_spks"].add(new_spk)
            if dirty:
                _safe_torch_save_replace(recs, p)
                changed_shards += 1
            if (si + 1) % 200 == 0:
                print(f"  [{lane}] processed {si+1}/{len(shards)} shards ({time.perf_counter()-t0:.1f}s)...", flush=True)

    # Filter v3.2 speakers to clips >= 2
    v32_train_spks = sorted(sp for sp, c in spk_counts_train.items() if c >= 2)
    singletons = sum(1 for sp, c in spk_counts_train.items() if c < 2)

    summary_by_src = {}
    print("\n================ CLEANED 532h SPEAKER AUDIT ================", flush=True)
    for src in sorted(src_stats):
        st = src_stats[src]
        summary_by_src[src] = {
            "clips": st["clips"],
            "unpaired_clips": st["unpaired"],
            "unique_spks": len(st["spks"]),
            "v32_eligible_spks": len(st["v32_spks"]),
        }
        print(
            f"  {src:24s} | clips={st['clips']:6d} | unpaired={st['unpaired']:5d} | "
            f"unique_spks={len(st['spks']):5d} | v32_spks={len(st['v32_spks']):5d}",
            flush=True,
        )

    out_doc = {
        "updated_at": time.time(),
        "total_recs": total_recs,
        "changed_recs": changed_recs,
        "changed_shards": changed_shards,
        "v32_train_speakers_ge2": v32_train_spks,
        "v32_train_speakers_count": len(v32_train_spks),
        "v32_singletons_excluded": singletons,
        "by_source": summary_by_src,
    }
    tmp_idx = OUT_INDEX_PATH.with_suffix(".tmp")
    tmp_idx.write_text(json.dumps(out_doc, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp_idx, OUT_INDEX_PATH)
    print(
        f"\n[Clean Speakers DONE in {time.perf_counter()-t0:.1f}s] "
        f"updated {changed_recs}/{total_recs} records across {changed_shards} shards | "
        f"v3.2 verified train speakers (>=2 clips) = {len(v32_train_spks)} (excluded {singletons} singletons)",
        flush=True,
    )


if __name__ == "__main__":
    main()

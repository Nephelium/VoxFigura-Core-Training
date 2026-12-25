"""Shared High-Throughput Streaming Consumers for `real_1000h_shards` + `.tags.pt` Sidecars.

Enables zero-RAM-blowup (<2 GB) streaming over 1,000+ hours of clean real-human audio across:
  1. `StreamingRealAbSPrefetcher`     -> Stage 4-XL Vox2Tract-M33 Teacher Real-Human AbS
  2. `StreamingVocoderXLPrefetcher`   -> Stage 5-XL Tract2Vox-M33-24k Conformer Vocoder
  3. `StreamingRealStudentPrefetcher` -> Stage 6-XL Vox2Tract-Lite-M33 Offline Student Distillation
  4. `load_val_jvs_from_shards`       -> Exact 120-clip unseen JVS 24 kHz val set matching Stage 2B/5B
"""
from __future__ import annotations

from collections import defaultdict
import json
from pathlib import Path
import queue
import threading
from typing import Any

import numpy as np
import torch

from tract2vox_conformer_24k import HOP_16K, HOP_24K


def _sidecar_path(shard_path: str | Path) -> Path:
    return Path(shard_path).with_suffix(".tags.pt")


def _is_reliable_spk(spk: str) -> bool:
    """Return True only when `spk` uniquely identifies one genuine human speaker (safe for cross-utterance pairing)."""
    s = spk.strip().lower()
    if not s or s.startswith("unpaired:"):
        return False
    if s.startswith("doreco:") and s.count(":") == 1:
        return False
    if s.endswith(":unknown") or s.endswith("_audio") or "zenodo_1323561_jacrc_part1" in s or "zenodo_1286350_jacrc_part3" in s or "mugen-benchmark" in s:
        return False
    return True


def _load_paired_shard(shard_path: str, *, require_m33: bool = True) -> list[dict[str, Any]]:
    """Load one audio shard and attach its sidecar `spk_emb_f16` (and optional `m33_f16`)."""
    sc = _sidecar_path(shard_path)
    if not sc.is_file():
        return []
    recs = torch.load(shard_path, map_location="cpu", weights_only=False)
    tags = torch.load(sc, map_location="cpu", weights_only=False)
    spk_all = tags.get("spk_emb_f16")
    m33_all = tags.get("m33_f16")
    if spk_all is None or (require_m33 and m33_all is None):
        return []
    out: list[dict[str, Any]] = []
    inv_f0 = np.float32(1.0 / 16.0)
    for i, r in enumerate(recs):
        has_m = (m33_all is not None) and (i < len(m33_all)) and (m33_all[i] is not None)
        if require_m33 and not has_m:
            continue
        fq = r["f0_q16"].astype(np.float32) * inv_f0
        v = fq > 19.0
        f0 = np.where(v, fq, 120.0).astype(np.float16)
        out.append({
            "utt_id": r["utt_id"],
            "lane": r["lane"],
            "is_24k": r["lane"] != "lane_b_16k",
            "spk": str(r["spk_id"]),
            "n_frames": int(r["n_frames"]),
            "wav_i16": r["wav_i16"],
            "f0_f16": f0,
            "vf0": v,
            "spk_emb_f16": spk_all[i],
            "m33_f16": m33_all[i] if has_m else None,
        })
    return out


def load_val_jvs_from_shards(manifest_path: str | Path) -> list[dict[str, Any]]:
    """Load the unseen JVS 24 kHz validation set in exact `evaluate_and_render_auditions` format."""
    man = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    out: list[dict[str, Any]] = []
    for s in man["shards"].get("val_jvs_24k", []):
        for rec in _load_paired_shard(s["path"]):
            if rec["n_frames"] >= 100 and len(rec["wav_i16"]) >= 100 * HOP_24K and len(rec["m33_f16"]) >= 100:
                out.append(rec)
    return out


def _crop_real_record(rec: dict[str, Any], crop_f: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray | None, np.ndarray, np.ndarray, np.ndarray]:
    """Randomly crop `crop_f` frames from a full-length (1.4..8.0 s) real utterance."""
    inv_s = np.float32(1.0 / 32767.0)
    hop = HOP_24K if rec["is_24k"] else HOP_16K
    T = int(rec["n_frames"])
    has_m = rec.get("m33_f16") is not None
    if T >= crop_f:
        s0 = int(rng.integers(0, T - crop_f + 1))
        s1 = s0 + crop_f
        w = rec["wav_i16"][s0 * hop : s1 * hop].astype(np.float32) * inv_s
        m = rec["m33_f16"][s0:s1].astype(np.float32) if has_m else None
        f0 = rec["f0_f16"][s0:s1].astype(np.float32)
        vf = rec["vf0"][s0:s1]
    else:
        # Rare short clip (< crop_f): zero-pad cleanly to crop_f
        w = np.zeros(crop_f * hop, dtype=np.float32)
        m = np.zeros((crop_f, 33), dtype=np.float32) if has_m else None
        f0 = np.full(crop_f, 125.0, dtype=np.float32)
        vf = np.zeros(crop_f, dtype=np.bool_)
        w_raw = rec["wav_i16"][: T * hop].astype(np.float32) * inv_s
        w[: len(w_raw)] = w_raw
        if has_m and m is not None:
            m[:T] = rec["m33_f16"][:T].astype(np.float32)
        f0[:T] = rec["f0_f16"][:T].astype(np.float32)
        vf[:T] = rec["vf0"][:T]
    return w, m, f0, vf, rec["spk_emb_f16"].astype(np.float32)


def _crop_phonation_record(
    rec: dict[str, Any],
    crop_f: int,
    rng: np.random.Generator,
    *,
    peak_bias_prob: float = 0.65,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray, np.ndarray, np.ndarray]:
    """Crop from a rare-phonation record, biasing toward the highest-salience creak/breathy/whisper/falsetto window."""
    T = int(rec["n_frames"])
    m_full = rec.get("m33_f16")
    if T <= crop_f or m_full is None or float(rng.random()) >= peak_bias_prob:
        return _crop_real_record(rec, crop_f, rng)
    mf = m_full[:T].astype(np.float32)
    pr_01 = np.clip((mf[:, 20] + 1.0) * 0.5, 0.0, 1.0)
    ra = mf[:, 25]  # [-1, 1]
    dp_01 = np.clip((mf[:, 27] + 1.0) * 0.5, 0.0, 1.0)
    reg_01 = np.clip((mf[:, 29] + 1.0) * 0.5, 0.0, 1.0)
    asp_01 = np.clip((mf[:, 30] + 1.0) * 0.5, 0.0, 1.0)
    shim_01 = np.clip((mf[:, 32] + 1.0) * 0.5, 0.0, 1.0)
    active = (pr_01 > 0.12).astype(np.float32)
    sal = active * (2.2 * dp_01 + 2.0 * asp_01 + 0.9 * reg_01 + 0.7 * shim_01 + 1.1 * np.clip(0.45 - ra, 0.0, 1.0))
    cs = np.concatenate(([0.0], np.cumsum(sal)))
    win_scores = cs[crop_f:] - cs[:-crop_f]
    if len(win_scores) == 0 or float(win_scores.max()) <= 1e-5:
        return _crop_real_record(rec, crop_f, rng)
    best_s0 = int(np.argmax(win_scores))
    jitter = int(rng.integers(-6, 7))
    s0 = max(0, min(T - crop_f, best_s0 + jitter))
    s1 = s0 + crop_f
    inv_s = np.float32(1.0 / 32767.0)
    hop = HOP_24K if rec["is_24k"] else HOP_16K
    w = rec["wav_i16"][s0 * hop : s1 * hop].astype(np.float32) * inv_s
    m = mf[s0:s1]
    f0 = rec["f0_f16"][s0:s1].astype(np.float32)
    vf = rec["vf0"][s0:s1]
    return w, m, f0, vf, rec["spk_emb_f16"].astype(np.float32)


class StreamingRealAbSPrefetcher:
    """Async prefetcher yielding 1,000h clean real-human AbS batches for Stage 4-XL Teacher."""

    def __init__(
        self,
        manifest_path: str | Path,
        *,
        batch_size: int = 16,
        crop_f: int = 64,
        lane_a_prob: float = 0.50,
        workers: int = 2,
        seed: int = 20261209,
    ) -> None:
        man = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
        self.shards_a = [s["path"] for s in man["shards"].get("lane_a_24k", [])]
        self.shards_b = [s["path"] for s in man["shards"].get("lane_b_16k", [])]
        self.total_hours = float(man.get("total_train_hours", 0.0))
        self.bs = int(batch_size)
        self.crop_f = int(crop_f)
        self.lane_a_prob = float(lane_a_prob)
        self.q: queue.Queue = queue.Queue(maxsize=12)
        self.stop_ev = threading.Event()
        self.threads = [
            threading.Thread(target=self._run, args=(seed + i * 3571,), daemon=True)
            for i in range(workers)
        ]
        for th in self.threads:
            th.start()

    def _run(self, seed: int) -> None:
        rng = np.random.default_rng(seed)
        while not self.stop_ev.is_set():
            oa = list(self.shards_a); ob = list(self.shards_b)
            rng.shuffle(oa); rng.shuffle(ob)
            ia = ib = 0
            while not self.stop_ev.is_set() and (ia < len(oa) or ib < len(ob)):
                pool_a: list[dict[str, Any]] = []
                pool_b: list[dict[str, Any]] = []
                for _ in range(3):
                    if oa:
                        pool_a.extend(_load_paired_shard(oa[ia % len(oa)], require_m33=False))
                        ia += 1
                for _ in range(5):
                    if ob:
                        pool_b.extend(_load_paired_shard(ob[ib % len(ob)], require_m33=False))
                        ib += 1
                if not pool_a and not pool_b:
                    continue
                for _ in range(40):
                    if self.stop_ev.is_set():
                        break
                    use_a = bool(pool_a) and (float(rng.random()) < self.lane_a_prob or not pool_b)
                    rpool = pool_a if use_a else pool_b
                    hop = HOP_24K if use_a else HOP_16K
                    w_tgt = np.empty((self.bs, self.crop_f * hop), dtype=np.float32)
                    has_any_m = rpool[0].get("m33_f16") is not None
                    m_anc = np.empty((self.bs, self.crop_f, 33), dtype=np.float32) if has_any_m else None
                    f0_r = np.empty((self.bs, self.crop_f), dtype=np.float32)
                    vf_r = np.empty((self.bs, self.crop_f), dtype=np.bool_)
                    spk_r = np.empty((self.bs, 512), dtype=np.float32)
                    picks = rng.integers(0, len(rpool), size=self.bs)
                    for bi, ri in enumerate(picks):
                        w, m, f0, vf, spk = _crop_real_record(rpool[int(ri)], self.crop_f, rng)
                        w_tgt[bi], f0_r[bi], vf_r[bi], spk_r[bi] = w, f0, vf, spk
                        if m_anc is not None and m is not None:
                            m_anc[bi] = m
                        elif m_anc is not None:
                            m_anc = None
                    pack = {
                        "use_a": use_a,
                        "w_tgt": torch.from_numpy(w_tgt).pin_memory(),
                        "m_anc": torch.from_numpy(m_anc).pin_memory() if m_anc is not None else None,
                        "f0_r": torch.from_numpy(f0_r).pin_memory(),
                        "vf_r": torch.from_numpy(vf_r).pin_memory(),
                        "spk_r": torch.from_numpy(spk_r).pin_memory(),
                    }
                    while not self.stop_ev.is_set():
                        try:
                            self.q.put(pack, timeout=0.5)
                            break
                        except queue.Full:
                            continue

    def next_batch(self) -> dict[str, Any]:
        return self.q.get()

    def close(self) -> None:
        self.stop_ev.set()


class StreamingVocoderXLPrefetcher:
    """Drop-in replacement for `VocoderBatchPrefetcher` streaming over 1,000+ h Lane A + Lane B + physical Lane C."""

    def __init__(
        self,
        manifest_path: str | Path,
        phys_pool: list[dict[str, Any]],
        *,
        start_step: int,
        total_steps: int,
        crop_switch_step: int,
        gan_start: int,
        lane_c_every: int,
        bs_a: int,
        bs_b: int,
        bs_c: int,
        pin_memory: bool = True,
        seed: int = 20261202,
        phonation_pack_path: str = "",
        phonation_ratio_a: float = 0.28,
        phonation_ratio_b: float = 0.30,
        expressive_balance: bool = False,
    ) -> None:
        man = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
        raw_a = man["shards"].get("lane_a_24k", [])
        raw_b = man["shards"].get("lane_b_16k", [])
        if expressive_balance:
            # M27-style expressive/opera/dubbing/rare-IPA shard weighting (no corpus mutation!)
            a_boost = {"ucla_train": 2, "doreco": 2, "arabic_ar": 2, "persian_fa": 2}
            b_boost = {"ext_opera": 3, "ext_dubbing": 5, "ext_overtone_laryngeal": 8, "expresso": 2, "vocalset": 2}
            self.shards_a = []
            for s in raw_a:
                mult = max([1] + [a_boost.get(src, 1) for src in (s.get("sources") or [])])
                self.shards_a.extend([s["path"]] * mult)
            self.shards_b = []
            for s in raw_b:
                mult = max([1] + [b_boost.get(src, 1) for src in (s.get("sources") or [])])
                self.shards_b.extend([s["path"]] * mult)
            print(
                f"[VocoderStream] Expressive-balanced shards: LaneA {len(raw_a)}->{len(self.shards_a)} | LaneB {len(raw_b)}->{len(self.shards_b)}",
                flush=True,
            )
        else:
            self.shards_a = [s["path"] for s in raw_a]
            self.shards_b = [s["path"] for s in raw_b]
        self.phys_pool = phys_pool
        self.start_step = start_step
        self.total_steps = total_steps
        self.crop_switch_step = crop_switch_step
        self.gan_start = gan_start
        self.lane_c_every = lane_c_every
        self.bs_a = bs_a
        self.bs_b = bs_b
        self.bs_c = bs_c
        self.pin_memory = pin_memory
        self.seed = seed
        self.phon_a_by_cat: dict[str, list[dict[str, Any]]] = {}
        self.phon_a_cats: list[str] = []
        self.phon_b_list: list[dict[str, Any]] = []
        self.n_phon_a = 0
        self.n_phon_b = 0
        if phonation_pack_path and Path(phonation_pack_path).is_file():
            pp = torch.load(phonation_pack_path, map_location="cpu", weights_only=False)
            pa_list = pp.get("lane_a_phonation_24k", [])
            pb_list = pp.get("lane_b_whisper_16k", [])
            by_cat: dict[str, list[dict[str, Any]]] = defaultdict(list)
            for rec in pa_list:
                by_cat[str(rec.get("cat", "phon"))].append(rec)
            self.phon_a_by_cat = dict(by_cat)
            self.phon_a_cats = sorted(self.phon_a_by_cat.keys())
            self.phon_b_list = list(pb_list)
            if self.phon_a_cats:
                self.n_phon_a = max(1, min(self.bs_a // 2, int(round(self.bs_a * float(phonation_ratio_a)))))
            if self.phon_b_list:
                self.n_phon_b = max(1, min(self.bs_b // 2, int(round(self.bs_b * float(phonation_ratio_b)))))
            print(
                f"[VocoderStream] Rare-Phonation Pack loaded: 24k={len(pa_list)} ({len(self.phon_a_cats)} cats, {self.n_phon_a}/{self.bs_a} per A-batch) | "
                f"16k_whisper={len(pb_list)} ({self.n_phon_b}/{self.bs_b} per B-batch)",
                flush=True,
            )
        self.q: queue.Queue = queue.Queue(maxsize=12)
        self.stop_ev = threading.Event()
        self.th = threading.Thread(target=self._run, daemon=True)
        self.th.start()

    def _pin(self, arr: np.ndarray) -> torch.Tensor:
        t = torch.from_numpy(arr)
        return t.pin_memory() if self.pin_memory else t

    def _run(self) -> None:
        rng = np.random.default_rng(self.seed)
        oa = list(self.shards_a); ob = list(self.shards_b)
        rng.shuffle(oa); rng.shuffle(ob)
        ia = ib = 0

        def _refill_pools():
            nonlocal ia, ib, oa, ob
            pa: list[dict[str, Any]] = []
            pb: list[dict[str, Any]] = []
            for _ in range(4):
                if ia >= len(oa):
                    rng.shuffle(oa); ia = 0
                pa.extend(_load_paired_shard(oa[ia]))
                ia += 1
            for _ in range(6):
                if ib >= len(ob):
                    rng.shuffle(ob); ib = 0
                pb.extend(_load_paired_shard(ob[ib]))
                ib += 1
            by_a: dict[str, list[int]] = defaultdict(list)
            for idx, r in enumerate(pa):
                if _is_reliable_spk(r["spk"]):
                    by_a[r["spk"]].append(idx)
            by_b: dict[str, list[int]] = defaultdict(list)
            for idx, r in enumerate(pb):
                if _is_reliable_spk(r["spk"]):
                    by_b[r["spk"]].append(idx)
            return pa, by_a, pb, by_b

        # Double-buffered background shard loader eliminates disk-read stalls between shard rotations!
        pool_q: queue.Queue = queue.Queue(maxsize=2)

        def _pool_loader():
            while not self.stop_ev.is_set():
                nxt = _refill_pools()
                while not self.stop_ev.is_set():
                    try:
                        pool_q.put(nxt, timeout=0.5)
                        break
                    except queue.Full:
                        continue

        th_loader = threading.Thread(target=_pool_loader, daemon=True)
        th_loader.start()

        pool_a, by_a, pool_b, by_b = pool_q.get()
        batches_since_refill = 0

        for step in range(self.start_step + 1, self.total_steps + 1):
            if self.stop_ev.is_set():
                break
            if batches_since_refill >= 144:
                pool_a, by_a, pool_b, by_b = pool_q.get()
                batches_since_refill = 0
            batches_since_refill += 1

            crop_f = 100 if step >= self.crop_switch_step else 64
            use_c = (step >= self.gan_start) and (len(self.phys_pool) > 0) and (step % self.lane_c_every == 0)

            ya = np.empty((self.bs_a, crop_f * HOP_24K), dtype=np.float32)
            ma = np.empty((self.bs_a, crop_f, 33), dtype=np.float32)
            f0a = np.empty((self.bs_a, crop_f), dtype=np.float32)
            va = np.empty((self.bs_a, crop_f), dtype=np.float32)
            spka = np.empty((self.bs_a, 512), dtype=np.float32)
            n_gen_a = self.bs_a - self.n_phon_a
            for bi, idx in enumerate(rng.integers(0, len(pool_a), size=n_gen_a)):
                rec = pool_a[int(idx)]
                w, m, f0, vf, spk = _crop_real_record(rec, crop_f, rng)
                # Cross-utterance same-speaker timbre conditioning whenever available in shard group
                peers = by_a.get(rec["spk"], [])
                if len(peers) >= 2:
                    alt = peers[int(rng.integers(len(peers)))]
                    if alt == int(idx):
                        alt = peers[(peers.index(alt) + 1) % len(peers)]
                    spk = pool_a[alt]["spk_emb_f16"].astype(np.float32)
                ya[bi], ma[bi], f0a[bi], va[bi], spka[bi] = w, m, f0, vf.astype(np.float32), spk
            for k_ph in range(self.n_phon_a):
                bi = n_gen_a + k_ph
                cat = self.phon_a_cats[(step + k_ph) % len(self.phon_a_cats)]
                bucket = self.phon_a_by_cat[cat]
                rec = bucket[int(rng.integers(len(bucket)))]
                w, m, f0, vf, spk = _crop_phonation_record(rec, crop_f, rng)
                ya[bi], ma[bi], f0a[bi], va[bi], spka[bi] = w, m, f0, vf.astype(np.float32), spk
            # CRITICAL: shuffle Lane A so rare-phonation clips enter the GAN subbatch `[:gan_a]` proportionally!
            if self.n_phon_a > 0:
                pa = rng.permutation(self.bs_a)
                ya, ma, f0a, va, spka = ya[pa], ma[pa], f0a[pa], va[pa], spka[pa]

            yb = np.empty((self.bs_b, crop_f * HOP_16K), dtype=np.float32)
            mb = np.empty((self.bs_b, crop_f, 33), dtype=np.float32)
            f0b = np.empty((self.bs_b, crop_f), dtype=np.float32)
            vb = np.empty((self.bs_b, crop_f), dtype=np.float32)
            spkb = np.empty((self.bs_b, 512), dtype=np.float32)
            n_gen_b = self.bs_b - self.n_phon_b
            for bi, idx in enumerate(rng.integers(0, len(pool_b), size=n_gen_b)):
                rec = pool_b[int(idx)]
                w, m, f0, vf, spk = _crop_real_record(rec, crop_f, rng)
                peers = by_b.get(rec["spk"], [])
                if len(peers) >= 2:
                    alt = peers[int(rng.integers(len(peers)))]
                    if alt == int(idx):
                        alt = peers[(peers.index(alt) + 1) % len(peers)]
                    spk = pool_b[alt]["spk_emb_f16"].astype(np.float32)
                yb[bi], mb[bi], f0b[bi], vb[bi], spkb[bi] = w, m, f0, vf.astype(np.float32), spk
            for k_ph in range(self.n_phon_b):
                bi = n_gen_b + k_ph
                rec = self.phon_b_list[int(rng.integers(len(self.phon_b_list)))]
                w, m, f0, vf, spk = _crop_phonation_record(rec, crop_f, rng)
                yb[bi], mb[bi], f0b[bi], vb[bi], spkb[bi] = w, m, f0, vf.astype(np.float32), spk
            # CRITICAL: shuffle Lane B so 16 kHz whisper clips enter MRD-16k `[:gan_b]` proportionally!
            if self.n_phon_b > 0:
                pb = rng.permutation(self.bs_b)
                yb, mb, f0b, vb, spkb = yb[pb], mb[pb], f0b[pb], vb[pb], spkb[pb]

            if use_c:
                mc = np.empty((self.bs_c, crop_f, 33), dtype=np.float32)
                f0c = np.empty((self.bs_c, crop_f), dtype=np.float32)
                vc = np.empty((self.bs_c, crop_f), dtype=np.float32)
                spkc = np.empty((self.bs_c, 512), dtype=np.float32)
                for bi, pi in enumerate(rng.integers(0, len(self.phys_pool), size=self.bs_c)):
                    pr = self.phys_pool[int(pi)]
                    Tp = len(pr["f0_f16"])
                    s0 = int(rng.integers(0, max(1, Tp - crop_f + 1)))
                    mc[bi] = pr["m33_f16"][s0 : s0 + crop_f].astype(np.float32)
                    f0c[bi] = pr["f0_f16"][s0 : s0 + crop_f].astype(np.float32)
                    vc[bi] = pr["vf0"][s0 : s0 + crop_f].astype(np.float32)
                    # Pair physical M33 with a real studio speaker embedding from pool_a
                    spkc[bi] = pool_a[int(rng.integers(len(pool_a)))]["spk_emb_f16"].astype(np.float32)
                m_all = np.concatenate([ma, mb, mc], axis=0)
                f0_all = np.concatenate([f0a, f0b, f0c], axis=0)
                v_all = np.concatenate([va, vb, vc], axis=0)
                spk_all = np.concatenate([spka, spkb, spkc], axis=0)
            else:
                m_all = np.concatenate([ma, mb], axis=0)
                f0_all = np.concatenate([f0a, f0b], axis=0)
                v_all = np.concatenate([va, vb], axis=0)
                spk_all = np.concatenate([spka, spkb], axis=0)

            pack = {
                "crop_f": crop_f,
                "use_c": use_c,
                "ya": self._pin(ya),
                "yb": self._pin(yb),
                "m_all": self._pin(m_all),
                "f0_all": self._pin(f0_all),
                "v_all": self._pin(v_all),
                "spk_all": self._pin(spk_all),
            }
            while not self.stop_ev.is_set():
                try:
                    self.q.put((step, pack), timeout=0.5)
                    break
                except queue.Full:
                    continue

    def next_batch(self) -> tuple[int, dict[str, Any]]:
        item = self.q.get()
        if isinstance(item, tuple) and len(item) == 2 and item[0] == "__ERR__":
            raise RuntimeError(f"StreamingVocoderXLPrefetcher worker error: {item[1]}")
        return item

    def close(self) -> None:
        self.stop_ev.set()


class StreamingRealStudentPrefetcher:
    """Async prefetcher yielding 1,000h real-human waveforms + F0 for Stage 6-XL Student distillation."""

    def __init__(
        self,
        manifest_path: str | Path,
        *,
        batch_size: int = 32,
        crop_f: int = 100,
        workers: int = 2,
        load_m33: bool = True,
        seed: int = 20261211,
    ) -> None:
        man = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
        self.shards = [(s["path"], True) for s in man["shards"].get("lane_a_24k", [])] + [
            (s["path"], False) for s in man["shards"].get("lane_b_16k", [])
        ]
        self.total_hours = float(man.get("total_train_hours", 0.0))
        self.bs = int(batch_size)
        self.crop_f = int(crop_f)
        self.load_m33 = bool(load_m33)
        self.q: queue.Queue = queue.Queue(maxsize=12)
        self.stop_ev = threading.Event()
        self.threads = [
            threading.Thread(target=self._run, args=(seed + i * 6133,), daemon=True)
            for i in range(workers)
        ]
        for th in self.threads:
            th.start()

    @staticmethod
    def _load_audio_only_shard(shard_path: str) -> list[dict[str, Any]]:
        recs = torch.load(shard_path, map_location="cpu", weights_only=False)
        inv_f0 = np.float32(1.0 / 16.0)
        out: list[dict[str, Any]] = []
        for r in recs:
            fq = r["f0_q16"].astype(np.float32) * inv_f0
            v = fq > 19.0
            out.append({
                "is_24k": r["lane"] != "lane_b_16k",
                "n_frames": int(r["n_frames"]),
                "wav_i16": r["wav_i16"],
                "f0_f16": np.where(v, fq, 125.0).astype(np.float16),
                "vf0": v,
                "spk_emb_f16": np.zeros(512, dtype=np.float16),
                "m33_f16": None,
            })
        return out

    def _run(self, seed: int) -> None:
        rng = np.random.default_rng(seed)
        while not self.stop_ev.is_set():
            order = list(self.shards)
            rng.shuffle(order)
            for s0 in range(0, len(order), 6):
                if self.stop_ev.is_set():
                    break
                p24, p16 = [], []
                for sp, is_24k in order[s0 : s0 + 6]:
                    recs = _load_paired_shard(sp) if self.load_m33 else self._load_audio_only_shard(sp)
                    if recs:
                        (p24 if is_24k else p16).extend(recs)
                if not p24 and not p16:
                    continue
                for _ in range(140):
                    if self.stop_ev.is_set():
                        break
                    use_24 = bool(p24) and (float(rng.random()) < 0.35 or not p16)
                    pool = p24 if use_24 else p16
                    hop = HOP_24K if use_24 else HOP_16K
                    w_np = np.zeros((self.bs, self.crop_f * hop), dtype=np.float32)
                    m_np = np.zeros((self.bs, self.crop_f, 33), dtype=np.float32) if self.load_m33 else None
                    f0_np = np.full((self.bs, self.crop_f), 125.0, dtype=np.float32)
                    vf_np = np.zeros((self.bs, self.crop_f), dtype=np.bool_)
                    for bi, ri in enumerate(rng.integers(0, len(pool), size=self.bs)):
                        r = pool[int(ri)]
                        w, m, f0, vf, _ = _crop_real_record(r, self.crop_f, rng)
                        w_np[bi], f0_np[bi], vf_np[bi] = w, f0, vf
                        if m_np is not None and m is not None:
                            m_np[bi] = m
                    pack = {
                        "is_24k": use_24,
                        "waves": torch.from_numpy(w_np).pin_memory(),
                        "t_m33": torch.from_numpy(m_np).pin_memory() if m_np is not None else None,
                        "f0": torch.from_numpy(f0_np).pin_memory(),
                        "vf0": torch.from_numpy(vf_np).pin_memory(),
                    }
                    while not self.stop_ev.is_set():
                        try:
                            self.q.put(pack, timeout=0.5)
                            break
                        except queue.Full:
                            continue

    def next_batch(self) -> dict[str, Any]:
        return self.q.get()

    def close(self) -> None:
        self.stop_ev.set()

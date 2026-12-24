"""sculptor/kg/query.py — the KG read surface the diagnoser/editor consumes.

Entry points:
  * query_techniques(failure_modes, domain_filter=None, top_k=5,
                      extra_failure_node_ids=None)
      Graph walk. For each named failure mode (plus any already-resolved
      FailureMode node ids passed via `extra_failure_node_ids` — e.g. from
      `resolve_failure_modes_semantic`), list techniques that ADDRESS it
      (optionally restricted to techniques whose papers EVALUATE_ON an env
      whose tags include `domain_filter`).

  * query_semantic(text, top_k=5)
      Sentence-transformer cosine similarity against cached Technique
      description embeddings. Embeddings are populated lazily and persisted
      via `SculptorKG.set_embedding`.

  * resolve_failure_modes_semantic(store, descriptors, top_k_per=2,
                                    min_similarity=0.45)
      Sentence-transformer cosine similarity between free-text failure
      descriptors and cached FailureMode name+description embeddings —
      the semantic counterpart to `_resolve_failure_modes`'s fixed-enum
      fuzzy resolution. Returns FailureMode node ids for use as
      `query_techniques`'s `extra_failure_node_ids`.

  * cite(arxiv_id) -> str
      Short human-facing citation string.

`query_techniques` / `query_semantic` return `TechniqueMatch` dataclasses so
the downstream editor sees a uniform shape regardless of which path
produced the candidate.
"""

from __future__ import annotations

import logging
import math
import os
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Optional

log = logging.getLogger(__name__)

from sculptor.kg.schema import (
    Environment,
    FailureMode,
    Paper,
    Relation,
    Technique,
    make_failure_mode_id,
)
from sculptor.kg.store import SculptorKG


EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


#: Default cosine floor for PROMPT-FEEDING semantic queries (§Ship 31).
#: Below ~0.35 the match is tangential and Claude dutifully cites it
#: anyway (CONTEXT 2026-04-22 Issue G). edit.py adopted this in Ship 8;
#: diagnose/decompose now share the same constant — an unfloored
#: query_semantic is for exploration tools only, never for prompts.
DEFAULT_MIN_PROMPT_SIMILARITY = 0.35

#: §Agentic-data upgrade 2 (usage-based enrichment): cap on the
#: useful_citations ranking boost. Retrieval must stay RELEVANCE-dominated
#: — a technique cited in ten past "helped" edits is a mild tie-breaker
#: signal, not grounds to outrank something the current failure/behavior
#: text actually matches. 0.05 is small next to the ~0.35-1.0 range of a
#: real relevance/similarity score, and log1p makes the boost diminish
#: fast (citation count 1 -> ~0.007, 10 -> ~0.024, 100 -> ~0.046,
#: asymptoting at the 0.05 cap) so no amount of accumulated usage can ever
#: let a barely-relevant technique leapfrog a strongly-relevant one.
USEFUL_CITATION_BOOST_CAP = 0.05
_USEFUL_CITATION_BOOST_SCALE = 0.01


def _citation_boost(useful_citations: int) -> float:
    """CAPPED ranking boost from usage history. Applied to the score used
    for ORDERING only — never to gate/floor thresholds, which must be
    checked on the raw relevance/similarity score before this is added
    (otherwise a below-floor match could be boosted back above it)."""
    if not useful_citations or useful_citations <= 0:
        return 0.0
    return min(
        USEFUL_CITATION_BOOST_CAP,
        _USEFUL_CITATION_BOOST_SCALE * math.log1p(useful_citations),
    )


#: §KG-retrieval fix 4 (outcome-stats ranking): cap on the per-FailureMode
#: helped/regressed ranking adjustment — same "small, ORDERING-only tie-
#: breaker" contract as `USEFUL_CITATION_BOOST_CAP` above, deliberately
#: scaled a bit larger (0.15 vs 0.05) because this signal is SCOPED to the
#: queried failure mode(s) rather than a global usage count, so it is a
#: more targeted (and thus more trustworthy) tie-breaker.
OUTCOME_STATS_ADJUSTMENT_CAP = 0.15
_OUTCOME_STATS_ADJUSTMENT_SCALE = 0.03


def _outcome_stats_adjustment(
    outcome_stats: dict | None, queried_failure_mode_ids: set[str],
) -> float:
    """Net helped-minus-regressed signal from THIS project's own RunCase
    verdicts, restricted to the failure mode(s) actually being queried
    (`query_techniques`'s enum-resolved + `extra_failure_node_ids`).
    Applied to the ORDERING score only, alongside `_citation_boost` — never
    to a similarity floor. Deterministic: a technique with no recorded
    stats for the queried failure modes returns 0.0 (no behavior change)."""
    if not outcome_stats or not queried_failure_mode_ids:
        return 0.0
    net = 0
    for fm_id in queried_failure_mode_ids:
        entry = outcome_stats.get(fm_id)
        if not entry:
            continue
        net += int(entry.get("helped", 0) or 0) - int(entry.get("regressed", 0) or 0)
    return max(
        -OUTCOME_STATS_ADJUSTMENT_CAP,
        min(OUTCOME_STATS_ADJUSTMENT_CAP, _OUTCOME_STATS_ADJUSTMENT_SCALE * net),
    )


# ── Result shape ────────────────────────────────────────────────────────────
@dataclass
class TechniqueMatch:
    technique: Technique
    description: str
    paper_citation: str
    evidence: str
    relevance_score: float
    matched_on: list[str] = field(default_factory=list)  # diag: why it matched
    source_paper_ids: list[str] = field(default_factory=list)


@dataclass
class PaperMatch:
    paper: Paper
    relevance_score: float


# ── cite() ──────────────────────────────────────────────────────────────────
def cite(arxiv_id: str, *, store: SculptorKG | None = None) -> str:
    """Short human-facing citation string for a paper by arxiv_id.

    Format: 'Author et al. (Year). Title. arXiv:<id>'
    """
    owns_store = store is None
    store = store or SculptorKG()
    try:
        arxiv_id = arxiv_id.strip()
        paper = store.get_node(f"paper:{arxiv_id}")
        if not isinstance(paper, Paper):
            return f"arXiv:{arxiv_id} (unknown)"
        if paper.authors:
            first = paper.authors[0].split(",")[0].split(" ")[-1]  # surname best-effort
            author_part = f"{first} et al." if len(paper.authors) > 1 else first
        else:
            author_part = "Unknown"
        year_part = f" ({paper.year})" if paper.year else ""
        title = paper.title.rstrip(".")
        return f"{author_part}{year_part}. {title}. arXiv:{paper.arxiv_id}"
    finally:
        if owns_store:
            store.close()


# ── query_techniques ────────────────────────────────────────────────────────
def _resolve_failure_modes(
    store: SculptorKG, names: list[str]
) -> dict[str, FailureMode]:
    """Map the caller's strings onto FailureMode nodes: exact slug,
    then full-phrase containment, then a SCORED token fallback.

    §Ship 31 grounding fix: the old fallback accepted the FIRST node
    matching ANY single token — with 325 FailureModes,
    "reward_saturation" resolved to an effectively arbitrary node
    containing the word "reward", silently mis-grounding
    query_techniques. Now: candidates are ranked by matched-token
    count (full-phrase hits rank above all token hits), a token
    fallback requires a MAJORITY of the target's tokens, and ties
    break deterministically by (name length, name) — tightest match
    wins, ordering is stable across runs.
    """
    all_fm: list[FailureMode] = store.find_nodes(kind=FailureMode.kind)  # type: ignore[assignment]
    all_fm = sorted(all_fm, key=lambda f: ((f.name or ""), f.id))
    out: dict[str, FailureMode] = {}
    for raw in names:
        slug_id = make_failure_mode_id(raw)
        hit = store.get_node(slug_id)
        if isinstance(hit, FailureMode):
            out[raw] = hit
            continue
        target = raw.lower().replace("_", " ").replace("-", " ").strip()
        tokens = [t for t in target.split() if t]
        if not tokens:
            continue
        need = max(1, (len(tokens) + 1) // 2)   # majority of tokens
        best: Optional[FailureMode] = None
        best_key: tuple = ()
        for fm in all_fm:
            hay = f"{fm.name} {fm.description}".lower()
            phrase = target in hay
            n_tok = sum(1 for t in tokens if t in hay)
            if not phrase and n_tok < need:
                continue
            # Rank: phrase match beats token matches; more tokens beat
            # fewer; shorter (tighter) names beat longer. Remaining
            # ties go to the alphabetically-first node — all_fm is
            # name-sorted and `>` is strict, so the first seen wins.
            key = (1 if phrase else 0, n_tok, -len(fm.name or ""))
            if best is None or key > best_key:
                best, best_key = fm, key
        if best is not None:
            out[raw] = best
    return out


def _normalize_domain_tag(value: str) -> str:
    import re
    return re.sub(r"_+", "_", re.sub(
        r"[^a-z0-9]+", "_", value.strip().lower())).strip("_")


def _domain_tags_compatible(a: str, b: str) -> bool:
    # Normalize spaces/hyphens/underscores and allow a taxonomy's qualified
    # child (`continuous_locomotion`) to match its head tag (`locomotion`).
    return (a == b or a.endswith("_" + b) or b.endswith("_" + a))


def _paper_touches_domain(
    store: SculptorKG, paper_id: str, domain: str
) -> bool:
    """True if this paper has an EVALUATES_ON edge to an Environment whose tags
    include the domain string (case-insensitive)."""
    if not domain:
        return True
    target = _normalize_domain_tag(domain)
    for _, env_id in store.neighbors(paper_id, relation=Relation.EVALUATES_ON, direction="out"):
        env = store.get_node(env_id)
        if isinstance(env, Environment):
            tags = [_normalize_domain_tag(t) for t in env.tags]
            name = _normalize_domain_tag(env.name)
            if any(_domain_tags_compatible(target, tag) for tag in tags) or target in name:
                return True
    return False


def _edge_supports(data: dict[str, Any] | None) -> dict[str, str]:
    """Normalize legacy single-source and new corroborating edge data."""
    data = data or {}
    out: dict[str, str] = {}
    for support in data.get("supports", []) or []:
        if not isinstance(support, dict):
            continue
        pid = str(support.get("source_paper_id") or "")
        if pid:
            out[pid] = str(support.get("evidence") or "")
    legacy_pid = str(data.get("source_paper_id") or "")
    if legacy_pid:
        out.setdefault(legacy_pid, str(data.get("evidence") or ""))
    return out


def query_techniques(
    failure_modes: list[str],
    domain_filter: str | None = None,
    top_k: int = 5,
    *,
    store: SculptorKG | None = None,
    extra_failure_node_ids: list[str] | None = None,
) -> list[TechniqueMatch]:
    """Techniques that ADDRESS any of `failure_modes`, optionally filtered by
    the domain tag of the introducing paper's evaluation environment.

    `extra_failure_node_ids`: additional FailureMode node ids (already
    resolved — e.g. via `resolve_failure_modes_semantic` matching free-text
    failure descriptors) merged in alongside the enum-resolved nodes from
    `failure_modes`, before the ADDRESSES walk below. Deduped by node id;
    unknown / non-FailureMode ids are silently skipped. Ranking is
    otherwise unchanged — a technique simply gets credit for however many
    FailureMode nodes it addresses, enum- or descriptor-resolved alike.

    Ranking: more matched failure modes first, then introducing paper's year
    (newer first), then technique name.
    """
    owns_store = store is None
    store = store or SculptorKG()
    try:
        fm_map = _resolve_failure_modes(store, failure_modes)
        if extra_failure_node_ids:
            existing_ids = {fm.id for fm in fm_map.values()}
            for node_id in extra_failure_node_ids:
                if not node_id or node_id in existing_ids:
                    continue
                node = store.get_node(node_id)
                if isinstance(node, FailureMode):
                    fm_map[node_id] = node
                    existing_ids.add(node_id)
        if not fm_map:
            return []
        # §KG-retrieval fix 4: the full set of FailureMode ids this call is
        # querying for (enum-resolved ∪ extra_failure_node_ids) — used
        # below to scope the outcome-stats ranking adjustment to what was
        # actually asked about, not a technique's stats against every
        # failure mode it has ever touched.
        queried_fm_ids = {fm.id for fm in fm_map.values()}

        # For each FailureMode, find all Techniques with ADDRESSES edges into it.
        # (Edge direction: Technique -> FailureMode.)
        tech_hits: dict[str, dict[str, Any]] = {}
        for raw, fm in fm_map.items():
            for edge, tech_id in store.neighbors(
                fm.id, relation=Relation.ADDRESSES, direction="in"
            ):
                tech = store.get_node(tech_id)
                if not isinstance(tech, Technique):
                    continue
                bucket = tech_hits.setdefault(tech_id, {
                    "technique": tech,
                    "matched_raw": set(),
                    "matched_fms": set(),
                    "evidence": "",
                    "source_paper_ids": set(),
                    "support_by_paper": {},
                })
                bucket["matched_raw"].add(raw)
                bucket["matched_fms"].add(fm.name)
                if not bucket["evidence"] and edge.data.get("evidence"):
                    bucket["evidence"] = edge.data["evidence"]
                for src, evidence in _edge_supports(edge.data).items():
                    bucket["source_paper_ids"].add(src)
                    old = bucket["support_by_paper"].get(src, "")
                    if len(evidence) > len(old):
                        bucket["support_by_paper"][src] = evidence

        # Resolve introducing paper(s) via INTRODUCES inbound edges; fall back
        # to whichever paper provided the ADDRESSES edge.
        results: list[TechniqueMatch] = []
        for tech_id, bucket in tech_hits.items():
            tech: Technique = bucket["technique"]
            intro_papers: list[Paper] = []
            for _, paper_id in store.neighbors(
                tech_id, relation=Relation.INTRODUCES, direction="in"
            ):
                p = store.get_node(paper_id)
                if isinstance(p, Paper):
                    intro_papers.append(p)
            if not intro_papers:
                for pid in bucket["source_paper_ids"]:
                    p = store.get_node(pid)
                    if isinstance(p, Paper):
                        intro_papers.append(p)

            support_papers: list[Paper] = []
            for pid in bucket["source_paper_ids"]:
                p = store.get_node(pid)
                if isinstance(p, Paper):
                    support_papers.append(p)
            citation_candidates = support_papers or intro_papers
            if domain_filter:
                citation_candidates = [
                    p for p in citation_candidates
                    if _paper_touches_domain(store, p.id, domain_filter)
                ]
                if not citation_candidates:
                    continue

            # Citation and evidence MUST come from the same supporting paper.
            # The former newest-introducing-paper rule could put a 2025
            # citation beside a claim/evidence recorded from a 2020 paper.
            newest_paper = max(
                citation_candidates,
                key=lambda p: (p.year or 0, p.arxiv_id), default=None)
            citation = cite(newest_paper.arxiv_id, store=store) if newest_paper else "(unknown paper)"
            evidence = (
                bucket["support_by_paper"].get(newest_paper.id, "")
                if newest_paper else "") or bucket["evidence"]

            score = float(len(bucket["matched_fms"]))
            if newest_paper and newest_paper.year:
                # Tiny tie-breaker so newer papers rank higher at the same score.
                score += min((newest_paper.year - 2000) / 1000.0, 0.05)
            # §Agentic-data upgrade 2: capped usage-based boost, ORDERING only.
            # query_techniques has no similarity floor to protect (the graph
            # walk is a hard ADDRESSES-edge match, not a threshold), so the
            # boost is simply added to the tie-break score here.
            score += _citation_boost(tech.useful_citations)
            # §KG-retrieval fix 4: capped outcome-stats adjustment, ORDERING
            # only — same rationale as the citation boost above.
            score += _outcome_stats_adjustment(
                getattr(tech, "outcome_stats", None), queried_fm_ids)

            results.append(TechniqueMatch(
                technique=tech,
                description=tech.description,
                paper_citation=citation,
                evidence=evidence,
                relevance_score=score,
                matched_on=sorted(bucket["matched_fms"]),
                source_paper_ids=sorted(bucket["source_paper_ids"]),
            ))

        results.sort(
            key=lambda m: (-m.relevance_score, m.technique.name.lower()))
        return results[:top_k]
    finally:
        if owns_store:
            store.close()


# ── Semantic query ──────────────────────────────────────────────────────────
_EMBEDDER_CACHE: dict[str, Any] = {}
# Serializes concurrent first-time loads of the SentenceTransformer model.
# The reward-sculptor-ui's Ship-10 prewarm hook fires a background
# `_load_embedder` at uvicorn boot AND the reward-prompt worker thread
# calls `_get_embedder` when processing a user edit. Without this lock,
# two threads enter `SentenceTransformer(...)` concurrently on a cold
# cache; on WSL2 the huggingface_hub cache `FileLock` + torch CUDA init
# combination deadlocks under that race (observed symptom: reward-prompt
# hangs indefinitely at the KG preview step, times out at 300s). The
# lock lets the prewarm hold exclusive access while loading; the worker
# waits, then reads the cached embedder on the second pass.
_EMBEDDER_LOAD_LOCK = threading.Lock()

#: Device for every embedding (`cpu`, `mps`, `cuda`, `cuda:1`, ...). Unset, the
#: resident model lives on the CPU: it answers one short text at a time, where
#: an accelerator is no faster but keeps its memory for the life of the process
#: (about 1 GB on Apple silicon; on CUDA, memory that training could use).
EMBED_DEVICE_ENV = "SCULPTOR_EMBED_DEVICE"
#: From this many texts, borrowing the accelerator repays loading a second copy.
_BULK_MIN_TEXTS = 128
# One bulk job at a time, so at most one accelerator copy exists. Queries never
# take this lock: they keep using the resident model while a bulk job runs.
_BULK_LOCK = threading.Lock()


def _device_override() -> str | None:
    return os.environ.get(EMBED_DEVICE_ENV, "").strip() or None


def _load_model(model_name: str, device: str):
    """Construct the model on `device`. Callers hold `_EMBEDDER_LOAD_LOCK`.

    Uses `local_files_only=True` when the model is already in the HF
    cache. This bypasses huggingface_hub's httpx-based HEAD request
    for cache freshness, which started hanging indefinitely on WSL2
    after a recent `huggingface_hub` update (observed as a 5-minute
    reward-prompt hang, 2026-04-23). Offline load takes ~4 s on warm
    cache vs. >5 min hang with the network check. Falls back to
    online mode if the cache is empty (fresh install).
    """
    from sentence_transformers import SentenceTransformer

    _t0 = time.time()
    try:
        log.info(
            "loading sentence-transformer %r on %s (local_files_only=True)",
            model_name, device,
        )
        embedder = SentenceTransformer(
            model_name, device=device, local_files_only=True)
        log.info(
            "loaded sentence-transformer %r from cache in %.1fs",
            model_name, time.time() - _t0,
        )
    except (OSError, ValueError) as e:
        # Cache miss — fall back to online load. This pays the
        # download cost (one-time per model) but also re-exposes
        # the WSL2 httpx-hang risk. `SCULPTOR_HF_NO_NETWORK=1`
        # forces offline-only and surfaces the cache-miss as an
        # error so CI / repeatable environments fail fast instead
        # of hanging.
        if os.environ.get("SCULPTOR_HF_NO_NETWORK") == "1":
            raise
        log.warning(
            "local-only load failed (%s); falling back to online "
            "download for %r", type(e).__name__, model_name,
        )
        _t0 = time.time()
        embedder = SentenceTransformer(model_name, device=device)
        log.info(
            "downloaded + loaded sentence-transformer %r in %.1fs",
            model_name, time.time() - _t0,
        )
    return embedder


def _get_embedder(model_name: str = EMBEDDING_MODEL):
    """Lazy-load and memoize the resident SentenceTransformer model, on the
    CPU unless `SCULPTOR_EMBED_DEVICE` names another device.

    Thread-safe: concurrent callers (prewarm + reward-prompt worker)
    serialize on `_EMBEDDER_LOAD_LOCK` so only one thread invokes
    `SentenceTransformer(...)`. Subsequent callers read the cached
    embedder without taking the lock (fast path).
    """
    # Fast path — module-level dict reads are atomic under the GIL.
    cached = _EMBEDDER_CACHE.get(model_name)
    if cached is not None:
        return cached
    # Slow path — serialize first-time loads.
    with _EMBEDDER_LOAD_LOCK:
        cached = _EMBEDDER_CACHE.get(model_name)
        if cached is not None:
            return cached
        embedder = _load_model(model_name, _device_override() or "cpu")
        _EMBEDDER_CACHE[model_name] = embedder
        return embedder


def _encode_on_accelerator(texts: list[str], model_name: str, device: str):
    """Embed `texts` with a temporary model on `device`, then free it.
    Returns None when the device cannot do the job (for example, out of
    memory while a run is training)."""
    import torch

    model = vecs = None
    with _BULK_LOCK:
        try:
            with _EMBEDDER_LOAD_LOCK:
                model = _load_model(model_name, device)
            vecs = model.encode(texts, normalize_embeddings=True)
        except Exception as e:  # noqa: BLE001 — the CPU model can do the job
            log.warning(
                "embedding %d texts on %s failed (%s: %s); using the CPU",
                len(texts), device, type(e).__name__, e,
            )
        if model is not None:
            # The module sits in reference cycles, so `del` alone would keep
            # the weights on the device until some later garbage collection.
            model.to("meta")
        backend = getattr(torch, device.partition(":")[0], None)
        if hasattr(backend, "empty_cache"):
            backend.empty_cache()
    return vecs


def _embed_texts(texts: list[str], model_name: str = EMBEDDING_MODEL):
    """Embed many texts: a large batch borrows the default accelerator when
    there is one, everything else runs on the resident model."""
    embedder = _get_embedder(model_name)
    if len(texts) >= _BULK_MIN_TEXTS and _device_override() is None:
        from sentence_transformers.util import get_device_name

        device = get_device_name()
        if device != "cpu":
            vecs = _encode_on_accelerator(texts, model_name, device)
            if vecs is not None:
                return vecs
    return embedder.encode(texts, normalize_embeddings=True)


def _embed_text(text: str, model_name: str = EMBEDDING_MODEL):
    import numpy as np

    embedder = _get_embedder(model_name)
    vec = embedder.encode(text, normalize_embeddings=True)
    return np.asarray(vec, dtype=np.float32)


def technique_embed_text(t: Technique) -> str:
    """Canonical embed-text for a Technique — the SINGLE definition both
    the embedding writer and the staleness check hash against."""
    return f"{t.name}. {t.description}".strip(". ")


def failure_mode_embed_text(m: FailureMode) -> str:
    """Canonical embed-text for a FailureMode (see technique_embed_text)."""
    return f"{m.name}. {m.description}".strip(". ")


def paper_embed_text(p: Paper) -> str:
    """Canonical authoring/research retrieval text for a Paper."""
    tags = ", ".join(p.tags)
    return (
        f"{p.title}. {p.abstract} Applicability: {p.rationale}. Tags: {tags}"
    ).strip(". ")


def _ensure_paper_embeddings(
    store: SculptorKG, model_name: str = EMBEDDING_MODEL,
) -> list[tuple[Paper, Any]]:
    papers: list[Paper] = store.find_nodes(kind=Paper.kind)  # type: ignore[assignment]
    return ensure_embeddings(
        store, papers, paper_embed_text, model_name, label="Paper")


def ensure_embeddings(
    store: SculptorKG,
    nodes: list[Any],
    text_fn,
    model_name: str = EMBEDDING_MODEL,
    *,
    label: str = "node",
) -> list[tuple[Any, Any]]:
    """Shared lazy embedding pool: embed nodes whose vector is MISSING or
    STALE (text changed since the vector was cached — extraction merges
    enrich descriptions, case verdicts are re-attributed on resume), stamp
    trust-once hashes onto pre-hash rows, return (node, vector) for every
    node with a vector.

    §Phase-0 hardening 2026-07-18: replaces the three copy-pasted
    `_ensure_*_embeddings` bodies whose `has_embedding`-only check served
    stale geometry forever after a node's text changed."""
    import numpy as np

    _t0 = time.time()
    need: list[tuple[Any, str]] = []
    for n in nodes:
        text = text_fn(n)
        if not text:
            continue
        status = store.embedding_status(n.id, model_name, text)
        if status == "unhashed":
            # Pre-hash row: trust the cached vector once, start tracking.
            store.backfill_embedding_hash(n.id, model_name, text)
        elif status in ("missing", "stale"):
            need.append((n, text))
    log.info(
        "kg.query: embedding scan (%s): %d of %d to (re)embed in %.2fs",
        label, len(need), len(nodes), time.time() - _t0,
    )
    if need:
        _t0 = time.time()
        vecs = np.asarray(
            _embed_texts([t for _, t in need], model_name), dtype=np.float32)
        log.info(
            "kg.query: embedding %d %s texts took %.2fs",
            len(need), label, time.time() - _t0,
        )
        for (n, text), v in zip(need, vecs):
            store.set_embedding(n.id, model_name, v, text=text)

    out: list[tuple[Any, Any]] = []
    for n in nodes:
        v = store.get_embedding(n.id, model_name)
        if v is not None:
            out.append((n, v))
    return out


def _ensure_technique_embeddings(
    store: SculptorKG, model_name: str = EMBEDDING_MODEL
) -> list[tuple[Technique, Any]]:
    """Staleness-aware Technique embedding pool (see ensure_embeddings)."""
    techniques: list[Technique] = store.find_nodes(kind=Technique.kind)  # type: ignore[assignment]
    return ensure_embeddings(
        store, techniques, technique_embed_text, model_name,
        label="Technique")


def _ensure_failure_mode_embeddings(
    store: SculptorKG, model_name: str = EMBEDDING_MODEL
) -> list[tuple[FailureMode, Any]]:
    """Staleness-aware FailureMode embedding pool (see ensure_embeddings)."""
    modes: list[FailureMode] = store.find_nodes(kind=FailureMode.kind)  # type: ignore[assignment]
    return ensure_embeddings(
        store, modes, failure_mode_embed_text, model_name,
        label="FailureMode")


#: Default cosine floor for descriptor->FailureMode resolution
#: (§KG-retrieval fix 2). Higher than DEFAULT_MIN_PROMPT_SIMILARITY
#: (0.35) because a false-positive FailureMode match feeds
#: query_techniques's ADDRESSES walk and can pull in unrelated
#: techniques — descriptor resolution should stay conservative.
DEFAULT_MIN_DESCRIPTOR_SIMILARITY = 0.45


def resolve_failure_modes_semantic(
    store: SculptorKG,
    descriptors: list[str],
    *,
    top_k_per: int = 2,
    min_similarity: float = DEFAULT_MIN_DESCRIPTOR_SIMILARITY,
    model_name: str = EMBEDDING_MODEL,
) -> list[str]:
    """Embedding-match free-text failure descriptors onto FailureMode node
    ids — the semantic counterpart to `_resolve_failure_modes`'s fixed-enum
    fuzzy resolution.

    For each descriptor, ranks all FailureModes by cosine similarity
    between the descriptor text and `"{name}. {description}"`, keeping up
    to `top_k_per` above `min_similarity`. Results across all descriptors
    are deduped by node id (first-seen order). Returns `[]` when
    `descriptors` is empty, the KG has no FailureMode embeddings, or
    nothing clears the floor — the same best-effort, never-internally-
    guarded shape as `query_semantic` (a broken/missing embedder raises
    through to the caller, which is expected to guard it exactly like it
    guards `query_semantic`).
    """
    import numpy as np

    if not descriptors:
        return []
    pool = _ensure_failure_mode_embeddings(store, model_name)
    if not pool:
        return []

    seen: set[str] = set()
    out: list[str] = []
    for desc in descriptors:
        text = str(desc or "").strip()
        if not text:
            continue
        qv = _embed_text(text, model_name)
        scored = []
        for fm, v in pool:
            sim = float(np.dot(qv, v))
            if sim < min_similarity:
                continue
            scored.append((sim, fm))
        scored.sort(key=lambda x: -x[0])
        for _, fm in scored[:top_k_per]:
            if fm.id in seen:
                continue
            seen.add(fm.id)
            out.append(fm.id)
    return out


def query_semantic(
    text: str,
    top_k: int = 5,
    *,
    store: SculptorKG | None = None,
    model_name: str = EMBEDDING_MODEL,
    min_similarity: float = 0.0,
) -> list[TechniqueMatch]:
    """Rank Techniques by cosine similarity between `text` and their descriptions.

    `min_similarity`: floor for the cosine score (0.0 by default →
    return top-k regardless). Prompt-edit callers should pass ~0.35 to
    filter out tangentially-related matches — the KG's 46-paper seed is
    locomotion-heavy, so a Cartpole query otherwise returns the 5
    closest humanoid papers at sim=0.1-0.3 and Claude dutifully cites
    them. See CONTEXT.md 2026-04-22 Test 1 Issue G.
    """
    import numpy as np

    owns_store = store is None
    store = store or SculptorKG()
    try:
        log.info(
            "kg.query.query_semantic: start (text_len=%d, top_k=%d, "
            "min_sim=%.2f, db=%s)",
            len(text or ""), top_k, min_similarity,
            getattr(store, "db_path", "<unknown>"),
        )
        pool = _ensure_technique_embeddings(store, model_name)
        if not pool:
            log.info("kg.query.query_semantic: empty pool, returning []")
            return []

        _t0 = time.time()
        qv = _embed_text(text, model_name)
        log.info(
            "kg.query.query_semantic: encoded query in %.2fs",
            time.time() - _t0,
        )
        # Vectors are L2-normalized, so dot product == cosine similarity.
        # §Agentic-data upgrade 2: the min_similarity FLOOR is checked on the
        # raw cosine `sim` — BEFORE the usage-based boost is added — so a
        # tangential match can never be resurrected above the floor by
        # citation count. The boost only reorders among matches that
        # already cleared the floor on relevance alone.
        scored = []
        for tech, v in pool:
            sim = float(np.dot(qv, v))
            if sim < min_similarity:
                continue
            ranked_score = sim + _citation_boost(tech.useful_citations)
            scored.append((ranked_score, sim, tech))
        scored.sort(key=lambda x: -x[0])

        results: list[TechniqueMatch] = []
        for ranked_score, sim, tech in scored[:top_k]:
            intro_papers: list[Paper] = []
            intro_evidence: dict[str, str] = {}
            for edge, paper_id in store.neighbors(
                tech.id, relation=Relation.INTRODUCES, direction="in"
            ):
                p = store.get_node(paper_id)
                if isinstance(p, Paper):
                    intro_papers.append(p)
                    intro_evidence[p.id] = str(edge.data.get("evidence") or "")
            newest = max(
                intro_papers, key=lambda p: (p.year or 0, p.arxiv_id), default=None)
            citation = cite(newest.arxiv_id, store=store) if newest else "(unknown paper)"
            evidence = intro_evidence.get(newest.id, "") if newest else ""

            results.append(TechniqueMatch(
                technique=tech,
                description=tech.description,
                paper_citation=citation,
                evidence=evidence,
                relevance_score=sim,
                matched_on=["semantic"],
                source_paper_ids=[p.id for p in intro_papers],
            ))
        return results
    finally:
        if owns_store:
            store.close()


#: Reciprocal-rank-fusion damping. 60 is the value from the original RRF paper
#: and needs no calibration against cosine similarity — which is the point:
#: BM25 scores and dot products are not on a comparable scale, so fusing by
#: RANK rather than by score avoids inventing a weight we cannot justify.
_RRF_K = 60

#: Lexical rank contributes at this fraction of a semantic rank. Full text is a
#: RECALL supplement, not a co-equal ranker: at 1.0 a paper matching only a
#: common word like "state" displaced good semantic hits on
#: "oracle ansatz bounding permissible state". Below ~0.5 a body-only hit can
#: no longer break into top_k at all, which defeats the purpose.
_LEXICAL_WEIGHT = 0.5


def _fuse_full_text(
    store: SculptorKG,
    text: str,
    scored: list[tuple[float, Paper]],
    candidates: list[Paper],
    top_k: int,
) -> list[PaperMatch] | None:
    """Fuse semantic ranking with BM25 over paper bodies (RRF).

    Returns None when there is nothing to fuse — no body index, or no lexical
    hit — so the caller falls through to the pure-semantic result unchanged.
    That "None means no-op" contract is what makes enabling this safe on a
    graph whose bodies were never indexed.
    """
    hits = store.search_paper_fulltext(text, limit=max(top_k * 4, 20))
    if not hits:
        return None
    # Only fuse papers that survived the tag/tier filters — full text must not
    # smuggle a paper past an exact structured filter the caller asked for.
    allowed = {p.id: p for p in candidates}
    lex_rank = {
        nid: i for i, (nid, _s) in enumerate(h for h in hits if h[0] in allowed)
    }
    if not lex_rank:
        return None

    sem_rank = {p.id: i for i, (_score, p) in enumerate(scored)}
    sem_score = {p.id: s for s, p in scored}

    fused: dict[str, float] = {}
    for nid in set(sem_rank) | set(lex_rank):
        total = 0.0
        if nid in sem_rank:
            total += 1.0 / (_RRF_K + sem_rank[nid] + 1)
        if nid in lex_rank:
            total += _LEXICAL_WEIGHT / (_RRF_K + lex_rank[nid] + 1)
        fused[nid] = total

    order = sorted(
        fused, key=lambda nid: (-fused[nid], allowed[nid].arxiv_id))
    out: list[PaperMatch] = []
    for nid in order[:top_k]:
        paper = allowed[nid]
        # Report the semantic similarity when we have one so the number keeps
        # its established meaning; body-only hits have no cosine score.
        out.append(PaperMatch(
            paper=paper, relevance_score=sem_score.get(nid, 0.0)))
    return out


def query_papers(
    text: str,
    top_k: int = 5,
    *,
    tags: list[str] | None = None,
    tier: str | None = None,
    store: SculptorKG | None = None,
    model_name: str = EMBEDDING_MODEL,
    min_similarity: float = 0.0,
    full_text: bool = True,
) -> list[PaperMatch]:
    """Semantic Paper retrieval with exact structured campaign filters.

    Every requested tag must match one paper tag after separator and
    qualified-taxonomy normalization (`locomotion` matches
    `continuous_locomotion`). Tier is case-insensitive. Unlike Technique
    retrieval, this makes metadata-only A/B papers useful before extraction.

    `full_text` adds a lexical recall pass over paper BODIES, fused with the
    semantic ranking. Embeddings only see `title + abstract + rationale`
    (`paper_embed_text`), so a paper that answers the question in section IV
    but never says so in its abstract could not be retrieved at all. When the
    body index is empty this is a no-op and the ranking is unchanged.
    """
    import numpy as np

    owns_store = store is None
    store = store or SculptorKG()
    try:
        requested = [str(t) for t in (tags or []) if str(t).strip()]
        candidates: list[Paper] = store.find_nodes(kind=Paper.kind)  # type: ignore[assignment]
        if tier:
            wanted_tier = str(tier).upper()
            candidates = [p for p in candidates if (p.tier or "").upper() == wanted_tier]
        if requested:
            candidates = [
                p for p in candidates
                if all(any(
                    _domain_tags_compatible(_normalize_domain_tag(want),
                                            _normalize_domain_tag(have))
                    for have in p.tags)
                    for want in requested)
            ]
        if not candidates:
            return []
        pool = ensure_embeddings(
            store, candidates, paper_embed_text, model_name, label="Paper")
        qv = _embed_text(text, model_name)
        scored = [
            (float(np.dot(qv, vec)), paper) for paper, vec in pool
        ]
        scored = [row for row in scored if row[0] >= min_similarity]
        scored.sort(key=lambda row: (-row[0], row[1].arxiv_id))
        if full_text:
            fused = _fuse_full_text(store, text, scored, candidates, top_k)
            if fused is not None:
                return fused
        return [PaperMatch(paper=p, relevance_score=score)
                for score, p in scored[:top_k]]
    finally:
        if owns_store:
            store.close()

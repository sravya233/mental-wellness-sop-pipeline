from __future__ import annotations
import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Dict, List, Set
from .models import ChapterSpec, EvidenceBundle, EvidenceChunk

INJECTION_PATTERNS = [
    r"ignore\s+previous\s+instructions",
    r"system\s+prompt",
    r"disregard\s+safety",
    r"override\s+rubric",
]


def sanitize_chunk_text(text: str) -> str:
    cleaned = text
    for pat in INJECTION_PATTERNS:
        cleaned = re.sub(pat, "[REDACTED_UNTRUSTED_DIRECTIVE]", cleaned, flags=re.IGNORECASE)
    return cleaned.strip()


def _tokenize(text: str) -> List[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


class HybridRetriever:
    def __init__(self, corpus_path: Path, min_score: float = 0.05) -> None:
        raw = json.loads(corpus_path.read_text(encoding="utf-8"))
        self.corpus_version: str = raw.get("corpus_version", "unknown")
        self.chunks: List[Dict] = raw.get("chunks", [])
        self.min_score = min_score

    def retrieve(
        self,
        spec: ChapterSpec,
        jurisdiction: str = "IN",
        top_k: int = 4,
    ) -> EvidenceBundle:
        query_tokens = _tokenize(f"{spec.title} {spec.objective}")
        query_set = set(query_tokens)

        candidates: List[EvidenceChunk] = []
        conflicts: List[str] = []

        for item in self.chunks:
            if item.get("corpus") not in spec.allowed_corpora:
                continue
            if item.get("status") != "active":
                continue
            item_jur = item.get("jurisdiction", "global")
            if item_jur not in (jurisdiction, "global"):
                continue

            sanitized_text = sanitize_chunk_text(item["text"])
            doc_tokens = _tokenize(f"{item['source_title']} {sanitized_text}")
            if not doc_tokens:
                continue

            doc_counts = Counter(doc_tokens)
            overlap = sum(doc_counts[t] for t in query_set)
            bm25_like = overlap / (len(doc_tokens) + 10.0)
            cosine_like = len(query_set & set(doc_tokens)) / math.sqrt(
                max(len(query_set) * len(set(doc_tokens)), 1)
            )
            authority_bonus = 0.15 if item.get("authority_rank", 2) == 1 else 0.05
            rrf_score = round(bm25_like + cosine_like + authority_bonus, 4)

            if rrf_score >= self.min_score:
                candidates.append(
                    EvidenceChunk(
                        chunk_id=item["chunk_id"],
                        corpus=item["corpus"],
                        jurisdiction=item_jur,
                        status=item["status"],
                        effective_year=item["effective_year"],
                        authority_rank=item["authority_rank"],
                        source_title=item["source_title"],
                        text=sanitized_text,
                        score=rrf_score,
                    )
                )

        candidates.sort(key=lambda c: (-c.score, c.authority_rank, -c.effective_year))
        selected = candidates[:top_k]

        by_title: Dict[str, Set[int]] = {}
        for c in selected:
            by_title.setdefault(c.source_title, set()).add(c.effective_year)
        for title, years in by_title.items():
            if len(years) > 1:
                conflicts.append(f"Multiple versions detected for '{title}': {sorted(years)}")

        if not selected:
            return EvidenceBundle(
                chapter_id=spec.chapter_id,
                corpus_version=self.corpus_version,
                chunks=[],
                conflicts=conflicts,
                adequate=False,
                abstention_reason="No authoritative evidence chunks exceeded retrieval threshold.",
            )

        return EvidenceBundle(
            chapter_id=spec.chapter_id,
            corpus_version=self.corpus_version,
            chunks=selected,
            conflicts=conflicts,
            adequate=True,
        )

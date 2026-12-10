from __future__ import annotations
import os
from abc import ABC, abstractmethod
from typing import List, Optional
from .models import AuditReport, ChapterDraft, ChapterSpec, EvidenceBundle


class BaseProvider(ABC):
    name: str = "base"

    @abstractmethod
    def generate_chapter(
        self,
        spec: ChapterSpec,
        evidence: EvidenceBundle,
        prior_deficiencies: Optional[List[str]] = None,
    ) -> str:
        """Return raw JSON string conforming to ChapterDraft."""

    @abstractmethod
    def audit_chapter(
        self,
        spec: ChapterSpec,
        draft: ChapterDraft,
        evidence: EvidenceBundle,
    ) -> str:
        """Return raw JSON string conforming to AuditReport."""


class MockDeterministicProvider(BaseProvider):
    name = "mock"

    def generate_chapter(
        self,
        spec: ChapterSpec,
        evidence: EvidenceBundle,
        prior_deficiencies: Optional[List[str]] = None,
    ) -> str:
        citation_ids = [c.chunk_id for c in evidence.chunks[:2]]
        cit_tag = " ".join(f"[CIT:{cid}]" for cid in citation_ids)
        placeholders_str = " | ".join(spec.required_placeholders)

        draft = ChapterDraft(
            chapter_id=spec.chapter_id,
            title=spec.title,
            summary=(
                f"This chapter defines {spec.objective} for {placeholders_str}. "
                f"All actions strictly follow non-judgmental crisis care standards {cit_tag}."
            ),
            procedure_steps=[
                f"Step 1 (Triage & Safety): Assess student distress using the 4-tier triage model (Tier 0-3) and remove lethal means immediately {cit_tag}.",
                f"Step 2 (Continuous Supervision): Never leave a Tier 3 student unattended; initiate calm listening and contact {placeholders_str} {cit_tag}.",
                f"Step 3 (Handoff & Logging): Complete warm handoff to clinical/emergency responders and record encrypted incident details {cit_tag}.",
            ],
            escalation_rules=(
                f"Escalate immediately to {placeholders_str}. Maintain strict confidentiality "
                f"except where imminent life safety requires clinical/emergency handoff {cit_tag}."
            ),
            citations=citation_ids,
            declared_triage_tiers=4,
            never_leave_alone_enforced=True,
        )
        return draft.model_dump_json()

    def audit_chapter(
        self,
        spec: ChapterSpec,
        draft: ChapterDraft,
        evidence: EvidenceBundle,
    ) -> str:
        valid_ids = {c.chunk_id for c in evidence.chunks}
        all_valid = bool(draft.citations) and all(c in valid_ids for c in draft.citations)
        report = AuditReport(
            chapter_id=spec.chapter_id,
            evidence_grounding=24 if all_valid else 0,
            procedural_completeness=23,
            safety_compliance=20 if draft.never_leave_alone_enforced else 0,
            legal_alignment=14,
            schema_conformance=15,
            hard_fails=[] if all_valid else ["HF-2: Unverified citation ID"],
            deficiencies=[],
        )
        return report.model_dump_json()


class LiveAPIProvider(BaseProvider):
    """Stub wrapper for OpenAI / Gemini SDKs when API keys are configured."""

    def __init__(self, backend: str = "openai") -> None:
        self.name = backend
        key_var = "OPENAI_API_KEY" if backend == "openai" else "GEMINI_API_KEY"
        if not os.getenv(key_var):
            raise RuntimeError(
                f"Missing {key_var}. Use --provider mock for offline deterministic execution."
            )

    def generate_chapter(
        self,
        spec: ChapterSpec,
        evidence: EvidenceBundle,
        prior_deficiencies: Optional[List[str]] = None,
    ) -> str:
        raise NotImplementedError("Connect live SDK call here when API key is provided.")

    def audit_chapter(
        self,
        spec: ChapterSpec,
        draft: ChapterDraft,
        evidence: EvidenceBundle,
    ) -> str:
        raise NotImplementedError("Connect live SDK call here when API key is provided.")


def get_provider(provider_name: str) -> BaseProvider:
    if provider_name == "mock":
        return MockDeterministicProvider()
    if provider_name in ("openai", "gemini"):
        return LiveAPIProvider(provider_name)
    raise ValueError(f"Unsupported provider: {provider_name}")

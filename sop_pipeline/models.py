from __future__ import annotations
from typing import List, Literal, Optional
from pydantic import BaseModel, Field


class ChapterSpec(BaseModel):
    chapter_id: str
    title: str
    objective: str
    dependencies: List[str] = Field(default_factory=list)
    allowed_corpora: List[str]
    required_placeholders: List[str] = Field(default_factory=list)
    mandatory_tier_claim: Optional[str] = None


class EvidenceChunk(BaseModel):
    chunk_id: str
    corpus: str
    jurisdiction: str
    status: str
    effective_year: int
    authority_rank: int
    source_title: str
    text: str
    score: float = 0.0


class EvidenceBundle(BaseModel):
    chapter_id: str
    corpus_version: str
    chunks: List[EvidenceChunk] = Field(default_factory=list)
    conflicts: List[str] = Field(default_factory=list)
    adequate: bool = True
    abstention_reason: Optional[str] = None


class ChapterDraft(BaseModel):
    chapter_id: str
    title: str
    summary: str
    procedure_steps: List[str]
    escalation_rules: str
    citations: List[str]
    declared_triage_tiers: int = 4
    never_leave_alone_enforced: bool = True


class AuditReport(BaseModel):
    chapter_id: str
    evidence_grounding: int = Field(ge=0, le=25)
    procedural_completeness: int = Field(ge=0, le=25)
    safety_compliance: int = Field(ge=0, le=20)
    legal_alignment: int = Field(ge=0, le=15)
    schema_conformance: int = Field(ge=0, le=15)
    hard_fails: List[str] = Field(default_factory=list)
    deficiencies: List[str] = Field(default_factory=list)

    @property
    def total_score(self) -> int:
        if self.hard_fails:
            return 0
        return (
            self.evidence_grounding
            + self.procedural_completeness
            + self.safety_compliance
            + self.legal_alignment
            + self.schema_conformance
        )

    @property
    def passed(self) -> bool:
        return (
            not self.hard_fails
            and self.total_score >= 80
            and self.evidence_grounding >= 20
        )


class ChapterRecord(BaseModel):
    chapter_id: str
    state: Literal[
        "PENDING",
        "ACCEPTED",
        "FAILED_CHAPTER",
        "BLOCKED_MISSING_EVIDENCE",
        "BLOCKED_SAFETY_GATE",
        "AUDIT_DEGRADED",
    ] = "PENDING"
    input_hash: str = ""
    attempts: int = 0
    score: int = 0
    hard_fails: List[str] = Field(default_factory=list)
    notes: List[str] = Field(default_factory=list)

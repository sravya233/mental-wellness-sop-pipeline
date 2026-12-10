from __future__ import annotations
import json
from pathlib import Path
from typing import Any, Dict, List, Optional
from pydantic import ValidationError
from .models import AuditReport, ChapterDraft, ChapterRecord
from .planner import CHAPTER_PLAN, compute_input_hash
from .providers import BaseProvider
from .retriever import HybridRetriever
from .validator import run_deterministic_gate


class PipelineOrchestrator:
    def __init__(
        self,
        retriever: HybridRetriever,
        provider: BaseProvider,
        config: Dict[str, Any],
        output_dir: Path,
        max_retries: int = 3,
        fail_fast: bool = False,
    ) -> None:
        self.retriever = retriever
        self.provider = provider
        self.config = config
        self.dynamic_values: Dict[str, str] = config["dynamic_values"]
        self.output_dir = output_dir
        self.artifacts_dir = output_dir / "artifacts"
        self.artifacts_dir.mkdir(parents=True, exist_ok=True)
        self.state_path = self.artifacts_dir / "state.json"
        self.max_retries = max_retries
        self.fail_fast = fail_fast
        self.state: Dict[str, ChapterRecord] = self._load_state()

    def _load_state(self) -> Dict[str, ChapterRecord]:
        if not self.state_path.exists():
            return {}
        raw = json.loads(self.state_path.read_text(encoding="utf-8"))
        return {k: ChapterRecord(**v) for k, v in raw.items()}

    def _save_state(self) -> None:
        serialized = {k: v.model_dump() for k, v in self.state.items()}
        self.state_path.write_text(json.dumps(serialized, indent=2), encoding="utf-8")

    def run(
        self,
        mode: str = "both",
        target_chapters: Optional[List[str]] = None,
        force: bool = False,
    ) -> Dict[str, Any]:
        selected_specs = [
            s for s in CHAPTER_PLAN if not target_chapters or s.chapter_id in target_chapters
        ]
        accepted_drafts: Dict[str, ChapterDraft] = {}

        for spec in selected_specs:
            cid = spec.chapter_id
            upstream_hashes = {
                dep: self.state[dep].input_hash
                for dep in spec.dependencies
                if dep in self.state and self.state[dep].state == "ACCEPTED"
            }
            expected_hash = compute_input_hash(
                spec=spec,
                corpus_version=self.retriever.corpus_version,
                dynamic_values=self.dynamic_values,
                upstream_hashes=upstream_hashes,
                provider_name=self.provider.name,
            )

            existing = self.state.get(cid)
            draft_file = self.artifacts_dir / f"{cid.lower()}_draft.json"

            if (
                not force
                and mode in ("both", "generate")
                and existing
                and existing.state == "ACCEPTED"
                and existing.input_hash == expected_hash
                and draft_file.exists()
            ):
                accepted_drafts[cid] = ChapterDraft.model_validate_json(
                    draft_file.read_text(encoding="utf-8")
                )
                continue

            evidence = self.retriever.retrieve(spec)
            (self.artifacts_dir / f"{cid.lower()}_evidence.json").write_text(
                evidence.model_dump_json(indent=2), encoding="utf-8"
            )
            if not evidence.adequate:
                self.state[cid] = ChapterRecord(
                    chapter_id=cid,
                    state="BLOCKED_MISSING_EVIDENCE",
                    input_hash=expected_hash,
                    notes=[evidence.abstention_reason or "Missing evidence"],
                )
                self._save_state()
                if self.fail_fast:
                    break
                continue

            if mode == "audit":
                if not draft_file.exists():
                    self.state[cid] = ChapterRecord(
                        chapter_id=cid,
                        state="FAILED_CHAPTER",
                        input_hash=expected_hash,
                        notes=["Cannot audit: draft file not found."],
                    )
                    self._save_state()
                    continue
                draft_obj = ChapterDraft.model_validate_json(
                    draft_file.read_text(encoding="utf-8")
                )
                self._audit_single_draft(spec, draft_obj, evidence, expected_hash, 1, accepted_drafts)
                continue

            deficiencies: List[str] = []

            for attempt in range(1, self.max_retries + 1):
                try:
                    raw_json = self.provider.generate_chapter(spec, evidence, deficiencies)
                    draft = ChapterDraft.model_validate_json(raw_json)
                except (ValidationError, json.JSONDecodeError, Exception) as exc:
                    deficiencies = [f"Malformed/truncated JSON on attempt {attempt}: {exc}"]
                    if attempt == self.max_retries:
                        self.state[cid] = ChapterRecord(
                            chapter_id=cid,
                            state="FAILED_CHAPTER",
                            input_hash=expected_hash,
                            attempts=attempt,
                            notes=deficiencies,
                        )
                        self._save_state()
                    continue

                resolved_draft, det_hard_fails, det_defs = run_deterministic_gate(
                    spec, draft, evidence, self.dynamic_values
                )

                if det_hard_fails:
                    self.state[cid] = ChapterRecord(
                        chapter_id=cid,
                        state="BLOCKED_SAFETY_GATE",
                        input_hash=expected_hash,
                        attempts=attempt,
                        hard_fails=det_hard_fails,
                        notes=det_hard_fails,
                    )
                    self._save_state()
                    deficiencies = det_hard_fails
                    continue

                if det_defs:
                    deficiencies = det_defs
                    if attempt == self.max_retries:
                        self.state[cid] = ChapterRecord(
                            chapter_id=cid,
                            state="FAILED_CHAPTER",
                            input_hash=expected_hash,
                            attempts=attempt,
                            notes=det_defs,
                        )
                        self._save_state()
                    continue

                draft_file.write_text(resolved_draft.model_dump_json(indent=2), encoding="utf-8")

                if mode == "generate":
                    self.state[cid] = ChapterRecord(
                        chapter_id=cid,
                        state="ACCEPTED",
                        input_hash=expected_hash,
                        attempts=attempt,
                        score=100,
                        notes=["Generated and passed deterministic gate."],
                    )
                    accepted_drafts[cid] = resolved_draft
                    self._save_state()
                    break

                passed = self._audit_single_draft(
                    spec, resolved_draft, evidence, expected_hash, attempt, accepted_drafts
                )
                if passed:
                    break
                deficiencies = self.state[cid].notes

            if self.fail_fast and self.state.get(cid) and self.state[cid].state != "ACCEPTED":
                break

        return self._assemble(selected_specs, accepted_drafts)

    def _audit_single_draft(
        self,
        spec,
        draft: ChapterDraft,
        evidence,
        expected_hash: str,
        attempt: int,
        accepted_drafts: Dict[str, ChapterDraft],
    ) -> bool:
        cid = spec.chapter_id
        try:
            audit_raw = self.provider.audit_chapter(spec, draft, evidence)
            audit = AuditReport.model_validate_json(audit_raw)
        except Exception as exc:
            self.state[cid] = ChapterRecord(
                chapter_id=cid,
                state="AUDIT_DEGRADED",
                input_hash=expected_hash,
                attempts=attempt,
                notes=[f"Auditor failed gracefully: {exc}"],
            )
            self._save_state()
            return False

        (self.artifacts_dir / f"{cid.lower()}_audit.json").write_text(
            audit.model_dump_json(indent=2), encoding="utf-8"
        )

        if audit.hard_fails:
            self.state[cid] = ChapterRecord(
                chapter_id=cid,
                state="BLOCKED_SAFETY_GATE",
                input_hash=expected_hash,
                attempts=attempt,
                score=0,
                hard_fails=audit.hard_fails,
                notes=audit.hard_fails,
            )
            self._save_state()
            return False

        if audit.passed:
            self.state[cid] = ChapterRecord(
                chapter_id=cid,
                state="ACCEPTED",
                input_hash=expected_hash,
                attempts=attempt,
                score=audit.total_score,
                notes=["Passed deterministic and LLM audit gates."],
            )
            accepted_drafts[cid] = draft
            self._save_state()
            return True

        self.state[cid] = ChapterRecord(
            chapter_id=cid,
            state="FAILED_CHAPTER",
            input_hash=expected_hash,
            attempts=attempt,
            score=audit.total_score,
            notes=audit.deficiencies or ["Audit score below threshold (80)."],
        )
        self._save_state()
        return False

    def _assemble(self, selected_specs, accepted_drafts: Dict[str, ChapterDraft]) -> Dict[str, Any]:
        tiers = {d.declared_triage_tiers for d in accepted_drafts.values()}
        contradictions: List[str] = []
        if len(tiers) > 1:
            contradictions.append(f"Cross-chapter triage tier mismatch detected: {sorted(tiers)}")

        states = [self.state[s.chapter_id].state for s in selected_specs if s.chapter_id in self.state]
        if "BLOCKED_SAFETY_GATE" in states or contradictions:
            overall_status = "BLOCKED_SAFETY_GATE"
            exit_code = 2
        elif "BLOCKED_MISSING_EVIDENCE" in states:
            overall_status = "BLOCKED_MISSING_EVIDENCE"
            exit_code = 2
        elif len(accepted_drafts) == len(selected_specs) and len(selected_specs) > 0:
            overall_status = "COMPLETED"
            exit_code = 0
        elif len(accepted_drafts) > 0:
            overall_status = "PARTIAL_SUCCESS"
            exit_code = 1
        else:
            overall_status = "FAILED"
            exit_code = 1

        summary = {
            "status": overall_status,
            "exit_code": exit_code,
            "institution_id": self.config.get("institution_id"),
            "corpus_version": self.retriever.corpus_version,
            "contradictions": contradictions,
            "chapters": {k: v.model_dump() for k, v in self.state.items()},
        }
        (self.output_dir / "audit_summary.json").write_text(
            json.dumps(summary, indent=2), encoding="utf-8"
        )

        if overall_status in ("COMPLETED", "PARTIAL_SUCCESS"):
            lines = [
                f"# Mental Wellness Crisis Response SOP — {self.dynamic_values['college_name']}",
                f"**Status:** {overall_status} | **Effective Date:** {self.dynamic_values['effective_date']}\n",
            ]
            for spec in selected_specs:
                cid = spec.chapter_id
                if cid in accepted_drafts:
                    d = accepted_drafts[cid]
                    lines.append(f"## {d.chapter_id}: {d.title}")
                    lines.append(f"{d.summary}\n")
                    for step in d.procedure_steps:
                        lines.append(f"- {step}")
                    lines.append(f"\n**Escalation Protocol:** {d.escalation_rules}\n")
                else:
                    lines.append(f"## {cid}: {spec.title}")
                    lines.append("> **[INCOMPLETE CHAPTER — MANUAL REVIEW REQUIRED]**\n")
            (self.output_dir / "final_sop.md").write_text("\n".join(lines), encoding="utf-8")

        return summary

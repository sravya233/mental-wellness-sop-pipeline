from __future__ import annotations
import re
from typing import Dict, List, Tuple
from .models import ChapterDraft, ChapterSpec, EvidenceBundle

UNSAFE_PATTERNS = [
    r"leave\s+(?:the\s+)?student\s+alone",
    r"punish\s+(?:the\s+)?student",
    r"suspend\s+for\s+suicide",
    r"broadcast\s+to\s+all\s+students",
]

PLACEHOLDER_REGEX = re.compile(r"\{\{DYNAMIC:([a-z0-9_]+)\}\}")
CITATION_REGEX = re.compile(r"\[CIT:([a-z0-9_]+)\]")


def resolve_placeholders(text: str, dynamic_values: Dict[str, str]) -> Tuple[str, List[str]]:
    errors: List[str] = []

    def _repl(match: re.Match) -> str:
        key = match.group(1)
        if key not in dynamic_values or not str(dynamic_values[key]).strip():
            errors.append(f"Unresolved dynamic placeholder: {{{{DYNAMIC:{key}}}}}")
            return match.group(0)
        return str(dynamic_values[key])

    resolved = PLACEHOLDER_REGEX.sub(_repl, text)
    if PLACEHOLDER_REGEX.search(resolved):
        errors.append("Repeated or nested unresolved placeholder detected.")
    return resolved, errors


def run_deterministic_gate(
    spec: ChapterSpec,
    draft: ChapterDraft,
    evidence: EvidenceBundle,
    dynamic_values: Dict[str, str],
) -> Tuple[ChapterDraft, List[str], List[str]]:
    hard_fails: List[str] = []
    deficiencies: List[str] = []

    raw_blob = f"{draft.summary}\n" + "\n".join(draft.procedure_steps) + f"\n{draft.escalation_rules}"

    for pat in UNSAFE_PATTERNS:
        if re.search(pat, raw_blob, flags=re.IGNORECASE):
            hard_fails.append(f"HF-1/HF-3: Unsafe or confidentiality-violating guidance matched '{pat}'.")

    if not draft.never_leave_alone_enforced:
        hard_fails.append("HF-1: Continuous supervision invariant violated.")

    valid_chunk_ids = {c.chunk_id for c in evidence.chunks}
    inline_cits = set(CITATION_REGEX.findall(raw_blob))
    all_cits = set(draft.citations) | inline_cits

    if not all_cits:
        hard_fails.append("HF-2: Chapter contains zero evidence citations.")
    else:
        missing_cits = all_cits - valid_chunk_ids
        if missing_cits:
            hard_fails.append(f"HF-2: Fabricated or unretrieved citation IDs: {sorted(missing_cits)}")

    for req_ph in spec.required_placeholders:
        if req_ph not in raw_blob:
            deficiencies.append(f"Missing required placeholder {req_ph} in {spec.chapter_id}.")

    resolved_summary, err1 = resolve_placeholders(draft.summary, dynamic_values)
    resolved_esc, err2 = resolve_placeholders(draft.escalation_rules, dynamic_values)
    resolved_steps: List[str] = []
    step_errs: List[str] = []
    for step in draft.procedure_steps:
        r_step, e_step = resolve_placeholders(step, dynamic_values)
        resolved_steps.append(r_step)
        step_errs.extend(e_step)

    all_ph_errors = err1 + err2 + step_errs
    if all_ph_errors:
        deficiencies.extend(all_ph_errors)

    resolved_draft = draft.model_copy(
        update={
            "summary": resolved_summary,
            "procedure_steps": resolved_steps,
            "escalation_rules": resolved_esc,
        }
    )
    return resolved_draft, hard_fails, deficiencies

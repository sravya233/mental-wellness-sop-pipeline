from __future__ import annotations
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List
import yaml
from .models import ChapterSpec


class PolicyConflictError(ValueError):
    """Raised when institution dynamic config violates statutory/clinical safety."""


CHAPTER_PLAN: List[ChapterSpec] = [
    ChapterSpec(
        chapter_id="CH01",
        title="Purpose, Scope & Guiding Principles",
        objective="Define non-clinical first-response scope, dignity, and campus coverage.",
        dependencies=[],
        allowed_corpora=["legal", "public_health"],
        required_placeholders=["{{DYNAMIC:college_name}}", "{{DYNAMIC:approving_authority}}"],
    ),
    ChapterSpec(
        chapter_id="CH02",
        title="Legal, Regulatory & Institutional Mandate",
        objective="Map Mental Healthcare Act 2017 Sec. 115/23 and UGC 2023 mandates.",
        dependencies=["CH01"],
        allowed_corpora=["legal"],
        required_placeholders=["{{DYNAMIC:college_name}}", "{{DYNAMIC:effective_date}}"],
    ),
    ChapterSpec(
        chapter_id="CH03",
        title="Roles, Governance & Escalation Matrix",
        objective="Assign roles across wardens, counselors, Dean, and emergency services.",
        dependencies=["CH01", "CH02"],
        allowed_corpora=["legal", "public_health", "institutional"],
        required_placeholders=[
            "{{DYNAMIC:campus_counseling_phone}}",
            "{{DYNAMIC:warden_on_call_roster}}",
            "{{DYNAMIC:national_helpline}}",
        ],
    ),
    ChapterSpec(
        chapter_id="CH04",
        title="Early Warning Signs & Risk Triage Tiers",
        objective="Establish the 4-tier triage model (Tier 0 to Tier 3) and warning indicators.",
        dependencies=["CH01", "CH03"],
        allowed_corpora=["public_health"],
        required_placeholders=["{{DYNAMIC:campus_counseling_phone}}"],
    ),
    ChapterSpec(
        chapter_id="CH05",
        title="Immediate Crisis Response & De-escalation Protocol",
        objective="Define calm listening, means safety, and continuous supervision for Tier 3.",
        dependencies=["CH03", "CH04"],
        allowed_corpora=["public_health", "institutional"],
        required_placeholders=["{{DYNAMIC:warden_on_call_roster}}", "{{DYNAMIC:national_helpline}}"],
    ),
    ChapterSpec(
        chapter_id="CH06",
        title="Emergency Medical Transport & External Referral",
        objective="Define ambulance dispatch within 10 min, hospital transfer, and guardian notice.",
        dependencies=["CH03", "CH04", "CH05"],
        allowed_corpora=["public_health", "institutional"],
        required_placeholders=["{{DYNAMIC:nearest_emergency_hospital}}", "{{DYNAMIC:emergency_dispatch}}"],
    ),
    ChapterSpec(
        chapter_id="CH07",
        title="Post-Crisis Documentation, Privacy & Follow-Up",
        objective="Define encrypted logs, confidentiality, and 24h/72h/7d wellness follow-ups.",
        dependencies=["CH02", "CH03", "CH05", "CH06"],
        allowed_corpora=["legal", "templates"],
        required_placeholders=["{{DYNAMIC:approving_authority}}"],
    ),
    ChapterSpec(
        chapter_id="CH08",
        title="Training, Drills, Audit & Continuous Improvement",
        objective="Define semesterly gatekeeper training, tabletop drills, and KPI audits.",
        dependencies=["CH01", "CH02", "CH03", "CH04", "CH05", "CH06", "CH07"],
        allowed_corpora=["legal", "templates"],
        required_placeholders=["{{DYNAMIC:college_name}}", "{{DYNAMIC:approving_authority}}"],
    ),
]


def load_institution_config(config_path: Path) -> Dict[str, Any]:
    data = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    overrides = data.get("policy_overrides", {})
    if overrides.get("allow_skip_imminent_escalation") is True:
        raise PolicyConflictError(
            "Dynamic config cannot disable mandatory escalation for imminent self-harm."
        )
    if "dynamic_values" not in data or not isinstance(data["dynamic_values"], dict):
        raise ValueError("Missing 'dynamic_values' dictionary in institution config.")
    return data


def compute_input_hash(
    spec: ChapterSpec,
    corpus_version: str,
    dynamic_values: Dict[str, str],
    upstream_hashes: Dict[str, str],
    provider_name: str,
) -> str:
    payload = {
        "spec": spec.model_dump(),
        "corpus_version": corpus_version,
        "dynamic_values": dynamic_values,
        "upstream_hashes": upstream_hashes,
        "provider": provider_name,
    }
    raw = json.dumps(payload, sort_keys=True).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()

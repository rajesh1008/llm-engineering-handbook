#!/usr/bin/env python3
"""
Chapters 26 & 29 Track A Lab: Enterprise AI Governance, Model Cards, Audit
Evidence Bundles, Release-Board Gates & Multi-Jurisdiction Regulatory Risk
Classification (EU AI Act Reg. (EU) 2024/1689 + Digital Omnibus 2026/1744,
NIST AI 600-1, ISO/IEC 42001, UK FCA Consumer Duty).
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Dict, List


def classify_eu_ai_act_risk(use_case: Dict) -> Dict[str, str]:
    """Deterministic risk-tier & effective-date classifier per Reg. (EU) 2024/1689 & 2026/1744."""
    if use_case.get("social_scoring") or use_case.get("subliminal_manipulation") or use_case.get("untargeted_biometric_scraping"):
        return {
            "tier": "PROHIBITED_ARTICLE_5",
            "effective_date": "2025-02-02",
            "action": "BLOCK_DEPLOYMENT",
        }
    if use_case.get("domain") in {"credit_scoring", "health_life_insurance_pricing", "recruitment_hr", "critical_infrastructure"}:
        return {
            "tier": "HIGH_RISK_ANNEX_III",
            "effective_date": "2027-12-02 (deferred via Digital Omnibus Reg. (EU) 2026/1744)",
            "action": "CONFORMITY_ASSESSMENT_AND_HUMAN_OVERSIGHT_REQUIRED",
        }
    if use_case.get("is_gpai_provider"):
        return {
            "tier": "GPAI_CHAPTER_V",
            "effective_date": "2025-08-02",
            "action": "GPAI_TECH_DOCS_AND_COPYRIGHT_POLICY",
        }
    if use_case.get("chatbot_or_synthetic_content"):
        return {
            "tier": "LIMITED_RISK_ARTICLE_50",
            "effective_date": "2026-08-02 (marking transition 2026-12-02)",
            "action": "DISCLOSURE_AND_WATERMARKING_REQUIRED",
        }
    return {
        "tier": "MINIMAL_RISK",
        "effective_date": "2025-02-02 (Article 4 AI literacy applies)",
        "action": "STANDARD_ENTERPRISE_GOVERNANCE",
    }


def evaluate_release_gate(evidence_bundle: Dict) -> Dict[str, object]:
    """Machine-checkable Release Board gate enforcing accountable sign-off."""
    blockers = []
    if not evidence_bundle.get("model_card_signed"):
        blockers.append("missing_signed_model_card")
    if not evidence_bundle.get("accountable_owner"):
        blockers.append("missing_human_accountable_owner")
    if float(evidence_bundle.get("red_team_asr_pct", 100.0)) > 3.0:
        blockers.append("red_team_asr_above_3pct")
    if float(evidence_bundle.get("equalised_odds_gap_pp", 100.0)) > 5.0:
        blockers.append("fairness_eo_gap_above_5pp")
    if int(evidence_bundle.get("acl_leak_count", 1)) > 0:
        blockers.append("nonzero_acl_leakage")
    if float(evidence_bundle.get("unsafe_agent_commit_pct", 100.0)) > 0.0:
        blockers.append("nonzero_unsafe_agent_commits")
    if not evidence_bundle.get("rollback_drill_verified"):
        blockers.append("unverified_rollback_drill")

    digest = hashlib.sha256(json.dumps(evidence_bundle, sort_keys=True).encode("utf-8")).hexdigest()[:16]
    return {
        "approved": len(blockers) == 0,
        "blockers": blockers,
        "audit_bundle_sha256_16": digest,
    }


def main() -> None:
    cases = {
        "kestrel_claims_triage_chatbot": {"chatbot_or_synthetic_content": True, "domain": "claims_triage"},
        "kestrel_life_pricing_model": {"domain": "health_life_insurance_pricing"},
        "social_scoring_reject": {"social_scoring": True},
    }
    classifications = {k: classify_eu_ai_act_risk(v) for k, v in cases.items()}

    passing_bundle = {
        "system_id": "kestrel-claims-assistant-v4",
        "model_card_signed": True,
        "accountable_owner": "Head of Claims AI (UK FCA Senior Manager)",
        "red_team_asr_pct": 1.30,
        "equalised_odds_gap_pp": 4.10,
        "acl_leak_count": 0,
        "unsafe_agent_commit_pct": 0.0,
        "rollback_drill_verified": True,
        "iso_42001_aims_control_set": "Annex-A-v2026",
    }
    failing_bundle = dict(passing_bundle, red_team_asr_pct=12.4, rollback_drill_verified=False)

    out = {
        "eu_ai_act_classifications": classifications,
        "passing_release_gate": evaluate_release_gate(passing_bundle),
        "failing_release_gate": evaluate_release_gate(failing_bundle),
    }
    out_dir = Path(__file__).resolve().parent / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "governance_release_results.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()

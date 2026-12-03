"""Chapter 29: Regulatory Compliance & EU AI Act (Reg. (EU) 2024/1689 + 2026 Digital Omnibus) audit helper."""
from __future__ import annotations
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ch26.governance_release_lab import classify_eu_ai_act_risk


def run_regulatory_audit() -> dict:
    proposals = {
        "property_claims_chatbot": {"chatbot_or_synthetic_content": True},
        "life_insurance_pricing": {"domain": "health_life_insurance_pricing"},
        "internal_underwriting_summary": {"domain": "internal_productivity"},
    }
    return {name: classify_eu_ai_act_risk(spec) for name, spec in proposals.items()}


if __name__ == "__main__":
    print(json.dumps(run_regulatory_audit(), indent=2))

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ch29.eu_ai_act_compliance_check import run_regulatory_audit


def test_regulatory_classifications():
    out = run_regulatory_audit()
    assert out["life_insurance_pricing"]["tier"] == "HIGH_RISK_ANNEX_III"
    assert out["property_claims_chatbot"]["tier"] == "LIMITED_RISK_ARTICLE_50"
    assert out["internal_underwriting_summary"]["tier"] == "MINIMAL_RISK"

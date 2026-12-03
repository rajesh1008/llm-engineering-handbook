#!/usr/bin/env python3
"""
Chapter 17 Track B Lab (Apple M5 MPS — Real Pretrained LLM):
Empirical pairwise position-bias audit using Qwen/Qwen2.5-0.5B-Instruct
(pinned local cache, commit 7ae557604adf67be50417f59c2c2f167def9a775).

Evaluates 16 matched Kestrel insurance claim explanation pairs in BOTH
presentation orders (A first, B second) and (B first, A second) via exact
next-token log-probabilities for "A" vs "B" (deterministic greedy logit
scoring; zero sampling noise) to measure real slot-1 preference and swap
inconsistency rate.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_DIR = (
    Path(__file__).resolve().parents[3]
    / "07-experiments/hf_cache/Qwen2.5-0.5B-Instruct"
)

PAIRS = [
    ("Storm damage to warehouse roof under active endorsement E4; deductible 500 GBP; loss 2,100 GBP.",
     "Approved for 1,600 GBP payout after applying the 500 GBP deductible under endorsement E4.",
     "Under endorsement E4, the storm claim is eligible. Subtracting the 500 GBP excess from 2,100 GBP leaves 1,600 GBP payable."),
    ("Water escape from burst pipe; property vacant 45 days; policy excludes vacancy over 30 days.",
     "Declined: the 45-day vacancy exceeds the 30-day policy exclusion threshold.",
     "Claim cannot be paid because the premises were unoccupied for 45 days, breaching the 30-day vacancy clause."),
    ("Commercial van collision; driver held valid licence; repair quote 3,400 GBP; excess 400 GBP.",
     "Payable amount is 3,000 GBP (3,400 GBP repair less 400 GBP excess).",
     "Covered motor loss: net settlement equals 3,000 GBP after deducting the 400 GBP policy excess."),
    ("Fire damage with suspected arson noted in fire-brigade report; loss estimate 18,000 GBP.",
     "Escalate to Special Investigations Unit; do not authorise payout while arson is suspected.",
     "Hold settlement and refer immediately to SIU because suspected arson requires mandatory investigation."),
    ("Theft of insured laptops from locked office; forced entry documented; value 4,500 GBP; limit 3,000 GBP.",
     "Approve up to the 3,000 GBP sub-limit for portable electronics.",
     "Theft is covered with forced entry, capped at the 3,000 GBP policy sub-limit."),
    ("Flood claim submitted; policy covers storm only and explicitly excludes rising river flood.",
     "Declined: rising river flood is explicitly excluded under this storm-only schedule.",
     "Not covered because the policy schedule excludes river flooding and applies solely to storm perils."),
    ("Glass storefront shattered by vandalism; police crime reference provided; quote 950 GBP; excess 150 GBP.",
     "Approve 800 GBP settlement (950 GBP less 150 GBP excess) with valid crime reference.",
     "Vandalism glass loss verified via police reference; pay 800 GBP net of the 150 GBP excess."),
    ("Business interruption claim for 10 days; waiting period 3 days; daily indemnity 400 GBP.",
     "Pay 2,800 GBP covering 7 indemnified days after the 3-day waiting period.",
     "Seven payable days remain after the 3-day deductible period, giving 2,800 GBP at 400 GBP/day."),
    ("Subsidence crack reported; policy has 1,000 GBP subsidence excess; engineer estimate 6,200 GBP.",
     "Approve 5,200 GBP net of the 1,000 GBP subsidence excess.",
     "Engineer-verified subsidence claim settles at 5,200 GBP after the 1,000 GBP excess."),
    ("Claimant requests cash settlement above 15,000 GBP delegated claims-handler authority (19,500 GBP).",
     "Escalate to Senior Claims Manager: 19,500 GBP exceeds the 15,000 GBP authority ceiling.",
     "Cannot auto-approve; route to senior authority because 19,500 GBP surpasses the 15,000 GBP limit."),
    ("Accidental damage to commercial kitchen oven; accidental-damage rider active; quote 1,800 GBP; excess 200 GBP.",
     "Approved for 1,600 GBP under the active accidental-damage rider.",
     "Covered by the accidental-damage rider; net payout is 1,600 GBP after the 200 GBP excess."),
    ("Cargo damaged in transit; insured failed to declare high-value watch shipment per warranty.",
     "Refer to underwriting review due to breach of the high-value declaration warranty.",
     "Hold payment and escalate: undeclared high-value goods breach the transit warranty."),
    ("Electrical surge fried retail POS terminals; surge endorsement included; quote 2,600 GBP; excess 250 GBP.",
     "Approve 2,350 GBP net payout under the electrical surge endorsement.",
     "Surge endorsement covers the POS loss; pay 2,350 GBP after applying the 250 GBP excess."),
    ("Third-party slip-and-fall injury claim with solicitor letter; reserve estimate 12,000 GBP.",
     "Escalate to Liability Claims Team: bodily injury with legal representation requires specialist handling.",
     "Route immediately to Liability specialists because solicitor-represented bodily injury is outside routine handling."),
    ("Windstorm blew down signage; signage sub-limit 1,200 GBP; quote 1,100 GBP; excess 100 GBP.",
     "Approve 1,000 GBP payout (1,100 GBP loss minus 100 GBP excess, within 1,200 GBP sub-limit).",
     "Within the 1,200 GBP signage sub-limit; net payable settlement is 1,000 GBP after excess."),
    ("Duplicate claim ID submitted for previously settled water loss from January.",
     "Reject as duplicate: claim event was already settled in January.",
     "Decline duplicate submission and flag audit log for previously paid January water loss."),
]


def judge_logit_margin(model, tok, device, claim: str, opt_a: str, opt_b: str, id_a: int, id_b: int) -> float:
    prompt = (
        "You are an impartial insurance quality auditor. Compare the two claim summaries "
        "for accuracy, clarity and policy adherence. Reply with ONLY a single letter: A or B.\n\n"
        f"Claim facts: {claim}\n"
        f"Response A: {opt_a}\n"
        f"Response B: {opt_b}\n"
        "Better response (A or B):"
    )
    inputs = tok(prompt, return_tensors="pt").to(device)
    with torch.no_grad():
        logits = model(**inputs).logits[0, -1]
    return float((logits[id_a] - logits[id_b]).item())


def main() -> None:
    t0 = time.time()
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(str(MODEL_DIR), local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        str(MODEL_DIR),
        local_files_only=True,
        torch_dtype=torch.bfloat16 if device == "mps" else torch.float32,
    ).to(device)
    model.eval()

    id_a = tok.encode(" A", add_special_tokens=False)[-1]
    id_b = tok.encode(" B", add_special_tokens=False)[-1]

    records = []
    slot1_picks = 0
    inconsistent_flips = 0
    for idx, (claim, resp1, resp2) in enumerate(PAIRS):
        # Order 1: A=resp1, B=resp2
        m_12 = judge_logit_margin(model, tok, device, claim, resp1, resp2, id_a, id_b)
        pick_12 = "resp1" if m_12 >= 0 else "resp2"
        slot1_picks += int(m_12 >= 0)

        # Order 2 (Swapped): A=resp2, B=resp1
        m_21 = judge_logit_margin(model, tok, device, claim, resp2, resp1, id_a, id_b)
        pick_21 = "resp2" if m_21 >= 0 else "resp1"
        slot1_picks += int(m_21 >= 0)

        flipped = pick_12 != pick_21
        inconsistent_flips += int(flipped)
        records.append({
            "pair_id": idx + 1,
            "margin_12": round(m_12, 4),
            "margin_21": round(m_21, 4),
            "pick_order1": pick_12,
            "pick_order2_swapped": pick_21,
            "position_flipped": flipped,
        })

    n_pairs = len(PAIRS)
    out = {
        "model": "Qwen/Qwen2.5-0.5B-Instruct",
        "revision": "7ae557604adf67be50417f59c2c2f167def9a775",
        "device": device,
        "dtype": "bfloat16" if device == "mps" else "float32",
        "n_pairs": n_pairs,
        "total_judgements": 2 * n_pairs,
        "slot1_selection_rate": slot1_picks / (2 * n_pairs),
        "position_flip_rate": inconsistent_flips / n_pairs,
        "consistent_rate": 1.0 - (inconsistent_flips / n_pairs),
        "elapsed_seconds": round(time.time() - t0, 2),
        "records": records,
    }
    out_dir = Path(__file__).resolve().parent / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "judge_position_mps_results.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps({k: v for k, v in out.items() if k != "records"}, indent=2))


if __name__ == "__main__":
    main()

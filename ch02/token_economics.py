"""Same meaning, different token counts: languages and tokenizers compared."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "common"))
from env_header import header
header("ch02 token_economics.py")
from transformers import AutoTokenizer
S = {
 "English": "Your claim has been approved and the payment will reach your account within five working days.",
 "German": "Ihr Anspruch wurde genehmigt und die Zahlung wird innerhalb von fünf Werktagen auf Ihrem Konto eingehen.",
 "French": "Votre demande a été approuvée et le paiement arrivera sur votre compte dans un délai de cinq jours ouvrables.",
 "Hindi": "आपका दावा स्वीकृत हो गया है और भुगतान पाँच कार्य दिवसों के भीतर आपके खाते में पहुँच जाएगा।",
 "Odia": "ଆପଣଙ୍କ ଦାବି ଅନୁମୋଦିତ ହୋଇଛି ଏବଂ ପାଞ୍ଚ କାର୍ଯ୍ୟ ଦିବସ ମଧ୍ୟରେ ଦେୟ ଆପଣଙ୍କ ଖାତାରେ ପହଞ୍ଚିବ।",
 "Japanese": "お客様の請求は承認され、お支払いは5営業日以内にお客様の口座に届きます。",
 "Python": "def approve(claim):\n    claim.status = 'approved'\n    schedule_payment(claim, days=5)\n",
}
TOKS = ["openai-community/gpt2", "HuggingFaceTB/SmolLM2-135M", "Qwen/Qwen3-0.6B", "unsloth/Llama-3.2-1B-Instruct"]
toks = {t: AutoTokenizer.from_pretrained(t) for t in TOKS}
print(f"{'text':<9}" + "".join(f"{t.split('/')[1][:14]:>16}" for t in TOKS) + f"{'chars':>8}")
base = {}
for lang, s in S.items():
    counts = [len(toks[t](s, add_special_tokens=False).input_ids) for t in TOKS]
    base[lang] = counts
    print(f"{lang:<9}" + "".join(f"{n:>16}" for n in counts) + f"{len(s):>8}")
print("\ncost relative to English (same tokenizer):")
for lang in S:
    print(f"{lang:<9}" + "".join(f"{base[lang][i]/base['English'][i]:>16.2f}" for i in range(len(TOKS))))
print("\nvocabulary sizes: " + ", ".join(f"{t.split('/')[1]}={len(toks[t]):,}" for t in TOKS))

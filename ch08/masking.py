"""Section 8.2: formatting and response masking. (1) What a chat template turns a conversation into. (2) Where the
loss goes with and without masking: share of supervised tokens that are the answer. (3) Masking a multi-turn
conversation by assistant spans, found by rendering prefixes. (4) Three formatting bugs and how a test catches them."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "modules"))
import paths
from env_header import header
header("ch08 masking.py")
from transformers import AutoTokenizer
import claims_data as C, ft

tok = AutoTokenizer.from_pretrained("HuggingFaceTB/SmolLM2-135M-Instruct")
def render_ids(msgs, gen=False):
    """Render with the template, then tokenise without adding special tokens (the template already has them)."""
    return tok(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=gen), add_special_tokens=False).input_ids
tr, _, _ = C.splits()
ex = tr[0]
msgs = [{"role": "user", "content": ft.INSTRUCT_PROMPT.format(note=ex["note"])},
        {"role": "assistant", "content": C.target_text(ex["target"])}]
text = tok.apply_chat_template(msgs, tokenize=False)
print("1. The rendered conversation (SmolLM2-135M-Instruct template)")
for line in text.splitlines(): print("   | " + line[:110])

print("\n2. Supervised tokens with and without masking (first 200 training notes)")
for name, fmt in (("instruction prompt + chat template", "chat"), ("short prompt, no template", "short")):
    tot_p = tot_t = 0
    for e in tr[:200]:
        if fmt == "chat":
            u = [{"role": "user", "content": ft.INSTRUCT_PROMPT.format(note=e["note"])}]
            p = len(render_ids(u, gen=True))
            full = len(render_ids(u + [{"role": "assistant", "content": C.target_text(e["target"])}]))
            tot_p += p; tot_t += full - p
        else:
            ids, lab = ft.encode(tok, e); n = sum(l != -100 for l in lab); tot_p += len(ids) - n; tot_t += n
    print(f"   {name:36s}: prompt {tot_p/200:5.1f} tokens, answer {tot_t/200:4.1f} tokens; unmasked loss spends "
          f"{tot_p/(tot_p+tot_t):.0%} of its terms on the prompt")

print("\n3. Masking a multi-turn conversation by assistant spans")
conv = [{"role": "user", "content": "Triage: " + tr[1]["note"]}, {"role": "assistant", "content": C.target_text(tr[1]["target"])},
        {"role": "user", "content": "Why refer?"}, {"role": "assistant", "content": "The account of events changed between calls."}]
ids = render_ids(conv)
labels = [-100] * len(ids)
for k, msg in enumerate(conv):
    if msg["role"] != "assistant": continue
    start = len(render_ids(conv[:k], gen=True))   # prefix up to the assistant header
    end = len(render_ids(conv[:k + 1]))                            # prefix including this reply
    labels[start:end] = ids[start:end]
sup = [i for i, l in zip(ids, labels) if l != -100]
print(f"   {len(ids)} tokens, {len(sup)} supervised. Supervised text, joined: {tok.decode(sup)!r}")

print("\n4. Three formatting bugs")
gen = tok.apply_chat_template(msgs[:1], tokenize=False, add_generation_prompt=True)
nogen = tok.apply_chat_template(msgs[:1], tokenize=False, add_generation_prompt=False)
print(f"   a. Inference prompt without the generation header ends with {nogen[-25:]!r}; with it: {gen[-25:]!r}")
print(f"      a model trained on the second sees the first only at inference time and often continues the user turn.")
plain = tok(text).input_ids; doubled = tok(tok.bos_token + text).input_ids if tok.bos_token else plain
print(f"   b. BOS handling: template already starts with {text[:13]!r}; prepending BOS again changes the length "
      f"{len(plain)} -> {len(doubled)} tokens.")
ans = C.target_text(ex["target"])
a1, a2 = tok(ans).input_ids, tok(" " + ans).input_ids
print(f"   c. Leading space: the answer tokenizes to {len(a1)} tokens, ' '+answer to {len(a2)}; first tokens "
      f"{tok.convert_ids_to_tokens(a1[:2])} vs {tok.convert_ids_to_tokens(a2[:2])}")
print(f"      train and serve must split prompt and answer at the same character, or the first answer token differs.")

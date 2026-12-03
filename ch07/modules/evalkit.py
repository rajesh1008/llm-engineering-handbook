"""Shared measurement kit for Chapter 7: fixed evaluation sets and the metrics every compression experiment reports.
Metrics: perplexity on WikiText-103 test windows and on Kestrel claims text, KL divergence and top-1 agreement against the
uncompressed model's next-token distribution, and a 4-way multiple-choice fact probe split into common and rare facts."""
import os, math, hashlib
import torch, torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.abspath(os.path.join(HERE, "..", ".."))
KESTREL = (open(os.path.join(CODE, "ch03", "data", "eval_text.txt"), encoding="utf8").read() + "\n\n" +
           open(os.path.join(CODE, "ch07", "data", "kestrel_notes.txt"), encoding="utf8").read())
SMOL, QWEN = "HuggingFaceTB/SmolLM2-135M", "Qwen/Qwen2.5-0.5B"


def wikitext(split="test", shard=0):
    from huggingface_hub import hf_hub_download
    import pyarrow.parquet as pq
    name = f"wikitext-103-raw-v1/{split}-{shard:05d}-of-{2 if split == 'train' else 1:05d}.parquet"
    p = hf_hub_download("Salesforce/wikitext", name, repo_type="dataset")
    return "".join(pq.read_table(p).column("text").to_pylist())


def load(name=SMOL, dtype=torch.float32):
    tok = AutoTokenizer.from_pretrained(name)
    m = AutoModelForCausalLM.from_pretrained(name, dtype=dtype).eval()
    return m, tok


def windows(tok, text, n, T, max_chars=3_000_000):
    """n consecutive non-overlapping windows of T tokens from the start of text (deterministic)."""
    ids = tok(text[:max_chars], return_tensors="pt").input_ids[0]
    n = min(n, len(ids) // T)
    return ids[: n * T].view(n, T)


_cache = {}
def eval_sets(tok, wiki_n=32, wiki_T=512, kl_n=8, kl_T=256, calib_n=16, calib_T=256):
    """The fixed sets: wiki (test split), kestrel (claims text, 256-token windows), kl (test split, after the wiki windows),
    calib (validation split, for data-driven importance and quantisation calibration)."""
    key = (tok.name_or_path, wiki_n, wiki_T, kl_n, kl_T, calib_n, calib_T)
    if key not in _cache:
        test = wikitext("test")
        allw = windows(tok, test, wiki_n * wiki_T // kl_T + kl_n, kl_T)
        wiki = allw[: wiki_n * wiki_T // kl_T].reshape(wiki_n, wiki_T)
        kl = allw[wiki_n * wiki_T // kl_T:]
        _cache[key] = dict(wiki=wiki, kl=kl, kestrel=windows(tok, KESTREL, 100, 256),
                           calib=windows(tok, wikitext("validation"), calib_n, calib_T))
    return _cache[key]


def digest(t):
    return hashlib.sha256(t.numpy().tobytes()).hexdigest()[:12]


@torch.no_grad()
def window_nll(model, wins, B=8):
    """Mean next-token NLL per window (tensor of length n)."""
    out = []
    for i in range(0, len(wins), B):
        x = wins[i:i + B]
        logits = model(x, use_cache=False).logits.float()
        nll = F.cross_entropy(logits[:, :-1].reshape(-1, logits.size(-1)), x[:, 1:].reshape(-1), reduction="none")
        out.append(nll.view(x.size(0), -1).mean(1))
    return torch.cat(out)


def ppl(model, wins, B=8):
    return math.exp(window_nll(model, wins, B).mean().item())


@torch.no_grad()
def ref_logprobs(model, wins, B=4):
    """Reference next-token log-probabilities, stored in float16 to save memory."""
    return torch.cat([F.log_softmax(model(wins[i:i + B], use_cache=False).logits.float(), -1).half()
                      for i in range(0, len(wins), B)])


@torch.no_grad()
def kl_top1(model, wins, ref, B=4):
    """Mean KL(reference || model) per token in nats, and share of positions where the argmax token agrees."""
    kls, agree, n = 0.0, 0, 0
    for i in range(0, len(wins), B):
        lp = F.log_softmax(model(wins[i:i + B], use_cache=False).logits.float(), -1)
        r = ref[i:i + B].float()
        kls += (r.exp() * (r - lp)).sum(-1).sum().item()
        agree += (r.argmax(-1) == lp.argmax(-1)).sum().item()
        n += r.shape[0] * r.shape[1]
    return kls / n, agree / n


# Capital-city probe (40-way choice within each half). "Common" countries appear often in web text; "rare" ones much less.
COMMON = [("France", "Paris"), ("Germany", "Berlin"), ("Italy", "Rome"), ("Spain", "Madrid"), ("Japan", "Tokyo"),
          ("the United Kingdom", "London"), ("Russia", "Moscow"), ("China", "Beijing"), ("Egypt", "Cairo"),
          ("Greece", "Athens"), ("Canada", "Ottawa"), ("Ireland", "Dublin"), ("Portugal", "Lisbon"), ("Austria", "Vienna"),
          ("Norway", "Oslo"), ("Sweden", "Stockholm"), ("Poland", "Warsaw"), ("Thailand", "Bangkok"),
          ("Argentina", "Buenos Aires"), ("India", "New Delhi"), ("South Korea", "Seoul"), ("Belgium", "Brussels"),
          ("Denmark", "Copenhagen"), ("Finland", "Helsinki"), ("Hungary", "Budapest"), ("the Czech Republic", "Prague"),
          ("Turkey", "Ankara"), ("Iran", "Tehran"), ("Iraq", "Baghdad"), ("Kenya", "Nairobi"), ("Peru", "Lima"),
          ("Chile", "Santiago"), ("Cuba", "Havana"), ("the Philippines", "Manila"), ("Indonesia", "Jakarta"),
          ("Vietnam", "Hanoi"), ("Australia", "Canberra"), ("Switzerland", "Bern"), ("Mexico", "Mexico City"),
          ("the Netherlands", "Amsterdam")]
RARE = [("Burkina Faso", "Ouagadougou"), ("Mali", "Bamako"), ("Niger", "Niamey"), ("Chad", "N'Djamena"),
        ("Eritrea", "Asmara"), ("Lesotho", "Maseru"), ("Malawi", "Lilongwe"), ("Zambia", "Lusaka"),
        ("Botswana", "Gaborone"), ("Namibia", "Windhoek"), ("Rwanda", "Kigali"), ("Togo", "Lomé"),
        ("Gabon", "Libreville"), ("Mauritania", "Nouakchott"), ("Sierra Leone", "Freetown"), ("Liberia", "Monrovia"),
        ("Guinea", "Conakry"), ("the Gambia", "Banjul"), ("Kyrgyzstan", "Bishkek"), ("Tajikistan", "Dushanbe"),
        ("Turkmenistan", "Ashgabat"), ("Uzbekistan", "Tashkent"), ("Mongolia", "Ulaanbaatar"), ("Bhutan", "Thimphu"),
        ("Laos", "Vientiane"), ("Moldova", "Chisinau"), ("Belarus", "Minsk"), ("Lithuania", "Vilnius"),
        ("Latvia", "Riga"), ("Estonia", "Tallinn"), ("Slovenia", "Ljubljana"), ("Slovakia", "Bratislava"),
        ("North Macedonia", "Skopje"), ("Albania", "Tirana"), ("Montenegro", "Podgorica"), ("Paraguay", "Asunción"),
        ("Uruguay", "Montevideo"), ("Honduras", "Tegucigalpa"), ("Nicaragua", "Managua"), ("Suriname", "Paramaribo")]


def _items(tok):
    key = ("facts", tok.name_or_path)
    if key not in _cache:
        items = []
        for group, facts in (("common", COMMON), ("rare", RARE)):
            opts = [tok(" " + c, add_special_tokens=False).input_ids for _, c in facts]
            for i, (country, cap) in enumerate(facts):
                items.append((group, tok(f"The capital of {country} is", add_special_tokens=False).input_ids, opts, i))
        _cache[key] = items
    return _cache[key]


@torch.no_grad()
def facts(model, tok, B=80):
    """40-way choice within each half: the true capital must score highest (summed log-probability) among all 40
    capitals of its half. With 40 options chance is 2.5%, so the probe has room to fall when knowledge is damaged."""
    items = _items(tok)
    pad = tok.pad_token_id if tok.pad_token_id is not None else 0
    seqs = [(gi, oi, p, o) for gi, (_, p, opts, _) in enumerate(items) for oi, o in enumerate(opts)]
    scores = torch.zeros(len(items), 40)
    for i in range(0, len(seqs), B):
        chunk = seqs[i:i + B]
        L = max(len(p) + len(o) for _, _, p, o in chunk)
        x = torch.full((len(chunk), L), pad); m = torch.zeros(len(chunk), L, dtype=torch.long)
        for j, (_, _, p, o) in enumerate(chunk):
            q = p + o; x[j, :len(q)] = torch.tensor(q); m[j, :len(q)] = 1
        lp = F.log_softmax(model(x, attention_mask=m, use_cache=False).logits.float(), -1)
        for j, (gi, oi, p, o) in enumerate(chunk):
            scores[gi, oi] = sum(lp[j, len(p) - 1 + k, t].item() for k, t in enumerate(o))
    hit = {"common": [], "rare": []}
    for gi, (g, _, _, ans) in enumerate(items):
        hit[g].append(int(scores[gi].argmax()) == ans)
    return {g: sum(v) / len(v) for g, v in hit.items()}, hit


def n_params(model, decoder_only=False):
    ps = model.model.layers.parameters() if decoder_only else model.parameters()
    return sum(p.numel() for p in ps)


def measure(model, tok, ref=None, sets=None):
    """Every metric the chapter's tables report, in one dict."""
    sets = sets or eval_sets(tok)
    r = dict(wiki=ppl(model, sets["wiki"]), kestrel=ppl(model, sets["kestrel"]))
    if ref is not None:
        r["kl"], r["top1"] = kl_top1(model, sets["kl"], ref)
    f, _ = facts(model, tok)
    r["common"], r["rare"] = f["common"], f["rare"]
    return r


HEAD = f"{'variant':>30} | {'params M':>8} | {'wiki ppl':>8} | {'kestrel ppl':>11} | {'KL nats':>7} | {'top-1':>6} | {'common':>6} | {'rare':>5}"
def row(name, model, r):
    kl = f"{r['kl']:7.4f}" if "kl" in r else f"{'-':>7}"
    t1 = f"{r['top1']:6.1%}" if "top1" in r else f"{'-':>6}"
    return (f"{name:>30} | {n_params(model) / 1e6:8.1f} | {r['wiki']:8.2f} | {r['kestrel']:11.2f} | {kl} | {t1} | "
            f"{r['common']:6.0%} | {r['rare']:5.0%}")


def drop_blocks(model, drop):
    """Remove decoder blocks in place (indices refer to the current list) and fix the layer indices the KV cache uses."""
    keep = [b for i, b in enumerate(model.model.layers) if i not in set(drop)]
    model.model.layers = torch.nn.ModuleList(keep)
    for i, b in enumerate(keep):
        b.self_attn.layer_idx = i
    model.config.num_hidden_layers = len(keep)
    if getattr(model.config, "layer_types", None):
        model.config.layer_types = [t for i, t in enumerate(model.config.layer_types) if i not in set(drop)]
    return model

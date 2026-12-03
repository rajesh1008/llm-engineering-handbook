"""Section 7.6: the same bfloat16 model evaluated several times on the box CPU. A float32 model gives the same
perplexity every time; the bfloat16 copy may not, which matters when the difference you are trying to detect between
two formats is smaller than the spread of one of them."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "modules"))
import paths
from env_header import header
header("ch07 bf16_repeat.py")
import torch, copy
import evalkit as E
torch.manual_seed(0); torch.set_num_threads(8)

base, tok = E.load(E.SMOL)
sets = E.eval_sets(tok)
print("   run | float32 wiki ppl | float32 kestrel ppl | bfloat16 wiki ppl | bfloat16 kestrel ppl")
for i in range(4):
    bf = copy.deepcopy(base).to(torch.bfloat16)
    print(f"   {i + 1:3d} | {E.ppl(base, sets['wiki']):16.2f} | {E.ppl(base, sets['kestrel']):19.2f} | "
          f"{E.ppl(bf, sets['wiki']):17.2f} | {E.ppl(bf, sets['kestrel']):20.2f}", flush=True)
    del bf

"""Section 6.3: splitting the model itself, on four CPU processes (gloo). Tensor parallelism of a kgpt block
(Megatron-style column/row split), a naive pipeline over four stages, and expert parallelism with all-to-all."""
import sys, os, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "modules"))
import paths
import torch, torch.nn as nn, torch.nn.functional as F, torch.distributed as dist, torch.multiprocessing as mp
from kgpt import Config, GPT, rope_tables, apply_rope

W = 4
cfg = Config(vocab=8192, d=256, n_layers=4, n_heads=4, d_ff=688, ctx=256)     # MHA: one head per rank


def tp_block(blk, x, rope, rank):
    """One pre-norm block with attention heads and FFN columns split over W ranks; two all-reduces."""
    B, T, d = x.shape
    hd, Hl = cfg.hd, cfg.n_heads // W
    rows = slice(rank * Hl * hd, (rank + 1) * Hl * hd)               # this rank's heads
    h = blk.n1(x)
    q, k, v = (F.linear(h, getattr(blk.attn, n).weight[rows]).view(B, T, Hl, hd).transpose(1, 2) for n in "qkv")
    q, k = apply_rope(q, *rope), apply_rope(k, *rope)
    y = F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).reshape(B, T, Hl * hd)
    part = F.linear(y, blk.attn.o.weight[:, rows])                    # row-parallel: a partial sum
    dist.all_reduce(part); x = x + part
    f = cfg.d_ff // W
    cols = slice(rank * f, (rank + 1) * f)                            # this rank's FFN columns
    h = blk.n2(x)
    a = F.silu(F.linear(h, blk.ffn.gate.weight[cols])) * F.linear(h, blk.ffn.up.weight[cols])
    part = F.linear(a, blk.ffn.down.weight[:, cols])
    dist.all_reduce(part)
    return x + part


def worker(rank, q):
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT="29534")
    torch.set_num_threads(2)
    dist.init_process_group("gloo", rank=rank, world_size=W)
    out = {}
    torch.manual_seed(0)
    model = GPT(cfg).eval()
    x_ids = torch.randint(0, cfg.vocab, (2, 128), generator=torch.Generator().manual_seed(1))
    y_ids = torch.randint(0, cfg.vocab, (2, 128), generator=torch.Generator().manual_seed(2))

    # 1. Tensor parallelism: the same block, split four ways.
    with torch.no_grad():
        x = model.tok(x_ids); rope = rope_tables(cfg.hd, 128, cfg.rope_theta, 0)
        ref = model.blocks[0](x, rope)
        tp = tp_block(model.blocks[0], x, rope, rank)
    blk = model.blocks[0]
    full_w = sum(p.numel() for n, p in blk.named_parameters() if p.dim() == 2)
    out["tp"] = ((tp - ref).abs().max().item(), ref.abs().max().item(), full_w, full_w // W, x.numel() * 4)

    # 2. A naive pipeline: rank r owns block r (rank 0 also the embedding, rank 3 the norm and head).
    torch.manual_seed(0); m = GPT(cfg)
    ref_m = GPT(cfg); ref_m.load_state_dict(m.state_dict())
    F.cross_entropy(ref_m(x_ids).flatten(0, 1), y_ids.flatten()).backward()
    rope = rope_tables(cfg.hd, 128, cfg.rope_theta, 0)
    shape = (2, 128, cfg.d)
    def pp_step():
        """One forward and backward through the pipeline. Returns this rank's compute intervals (perf_counter
        is the same monotonic clock in every process on one machine, so intervals compare across ranks)."""
        m.zero_grad(set_to_none=True); iv = []
        if rank == 0:
            s = time.perf_counter(); h_in = m.tok(x_ids)
        else:
            h_in = torch.empty(shape); dist.recv(h_in, rank - 1); h_in.requires_grad_(True); s = time.perf_counter()
        h_out = m.blocks[rank](h_in, rope)
        if rank < W - 1:
            iv.append((s, time.perf_counter()))
            dist.send(h_out.detach(), rank + 1)
            g = torch.empty(shape); dist.recv(g, rank + 1); s = time.perf_counter()
            h_out.backward(g)
        else:
            F.cross_entropy(m.head(m.norm(h_out)).flatten(0, 1), y_ids.flatten()).backward()
        iv.append((s, time.perf_counter()))
        if rank > 0:
            dist.send(h_in.grad, rank - 1)
        return iv
    for _ in range(3):                                          # warm up, then keep the last step
        dist.barrier(); iv = pp_step()
    mine = [p for n, p in m.named_parameters() if n.startswith(f"blocks.{rank}.")]
    theirs = [p for n, p in ref_m.named_parameters() if n.startswith(f"blocks.{rank}.")]
    gd = max((a.grad - b.grad).abs().max().item() for a, b in zip(mine, theirs))
    out["pp"] = (gd, iv, sum(p.numel() for p in mine))

    # 3. Expert parallelism: one expert (a small SwiGLU FFN) per rank, top-1 routing, all-to-all dispatch.
    torch.manual_seed(0)
    d, ff, n_tok = 64, 128, 256
    experts = [nn.ModuleDict({"gate": nn.Linear(d, ff, bias=False), "up": nn.Linear(d, ff, bias=False),
                              "down": nn.Linear(ff, d, bias=False)}) for _ in range(W)]
    router = nn.Linear(d, W, bias=False)
    ffn = lambda e, z: e["down"](F.silu(e["gate"](z)) * e["up"](z))
    toks = torch.randn(n_tok, d, generator=torch.Generator().manual_seed(10 + rank))   # this rank's tokens
    with torch.no_grad():
        choice = router(toks).argmax(-1)
        ref = torch.stack([ffn(experts[c], t) for c, t in zip(choice.tolist(), toks)])
        order = choice.argsort(stable=True)
        send_counts = torch.bincount(choice, minlength=W)
        recv_counts = torch.empty_like(send_counts)
        try:
            dist.all_to_all_single(recv_counts, send_counts)              # how many tokens each rank will send me
            recv = torch.empty(int(recv_counts.sum()), d)
            t = time.perf_counter()
            dist.all_to_all_single(recv, toks[order], recv_counts.tolist(), send_counts.tolist())
            done = ffn(experts[rank], recv)                               # my expert on everyone's tokens for it
            back = torch.empty(n_tok, d)
            dist.all_to_all_single(back, done, send_counts.tolist(), recv_counts.tolist())
            a2a = time.perf_counter() - t
            mine_out = torch.empty_like(back); mine_out[order] = back
            out["ep"] = ((mine_out - ref).abs().max().item(), int(recv_counts.sum()), send_counts.tolist(), a2a)
        except Exception as e:
            out["ep"] = f"{type(e).__name__}: {str(e).splitlines()[0][:100]}"
    q.put((rank, out))
    dist.destroy_process_group()


if __name__ == "__main__":
    from env_header import header
    header("ch06 model_parallel.py")
    ctx = mp.get_context("spawn"); q = ctx.Queue()
    ps = [ctx.Process(target=worker, args=(r, q)) for r in range(W)]
    [p.start() for p in ps]
    res = dict(q.get() for _ in range(W)); [p.join() for p in ps]
    diff, scale, fw, lw, ar = res[0]["tp"]
    print(f"1. Tensor parallelism over {W} ranks: one kgpt block (d=256, 4 heads, SwiGLU 688), batch 2 x 128")
    print(f"   max |TP output - single-process output| {diff:.2e} (largest output value {scale:.2f})")
    print(f"   block matrices per rank {lw:,} of {fw:,}; 2 all-reduces per block forward, {ar / 1e6:.2f} MB each")
    print(f"   (and 2 more in the backward pass), on the critical path of every layer")
    print(f"\n2. Naive pipeline: 4 stages, one block each, one batch (forward to the last stage, backward to the first)")
    t0 = min(iv[0][0] for _, iv, _ in (res[r]["pp"] for r in range(W)))
    t1 = max(iv[-1][1] for _, iv, _ in (res[r]["pp"] for r in range(W)))
    print(f"   step time (first compute starts to last compute ends, all ranks): {(t1 - t0) * 1e3:.1f} ms")
    print(f"   {'rank':>4} | {'params':>9} | {'max |grad - reference|':>22} | {'computing':>9} | {'idle':>5} | timeline (ms from step start)")
    for r in range(W):
        gd, iv, n = res[r]["pp"]
        busy = sum(e - s for s, e in iv)
        tl = "  ".join(f"{(s - t0) * 1e3:.1f}-{(e - t0) * 1e3:.1f}" for s, e in iv)
        print(f"   {r:>4} | {n:9,} | {gd:22.2e} | {busy * 1e3:6.1f} ms | {1 - busy / (t1 - t0):5.0%} | {tl}")
    print(f"\n3. Expert parallelism: {W} experts, one per rank, top-1 routing of 256 tokens per rank, all-to-all")
    if isinstance(res[0]["ep"], str):
        print("   " + res[0]["ep"])
    else:
        print(f"   {'rank':>4} | {'max |EP - local|':>16} | {'tokens sent to experts 0-3':>26} | {'tokens my expert ran':>20}")
        for r in range(W):
            e, n_recv, sc, a2a = res[r]["ep"]
            print(f"   {r:>4} | {e:16.2e} | {str(sc):>26} | {n_recv:>20}")
        loads = [res[r]["ep"][1] for r in range(W)]
        print(f"   load on the busiest expert / mean: {max(loads) / (sum(loads) / W):.2f} (every rank waits for it)")

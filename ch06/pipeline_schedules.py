"""Section 6.4: pipeline schedules on four CPU processes (gloo). GPipe (all forwards, then all backwards) and
1F1B (one forward, one backward) with M micro-batches, against a single-process reference; a unit-time
simulation that draws both schedules; and overlapping an all-reduce with computation."""
import sys, os, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "modules"))
import paths
import torch, torch.nn.functional as F, torch.distributed as dist, torch.multiprocessing as mp
from kgpt import Config, GPT, rope_tables

W, GB, T = 4, 16, 128                                       # 4 stages; global batch 16 sequences of 128 tokens
cfg = Config(vocab=1024, d=256, n_layers=4, n_heads=4, d_ff=688, ctx=T)   # small vocab keeps stages balanced


def schedule(kind, rank, M):
    """The order of operations on one stage: ('F', i) or ('B', i) for micro-batch i."""
    if kind == "gpipe":
        return [("F", i) for i in range(M)] + [("B", i) for i in range(M)]
    warm = min(W - rank - 1, M)                             # 1F1B: warm up, then alternate, then drain
    ops = [("F", i) for i in range(warm)]
    for i in range(warm, M):
        ops += [("F", i), ("B", i - warm)]
    ops += [("B", i) for i in range(M - warm, M)]
    return ops


def run_pipeline(m, rank, kind, xs, ys, rope):
    """One training step through the pipeline. Returns compute intervals and the peak number of micro-batches
    whose activations this stage was holding (forward done, backward not yet)."""
    M, shape = len(xs), (xs[0].shape[0], T, cfg.d)
    m.zero_grad(set_to_none=True)
    stash, iv, peak, sends = {}, [], 0, []
    for op, i in schedule(kind, rank, M):
        if op == "F":
            if rank == 0:
                s = time.perf_counter(); h_in = m.tok(xs[i])
            else:
                h_in = torch.empty(shape); dist.recv(h_in, rank - 1); h_in.requires_grad_(True); s = time.perf_counter()
            h_out = m.blocks[rank](h_in, rope)
            if rank == W - 1:
                h_out = F.cross_entropy(m.head(m.norm(h_out)).flatten(0, 1), ys[i].flatten()) / M
            iv.append(("F", s, time.perf_counter()))
            if rank < W - 1:
                sends.append(dist.isend(h_out.detach(), rank + 1))
            stash[i] = (h_in, h_out); peak = max(peak, len(stash))
        else:
            h_in, h_out = stash.pop(i)
            if rank == W - 1:
                s = time.perf_counter(); h_out.backward()
            else:
                g = torch.empty(shape); dist.recv(g, rank + 1); s = time.perf_counter(); h_out.backward(g)
            iv.append(("B", s, time.perf_counter()))
            if rank > 0:
                sends.append(dist.isend(h_in.grad, rank - 1))
    for h in sends:
        h.wait()
    return iv, peak


def worker(rank, q):
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT="29541")
    torch.set_num_threads(2)
    dist.init_process_group("gloo", rank=rank, world_size=W)
    torch.manual_seed(0)
    m = GPT(cfg)
    ref = GPT(cfg); ref.load_state_dict(m.state_dict())
    g = torch.Generator().manual_seed(1)
    X = torch.randint(0, cfg.vocab, (GB, T), generator=g); Y = torch.randint(0, cfg.vocab, (GB, T), generator=g)
    F.cross_entropy(ref(X).flatten(0, 1), Y.flatten()).backward()          # full batch on one process
    rope = rope_tables(cfg.hd, T, cfg.rope_theta, 0)
    mine = lambda mod: [p for n, p in mod.named_parameters() if n.startswith(f"blocks.{rank}.")]
    out = {}
    for kind in ("gpipe", "1f1b"):
        for M in (1, 2, 4, 8, 16):
            xs, ys = X.chunk(M), Y.chunk(M)
            best = None
            for _ in range(4):                                             # warm up, keep the fastest step
                dist.barrier()
                iv, peak = run_pipeline(m, rank, kind, xs, ys, rope)
                t0 = torch.tensor([iv[0][1]], dtype=torch.float64); t1 = torch.tensor([iv[-1][2]], dtype=torch.float64)
                dist.all_reduce(t0, op=dist.ReduceOp.MIN); dist.all_reduce(t1, op=dist.ReduceOp.MAX)
                span = (t1 - t0).item()
                if best is None or span < best[0]:
                    best = (span, sum(e - s for _, s, e in iv), peak, iv, t0.item())
            gd = max((a.grad - b.grad).abs().max().item() for a, b in zip(mine(m), mine(ref)))
            out[(kind, M)] = best + (gd,)

    # Activation bytes one micro-batch of 1 sequence keeps alive in this stage (saved-tensor hooks, as in 6.1).
    seen = {}
    def pack(t):
        s = t.untyped_storage(); seen[s.data_ptr()] = s.nbytes(); return t
    with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
        h = m.blocks[rank](torch.randn(1, T, cfg.d, requires_grad=True), rope)
    out["act_per_seq"] = sum(seen.values())

    # Overlap: a 16 MB gradient all-reduce, then 8 matmuls, sequentially and overlapped (async_op=True).
    buf = torch.randn(4 * 1024 * 1024); a = torch.randn(1024, 1024); b = torch.randn(1024, 1024)
    def compute():
        for _ in range(8):
            a @ b
    modes = ("compute only", "all-reduce only", "sequential", "overlapped")
    ts = {k: [] for k in modes}
    for _ in range(15):                                                    # round-robin, keep the best of 15
        for mode in modes:
            dist.barrier(); s = time.perf_counter()
            if mode == "compute only":
                compute()
            elif mode == "all-reduce only":
                dist.all_reduce(buf)
            elif mode == "sequential":
                dist.all_reduce(buf); compute()
            else:
                h = dist.all_reduce(buf, async_op=True); compute(); h.wait()
            ts[mode].append(time.perf_counter() - s)
    res = {k: min(v) for k, v in ts.items()}
    out["overlap"] = res
    q.put((rank, out))
    dist.destroy_process_group()


def simulate(kind, M, tf=1, tb=2):
    """Unit-time simulation: forward takes tf, backward tb, communication is free. Returns per-stage strings."""
    done, free, lanes = {}, [0] * W, [[] for _ in range(W)]
    todo = {r: schedule(kind, r, M) for r in range(W)}
    while any(todo.values()):
        for r in range(W):
            if not todo[r]:
                continue
            op, i = todo[r][0]
            dep = (("F", r - 1, i) if r > 0 else None) if op == "F" else (("B", r + 1, i) if r < W - 1 else ("F", r, i))
            if dep is not None and dep not in done:
                continue
            start = max(free[r], done.get(dep, 0)) if dep else free[r]
            end = start + (tf if op == "F" else tb)
            done[(op, r, i)] = end; free[r] = end; lanes[r].append((start, end, op, i)); todo[r].pop(0)
    span = max(free)
    rows = []
    for r in range(W):
        line = ["."] * span
        for s, e, op, i in lanes[r]:
            ch = str(i % 10) if op == "F" else "abcdefghij"[i % 10]
            for t in range(s, e):
                line[t] = ch
        rows.append("".join(line))
    busy = W * M * (tf + tb)
    return rows, span, 1 - busy / (W * span)


if __name__ == "__main__":
    from env_header import header
    header("ch06 pipeline_schedules.py")
    print("1. Unit-time simulation, 4 stages, 8 micro-batches, forward = 1 unit, backward = 2 units")
    print("   digits = forward of micro-batch 0-7, letters a-h = its backward, '.' = idle")
    for kind in ("gpipe", "1f1b"):
        rows, span, idle = simulate(kind, 8)
        print(f"   {kind:>5}: {span} units, idle {idle:.0%} (formula (p-1)/(m+p-1) = {3 / 11:.0%})")
        for r, row in enumerate(rows):
            print(f"     stage {r} |{row}|")
    ctx = mp.get_context("spawn"); q = ctx.Queue()
    ps = [ctx.Process(target=worker, args=(r, q)) for r in range(W)]
    [p.start() for p in ps]
    res = dict(q.get() for _ in range(W)); [p.join() for p in ps]
    print(f"\n2. Real pipeline on 4 gloo processes: kgpt d=256, one block per stage, global batch {GB} x {T} tokens")
    print(f"   {'schedule':>8} | {'M':>2} | {'step ms':>7} | {'compute ms':>10} | {'idle':>5} | {'(p-1)/(m+p-1)':>13} | {'peak stash per stage':>20} | max |grad - ref|")
    for kind in ("gpipe", "1f1b"):
        for M in (1, 2, 4, 8, 16):
            span = res[0][(kind, M)][0]
            busy = sum(res[r][(kind, M)][1] for r in range(W))
            peaks = [res[r][(kind, M)][2] for r in range(W)]
            gd = max(res[r][(kind, M)][5] for r in range(W))
            print(f"   {kind:>8} | {M:>2} | {span * 1e3:7.1f} | {busy * 1e3:10.1f} | {1 - busy / (W * span):5.0%} | {3 / (M + 3):13.0%} | "
                  f"{str(peaks):>20} | {gd:.2e}")
    a = res[0]["act_per_seq"]
    print(f"   activations kept per stage per sequence: {a / 1e6:.2f} MB; at M=16 (1 sequence each), GPipe stage 0 "
          f"holds {16 * a / 1e6:.1f} MB, 1F1B {4 * a / 1e6:.1f} MB")
    print("\n3. Overlapping a 16 MB all-reduce with 8 matmuls (1024x1024), best of 15, rank 0")
    o = res[0]["overlap"]
    for k, v in o.items():
        print(f"   {k:>15}: {v * 1e3:6.1f} ms")
    hidden = (o["compute only"] + o["all-reduce only"] - o["overlapped"]) / o["all-reduce only"]
    print(f"   overlapped saves {(o['sequential'] - o['overlapped']) * 1e3:.1f} ms against sequential; "
          f"(compute + all-reduce - overlapped) / all-reduce = {hidden:.0%} of the all-reduce hidden")

"""Section 6.2: data parallelism on four CPU processes (gloo backend). DDP against a single process,
then ZeRO-1 (ZeroRedundancyOptimizer) and FSDP2 (fully_shard) against DDP: same losses, less memory per rank."""
import sys, os, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "modules"))
import paths
import torch, torch.nn.functional as F, torch.distributed as dist, torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.distributed.optim import ZeroRedundancyOptimizer
from torch.distributed.fsdp import fully_shard
from kgpt import Config, GPT
from corpus import get_corpus
from loop import get_batch

W, B, T, STEPS = 4, 16, 128, 30
cfg = Config(vocab=8192, d=192, n_layers=4, n_heads=4, n_kv=2, d_ff=512, ctx=T)


def batches(tr, n):
    g = torch.Generator().manual_seed(0)
    return [get_batch(tr, B, T, g) for _ in range(n)]          # identical global batches on every rank


def local_numel(ts):
    return sum((t.to_local() if hasattr(t, "to_local") else t).numel() for t in ts)


def opt_state_numel(opt):
    st = opt.optim.state if isinstance(opt, ZeroRedundancyOptimizer) else opt.state
    return sum(local_numel([v]) for s in st.values() for v in s.values() if torch.is_tensor(v) and v.dim() > 0)


def run(rank, mode, data):
    torch.manual_seed(0)
    m = GPT(cfg)
    if mode == "ddp":
        model = DDP(m); opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    elif mode == "zero1":
        model = DDP(m); opt = ZeroRedundancyOptimizer(model.parameters(), optimizer_class=torch.optim.AdamW, lr=1e-3)
    else:                                                    # fsdp2: shard each block, then the root
        for b in m.blocks:
            fully_shard(b)
        fully_shard(m); model = m; opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    losses, t0 = [], time.perf_counter()
    for x, y in data:
        xs, ys = x.chunk(W)[rank], y.chunk(W)[rank]            # this rank's quarter of the global batch
        loss = F.cross_entropy(model(xs).flatten(0, 1), ys.flatten())
        loss.backward()
        opt.step(); opt.zero_grad(set_to_none=True)
        lt = loss.detach().clone(); dist.all_reduce(lt); losses.append(lt.item() / W)   # global mean loss
    secs = time.perf_counter() - t0
    mem = (local_numel(model.parameters()), opt_state_numel(opt))
    return losses, secs, mem


def worker(rank, q):
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT="29533")
    torch.set_num_threads(2)
    dist.init_process_group("gloo", rank=rank, world_size=W)
    tok, tr, va = get_corpus()
    data = batches(tr, STEPS)
    # 1. One step: DDP's averaged gradient against the full batch in one process.
    torch.manual_seed(0); ref = GPT(cfg)
    x, y = data[0]
    F.cross_entropy(ref(x).flatten(0, 1), y.flatten()).backward()
    torch.manual_seed(0); ddp = DDP(GPT(cfg))
    F.cross_entropy(ddp(x.chunk(W)[rank]).flatten(0, 1), y.chunk(W)[rank].flatten()).backward()
    diff = max((a.grad - b.grad).abs().max().item() for a, b in zip(ref.parameters(), ddp.module.parameters()))
    scale = max(a.grad.abs().max().item() for a in ref.parameters())
    out = {"grad": (diff, scale)}
    # 2. Thirty steps under each scheme.
    for mode in ["ddp", "zero1", "fsdp2"]:
        dist.barrier()
        out[mode] = run(rank, mode, data)
    # 3. Collectives on 16 MB of float32.
    t = torch.randn(4_000_000)
    def best(f, n=5):
        r = 1e9
        for _ in range(n):
            dist.barrier(); s = time.perf_counter(); f(); r = min(r, time.perf_counter() - s)
        return r
    out["allreduce"] = best(lambda: dist.all_reduce(t))
    shard = torch.empty(len(t) // W)
    try:
        out["reduce_scatter"] = best(lambda: dist.reduce_scatter_tensor(shard, t))
        out["all_gather"] = best(lambda: dist.all_gather_into_tensor(t, shard))
    except Exception as e:
        out["rs_error"] = f"{type(e).__name__}: {str(e).splitlines()[0][:90]}"
    q.put((rank, out))
    dist.destroy_process_group()


if __name__ == "__main__":
    from env_header import header
    header("ch06 data_parallel.py")
    ctx = mp.get_context("spawn"); q = ctx.Queue()
    ps = [ctx.Process(target=worker, args=(r, q)) for r in range(W)]
    [p.start() for p in ps]
    res = dict(q.get() for _ in range(W))
    [p.join() for p in ps]
    r0 = res[0]
    n = GPT(cfg).n_params()
    print(f"model: {n:,} parameters; global batch {B} x {T} tokens split over {W} processes (gloo, 2 threads each)")
    d, s = r0["grad"]
    print(f"\n1. DDP gradient (mean of 4 quarter-batches) against one process on the full batch:")
    print(f"   max |difference| {d:.2e}, largest gradient entry {s:.2e} (relative {d / s:.1e})")
    print(f"\n2. {STEPS} AdamW steps, same data and seed. Values per rank, in float32 numbers")
    print(f"   {'scheme':<34} | {'loss @1':>7} | {'loss @30':>8} | {'max |loss - DDP|':>16} | {'weights held':>12} | {'optimizer state':>15} | {'time':>6}")
    base = r0["ddp"][0]
    for mode, lab in [("ddp", "DDP (replicate everything)"), ("zero1", "ZeRO-1 (ZeroRedundancyOptimizer)"), ("fsdp2", "FSDP2 (fully_shard per block)")]:
        L, secs, (pn, on) = r0[mode]
        dev = max(abs(a - b) for a, b in zip(L, base))
        print(f"   {lab:<34} | {L[0]:7.4f} | {L[-1]:8.4f} | {dev:16.2e} | {pn:12,} | {on:15,} | {secs:5.1f}s")
    on_ranks = [res[r]["zero1"][2][1] for r in range(W)]
    print(f"   ZeRO-1 optimizer state on ranks 0-3: {', '.join(f'{v:,}' for v in on_ranks)} (sum {sum(on_ranks):,}; DDP holds {r0['ddp'][2][1]:,} on every rank)")
    print(f"\n3. Collectives on a 16 MB float32 tensor across {W} processes (best of 5)")
    print(f"   all_reduce                 {r0['allreduce'] * 1e3:7.1f} ms")
    if "rs_error" in r0:
        print(f"   reduce_scatter: {r0['rs_error']}")
    else:
        print(f"   reduce_scatter             {r0['reduce_scatter'] * 1e3:7.1f} ms")
        print(f"   all_gather                 {r0['all_gather'] * 1e3:7.1f} ms")
        print(f"   reduce_scatter + all_gather {(r0['reduce_scatter'] + r0['all_gather']) * 1e3:6.1f} ms")

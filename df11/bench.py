"""One GPU: the Thinker's own expert weights, FlashInfer's Hopper kernels (what vLLM serves with) against 12.1-bit packed weights.
Both inside CUDA graphs, several layers in turn so nothing stays in cache.   python bench.py <model dir> <fish_df11.so> <out.json>"""
import importlib.util, json, statistics as st, sys, time
import torch
from safetensors import safe_open
sys.path.insert(0, __file__.rsplit("/", 1)[0])
from pack import encode  # noqa: E402
import flashinfer  # noqa: E402
from vllm.model_executor.layers.fused_moe.moe_align_block_size import moe_align_block_size  # noqa: E402
from vllm.model_executor.layers.quantization.utils.flashinfer_utils import interleave_w13_up_gate_for_flashinfer_cutedsl_sm90 as ilv  # noqa: E402

D, SO, OUT = sys.argv[1:4]
sp = importlib.util.spec_from_file_location("fish_df11", SO)
X = importlib.util.module_from_spec(sp); sp.loader.exec_module(X)
T0 = time.time()
say = lambda *a: print(f"[{time.time() - T0:5.0f}s]", *a, flush=True)
dev, E, TOPK, H, I = "cuda", 256, 8, 2048, 512
idx = json.load(open(f"{D}/model.safetensors.index.json"))["weight_map"]
LAYERS, W = [3, 14, 26, 39], []
for L in LAYERS:
    g = []
    for n in ("gate_up_proj", "down_proj"):
        k = f"model.language_model.layers.{L}.mlp.experts.{n}"
        with safe_open(f"{D}/{idx[k]}", "pt", device=dev) as f:
            g.append(f.get_tensor(k))
    gu, dn = g
    packs = []
    for w, inter in ((gu, True), (dn, False)):
        sm, off, base, e = encode(w, chunk=16, interleave=inter)
        p = [sm, off, base, e["ptr"], e["k"], e["val"], e["clamp"]]
        u = torch.empty_like(w)
        X.unpack(p, u, int(inter))
        torch.cuda.synchronize()
        same = torch.equal(u.view(torch.int16), w.contiguous().view(torch.int16))
        bits = 8 * sum(t.numel() * t.element_size() for t in p) / w.numel()
        say(f"layer {L} {'gate_up' if inter else 'down'}: {bits:.2f} bits, escapes {100 * e['n'] / w.numel():.4f}%, unpacked == original: {same}")
        assert same
        packs.append(p)
        del u
    W.append((ilv(gu), dn.contiguous(), packs, gu if L == LAYERS[0] else None))
    del gu, dn, g
    torch.cuda.empty_cache()


def route(m, pool, seed):
    r = torch.Generator().manual_seed(seed)
    sub = torch.randperm(E, generator=r)[:pool]
    ids = torch.stack([sub[torch.randperm(pool, generator=r)[:TOPK]] for _ in range(m)]).int()
    w = torch.softmax(torch.randn(m, TOPK, generator=r), -1).float()
    x = torch.randn(m, H, generator=r).to(torch.bfloat16) * 0.5
    return ids.to(dev), w.to(dev), x.to(dev)


def base(l, ids, w, x, out):
    flashinfer.cute_dsl_fused_moe_bf16(x=x, token_selected_experts=ids, token_final_scales=w, w1_weight=W[l][0], w2_weight=W[l][1],
                                       num_experts=E, top_k=TOPK, use_fused_finalize=False, moe_output=out)


def ours(bm, w1, w2, pdl, own=True, parts=("route", "mm1", "mm2", "combine")):
    def f(l, ids, w, x, out):
        n = ids.numel()
        if own:
            nb = min(n, E + n // bm)
            sid, eid = torch.empty(nb * bm, dtype=torch.int32, device=dev), torch.empty(nb, dtype=torch.int32, device=dev)
            if "route" in parts:
                X.route(ids, bm, sid, eid)
        else:                                              # vLLM's own routing kernels, for prefill; unused blocks must read -1
            sid, eid, ntpp = moe_align_block_size(ids, bm, E)
            eid = torch.where(torch.arange(eid.numel(), device=dev) * bm < ntpp, eid, -1).int()
        a = torch.empty(n, I, dtype=torch.bfloat16, device=dev)
        y = torch.empty(n, H, dtype=torch.bfloat16, device=dev)
        if "mm1" in parts:
            X.mm(x, TOPK, sid, eid, n, W[l][2][0], a, 2 * I, H, True, bm, w1, pdl)
        if "mm2" in parts:
            X.mm(a, 1, sid, eid, n, W[l][2][1], y, H, I, False, bm, w2, pdl)
        if "combine" in parts:
            X.combine(y, ids, E, w, out, TOPK, pdl)
    return f


def timed(fn, cases, reps=6, rounds=9):
    outs = [torch.empty_like(c[2]) for c in cases]
    for l, c in enumerate(cases):
        fn(l, *c, outs[l])
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(reps):
            for l, c in enumerate(cases):
                fn(l, *c, outs[l])
    g.replay(); torch.cuda.synchronize()
    ts = []
    for _ in range(rounds):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record(); g.replay(); b.record(); b.synchronize()
        ts.append(1e3 * a.elapsed_time(b) / reps / len(cases))
    return ts, [o.clone() for o in outs], g


def exact(l, ids, w, x, rounded):                          # FP64; rounded: with BF16 between the steps, as both kernels hand over
    b = (lambda t: t.to(torch.bfloat16).double()) if rounded else (lambda t: t)
    dn, out = W[l][1], torch.zeros(x.shape, dtype=torch.float64, device=dev)
    for t in range(x.shape[0]):
        for k in range(TOPK):
            e = int(ids[t, k])
            h = GU0[e].double() @ x[t].double()
            out[t] += float(w[t, k]) * b(dn[e].double() @ b(h[:I] * torch.sigmoid(h[:I]) * h[I:]))
    return out


GU0 = W[0][3]
rows = []
VARS = {"b8 w8/8 pdl": (8, 8, 8, True), "b8 w4/4 pdl": (8, 4, 4, True), "b8 w8/4 pdl": (8, 8, 4, True), "b8 w4/8 pdl": (8, 4, 8, True),
        "b8 w8/8": (8, 8, 8, False), "b16 w8/8 pdl": (16, 8, 8, True)}
with flashinfer.autotune(True):                            # as vLLM's warm-up does, before anything is timed
    for m in (24, 1024, 2048):
        c = route(m, 100, 1); base(0, *c, torch.empty_like(c[2]))
        say("FlashInfer tuned for", m, "tokens")
for m, pools in ((24, (110,)), (1024, (256,)), (2048, (256,))):
    for pool in pools:
        cases = [route(m, pool, 10 + l) for l in range(len(LAYERS))]
        dist = st.mean(len(c[0].unique()) for c in cases)
        todo = {"flashinfer": base, **{k: ours(*v) for k, v in VARS.items()}} if m <= 24 else {"flashinfer": base, "b16 w8/8 pdl": ours(16, 8, 8, True, own=False)}
        ref, t_all = None, {}
        for turn in range(2):                              # twice, in both orders
            for name in (list(todo) if turn == 0 else list(todo)[::-1]):
                ts, o, g = timed(todo[name], cases, reps=6 if m <= 24 else 2)
                t_all.setdefault(name, []).extend(ts)
                if turn == 0:
                    if name == "flashinfer":
                        ref = o
                    elif name in ("b8 w8/8 pdl", "b16 w8/8 pdl"):
                        same = st.mean((a == b).float().mean().item() for a, b in zip(o, ref))
                        extra = ""
                        if m == 24:
                            for rd in (True, False):
                                r = exact(0, *cases[0], rd); err = lambda y: ((y[0].double() - r).norm() / r.norm()).item()
                                extra += f"; error against FP64 {'with' if rd else 'without'} BF16 hand-overs: ours {err(o):.2e}, FlashInfer {err(ref):.2e}"
                        say(f"    {name}: outputs equal bit for bit {100 * same:.2f}%{extra}")
                del g
        b0 = st.median(t_all["flashinfer"])
        gb = dist * 3 * H * I * 2 * 1e-9
        say(f"== {m} tokens, {dist:.0f} experts a layer, {gb:.2f} GB in BF16")
        for name, ts in t_all.items():
            v = st.median(ts)
            rows.append(dict(m=m, pool=pool, distinct=dist, name=name, us=v, lo=min(ts), hi=max(ts), gain=b0 / v - 1))
            say(f"   {name:>12} {v:7.1f} us per layer ({min(ts):.1f}-{max(ts):.1f})  {100 * (v / b0 - 1):+5.1f}%   BF16-equivalent {gb / v * 1e3:.2f} TB/s")
cases = [route(24, 110, 10 + l) for l in range(len(LAYERS))]
say("parts alone, 24 tokens, no overlap:")
for part in ("route", "mm1", "mm2", "combine"):            # routing results are needed by the products, so it is timed with them and taken off
    ts, _, g = timed(ours(8, 8, 8, False, parts=("route", part)), cases)
    v = st.median(ts); r0 = v if part == "route" else r0
    say(f"   {part:>8} {v - (0 if part == 'route' else r0):6.1f} us"); del g
# prefill's other way out: unpack a layer, then FlashInfer
u1, u2 = torch.empty(E, 2 * I, H, dtype=torch.bfloat16, device=dev), torch.empty(E, H, I, dtype=torch.bfloat16, device=dev)
ts = []
for _ in range(9):
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    p, q = W[1][2]
    a.record(); X.unpack(p, u1, 1); X.unpack(q, u2, 0); b.record(); b.synchronize()
    ts.append(1e3 * a.elapsed_time(b))
say(f"unpacking one whole layer: {st.median(ts):.0f} us")
json.dump(dict(rows=rows, unpack_us=st.median(ts)), open(OUT, "w"), indent=1)

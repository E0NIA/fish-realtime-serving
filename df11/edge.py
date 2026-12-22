"""One GPU: the patched vLLM class against the stock one, every recorded step size, with the ids a server can meet in warm-up and padding.
FISH_DF11=<so> python edge.py <model dir>"""
import json, sys, time, types
import torch
from safetensors import safe_open
import vllm.model_executor.layers.fused_moe.experts.flashinfer_cutedsl_sm90_moe as m
from vllm.model_executor.layers.quantization.utils.flashinfer_utils import interleave_w13_up_gate_for_flashinfer_cutedsl_sm90 as ilv
import flashinfer

D, L, E, K, H, I, T0 = sys.argv[1], 14, 256, 8, 2048, 512, time.time()
idx, dev = json.load(open(f"{D}/model.safetensors.index.json"))["weight_map"], "cuda"
w = []
for n in ("gate_up_proj", "down_proj"):
    k = f"model.language_model.layers.{L}.mlp.experts.{n}"
    with safe_open(f"{D}/{idx[k]}", "pt", device=dev) as f:
        w.append(f.get_tensor(k))
w1, w2 = ilv(w[0]), w[1].contiguous()
layer = types.SimpleNamespace(w13_weight=torch.nn.Parameter(w1.clone(), requires_grad=False), w2_weight=torch.nn.Parameter(w2.clone(), requires_grad=False), expert_map=None)
me = types.SimpleNamespace(topk=K, local_num_experts=E, local_expert_offset=0, _activation_kwargs=lambda a: {})
C, SILU = m.FlashInferCuteDSLSm90Experts, m.MoEActivation.SILU
C.process_weights_after_loading(me, layer)
assert me.fish is not None and layer.w13_weight.shape == w1.shape


def ours(out, x, ids, s):
    C.apply(me, out, x, layer.w13_weight, layer.w2_weight, s, ids, SILU, E, None, None, None, None, None, None, False)


def exact(x, ids, s):                                      # FP64, with BF16 where both kernels hand over
    b, out = (lambda t: t.to(torch.bfloat16).double()), torch.zeros(x.shape, dtype=torch.float64, device=dev)
    for t in range(x.shape[0]):
        for k in range(K):
            e = int(ids[t, k])
            if 0 <= e < E:
                h = w[0][e].double() @ x[t].double()
                out[t] += float(s[t, k]) * b(w2[e].double() @ b(h[:I] * torch.sigmoid(h[:I]) * h[I:]))
    return out


g, bad, n = torch.Generator().manual_seed(3), 0, 0
for M in (1, 2, 4, 8, 16, 24, 32, 40, 48, 56, 63, 64, 65, 80, 128, 256, 1024, 2048, 2049, 4096):
    base = torch.stack([torch.randperm(E, generator=g)[:K] for _ in range(M)]).int()
    pad = base.clone(); pad[M // 2:] = -1
    junk = base.clone(); junk[torch.rand(M, K, generator=g) < 0.3] = -1; junk[0, 0], junk[-1, -1] = 2**31 - 1, 256
    for name, ids in (("random", base), ("identical", base[:1].expand(M, K).contiguous()), ("padded", pad), ("junk", junk)):
        if M > 2048 and name in ("padded", "junk"):
            continue                                       # FlashInfer itself serves these
        x, s = (torch.randn(M, H, generator=g) * 0.5).to(torch.bfloat16).to(dev), torch.softmax(torch.randn(M, K, generator=g), -1).float().to(dev)
        ids = ids.to(dev)
        ok = (ids >= 0) & (ids < E)
        ref, out = torch.empty_like(x), torch.full_like(x, 7.0)
        flashinfer.cute_dsl_fused_moe_bf16(x=x, token_selected_experts=torch.where(ok, ids, 0), token_final_scales=torch.where(ok, s, 0.0), w1_weight=w1, w2_weight=w2,
                                           num_experts=E, top_k=K, use_fused_finalize=False, moe_output=ref)
        ours(out, x, ids, s)
        torch.cuda.synchronize()
        res = [out.clone()]
        if M in (24, 64, 1024):                            # and replayed from a CUDA graph, as in serving
            gr = torch.cuda.CUDAGraph()
            with torch.cuda.graph(gr):
                ours(out, x, ids, s)
            out.fill_(7.0); gr.replay(); torch.cuda.synchronize()
            res.append(out.clone())
        for r in res:
            same, rel = (r == ref).float().mean().item(), ((r.float() - ref.float()).norm() / ref.float().norm().clamp(min=1e-9)).item()
            n += 1
            if same < 0.995 or rel > 1e-3 or not r.isfinite().all():
                r64 = exact(x, ids, s)
                eo, ef = (((y.double() - r64).norm() / r64.norm().clamp(min=1e-9)).item() for y in (r, ref))
                worse = not eo <= 1.05 * ef or rel > 2e-3
                bad += worse
                print(f"{'DIFFERENT' if worse else 'rounding only'}: error against FP64 ours {eo:.3e}, FlashInfer {ef:.3e}; {M} tokens {name}: {100 * same:.2f}% equal, relative difference {rel:.1e}", flush=True)
print(f"edge cases: {n - bad} of {n} match FlashInfer, {time.time() - T0:.0f} s", flush=True)
sys.exit(bad > 0)

"""Runs at the end of vLLM's flashinfer_cutedsl_sm90_moe.py when FISH_DF11 is set: experts kept in 12.1 bits, answers' maths as FlashInfer's.
Steps up to BIG tokens multiply straight from the packed weights; larger ones unpack a layer into a shared BF16 buffer and use FlashInfer."""
import importlib.util
import os

import torch

BIG = int(os.environ.get("FISH_DF11_BIG", 2048))


def _mod(name, path):
    sp = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(m)
    return m


X = _mod("fish_df11", os.environ["FISH_DF11"])
encode = _mod("fish_df11_pack", os.path.join(os.path.dirname(os.path.abspath(__file__)), "pack.py")).encode
S = {"packed": 0, "kept": 0, "saved": 0, "buf": None}


def install(cls, activation):
    from vllm.model_executor.layers.fused_moe.moe_align_block_size import moe_align_block_size

    after0, apply0 = cls.process_weights_after_loading, cls.apply

    def natural(w):                                        # FlashInfer's [up 32 | gate 32 | ...] back to [gate; up]
        e, n, k = w.shape
        v = w.view(e, n // 64, 2, 32, k)
        return torch.cat([v[:, :, 1].reshape(e, n // 2, k), v[:, :, 0].reshape(e, n // 2, k)], 1)

    @torch.no_grad()
    def after(self, layer):
        after0(self, layer)
        self.fish = None
        w = [layer.w13_weight.data, layer.w2_weight.data]
        assert w[0].is_cuda and w[0].dtype == torch.bfloat16 and self.local_expert_offset == 0, (w[0].device, w[0].dtype)
        packs = []
        for i, t in enumerate(w):
            sm, off, base, e = encode(natural(t) if i == 0 else t, chunk=16, interleave=i == 0)
            packs.append([sm, off, base, e["ptr"], e["k"], e["val"], e["clamp"]])
            if e["n"] > 0.01 * t.numel():                  # layer 0: too many weights outside the window
                S["kept"] += 1
                print(f"FISH_DF11 kept one layer in BF16 ({100 * e['n'] / t.numel():.1f}% escapes)", flush=True)
                return
        if S["buf"] is None:
            S["buf"] = [torch.empty_like(t) for t in w]
        for i, t in enumerate(w):
            X.unpack(packs[i], S["buf"][i], 2 if i == 0 else 0)
            torch.cuda.synchronize()
            assert torch.equal(S["buf"][i].view(torch.int16), t.contiguous().view(torch.int16)), "unpacked weights differ from the originals"
        S["packed"] += 1
        S["saved"] += sum(t.numel() * 2 for t in w) - sum(p.numel() * p.element_size() for q in packs for p in q)
        shapes = [t.shape for t in w]
        del w, t
        layer.w13_weight.data = torch.zeros(1, 1, 1, dtype=torch.bfloat16, device="cuda").expand(shapes[0])     # the shape is still read
        layer.w2_weight.data = torch.zeros(1, 1, 1, dtype=torch.bfloat16, device="cuda").expand(shapes[1])
        self.fish = packs
        torch.cuda.empty_cache()
        print(f"FISH_DF11 {S['packed']} layers packed, {S['saved'] / 2**30:.1f} GiB saved, {S['kept']} kept; bit-exact", flush=True)

    def apply(self, output, hidden_states, w1, w2, topk_weights, topk_ids, activation, *a, **kw):
        x, m = hidden_states, hidden_states.shape[0]
        if self.fish is None or m == 0:
            return apply0(self, output, hidden_states, w1, w2, topk_weights, topk_ids, activation, *a, **kw)
        if m > BIG:
            b = S["buf"]
            X.unpack(self.fish[0], b[0], 2)
            X.unpack(self.fish[1], b[1], 0)
            return apply0(self, output, hidden_states, b[0], b[1], topk_weights, topk_ids, activation, *a, **kw)
        assert activation == activation_silu and not (a[-1] if a else kw.get("apply_router_weight_on_input"))
        (E, N, H), k, dev = w1.shape, self.topk, x.device
        ids, n = topk_ids.to(torch.int32).contiguous(), m * k
        if n <= 512:
            bm, nb = 8, min(n, E + n // 8)
            sid, eid = torch.empty(nb * bm, dtype=torch.int32, device=dev), torch.empty(nb, dtype=torch.int32, device=dev)
            X.route(ids, bm, sid, eid)
        else:
            bm = 16
            sid, eid, ntpp = moe_align_block_size(torch.where((ids >= 0) & (ids < E), ids, 0), bm, E)   # combine leaves invalid ids out
            eid = torch.where(torch.arange(eid.numel(), device=dev) * bm < ntpp, eid, -1).int()
        act = torch.empty(n, N // 2, dtype=torch.bfloat16, device=dev)
        y = torch.empty(n, H, dtype=torch.bfloat16, device=dev)
        X.mm(x.contiguous(), k, sid, eid, n, self.fish[0], act, N, H, True, bm, 8, True)
        X.mm(act, 1, sid, eid, n, self.fish[1], y, H, N // 2, False, bm, 8, True)
        X.combine(y, ids, E, topk_weights.to(torch.float32).contiguous(), output, k, True)

    activation_silu = activation.SILU
    cls.process_weights_after_loading, cls.apply = after, apply
    print("FISH_DF11 installed", flush=True)

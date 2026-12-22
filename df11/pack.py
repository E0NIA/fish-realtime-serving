"""Lossless 12.1-bit packing of expert weights, from https://github.com/E0NIA/eka1-h100-inference (eka_vllm_fast/df11.py)."""
import torch

_PERM = None


def _to_frag(X: torch.Tensor) -> torch.Tensor:
    global _PERM
    if _PERM is None or _PERM.device != X.device:
        _PERM = torch.tensor([16 * s + 2 * q + d for q in range(4) for s in range(4) for d in (0, 1, 8, 9)],
                             device=X.device)
    E, N, K = X.shape
    X = X.view(E, N // 8, 8, K // 64, 64)[..., _PERM]
    return X.permute(0, 1, 3, 2, 4).contiguous()


@torch.no_grad()
def encode(W: torch.Tensor, chunk: int = 4, interleave: bool = False):
    """W [E, N, K] bf16 -> (SM, OFF, BASE, esc) with esc = dict(ptr, k, val, clamp, n): the exact escape list
    (CSR over the E*N rows). Lossless: decode(SM, OFF, BASE) with escapes patched == W bit for bit.
    Processed `chunk` experts at a time to bound memory."""
    E, N, K = W.shape
    assert N % 8 == 0 and K % 64 == 0
    SM = torch.empty(E, N // 8, K // 64, 8, 64, dtype=torch.uint8, device=W.device)
    OFF = torch.empty(E, N // 8, K // 64, 8, 32, dtype=torch.uint8, device=W.device)
    BASE = torch.empty(E, N // 8, K // 64, 8, dtype=torch.uint8, device=W.device)
    counts, ks, vals, clamps = [], [], [], []
    for e0 in range(0, E, chunk):
        e1 = min(E, e0 + chunk)
        wc = W[e0:e1]
        if interleave:
            wc = wc.view(e1 - e0, 2, N // 2, K).transpose(1, 2).reshape(e1 - e0, N, K)
        else:
            wc = wc.contiguous()
        u = wc.view(torch.int16).to(torch.int32) & 0xFFFF
        ex = (u >> 7) & 0xFF
        eb = ex.view(e1 - e0, N, K // 64, 64)
        base = (eb.amax(-1) - 15).clamp(min=0)
        d = eb - base[..., None]
        mask = (d < 0).view(e1 - e0, N, K)
        counts.append(mask.sum(-1).reshape(-1).to(torch.int32))
        d = d.clamp(0, 15).view(e1 - e0, N, K)
        sm = ((u >> 8) & 0x80) | (u & 0x7F)
        if bool(mask.any()):
            ee, nn, kk = mask.nonzero(as_tuple=True)              # row-major order = CSR order
            clamped = (((u >> 8) & 0x80) << 8) | ((base.repeat_interleave(64, -1) + d) << 7) | (u & 0x7F)
            ks.append(kk.to(torch.int16))
            vals.append(wc[ee, nn, kk].contiguous())
            clamps.append(clamped[ee, nn, kk].to(torch.int32).to(torch.int16).view(torch.bfloat16))
            del clamped
        del wc
        SM[e0:e1] = _to_frag(sm).to(torch.uint8)
        df = _to_frag(d)
        OFF[e0:e1] = (df[..., 0::2] | (df[..., 1::2] << 4)).to(torch.uint8)
        BASE[e0:e1] = base.view(e1 - e0, N // 8, 8, K // 64).permute(0, 1, 3, 2).to(torch.uint8)
        del u, ex, eb, base, d, sm, df, mask
    cnt = torch.cat(counts)
    ptr = torch.zeros(E * N + 1, dtype=torch.int32, device=W.device)
    ptr[1:] = torch.cumsum(cnt, 0).to(torch.int32)
    n = int(ptr[-1])
    if n == 0:
        z = torch.empty(0, dtype=torch.int32, device=W.device)
        return SM, OFF, BASE, dict(ptr=z, k=z.to(torch.int16), val=z.to(torch.bfloat16), clamp=z.to(torch.bfloat16),
                                   n=0)
    return SM, OFF, BASE, dict(ptr=ptr, k=torch.cat(ks), val=torch.cat(vals), clamp=torch.cat(clamps), n=n)

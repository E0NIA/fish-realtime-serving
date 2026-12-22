# Faster serving for Fish Audio Realtime

I ran Fish Audio's open [realtime voice stack](https://github.com/fishaudio/fish-realtime) end to end, profiled it, and tried to make it
faster. This is what worked, what did not, and the code to check it. All three changes keep BF16 weights and leave the model's thinking
uncapped.

| Change | Before | After | Measured on |
|---|---|---|---|
| **S2-Pro:** turn on async decode (one flag) | 611 ms to first audio | **332 ms** | one A100 80 GB |
| **Thinker:** record larger prefill graphs (one setting) | calls stall 165 ms when a question joins | **95 ms** | one H100, 6 calls at once |
| **Thinker:** expert weights packed to 12.1 bits, lossless | 162 tokens/s per call, 67.5 GiB of weights | **172 tokens/s, 55.0 GiB** | one H100, 6 calls at once |

Times are medians. Compare numbers within a table only: the experiments ran on different machines.

## 1. S2-Pro: async decode

SGLang-Omni can prepare the next step while the GPU works on the current one. For S2-Pro this is off by default, and the start command in
Fish's README does not turn it on. Add this to it:

```
--tts_engine.factory.enable_async_decode true
```

| | Stock | Async |
|---|---|---|
| First audio, one stream | 611 ms | **332 ms** |
| First audio, four streams | 860 ms | **481 ms** |
| Sentences with a playback gap over 20 ms, four streams | 8 of 8 | **0 of 8** |
| Audio byte-identical to stock, same seeds | - | 25 of 25 (one stream), 6 of 8 (four streams) |

## 2. Thinker: larger prefill graphs

When a new question joins, the other calls wait for its prefill step. vLLM replays recorded CUDA graphs only up to a size limit; larger
steps are launched from Python one kernel at a time. On an H100 the shipped `fish_omni_thinker.yaml` works out to a limit of 128 tokens.
Raise it in the deploy config:

```yaml
compilation_config:
  cudagraph_mode: FULL_AND_PIECEWISE
  max_prefill_cudagraph_capture_tokens: 1024
```

| 200 Big Bench Audio questions, 6 at once | 128 | 1,024 |
|---|---|---|
| Stall when a question joins | 165 ms | **95 ms** |
| First token | 202 ms | **133 ms** |
| Tokens/s per call | 139 | **157** |

This is for H100-class cards: vLLM 0.35 already defaults to 8,192 tokens on B200. The small default is a known vLLM topic
([vllm-project/vllm#60264](https://github.com/vllm-project/vllm/issues/60264)); what is added here is the measurement on this model.

## 3. Thinker: lossless 12-bit expert weights

At 6 calls the experts take about 60% of each step, and most of that is reading weights from memory. The BF16 exponents carry only about
2.6 bits of information, so each run of 64 weights shares one base exponent, and every weight keeps its sign, its mantissa and a 4-bit
offset: 12.1 bits instead of 16. Weights outside that range are stored exactly in a side list. The kernel in [`df11/`](df11) unpacks them in
registers inside the matrix product. The idea comes from [DFloat11](https://arxiv.org/abs/2504.11651), the block format from my
[EKA-1 work](https://github.com/E0NIA/eka1-h100-inference).

| 200 questions, 6 at once, same machine | Stock BF16 | Packed (two runs) |
|---|---|---|
| Tokens/s per call | 162 | **172 / 173** |
| Whole answer, mean | 2.38 s | **2.24 / 2.22 s** |
| Room for KV cache | 96,858 tokens | **364,303 tokens** |
| Right answers | 198 | 199 / 199 |
| Tokens/s, one call alone | **375** | 359 / 357 |

- 39 of 41 expert layers are packed, each checked bit for bit against the original at load. Two pack badly and stay in BF16.
- In a kernel test the experts are 19% faster than FlashInfer's BF16 kernel. Only part of that reaches the server; I have not found out why.
- It does not help a single call, and prefill steps of 1,024 tokens or more spend over 50% longer in the experts.

```
python df11/build.py                                                  # needs nvcc; Hopper (H100/H200) only
python df11/install.py                                                # one hook in vLLM, off unless FISH_DF11 is set; --remove takes it out
FISH_DF11=$PWD/df11/fish_df11.so python df11/edge.py <model folder>   # 88 cases against FlashInfer
FISH_DF11=$PWD/df11/fish_df11.so vllm serve ...                       # the rest as in Fish's README
```

## The whole pipeline on one H100

Turn detector, Thinker (FP8 here, to fit one card) and S2-Pro together, 12 Big Bench Audio questions, one call at a time, **before** the
changes above: **1.89 s** on average from the end of the question to the first audio, 12 of 12 right.

| Turn detector | First token | Thinking and first sentence | S2-Pro, first audio |
|---|---|---|---|
| 0.67 s | 0.12 s | 0.73 s | 0.36 s |

## What did not help

| Tried on the Thinker, 6 calls | Result |
|---|---|
| 4 draft tokens instead of 3 | steps 15% longer, more than the extra tokens give back |
| 2 draft tokens | steps 12% shorter but fewer tokens in each: no real difference |
| `VLLM_USE_BREAKABLE_CUDAGRAPH=1` | steps 20% longer |
| Draft head in FP8 | steps 5% shorter; too few questions to say if the drafts stay as good |

## Limits

These are small tests: 25 and 8 sentences for S2-Pro, one run per setting for the prefill graphs, one stock run against two packed runs for
the 12-bit weights, and 12 questions for the pipeline and for the table above.

## Files

| | |
|---|---|
| `df11/` | kernel, packing, vLLM hook, edge-case test, kernel benchmark |
| `bench/s2_first_audio.py` | first audio, playback gaps and identical audio for S2-Pro variants |
| `bench/thinker_load.py` | N questions at once: stalls, first token, tokens/s, right answers |
| `results/` | the measurements behind sections 1 to 3, one row per request |

In `results/s2_first_audio.jsonl`, `hold` and `both` are an experiment that delays the first vocoder pass. Alone it caused playback gaps; on
top of async it saved about 30 ms more. It is not part of this repo.

Versions: vLLM 0.35.0, vLLM-Omni with [PR 12270](https://github.com/vllm-project/vllm-omni/pull/12270), FlashInfer 0.7.6.post1.
The code here is Apache 2.0. Fish Audio's models and code have their own licence and are not included.

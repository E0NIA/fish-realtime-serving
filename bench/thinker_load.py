"""N questions at a time, a fixed Big Bench Audio set, no profiler: how long do the other calls wait when a question joins?
python thinker_load.py <big_bench_audio folder> <out json> <at once> <questions>
The folder holds big_bench_audio.jsonl and its audio, as prepared by the think_while_speaking benchmark in fish-realtime.
The Thinker listens on port 8000."""
import asyncio, base64, io, json, random, re, sys, time, wave
from concurrent.futures import ThreadPoolExecutor
import aiohttp, numpy as np, soundfile as sf, soxr

BASE, N, Q = "http://127.0.0.1:8000", int(sys.argv[3]), int(sys.argv[4])
ROOT = sys.argv[1].rstrip("/") + "/"
WORDS = ("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen "
         "nineteen twenty").split()
NUM = {w: str(i) for i, w in enumerate(WORDS)}


def right(answer, said):
    """The first yes/no, valid/invalid or number of the spoken reply decides."""
    want = answer.strip().lower()
    words = [NUM.get(w, w) for w in re.findall(r"[a-z]+|\d+", said.lower())]
    if want.isdigit():
        return next((w for w in words if w.isdigit()), None) == want
    options = ("yes", "no") if want in ("yes", "no") else ("valid", "invalid")
    return next((w for w in words if w in options), None) == want


def body(r):
    a, rate = sf.read(ROOT + r["turns"][0]["audio_path"], dtype="float32", always_2d=True)
    pcm = (np.clip(soxr.resample(a.mean(1), rate, 16000), -1, 1) * 32767).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1), w.setsampwidth(2), w.setframerate(16000), w.writeframes(pcm.tobytes())
    return json.dumps({"model": "fishaudio/realtime1-mini-thinker", "stream": True, "temperature": 0.6, "top_p": 0.95, "top_k": -1, "seed": 42,
                       "max_tokens": 8704, "skip_special_tokens": False, "chat_template_kwargs": {"enable_thinking": True},
                       "stream_options": {"include_usage": True}, "messages": [{"role": "user", "content": [
                           {"type": "input_audio", "input_audio": {"data": base64.b64encode(buf.getvalue()).decode(), "format": "wav"}}]}]}).encode()


async def ask(http, i, b):
    t0, stamps, n, prompt, text = time.perf_counter(), [], 0, 0, []
    async with http.post(BASE + "/v1/chat/completions", data=b, headers={"Content-Type": "application/json"}) as r:
        assert r.status == 200, await r.text()
        async for line in r.content:
            if line.startswith(b"data: {"):
                now = time.perf_counter()
                d = json.loads(line[6:])
                if d.get("usage"):
                    n, prompt = d["usage"]["completion_tokens"], d["usage"]["prompt_tokens"]
                if d.get("choices"):
                    stamps.append(now)
                    text.append(d["choices"][0]["delta"].get("content") or "")
    gaps = np.diff(stamps)
    return {"id": i, "prompt": prompt, "tokens": n, "ttft": stamps[0] - t0, "total": stamps[-1] - t0, "decode": stamps[-1] - stamps[0], "text": "".join(text),
            "gaps_ms": [round(1e3 * float(g), 1) for g in gaps if g > 0.03]}


async def main():
    items = [json.loads(x) for x in open(ROOT + "big_bench_audio.jsonl", encoding="utf-8")]
    items = random.Random(7).sample(items, Q + N)
    with ThreadPoolExecutor(8) as ex:
        bodies = list(ex.map(body, items))
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=600)) as http:
        await asyncio.gather(*(ask(http, -1, b) for b in bodies[Q:]))      # warm-up with other questions
        queue, rows = list(enumerate(bodies[:Q])), []

        async def worker():
            while queue:
                i, b = queue.pop(0)
                rows.append(await ask(http, i, b))
        t = time.perf_counter()
        await asyncio.gather(*(worker() for _ in range(N)))
        wall = time.perf_counter() - t
        alone = [await ask(http, i, b) for i, b in enumerate(bodies[:12])]
    for r in rows:
        r["answer"] = str(items[r["id"]]["metadata"]["reference"])
        r["right"] = right(r["answer"], r["text"])
    p = lambda k, q, rr=rows: float(np.percentile([r[k] for r in rr], q))
    g = [x for r in rows for x in r["gaps_ms"]]
    s = {"questions": len(rows), "right": sum(r["right"] for r in rows), "wall_s": wall, "tokens": sum(r["tokens"] for r in rows), "tok_s_per_call": sum(r["tokens"] for r in rows) / sum(r["decode"] for r in rows),
         "ttft_p50_ms": 1e3 * p("ttft", 50), "ttft_p90_ms": 1e3 * p("ttft", 90), "total_p50_s": p("total", 50), "total_mean_s": float(np.mean([r["total"] for r in rows])),
         "stalls": len(g), "stall_p50_ms": float(np.median(g)) if g else 0, "stall_share": sum(g) / 1e3 / sum(r["decode"] for r in rows),
         "alone_ttft_p50_ms": 1e3 * p("ttft", 50, alone), "alone_tok_s": sum(r["tokens"] for r in alone) / sum(r["decode"] for r in alone)}
    print(json.dumps({k: round(v, 3) for k, v in s.items()}), flush=True)
    json.dump({"summary": s, "rows": rows, "alone": alone}, open(sys.argv[2], "w"))

asyncio.run(main())

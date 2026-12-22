"""S2-Pro variants on one card, one server each, taking turns: first audio, stalls in playback, and whether the voice is the same.

  python s2_first_audio.py <out dir> stock=8091 async=8092      # name=port, the first is the reference; run from fish-realtime/realtime
The same seed for every variant, so equal codes give equal audio bytes.
"""
import asyncio, base64, collections, hashlib, json, os, statistics as st, sys, time, wave
from pathlib import Path
import aiohttp
sys.path.insert(0, os.getcwd())
from fish_duplex.server import VOICE  # noqa: E402

RATE, REPS = 44100, int(os.environ.get("REPS", 5))
SAY = ["No.", "You have three musical instruments.", "You end up back at the starting point.",
       "Yes. Since Tamika lies, Jerry's claim that she tells the truth is false, so Jerry lies.",
       "No. Since Ryan tells the truth, Helene tells the truth, then Candy tells the truth, then Inga tells the truth, so Leda lies."]
v = Path(VOICE)
OPT = {"model": "fishaudio/s2-pro", "voice": "default", "response_format": "pcm", "stream": True,
       "ref_audio": f"data:audio/{v.suffix.lstrip('.').replace('mp3', 'mpeg')};base64," + base64.b64encode(v.read_bytes()).decode(),
       "ref_text": v.with_suffix(".txt").read_text(encoding="utf-8").strip()}


async def say(http, port, text, seed):
    t0, first, pcm, stall = time.perf_counter(), None, b"", 0.0
    async with http.post(f"http://127.0.0.1:{port}/v1/audio/speech", json={**OPT, "input": text, "seed": seed}) as r:
        assert r.status == 200, (r.status, await r.text())
        async for data in r.content.iter_any():
            now = time.perf_counter()
            if first is None:
                first = now
            else:                                          # how long playback would have stood still before this piece
                stall = max(stall, now - first - len(pcm) / 2 / RATE)
            pcm += data
    return {"first": 1e3 * (first - t0), "total": 1e3 * (time.perf_counter() - t0), "sec": len(pcm) / 2 / RATE, "stall": 1e3 * stall,
            "sha": hashlib.sha1(pcm).hexdigest()[:10], "pcm": pcm}


async def main():
    out, arms = sys.argv[1], [(a.split("=")[0], int(a.split("=")[1])) for a in sys.argv[2:]]
    os.makedirs(out, exist_ok=True)
    rows, keep = [], {}
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=120)) as http:
        for text in SAY * 2:                               # warm-up
            for _, port in arms:
                await say(http, port, text, 999)
        for rep in range(REPS):
            for i, text in enumerate(SAY):
                k = (rep + i) % len(arms)
                for name, port in arms[k:] + arms[:k]:
                    r = await say(http, port, text, 1000 + rep)
                    keep[name, i, rep] = r.pop("pcm")
                    rows.append({"load": 1, "arm": name, "text": i, "rep": rep, **r})
        for rep in range(max(2, REPS // 2)):               # four sentences at once, as when a long reply is spoken
            k = rep % len(arms)
            for name, port in arms[k:] + arms[:k]:
                for i, r in enumerate(await asyncio.gather(*[say(http, port, t, 2000 + rep) for t in SAY[1:]])):
                    r.pop("pcm")
                    rows.append({"load": 4, "arm": name, "text": i + 1, "rep": rep, **r})
    with open(f"{out}/rows.jsonl", "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)
    for (name, i, rep), pcm in keep.items():
        if rep == 0:
            with wave.open(f"{out}/{name}_{i}.wav", "wb") as w:
                w.setnchannels(1), w.setsampwidth(2), w.setframerate(RATE), w.writeframes(pcm)
    ref = arms[0][0]
    for load in (1, 4):
        print(f"\n{load} at once: first audio per sentence, median ms (p90 over all) | frames/s | worst stall ms | same audio as {ref}")
        by = {(r["arm"], r["text"], r["rep"]): r for r in rows if r["load"] == load}
        for name, _ in arms:
            mine = [r for r in by.values() if r["arm"] == name]
            per = collections.defaultdict(list)
            for r in mine:
                per[r["text"]].append(r["first"])
            same = sum(r["sha"] == by[ref, r["text"], r["rep"]]["sha"] for r in mine)
            print(f"{name:>8} {[round(st.median(x)) for _, x in sorted(per.items())]} all {st.median(r['first'] for r in mine):.0f} "
                  f"({sorted(r['first'] for r in mine)[int(.9 * len(mine))]:.0f}) | {st.median(r['sec'] * RATE / 2048 / r['total'] * 1e3 for r in mine):.1f} | "
                  f"{max(r['stall'] for r in mine):.0f} | {same}/{len(mine)}")
            if name != ref:
                d = [r["first"] - by[ref, r["text"], r["rep"]]["first"] for r in mine if r["text"] != 0]
                print(f"         against {ref}, sentences longer than 'No.': {st.median(d):+.0f} ms (range {min(d):+.0f} to {max(d):+.0f})")

asyncio.run(main())

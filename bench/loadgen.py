import argparse, asyncio, csv, json, os, random, subprocess, time
import aiohttp, numpy as np
from transformers import AutoTokenizer

WORDS = ("time year people way day man thing woman life child world school state family "
         "student group country problem hand part place case week company system program "
         "question work government number night point home water room mother area money "
         "story fact month right study book eye job word business issue side kind head "
         "house service friend father power hour game line end member law car city").split()

FIELDS = ["engine", "variant", "concurrency", "num_requests", "errors", "duration_s",
          "out_tok_per_s", "ttft_p50_ms", "ttft_p95_ms", "itl_p50_ms", "itl_p95_ms",
          "e2e_p95_s", "gpu_mem_mb"]


def make_text(tok, n, rng):
    ids = []
    while len(ids) < n:
        ids += tok.encode(" " + " ".join(rng.choice(WORDS) for _ in range(n)),
                          add_special_tokens=False)
    return tok.decode(ids[:n])


def gpu_mem():
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"])
        return int(out.decode().split()[0])
    except Exception:
        return 0


async def one_request(session, url, payload):
    t0 = time.perf_counter()
    first, last, gaps, n = None, None, [], 0
    try:
        async with session.post(url, json=payload) as r:
            if r.status != 200:
                return None
            async for raw in r.content:
                line = raw.decode().strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                obj = json.loads(data)
                ch = obj.get("choices") or []
                if not ch:
                    continue
                if (ch[0].get("delta") or {}).get("content"):
                    now = time.perf_counter()
                    if first is None:
                        first = now - t0
                    else:
                        gaps.append(now - last)
                    last = now
                    n += 1
    except Exception:
        return None
    if first is None:
        return None
    return {"ttft": first, "gaps": gaps, "e2e": time.perf_counter() - t0, "out": n}


async def run_level(args, session, url, prompts, conc):
    queue = asyncio.Queue()
    for p in prompts:
        queue.put_nowait(p)
    results = []

    async def worker():
        while not queue.empty():
            msgs = queue.get_nowait()
            payload = {"model": args.model, "messages": msgs,
                       "max_tokens": args.output_len, "temperature": 0.0,
                       "stream": True, "ignore_eos": True}
            results.append(await one_request(session, url, payload))

    t0 = time.perf_counter()
    await asyncio.gather(*[worker() for _ in range(conc)])
    return results, time.perf_counter() - t0


async def main(args):
    rng = random.Random(0)
    tok = AutoTokenizer.from_pretrained(args.tokenizer)
    url = args.base_url.rstrip("/") + "/v1/chat/completions"

    def build():
        return [{"role": "user", "content": make_text(tok, args.input_len, rng)}]

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    new_file = not os.path.exists(args.out)
    timeout = aiohttp.ClientTimeout(total=600)
    async with aiohttp.ClientSession(timeout=timeout,
                                     connector=aiohttp.TCPConnector(limit=0)) as session:
        print("warm-up...")
        await run_level(args, session, url, [build() for _ in range(6)], 2)
        for c in args.concurrency:
            n = max(30, c * 10)
            prompts = [build() for _ in range(n)]
            res, dur = await run_level(args, session, url, prompts, c)
            mem = gpu_mem()
            ok = [r for r in res if r]
            if not ok:
                print("C=%d: tout a echoue" % c)
                continue
            ttft = np.array([r["ttft"] for r in ok]) * 1000
            itl = np.array([g for r in ok for g in r["gaps"]]) * 1000
            e2e = np.array([r["e2e"] for r in ok])
            row = {"engine": args.engine, "variant": args.variant, "concurrency": c,
                   "num_requests": len(ok), "errors": len(res) - len(ok),
                   "duration_s": round(dur, 2),
                   "out_tok_per_s": round(sum(r["out"] for r in ok) / dur, 2),
                   "ttft_p50_ms": round(float(np.percentile(ttft, 50)), 1),
                   "ttft_p95_ms": round(float(np.percentile(ttft, 95)), 1),
                   "itl_p50_ms": round(float(np.percentile(itl, 50)), 2),
                   "itl_p95_ms": round(float(np.percentile(itl, 95)), 2),
                   "e2e_p95_s": round(float(np.percentile(e2e, 95)), 2),
                   "gpu_mem_mb": mem}
            with open(args.out, "a", newline="") as f:
                w = csv.DictWriter(f, fieldnames=FIELDS)
                if new_file:
                    w.writeheader()
                    new_file = False
                w.writerow(row)
            print("C=%3d | TTFT p95 %8s ms | ITL p95 %7s ms | %8s tok/s | err %d" % (
                c, row["ttft_p95_ms"], row["itl_p95_ms"], row["out_tok_per_s"], row["errors"]))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", default="vllm")
    ap.add_argument("--variant", required=True)
    ap.add_argument("--base-url", default="http://localhost:8000")
    ap.add_argument("--model", default="qwen")
    ap.add_argument("--tokenizer", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--input-len", type=int, default=512)
    ap.add_argument("--output-len", type=int, default=128)
    ap.add_argument("--concurrency", type=int, nargs="+", default=[1, 2, 4, 8, 16])
    ap.add_argument("--out", default="bench/results/results.csv")
    asyncio.run(main(ap.parse_args()))
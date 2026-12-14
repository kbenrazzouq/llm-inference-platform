import os
import pandas as pd

PRICE = {"gpu": 0.35, "cpu": 0.30}
UTIL = 0.40
SLO_TTFT, SLO_ITL = 500.0, 50.0

# Qualite 0-shot, serveur vLLM, 2000 exemples (arc complet : 1172)
# (arc_challenge acc_norm, hellaswag acc_norm)
Q = {
    "fp16": (0.4659, 0.5950),
    "awq": (0.4428, 0.5770),
    "gptq": (0.4548, 0.5795),
}
# Perte moyenne mesuree par le test apparie, en points
PAIRED = {"fp16": 0.0, "awq": -2.05, "gptq": -1.33}
VERDICT = {
    "fp16": "reference",
    "awq": "marge depassee (IC95 -3.18 ; -0.93)",
    "gptq": "non tranche (IC95 -2.41 ; -0.25)",
}

files = ["bench/results/results.csv", "bench/results/llamacpp_gguf_q4km.csv"]
df = pd.concat([pd.read_csv(f) for f in files if os.path.exists(f)],
               ignore_index=True)
df = df.drop_duplicates(["engine", "variant", "concurrency"], keep="last")

rows = []
for (engine, variant), g in df.groupby(["engine", "variant"]):
    g = g.sort_values("concurrency")
    hw = "cpu" if engine == "llama.cpp" else "gpu"
    best = None
    for _, r in g.iterrows():
        ok = (r.errors == 0 and r.ttft_p95_ms <= SLO_TTFT
              and r.itl_p95_ms <= SLO_ITL)
        if ok:
            best = r
        else:
            break
    ref = best if best is not None else g.iloc[0]
    cost = PRICE[hw] / (ref.out_tok_per_s * 3600) * 1e6
    q = Q.get(variant)
    rows.append({
        "engine": engine,
        "variant": variant,
        "hardware": hw,
        "slo_ok": best is not None,
        "max_conc_slo": int(best.concurrency) if best is not None else 0,
        "ref_conc": int(ref.concurrency),
        "ttft_p95_ms": ref.ttft_p95_ms,
        "itl_p95_ms": ref.itl_p95_ms,
        "out_tok_s": ref.out_tok_per_s,
        "usd_per_M_out": round(cost, 3),
        "usd_per_M_out_util40": round(cost / UTIL, 3),
        "acc_norm_mean": round(sum(q) / 2, 4) if q else None,
        "delta_pt_paired": PAIRED.get(variant),
        "quality_verdict": VERDICT.get(variant, "non mesure"),
    })

m = pd.DataFrame(rows)
base = m[(m.engine == "vllm") & (m.variant == "fp16")].usd_per_M_out.iloc[0]
m["x_vs_vllm_fp16"] = (base / m.usd_per_M_out).round(2)
m.loc[~m.slo_ok, "x_vs_vllm_fp16"] = None
m.to_csv("report/matrix.csv", index=False)
print(m.to_string(index=False))
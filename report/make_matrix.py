import pandas as pd

PRICE_GPU = 0.35
UTIL = 0.40
SLO_TTFT = 500.0
SLO_ITL = 50.0

QUALITY = {
    "fp16": {
        "arc_acc": 0.4343,
        "arc_acc_norm": 0.4650,
        "hellaswag_acc": 0.4575,
        "hellaswag_acc_norm": 0.5955,
    },
    "awq": {
        "arc_acc": 0.4087,
        "arc_acc_norm": 0.4437,
        "hellaswag_acc": 0.4520,
        "hellaswag_acc_norm": 0.5775,
    },
    "gptq": {
        "arc_acc": 0.4258,
        "arc_acc_norm": 0.4539,
        "hellaswag_acc": 0.4495,
        "hellaswag_acc_norm": 0.5795,
    },
}

df = pd.read_csv("bench/results/results.csv")

rows = []

for (engine, variant), group in df.groupby(["engine", "variant"]):
    group = group.sort_values("concurrency")

    valid = group[
        (group["errors"] == 0)
        & (group["ttft_p95_ms"] <= SLO_TTFT)
        & (group["itl_p95_ms"] <= SLO_ITL)
    ]

    if valid.empty:
        continue

    # Plus grande concurrence respectant les deux SLO
    best = valid.iloc[-1]

    tps = best["out_tok_per_s"]
    cost = PRICE_GPU / (tps * 3600) * 1_000_000

    q = QUALITY[variant]
    quality_mean = (
        q["arc_acc_norm"] + q["hellaswag_acc_norm"]
    ) / 2

    rows.append({
        "engine": engine,
        "variant": variant,
        "max_conc_slo": int(best["concurrency"]),
        "ttft_p95_ms": best["ttft_p95_ms"],
        "itl_p95_ms": best["itl_p95_ms"],
        "out_tok_s": tps,
        "gpu_mem_mb": best["gpu_mem_mb"],
        "usd_per_M_out": round(cost, 3),
        "usd_per_M_out_util40": round(cost / UTIL, 3),
        **q,
        "quality_mean_acc_norm": round(quality_mean, 5),
    })

matrix = pd.DataFrame(rows)

if not matrix.empty:
    matrix.to_csv("report/matrix.csv", index=False)
    print("\nMatrice comparative enregistrée dans report/matrix.csv")
    print(matrix.to_string(index=False))
else:
    print("Aucune configuration ne respecte les deux SLO.")

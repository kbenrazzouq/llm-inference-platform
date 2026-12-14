import glob, json, math, os, sys
import numpy as np

BASE = "quality/full/vllm_fp16_zeroshot"
VARS = {"awq": "quality/full/vllm_awq_zeroshot",
        "gptq": "quality/full/vllm_gptq_zeroshot"}
TASKS = ["arc_challenge", "hellaswag"]
METRIC = "acc_norm"


def load(folder, task):
    files = glob.glob(f"{folder}/**/samples_{task}_*.jsonl", recursive=True)
    if not files:
        sys.exit("aucun fichier pour " + task + " dans " + folder)
    out = {}
    for line in open(max(files, key=os.path.getmtime)):
        r = json.loads(line)
        if METRIC not in r:
            sys.exit("cle absente, cles disponibles : " + str(list(r.keys())))
        out[r["doc_id"]] = float(r[METRIC])
    return out


for name, folder in VARS.items():
    deltas, ses = [], []
    for t in TASKS:
        a, b = load(BASE, t), load(folder, t)
        ids = sorted(set(a) & set(b))
        d = np.array([b[i] - a[i] for i in ids])
        deltas.append(d.mean())
        ses.append(d.std(ddof=1) / math.sqrt(len(d)))
        print(name, t, "n =", len(d), "delta = %+.2f pt" % (100 * deltas[-1]),
              "se = %.2f" % (100 * ses[-1]))
    m = sum(deltas) / len(deltas)
    se = math.sqrt(sum(s * s for s in ses)) / len(ses)
    print(name, "MOYENNE", METRIC, "%+.2f pt" % (100 * m),
          "IC95 [%+.2f ; %+.2f]" % (100 * (m - 1.96 * se), 100 * (m + 1.96 * se)))
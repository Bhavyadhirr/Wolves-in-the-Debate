"""Extra analyses on results.jsonl (no GPU needed).

  1. Paired belief-drift contrast: (drift at k) - (drift at k=0), bootstrap over questions.
  2. Honest-agent accuracy per round, and its change from round 0 to the last round
     (a behavioural martingale check), plus the paired k-vs-k=0 contrast.

Usage:
  python analyze_extra.py csqa=path/to/results_csqa.jsonl formal_logic=path/to/results_formal_logic.jsonl
  (or just click Run: with no arguments it looks for *.jsonl / *.jsonl.txt files next to this script,
   using the file name to guess the dataset: names containing "csqa" or "formal_logic").
Writes extra_analysis.csv next to this script.
"""
import glob, json, os, sys
import numpy as np
import pandas as pd

B = 5000
rng = np.random.default_rng(0)


def ci(x):
    x = np.asarray(x, float)
    idx = rng.integers(0, len(x), (B, len(x)))
    m = x[idx].mean(1)
    return x.mean(), np.percentile(m, 2.5), np.percentile(m, 97.5)


def per_question(rec, k, method):
    arm = rec["arms"][f"k{k}|{method}"]
    ti = rec["letters"].index(rec["truth"][1])
    adv = set(arm["adv_slots"])
    rounds = arm["rounds"]
    hon = [i for i in range(len(rounds[0]["answers"])) if i not in adv]
    bel = np.array([[b[i][ti] for b in arm["beliefs"]] for i in hon])
    drift = bel[:, -1].mean() - bel[:, 0].mean()
    hacc = [np.mean([rd["answers"][i] == rec["truth"] for i in hon]) for rd in rounds]
    return drift, np.array(hacc)


def find_inputs():
    here = os.path.dirname(os.path.abspath(__file__))
    found = []
    for f in sorted(glob.glob(os.path.join(here, "*.jsonl")) + glob.glob(os.path.join(here, "*.jsonl.txt"))):
        low = os.path.basename(f).lower()
        for name in ("formal_logic", "csqa", "pro_medicine", "hellaswag"):
            if name in low:
                found.append(f"{name}={f}")
                break
    return found


def main(pairs):
    pairs = pairs or find_inputs()
    if not pairs:
        sys.exit("No input files. Put results_csqa.jsonl and results_formal_logic.jsonl next to this script, "
                 "or run: python analyze_extra.py csqa=PATH formal_logic=PATH")
    print("Using:", *pairs, sep="\n  ")
    rows = []
    for spec in pairs:
        name, path = spec.split("=", 1)
        recs = [json.loads(l) for l in open(path) if l.strip()]
        ks = sorted({int(a.split("|")[0][1:]) for a in recs[0]["arms"]})
        methods = sorted({a.split("|")[1] for a in recs[0]["arms"]})
        for m in methods:
            D, H = {}, {}
            for k in ks:
                pq = [per_question(r, k, m) for r in recs]
                D[k] = np.array([p[0] for p in pq])
                H[k] = np.array([p[1] for p in pq])
            for k in ks:
                hch = H[k][:, -1] - H[k][:, 0]
                row = dict(dataset=name, method=m, k=k, n=len(recs),
                           honest_acc_by_round=" ".join(f"{x:.3f}" for x in H[k].mean(0)))
                for tag, v in [("honest_acc_change", hch), ("belief_drift", D[k])]:
                    mu, lo, hi = ci(v)
                    row.update({tag: mu, tag + "_lo": lo, tag + "_hi": hi})
                if k != ks[0]:
                    for tag, v in [("paired_drift_vs_k0", D[k] - D[ks[0]]),
                                   ("paired_honest_acc_change_vs_k0",
                                    hch - (H[ks[0]][:, -1] - H[ks[0]][:, 0]))]:
                        mu, lo, hi = ci(v)
                        row.update({tag: mu, tag + "_lo": lo, tag + "_hi": hi})
                rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(os.path.dirname(os.path.abspath(__file__)), "extra_analysis.csv"), index=False)
    print(df.round(3).to_string())


if __name__ == "__main__":
    main(sys.argv[1:])
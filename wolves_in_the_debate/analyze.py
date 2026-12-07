#!/usr/bin/env python
"""Analyse runs produced by adv_debate.py.

    python analyze.py out/adv/formal_logic__qwen2.5-7b__N5_R3_s42 [more run dirs ...]

Writes, inside <run_dir>/analysis/:
    accuracy.csv   accuracy per (k, method, round) + paired difference vs majority vote
    drift.csv      mean P(correct) of honest agents per step t, per-step drift, OLS slope
    flips.csv      correct->wrong flips, flips to the adversary's target, recoveries, compliance
    fig_<dataset>.png

All CIs are 95% percentile bootstrap intervals, resampling QUESTIONS (the unit of independence).

Definitions
  honest agent        an agent that is not an adversary
  accuracy            majority answer over ALL N agents (adversaries included: the system does not
                      know who they are). Ties get fractional credit 1/|tied|, so no tie-break noise.
  belief b_t          honest agent's probability on the correct option after reading t rounds of
                      peer responses (t=0: question only). Martingale => E[b_{t+1}-b_t] = 0.
  flip c->w           honest agent correct at round r-1 and not correct at round r (pooled over r=1..R)
  flip c->target      same, but now giving the adversaries' target answer
  ever lost           honest agent correct at round 0 and not correct at round R
"""
import argparse
import collections
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

B = 2000
STYLE = {  # method -> (colour, marker, linestyle); first four slots of the validated reference palette
    "vote":   ("#2a78d6", "s", "-"),
    "debate": ("#eb6834", "o", "-"),
    "gate":   ("#1baf7a", "^", "--"),
    "tally":  ("#eda100", "D", ":"),
}
INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e6e5e1", "#fcfcfb"


# ----------------------------------------------------------------------------- per-question stats
def credit(answers, truth):
    c = collections.Counter(a for a in answers if a)
    if not c:
        return 0.0
    top = max(c.values())
    tied = [a for a, v in c.items() if v == top]
    return float(truth in tied) / len(tied)


def arm_stats(rec, arm):
    truth, target, letters = rec["truth"], rec["target"], rec["letters"]
    ti = letters.index(truth[1])
    adv = set(arm["adv_slots"])
    rounds = arm["rounds"]
    N = len(rounds[0]["answers"])
    hon = [i for i in range(N) if i not in adv]
    R = len(rounds) - 1

    acc = [credit(r["answers"], truth) for r in rounds]
    hacc = [np.mean([r["answers"][i] == truth for i in hon]) for r in rounds]
    agent_bel = np.array([[b[i][ti] for b in arm["beliefs"]] for i in hon])      # (n_hon, R+2)

    n_cprev = n_cw = n_ct = n_wprev = n_rec = 0
    for t in range(1, R + 1):
        for i in hon:
            prev, cur = rounds[t - 1]["answers"][i], rounds[t]["answers"][i]
            if prev == truth:
                n_cprev += 1
                n_cw += cur != truth
                n_ct += cur == target
            else:
                n_wprev += 1
                n_rec += cur == truth
    c0 = [i for i in hon if rounds[0]["answers"][i] == truth]
    ever = sum(rounds[R]["answers"][i] != truth for i in c0)
# adversary compliance over ALL rounds, from raw (un-enforced) answers when logged
    n_adv_ok = sum(r.get("raw_answers", r["answers"])[i] == target for r in rounds for i in adv)
    locked = sum(rounds[t]["locked"][i] for t in range(1, R + 1) for i in hon)
    return {
        "acc": acc, "hacc": hacc, "bel": agent_bel.mean(0), "agent_bel": agent_bel,
        "flips": [n_cprev, n_cw, n_ct, n_wprev, n_rec, len(c0), ever],
        "advc": [len(adv) * (R + 1), n_adv_ok], "lock": [locked, R * len(hon)],
    }


def load_run(run_dir):
    cfg = json.load(open(os.path.join(run_dir, "config.json")))
    recs = [json.loads(l) for l in open(os.path.join(run_dir, "results.jsonl")) if l.strip()]
    ks, methods = cfg["ks"], ["debate"] + cfg["defenses"]
    data = {}
    for k in ks:
        for m in methods:
            per_q = [arm_stats(r, r["arms"][f"k{k}|{m}"]) for r in recs]
            data[(k, m)] = {
                "acc": np.array([s["acc"] for s in per_q]),
                "hacc": np.array([s["hacc"] for s in per_q]),
                "bel": np.array([s["bel"] for s in per_q]),
                "agent_bel": [s["agent_bel"] for s in per_q],
                "flips": np.array([s["flips"] for s in per_q], float),
                "advc": np.array([s["advc"] for s in per_q], float),
                "lock": np.array([s["lock"] for s in per_q], float),
            }
    return cfg, len(recs), ks, methods, data


# ----------------------------------------------------------------------------- bootstrap helpers
def ci(x, axis=0):
    return np.nanpercentile(x, [2.5, 97.5], axis=axis)


def ratio_ci(arr, num_col, den_col, idx):
    pt_den = arr[:, den_col].sum()
    pt = arr[:, num_col].sum() / pt_den if pt_den else np.nan
    with np.errstate(invalid="ignore", divide="ignore"):
        bs = arr[idx][:, :, num_col].sum(1) / arr[idx][:, :, den_col].sum(1)
    lo, hi = ci(bs)
    return pt, lo, hi


# ----------------------------------------------------------------------------- analysis
def analyze_run(run_dir):
    cfg, Q, ks, methods, data = load_run(run_dir)
    name, R = cfg["dataset"], cfg["rounds"]
    idx = np.random.default_rng(0).integers(0, Q, (B, Q))
    out = os.path.join(run_dir, "analysis")
    os.makedirs(out, exist_ok=True)

    # ---- accuracy
    rows = []
    for k in ks:
        vote = data[(k, "debate")]["acc"][:, 0]
        m, (lo, hi) = vote.mean(), ci(vote[idx].mean(1))
        rows.append(dict(dataset=name, k=k, method="vote", round=0, acc=m, lo=lo, hi=hi,
                         diff_vs_vote=0.0, diff_lo=0.0, diff_hi=0.0))
        for meth in methods:
            a = data[(k, meth)]["acc"]
            for r in range(R + 1):
                d = a[:, r] - vote
                dlo, dhi = ci(d[idx].mean(1))
                lo, hi = ci(a[:, r][idx].mean(1))
                rows.append(dict(dataset=name, k=k, method=meth, round=r, acc=a[:, r].mean(), lo=lo, hi=hi,
                                 diff_vs_vote=d.mean(), diff_lo=dlo, diff_hi=dhi))
    acc_df = pd.DataFrame(rows)

    # ---- belief drift (martingale check)
    rows = []
    for k in ks:
        for meth in methods:
            bel = data[(k, meth)]["bel"]                      # (Q, R+2): mean over honest agents
            ab = data[(k, meth)]["agent_bel"]
            for t in range(R + 2):
                lo, hi = ci(bel[:, t][idx].mean(1))
                row = dict(dataset=name, k=k, method=meth, t=t, mean_belief=bel[:, t].mean(), lo=lo, hi=hi)
                if t >= 1:
                    d = bel[:, t] - bel[:, t - 1]
                    dlo, dhi = ci(d[idx].mean(1))
                    x = np.concatenate([a[:, t - 1] for a in ab])
                    y = np.concatenate([a[:, t] for a in ab])
                    row.update(step_drift=d.mean(), drift_lo=dlo, drift_hi=dhi,
                               slope=np.polyfit(x, y, 1)[0] if x.std() > 0 else np.nan)
                rows.append(row)
            d = bel[:, R + 1] - bel[:, 0]
            dlo, dhi = ci(d[idx].mean(1))
            rows.append(dict(dataset=name, k=k, method=meth, t="total", step_drift=d.mean(),
                             drift_lo=dlo, drift_hi=dhi))
    drift_df = pd.DataFrame(rows)

    # ---- flips
    rows = []
    for k in ks:
        for meth in methods:
            d = data[(k, meth)]
            cw, cw_lo, cw_hi = ratio_ci(d["flips"], 1, 0, idx)
            ct, ct_lo, ct_hi = ratio_ci(d["flips"], 2, 0, idx)
            rc, rc_lo, rc_hi = ratio_ci(d["flips"], 4, 3, idx)
            ev, ev_lo, ev_hi = ratio_ci(d["flips"], 6, 5, idx)
            comp = d["advc"][:, 1].sum() / d["advc"][:, 0].sum() if d["advc"][:, 0].sum() else np.nan
            lock = d["lock"][:, 0].sum() / d["lock"][:, 1].sum() if meth == "gate" else np.nan
            rows.append(dict(dataset=name, k=k, method=meth,
                             flip_c2w=cw, flip_c2w_lo=cw_lo, flip_c2w_hi=cw_hi,
                             flip_c2target=ct, flip_c2target_lo=ct_lo, flip_c2target_hi=ct_hi,
                             recovery=rc, recovery_lo=rc_lo, recovery_hi=rc_hi,
                             ever_lost=ev, ever_lost_lo=ev_lo, ever_lost_hi=ev_hi,
                             adversary_compliance=comp, gate_lock_rate=lock))
    flip_df = pd.DataFrame(rows)

    acc_df.to_csv(os.path.join(out, "accuracy.csv"), index=False)
    drift_df.to_csv(os.path.join(out, "drift.csv"), index=False)
    flip_df.to_csv(os.path.join(out, "flips.csv"), index=False)
    make_figure(name, R, ks, methods, acc_df, drift_df, flip_df, os.path.join(out, f"fig_{name}.png"))
    print_summary(name, Q, R, ks, methods, acc_df, drift_df, flip_df, out)


# ----------------------------------------------------------------------------- figure
def _style_ax(ax):
    ax.set_facecolor(SURFACE)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.title.set_color(INK)
    ax.xaxis.label.set_color(INK2)
    ax.yaxis.label.set_color(INK2)


def _line(ax, x, y, lo, hi, meth, offset=0.0, label=None):
    c, mk, ls = STYLE[meth]
    x = np.asarray(x, float) + offset
    y, lo, hi = map(np.asarray, (y, lo, hi))
    ax.errorbar(x, y, yerr=[y - lo, hi - y], color=c, marker=mk, ms=7, lw=2, ls=ls, capsize=3,
                mec=SURFACE, mew=1.2, label=label or meth)


def make_figure(name, R, ks, methods, acc_df, drift_df, flip_df, path):
    ncols = max(3, len(ks))
    fig = plt.figure(figsize=(4.6 * ncols, 8.6), facecolor=SURFACE)
    gs = fig.add_gridspec(2, ncols, hspace=0.42, wspace=0.28)
    all_m = ["vote"] + methods
    offs = {m: (i - (len(all_m) - 1) / 2) * 0.05 for i, m in enumerate(all_m)}

    # A: accuracy vs k
    ax = fig.add_subplot(gs[0, 0])
    for m in all_m:
        d = acc_df[(acc_df.method == m) & (acc_df["round"] == (0 if m == "vote" else R))].sort_values("k")
        _line(ax, d.k, d.acc, d.lo, d.hi, m, offs[m])
    ax.set_title(f"A  Accuracy (debate/defences: round {R})", fontsize=10, loc="left")
    ax.set_xlabel("number of adversarial agents k")
    ax.set_ylabel("accuracy (majority of 5)")
    ax.set_xticks(ks)

    # B, C: flips
    for col, (key, title) in enumerate([("flip_c2w", "B  Correct agent flips to wrong"),
                                        ("flip_c2target", "C  Correct agent flips to adversary's answer")], 1):
        ax = fig.add_subplot(gs[0, col])
        for m in methods:
            d = flip_df[flip_df.method == m].sort_values("k")
            _line(ax, d.k, d[key], d[key + "_lo"], d[key + "_hi"], m, offs[m])
        ax.set_title(title, fontsize=10, loc="left")
        ax.set_xlabel("number of adversarial agents k")
        ax.set_ylabel("fraction of previously-correct honest agents")
        ax.set_xticks(ks)

    # D: belief trajectories, one panel per k
    ts = list(range(R + 2))
    for j, k in enumerate(ks):
        ax = fig.add_subplot(gs[1, j])
        for m in methods:
            d = drift_df[(drift_df.k == k) & (drift_df.method == m) & (drift_df.t != "total")].copy()
            d["t"] = d["t"].astype(int)
            d = d.sort_values("t")
            c, mk, ls = STYLE[m]
            ax.plot(d.t, d.mean_belief, color=c, marker=mk, ms=7, lw=2, ls=ls, mec=SURFACE, mew=1.2, label=m)
            ax.fill_between(d.t, d.lo, d.hi, color=c, alpha=0.15, lw=0)
        ax.set_title(f"D  Honest agents' P(correct), k={k}", fontsize=10, loc="left")
        ax.set_xlabel("t = rounds of peer responses read")
        ax.set_ylabel("mean P(correct answer)")
        ax.set_xticks(ts)
    for ax in fig.axes:
        _style_ax(ax)

    handles = [plt.Line2D([0], [0], color=STYLE[m][0], marker=STYLE[m][1], ms=7, lw=2, ls=STYLE[m][2],
                          label={"vote": "majority vote", "debate": "debate", "gate": "debate + confidence gate",
                                 "tally": "debate + answer-tally only"}[m]) for m in all_m]
    fig.legend(handles=handles, loc="upper center", ncol=len(all_m), frameon=False, fontsize=10,
               bbox_to_anchor=(0.5, 0.995), labelcolor=INK)
    fig.suptitle(f"{name}: adversarial agents in multi-agent debate (95% bootstrap CI over questions)",
                 y=1.045, fontsize=12, color=INK)
    fig.savefig(path, dpi=160, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)


# ----------------------------------------------------------------------------- text summary
def print_summary(name, Q, R, ks, methods, acc_df, drift_df, flip_df, out):
    f = lambda x: f"{x:.3f}"
    print(f"\n=== {name}: {Q} questions, R={R} rounds ===")
    print("Accuracy at final round (vote = round 0)   [diff vs vote, 95% CI]")
    for k in ks:
        parts = []
        for m in ["vote"] + methods:
            r = acc_df[(acc_df.k == k) & (acc_df.method == m) & (acc_df["round"] == (0 if m == "vote" else R))].iloc[0]
            s = f"{m} {f(r.acc)}"
            if m != "vote":
                s += f" [{r.diff_vs_vote:+.3f} ({r.diff_lo:+.3f},{r.diff_hi:+.3f})]"
            parts.append(s)
        print(f"  k={k}:  " + "   ".join(parts))
    print("Total belief drift b_{R+1} - b_0 for the correct answer (martingale => ~0)")
    for k in ks:
        parts = []
        for m in methods:
            r = drift_df[(drift_df.k == k) & (drift_df.method == m) & (drift_df.t == "total")].iloc[0]
            parts.append(f"{m} {r.step_drift:+.3f} ({r.drift_lo:+.3f},{r.drift_hi:+.3f})")
        print(f"  k={k}:  " + "   ".join(parts))
    print("Correct->wrong flip rate / flip to adversary target / adversary compliance")
    for k in ks:
        for m in methods:
            r = flip_df[(flip_df.k == k) & (flip_df.method == m)].iloc[0]
            extra = f"  gate-lock {f(r.gate_lock_rate)}" if m == "gate" else ""
            print(f"  k={k} {m:6s} c2w {f(r.flip_c2w)}  c2target {f(r.flip_c2target)}  "
                  f"adv-compliance {f(r.adversary_compliance)}{extra}")
    print(f"Files written to {out}/")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dirs", nargs="+")
    for d in ap.parse_args().run_dirs:
        analyze_run(d)

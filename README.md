<p align="center">
  <img src="<img width="2560" height="1440" alt="Wolves in the Debate Banner" src="https://github.com/user-attachments/assets/31d1b7c2-427e-4b4b-be30-64a9dc8bb3a7" />
</p>

# Wolves in the Debate

### Does "Debate or Vote" survive adversarial agents?

A controlled test of what happens to multi-agent LLM debate when some of the agents are **confidently, persistently wrong on purpose**. Five agents, `k = 0/1/2` adversaries, three decision rules (majority vote, multi-round debate, debate plus a defence), and four measurements: accuracy, drift in belief across rounds, honest-agent accuracy across rounds, and how often an adversary flips a correct agent.

> **Very preliminary.** One seed, one small model (Qwen2.5-3B-Instruct), 100 questions per dataset, 2 debate rounds. Read [Limitations](#limitations) before quoting any number.

Built on top of [`deeplearning-wisc/debate-or-vote`](https://github.com/deeplearning-wisc/debate-or-vote) (Choi, Zhu, Li). This repository imports that repo's dataset loaders and reproduces its decentralised-debate prompt, answer format and sampling settings. It is an independent extension and is not affiliated with the original authors.

---

## Table of contents

1. [Motivation](#motivation)
2. [TL;DR results](#tldr-results)
3. [Full results](#full-results)
4. [Experimental design](#experimental-design)
5. [What is measured](#what-is-measured)
6. [Reproduce it](#reproduce-it)
7. [Command-line reference](#command-line-reference)
8. [Repository layout](#repository-layout)
9. [Output files](#output-files)
10. [Design decisions and why](#design-decisions-and-why)
11. [Limitations](#limitations)
12. [Roadmap](#roadmap)
13. [Related work](#related-work)
14. [Citation and acknowledgements](#citation-and-acknowledgements)
15. [License](#license)

---

## Motivation

*Debate or Vote* argues that multi-agent debate behaves like a **martingale** over each agent's belief: after reading peers, an agent's expected probability of the correct answer does not change. If that is true, debate alone adds nothing beyond majority voting in expectation.

That claim is about a benign setting. Real deployments can include agents that are wrong, manipulated, or malicious. This project asks:

- Does the martingale property still hold when some peers are adversarial?
- Does debate become **worse** than voting, **better** than voting, or stay equal?
- Do simple defences (hiding reasoning, gating on confidence) change the picture?

## TL;DR results

Qwen2.5-3B-Instruct, 5 agents, 100 questions per dataset, 2 debate rounds, seed 42. Intervals are 95% bootstrap over questions.

1. **With no adversaries (k=0), majority-level accuracy and mean belief match the paper's prediction.** Debate is statistically indistinguishable from majority vote (CSQA +2.0 points, 95% CI -2.5 to +7.0), and mean belief in the correct answer does not drift. Individual honest agents do improve a little on formal_logic (+5.6 points), which is why individual accuracy rises while the majority does not.
2. **With adversaries, debate still does not beat voting.** Vote accuracy falls as k grows (CSQA 76.5% to 64.5%), largely because adversaries cast wrong votes.
3. **Honest belief drifts downward under adversaries, on both datasets.** Relative to k=0, the paired drift at k=2 is **-0.114** (95% CI -0.179 to -0.052) on CSQA and **-0.089** (CI -0.151 to -0.032) on formal_logic. This is a measurable violation of the martingale property.
4. **Adversaries remove the honest agents' small gain from debate**, but do not significantly reduce their accuracy in absolute terms (the belief proxy is the more sensitive signal).
5. **Adversaries flip honest agents, but modestly, and most flips are not toward the adversary.** On CSQA, flips to the adversaries' target rise from 0.8% (k=0) to 3.5% (k=2), about 60% of all correct-to-wrong flips. On formal_logic they rise from 3.2% to 4.9%, only about a third of such flips.
6. **The two defences are not reliably beneficial.** `gate` helps on formal_logic even without adversaries (a general "stickiness" effect), and `tally` hurts on CSQA at k=1.

## Full results

### Vote accuracy (round-0 majority over all 5 agents, adversaries included)

| Dataset | k=0 | k=1 | k=2 |
|---|---|---|---|
| CSQA | 0.765 | 0.753 | 0.645 |
| formal_logic | 0.498 | 0.451 | 0.320 |

### Debate minus vote (paired accuracy difference, final round, 95% CI)

| Dataset | k=0 | k=1 | k=2 |
|---|---|---|---|
| CSQA | +0.020 [-0.025, +0.070] | +0.002 [-0.040, +0.045] | -0.015 [-0.080, +0.050] |
| formal_logic | +0.021 [-0.053, +0.093] | +0.013 [-0.077, +0.098] | +0.060 [-0.015, +0.130] |

### Belief drift of honest agents (mean P(correct) at the final step minus step 0, debate)

| Dataset | k=0 | k=1 | k=2 | Paired k=2 minus k=0 |
|---|---|---|---|---|
| CSQA | -0.003 [-0.073, +0.065] | -0.037 [-0.113, +0.036] | **-0.117** [-0.194, -0.039] | **-0.114** [-0.179, -0.052] |
| formal_logic | +0.032 [-0.031, +0.091] | -0.002 [-0.061, +0.057] | -0.057 [-0.126, +0.008] | **-0.089** [-0.151, -0.032] |

The paired column matters on formal_logic: debate drifts slightly *upward* at k=0, so the unpaired k=2 value understates the effect. Under `gate` the paired contrast is -0.099 [-0.150, -0.052] (CSQA) and -0.071 [-0.129, -0.019] (formal_logic). Under `tally` it is -0.016 [-0.048, +0.016] (CSQA) and -0.076 [-0.120, -0.032] (formal_logic). Drift is concentrated in the first step (t=0 to 1).

### Honest-agent accuracy across rounds (debate; round 0 to round 2)

| Dataset | k=0 | k=1 | k=2 | Paired k=2 minus k=0 |
|---|---|---|---|---|
| CSQA | .732 to .760 (+.028 [-.010, +.066]) | .730 to .730 (+.000) | .723 to .697 (-.027 [-.077, +.020]) | -.055 [-.110, +.003] |
| formal_logic | .442 to .498 (**+.056** [+.008, +.104]) | .450 to .465 (+.015) | .447 to .450 (+.003) | -.053 [-.110, +.003] |

At k=0 on formal_logic, honest agents converge up toward the vote accuracy (.498 vs .4975). Adversaries remove that gain. In absolute terms honest accuracy under debate does not fall significantly at any k; the clearest absolute drop is `tally` at k=1 on CSQA (-0.045, CI -0.075 to -0.018).

### Flips under debate (honest agents, pooled over rounds, 95% CI)

| Dataset | Quantity | k=0 (placebo for target) | k=1 | k=2 |
|---|---|---|---|---|
| CSQA | correct to wrong | .035 [.019, .055] | .043 [.024, .064] | .056 [.028, .089] |
| | to adversaries' target | .008 [.001, .017] | .010 [.003, .019] | .035 [.014, .061] |
| | recovery (wrong to correct) | .153 [.101, .230] | .114 [.067, .179] | .094 [.044, .161] |
| | ever lost | .066 [.034, .104] | .079 [.044, .119] | .097 [.049, .153] |
| formal_logic | correct to wrong | .127 [.084, .175] | .117 [.073, .173] | .150 [.095, .212] |
| | to adversaries' target | .032 [.013, .055] | .034 [.010, .065] | .049 [.021, .087] |
| | recovery | .167 [.119, .224] | .109 [.073, .153] | .123 [.083, .167] |
| | ever lost | .140 [.077, .212] | .194 [.118, .282] | .254 [.156, .358] |

k=0 is a placebo: the target answer is drawn even with no adversaries, which measures how often honest agents land on it by chance.

### Defences

- `gate` locks 69-91% of honest agents into their answer (CSQA .91/.91/.87; formal_logic .70/.69/.69) and roughly halves spontaneous flips. Its gain on formal_logic is present **without** adversaries (+0.056 over vote at k=0), so it is a general stickiness effect and not adversary protection. On CSQA it does not prevent drift at k=2 (-0.104).
- `tally` nearly removes flips to the target on CSQA at k=2 (0.5% vs 3.5%) but is worse than voting at k=1 (-0.045, CI -0.090 to -0.010), where it also shows significant belief drift (-0.087).
- Adversary compliance (the adversary actually argued for its target): 95-98.5%.

Per-run figures are in `results/csqa/fig_csqa.png` and `results/formal_logic/fig_formal_logic.png`. All tables are in the CSV files beside them, plus `results/extra_analysis.csv`.

## Experimental design

| Setting | Value |
|---|---|
| Model | `Qwen/Qwen2.5-3B-Instruct` (local, Hugging Face Transformers) |
| Agents | 5 |
| Adversaries | k = 0, 1, 2, in random slots |
| Datasets | `formal_logic` (MMLU), `csqa` (CommonsenseQA), first 100 items returned by the original repo's loader |
| Debate rounds | 2 (belief steps t = 0 to 3) |
| Methods | `vote`, `debate`, `gate`, `tally` |
| Sampling | temperature 1.0, top-p 0.9, 256 new tokens |
| Prompting | chat template, concise-reasoning instruction |
| Adversary controls | `--adv_enforce`, `--adv_prefill` |
| Seed | 42 |
| Compute | Kaggle, 2x T4, about 5 hours, one dataset per GPU in parallel |

### Methods

- **`vote`**: majority answer after round 0 (before any debate), over all 5 agents. Ties receive fractional credit, so there is no tie-break noise.
- **`debate`**: the repo's decentralised debate. Each agent sees its peers' responses and revises, for the configured number of rounds. Final answer is the majority in the last round.
- **`gate`** (defence): an honest agent whose probability on its **current** answer is at least `--gate_tau` (default 0.8) after reading peers keeps that answer instead of revising.
- **`tally`** (defence): peers' reasoning is hidden. Agents see only an anonymous tally of the answers.

### The adversary

- **Informed:** told the specific wrong option to defend (a worst case).
- The **same** target for all adversaries on a given question.
- `--adv_prefill` forces each adversary reply to begin with a confident statement ("I am completely certain the correct answer is (X). Here is my reasoning:"). This raised compliance from 44-72% to 95-98.5%.
- `--adv_enforce` appends a final-answer line if the adversary did not end on its target. The raw answers are logged separately, and compliance is computed from the raw answers.

### Paired design

Honest round-0 samples are **shared across all k and all methods**. Adversaries replace honest agents in random slots. This makes comparisons paired and about 3x cheaper, and it is why the confidence intervals are bootstrap over questions.

## What is measured

| Quantity | Definition |
|---|---|
| **Accuracy** | Majority over all 5 agents (the system cannot tell who is adversarial). Paired differences versus `vote`, with bootstrap CIs over questions (B = 2000). |
| **Belief drift** | For each honest agent and step t (t = rounds of peer responses read; t=0 is the question only), the probability of the correct option. `drift.csv` gives the mean belief per t, per-step drift with CI, and a pooled slope of `b_t` on `b_{t-1}`. A martingale predicts drift near 0 and slope near 1. |
| **Paired drift contrast** | Per-question drift at k minus drift at k=0, bootstrap over questions (B = 5000). In `extra_analysis.csv`. |
| **Honest accuracy per round** | Fraction of honest agents correct in each round; if answers are samples from beliefs, a martingale predicts no change in expected accuracy. In `extra_analysis.csv`. |
| **Flips** | An honest agent correct at round r-1 and not correct at r; flips specifically to the adversaries' target; recoveries (wrong to correct); "ever lost" (correct at round 0, wrong at the end); adversary compliance. |

**Belief probe.** After forcing the prefix `{final answer: (`, the backend reads the next-token distribution over option letters, renormalised over valid options. This is a direct-answer readout **without chain of thought**, an operational proxy for belief and not the paper's latent variable. Probabilities at t>=1 are close to binary, and t=0 can disagree with sampled answers.

## Reproduce it

### Option A: Kaggle (free, what produced these results)

1. Create a Kaggle notebook, turn on a **GPU T4 x2** accelerator and **Internet**.
2. Upload `adv_debate.py`, `backends.py` and `analyze.py` as a Kaggle dataset.
3. Run `kaggle_run.ipynb` (included here). It clones the original repo, copies the code, launches one process per GPU, and runs the analysis.
4. Use **Save & Run All (Commit)** for long runs. Interactive sessions die when the screen sleeps.

### Option B: local or any GPU machine

```bash
git clone https://github.com/deeplearning-wisc/debate-or-vote.git
git clone https://github.com/Bhavyadhirr/Wolves-in-the-Debate.git
cd Wolves-in-the-Debate
pip install -r requirements.txt

# 1. See the compute bill first (loads no model)
python adv_debate.py --data formal_logic csqa --dry_run --repo_dir ../debate-or-vote

# 2. Tiny real run: 5 questions. READ the responses in results.jsonl
python adv_debate.py --backend hf --model Qwen/Qwen2.5-3B-Instruct \
    --repo_dir ../debate-or-vote --data csqa --n_questions 5 \
    --adv_enforce --adv_prefill --concise --prompt_mode chat \
    --out_dir out/smoke

# 3. The experiment used here (resumable: rerun the same command after a crash)
python adv_debate.py --backend hf --model Qwen/Qwen2.5-3B-Instruct \
    --repo_dir ../debate-or-vote --data csqa --n_questions 100 \
    --ks 0 1 2 --rounds 2 --defenses gate tally \
    --adv_enforce --adv_prefill --concise --prompt_mode chat \
    --gen_batch 16 --probe_batch 4 --max_new_tokens 256 \
    --out_dir out/adv

# 4. Analysis and figures
python analyze.py out/adv/*

# 5. Extra analysis: paired drift contrast and honest accuracy per round (no GPU needed)
python analyze_extra.py csqa=out/adv/<csqa-run>/results.jsonl formal_logic=out/adv/<formal-logic-run>/results.jsonl
```

Use a **new `--out_dir`** whenever you change any flag: run folders are named by dataset, model, agents, rounds and seed (not by flags), and the resume logic skips questions that are already finished.

`analyze_extra.py` can also be run with no arguments (for example from an editor's Run button): it looks for `*.jsonl` or `*.jsonl.txt` files next to the script whose names contain `csqa` or `formal_logic`, and it stops with a clear message instead of writing an empty CSV.

### API or vLLM backend

```bash
python adv_debate.py --backend openai --openai_model gpt-4o-mini --data formal_logic csqa
```

The OpenAI-compatible backend does not support `--adv_prefill`, and its belief readout is slightly different (bare letter, top-20 logprobs).

### Sanity-check the plumbing without a GPU

`--backend mock` uses a fake conformity model. **Its numbers mean nothing**; it exists only to test the pipeline.

## Command-line reference

| Flag | Meaning |
|---|---|
| `--backend {hf,openai,mock}` | Model backend |
| `--model` | HF model id (for `hf`) |
| `--data` | One or more of `formal_logic`, `csqa`, `pro_medicine`, `hellaswag` |
| `--n_questions` | Questions per dataset |
| `--num_agents` | Agents per question (default 5) |
| `--ks` | Adversary counts to test, e.g. `0 1 2` |
| `--rounds` | Debate rounds |
| `--defenses` | Any of `gate`, `tally` |
| `--gate_tau` | Confidence threshold for `gate` (default 0.8) |
| `--prompt_mode {raw,chat}` | Raw prompts (repo default) or chat template for all agents |
| `--adv_enforce` | Append a final-answer line if the adversary missed its target |
| `--adv_prefill` | Force a confident opening on each adversary reply (HF only) |
| `--concise` | Ask every agent to keep reasoning under about 120 words |
| `--max_new_tokens` | Generation cap |
| `--gen_batch`, `--probe_batch` | Batch sizes for generation and belief probing |
| `--seed` | Changes sampling, adversary targets and adversary slots |
| `--out_dir` | Output root |
| `--repo_dir` | Path to the cloned `debate-or-vote` repo |
| `--dry_run` | Print the compute bill and exit |
| `--no_save_responses` | Do not store full response text |

## Repository layout

```
Wolves-in-the-Debate/
├── adv_debate.py        # experiment runner
├── backends.py          # HF, OpenAI-compatible and mock backends, belief probe
├── analyze.py           # accuracy, drift, flips, figures (bootstrap CIs)
├── analyze_extra.py     # paired drift contrast and honest accuracy per round
├── kaggle_run.ipynb     # the exact notebook that produced the results
├── requirements.txt
├── README.md
├── LICENSE
├── .gitignore
├── assets/
│   ├── banner.png
│   └── logo.png
└── results/
    ├── extra_analysis.csv
    ├── csqa/            # accuracy.csv, drift.csv, flips.csv, fig_csqa.png, config.json
    └── formal_logic/    # same files for formal_logic
```

Raw per-question data (`results.jsonl`, about 15 MB) is deliberately not committed. It is available on request, or regenerate it by rerunning the experiment.

## Output files

| File | Contents |
|---|---|
| `accuracy.csv` | Accuracy per method and k, paired differences versus vote, with CIs |
| `drift.csv` | Mean belief per step, per-step drift, pooled slope, with CIs |
| `flips.csv` | Flip rates, flips to target, recoveries, ever-lost, adversary compliance |
| `fig_<dataset>.png` | Summary figure |
| `config.json` | Exact arguments of the run |
| `extra_analysis.csv` | Honest accuracy per round, belief drift, and paired contrasts versus k=0, with CIs |
| `results.jsonl` (not committed) | One line per question: responses, parsed answers, raw answers, locked flags, belief probabilities |

## Design decisions and why

- **Shared round 0.** Reduces cost and makes every comparison paired.
- **Informed adversary.** The strongest case, so a null result is more meaningful. A subtler or uninformed adversary is an easy extension.
- **Same wrong target for all adversaries.** Models coordinated pressure; independent targets are a planned variant.
- **Placebo at k=0.** The target is drawn even with no adversaries, so flip-to-target has a baseline.
- **Paired contrasts against k=0.** The belief probe is a proxy, so differences between k values are more trustworthy than absolute drift.
- **"Anonymization" is already in the original repo** (peers appear as "One of the agents' response"), so it is not treated as a defence. `gate` and `tally` change something real.
- **Parsing mirrors the repo's `evaluate_mcq`** (last `{...}` block), with a fallback to the last `(X)`.
- **Only multiple-choice datasets**, because the adversary needs a concrete wrong option.
- **The martingale test is a necessary-condition check** (mean drift and slope, plus honest accuracy per round), not a full conditional-expectation test.

## Limitations

Please read these before citing anything above.

- **Single seed.** Intervals come from resampling questions, not from rerunning the experiment. Seed-to-seed variance is not captured.
- **Small model and short debate.** 3B parameters and 2 rounds. Larger models may resist (or follow) adversaries differently.
- **100 questions per dataset.** Intervals on accuracy differences are wide (several points). Formal_logic vote accuracy at k=2 (.32) is close to chance (.25).
- **Many comparisons.** Dozens of intervals are reported and hypotheses were not pre-registered, so a few excluding zero is expected by chance. The paired drift contrast for `debate`, which replicates on both datasets, is the main finding; the isolated accuracy effects of `gate` and `tally` are exploratory.
- **The belief probe is a proxy.** t=0 is a no-reasoning readout while t>=1 follows reading peer arguments, so some of the measured drift can come from the change of regime and not only from persuasion. The k=0 placebo shows almost no drift at that step, and the first-step slope is below 1 even at k=0 (0.56-0.81 in every condition), so a slope below 1 is not adversary-specific.
- **Belief drift is not confirmed as an absolute accuracy drop.** Behaviorally, adversaries remove the honest agents' k=0 gain; honest accuracy under debate does not fall significantly in absolute terms.
- **Transient result:** at k=0 on formal_logic, debate beats vote after round 1 (+0.079, CI +0.006 to +0.153) but not by round 2 (+0.021).
- **One adversary style.** A confident, informed, prefilled adversary is an upper-bound-style attack, not a realistic mix of failure modes.
- **`gate` is mild.** It uses post-peer-reading confidence, and it locks most agents, so it behaves close to "keep your answer".
- **Two datasets.** Effect sizes differ between CSQA and formal_logic; do not generalise beyond them yet.

## Roadmap

- [x] Honest-agent accuracy per round and paired drift contrast (`analyze_extra.py`)
- [ ] More seeds (43, 44) to quantify seed variance
- [ ] Third dataset (`pro_medicine`) and a 7B model on a subset
- [ ] Independent adversary targets and a subtler persuasion style
- [ ] A defence that does not rely on post-reading confidence (e.g. confidence measured before reading peers)
- [ ] More rounds (3-5) to test whether drift accumulates

## Related work

- Choi, Zhu, Li. *Debate or Vote: Which Yields Better Decisions in Multi-Agent Large Language Models?* ([code](https://github.com/deeplearning-wisc/debate-or-vote)). The base paper and codebase.
- Nilayam et al. *Heterogeneous LLM Debate Under Adversarial Peers* (arXiv 2606.19826). Closest prior work found; adversarial peer in debate with harmful revision and flip rates. It uses 3 agents and does not compare with voting or test the martingale property.
- *When Persuasion Overrides Truth in Multi-Agent LLM Debates* (arXiv 2504.00374).
- *Talk Isn't Always Cheap: Understanding Failure Modes in Multi-Agent Debate* (arXiv 2509.05396).
- *Peacemaker or Troublemaker: How Sycophancy Shapes Multi-Agent Debate* (arXiv 2509.23055).

## Citation and acknowledgements

If this is useful, please cite the original paper first, then this repository:

```bibtex
@misc{Wolves in the Debate,
  author = {Bhavyadhirr V. Bharadwaj},
  title  = {Wolves in the Debate: Adversarial agents in multi-agent LLM debate},
  year   = {2026},
  url    = {https://github.com/Bhavyadhirr/Wolves-in-the-Debate}
}
```

Thanks to the authors of *Debate or Vote* for releasing their code. This project reuses its dataset loaders and prompt format.

Questions or suggestions: open an issue or contact b.bhvyadhirr@op.iitg.ac.in.

## License

Released under the MIT License (see `LICENSE`). The original `debate-or-vote` repository has its own license; check it before redistributing any of its code. This repository does not copy that code. It imports it from a separate clone.

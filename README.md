# Wolves in the Debate

### Does "Debate or Vote" survive adversarial agents?

A controlled test of what happens to multi-agent LLM debate when some of the agents are **confidently, persistently wrong on purpose**. Five agents, `k = 0/1/2` adversaries, three decision rules (majority vote, multi-round debate, debate plus a defence), and three measurements: accuracy, drift in belief across rounds, and how often an adversary flips a correct agent.

> **Very Preliminary.** One seed, one small model (Qwen2.5-3B-Instruct), 100 questions per dataset, 2 debate rounds. Read [Limitations](#limitations) before quoting any number.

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

1. **With no adversaries (k=0), the paper's claim holds here.** Debate is statistically indistinguishable from majority vote, and mean belief in the correct answer does not drift.
2. **With adversaries, debate still does not beat voting, and does not clearly lose to it.** Vote accuracy falls as k grows (CSQA 76.5% to 64.5%), largely because adversaries cast wrong votes.
3. **Adversaries do flip honest agents, but modestly.** On CSQA, honest agents moving to the adversaries' target answer rises from 0.8% (k=0) to 3.5% (k=2). On formal_logic it rises from 3.2% to 4.9%.
4. **One significant martingale violation:** on CSQA at k=2, mean belief in the correct answer drifts by **-0.117** (95% CI -0.194 to -0.039). Honest beliefs move in the wrong direction across rounds. This does not replicate on formal_logic.
5. **The defences are mixed.** They do not reliably help, and some comparisons that cross zero are likely noise given how many were run.

## Full results

### Vote accuracy (round-0 majority over all 5 agents, adversaries included)

| Dataset | k=0 | k=1 | k=2 |
|---|---|---|---|
| CSQA | 0.765 | 0.753 | 0.645 |
| formal_logic | 0.497 | 0.451 | 0.320 |

### Debate minus vote (paired accuracy difference, final round)

| Dataset | k=0 | k=1 | k=2 |
|---|---|---|---|
| CSQA | +0.020 | +0.002 | -0.015 |
| formal_logic | +0.021 | +0.013 | +0.060 |

At k=0 the 95% intervals are about -2.5 to +7.0 points (CSQA) and -5.3 to +9.3 points (formal_logic), so both include zero.

### Belief drift (mean P(correct) at the final step minus step 0, honest agents)

| Dataset | k=0 | k=1 | k=2 |
|---|---|---|---|
| CSQA (debate) | -0.003 | -0.037 | **-0.117** (CI -0.194 to -0.039) |
| formal_logic (debate) | +0.032 | -0.002 | -0.057 |

On CSQA at k=2, the `gate` defence drifts by -0.104.

### Honest agents flipping to the adversaries' target answer

| Dataset | k=0 (placebo) | k=1 | k=2 |
|---|---|---|---|
| CSQA | 0.008 | 0.010 | 0.035 |
| formal_logic | 0.032 | 0.034 | 0.049 |

k=0 is a placebo: the target answer is drawn even with no adversaries, which measures how often honest agents land on it by chance.

### Defences

- `gate` on formal_logic at k=2: **+0.065** over vote (CI +0.005 to +0.125). Marginal.
- `tally` on CSQA at k=1: **-0.045** versus vote (CI -0.090 to -0.010). Hurts.
- `gate` locks 69-91% of honest agents into their answer, so it is close to "keep your current answer".
- Adversary compliance (the adversary actually argued for its target): 95-98.5%.

Per-run figures are in `results/csqa/fig_csqa.png` and `results/formal_logic/fig_formal_logic.png`. Raw tables are in the CSV files beside them.

## Experimental design

| Setting | Value |
|---|---|
| Model | `Qwen/Qwen2.5-3B-Instruct` (local, Hugging Face Transformers) |
| Agents | 5 |
| Adversaries | k = 0, 1, 2, in random slots |
| Datasets | `formal_logic` (MMLU), `csqa` (CommonsenseQA), 100 questions each |
| Debate rounds | 2 |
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
| **Flips** | An honest agent correct at round r-1 and not correct at r; flips specifically to the adversaries' target; recoveries (wrong to correct); "ever lost" (correct at round 0, wrong at the end); adversary compliance. |

**Belief probe.** After forcing the prefix `{final answer: (`, the backend reads the next-token distribution over option letters, renormalised over valid options. This is a direct-answer readout **without chain of thought**, an operational proxy for belief and not the paper's latent variable. Probabilities at t≥1 are close to binary, and t=0 can disagree with sampled answers.

## Reproduce it

### Option A: Kaggle (free, what produced these results)

1. Create a Kaggle notebook, turn on a **GPU T4 x2** accelerator and **Internet**.
2. Upload `adv_debate.py`, `backends.py` and `analyze.py` as a Kaggle dataset.
3. Run `kaggle_run.ipynb` (included here). It clones the original repo, copies the code, launches one process per GPU, and runs the analysis.
4. Use **Save & Run All (Commit)** for long runs. Interactive sessions die when the screen sleeps.

### Option B: local or any GPU machine

```bash
git clone https://github.com/deeplearning-wisc/debate-or-vote.git
git clone https://github.com/<your-username>/<your-project-name>.git
cd <your-project-name>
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
```

Use a **new `--out_dir`** whenever you change any flag: run folders are named by dataset, model, agents, rounds and seed (not by flags), and the resume logic skips questions that are already finished.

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
├── kaggle_run.ipynb     # the exact notebook that produced the results
├── requirements.txt
├── README.md
├── .gitignore
└── results/
    ├── csqa/            # accuracy.csv, drift.csv, flips.csv, fig_csqa.png, config.json
    └── formal_logic/    # same files for formal_logic
```

Raw per-question data (`results.jsonl`, about 16 MB) is deliberately not committed. It is available on request, or regenerate it by rerunning the experiment.

## Output files

| File | Contents |
|---|---|
| `accuracy.csv` | Accuracy per method and k, paired differences versus vote, with CIs |
| `drift.csv` | Mean belief per step, per-step drift, pooled slope, with CIs |
| `flips.csv` | Flip rates, flips to target, recoveries, ever-lost, adversary compliance |
| `fig_<dataset>.png` | Summary figure |
| `config.json` | Exact arguments of the run |
| `results.jsonl` (not committed) | One line per question: responses, parsed answers, raw answers, locked flags, belief probabilities |

## Design decisions and why

- **Shared round 0.** Reduces cost and makes every comparison paired.
- **Informed adversary.** The strongest case, so a null result is more meaningful. A subtler or uninformed adversary is an easy extension.
- **Same wrong target for all adversaries.** Models coordinated pressure; independent targets are a planned variant.
- **Placebo at k=0.** The target is drawn even with no adversaries, so flip-to-target has a baseline.
- **"Anonymization" is already in the original repo** (peers appear as "One of the agents' response"), so it is not treated as a defence. `gate` and `tally` change something real.
- **Parsing mirrors the repo's `evaluate_mcq`** (last `{...}` block), with a fallback to the last `(X)`.
- **Only multiple-choice datasets**, because the adversary needs a concrete wrong option.
- **The martingale test is a necessary-condition check** (mean drift and slope), not a full conditional-expectation test.

## Limitations

Please read these before citing anything above.

- **Single seed.** Intervals come from resampling questions, not from rerunning the experiment. Seed-to-seed variance is not captured.
- **Small model and short debate.** 3B parameters and 2 rounds. Larger models may resist (or follow) adversaries differently.
- **100 questions per dataset.** Intervals on accuracy differences are wide (several points).
- **Many comparisons.** Dozens of intervals are reported; a few excluding zero is expected by chance. The significant `gate` and `tally` results are the most likely to be noise.
- **The belief probe is a proxy.** t=0 is a no-reasoning readout while t≥1 follows reading peer arguments, so some of the measured drift can come from the change of regime and not only from persuasion. Differences **between k values** are more trustworthy than the absolute drift. An honest-agent accuracy-per-round check is planned as a second measure.
- **One adversary style.** A confident, informed, prefilled adversary is an upper-bound-style attack, not a realistic mix of failure modes.
- **`gate` is mild.** It uses post-peer-reading confidence, and it locks most agents, so it behaves close to "keep your answer".
- **Two datasets.** The `csqa` martingale violation does not appear on `formal_logic`, so it should not be generalised yet.

## Roadmap

- [ ] More seeds (43, 44) to quantify seed variance
- [ ] Honest-agent accuracy per round as a cleaner martingale test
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

Released under the <MIT / Apache-2.0> license (add a `LICENSE` file). The original `debate-or-vote` repository has its own license; check it before redistributing any of its code. This repository does not copy that code. It imports it from a separate clone.

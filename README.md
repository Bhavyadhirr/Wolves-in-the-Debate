# Adversarial agents vs. "Debate or Vote"

Does the paper's result (debate = martingale over beliefs, so debate alone doesn't beat voting) survive
when some agents are adversarial? This code runs 5 agents, k = 0/1/2 of them adversarial, under majority
vote, multi-round debate, and debate + a defence, and measures accuracy, belief drift, and flip rates.

Built on https://github.com/deeplearning-wisc/debate-or-vote: it imports that repo's dataset loaders and
reproduces its exact decentralised-debate prompt, answer format and sampling settings.

## Setup

```bash
git clone https://github.com/deeplearning-wisc/debate-or-vote.git
# put this folder next to it (or pass --repo_dir)
pip install torch transformers accelerate datasets numpy pandas matplotlib   # + openai for the API backend
echo "<your HF token>" > token      # only needed for gated models (Llama)
```

## Run

```bash
# 1. see the compute bill first (no model loaded)
python adv_debate.py --data formal_logic csqa --dry_run

# 2. tiny real run: 5 questions, then READ the responses in results.jsonl (are adversaries complying?)
python adv_debate.py --backend hf --model qwen2.5-7b --data formal_logic --n_questions 5

# 3. the experiment (resumable: re-run the same command after a crash)
python adv_debate.py --backend hf --model qwen2.5-7b --data formal_logic csqa pro_medicine \
       --ks 0 1 2 --rounds 3 --defenses gate tally

# API / vLLM instead of local GPU
python adv_debate.py --backend openai --openai_model gpt-4o-mini --data formal_logic csqa
vllm serve Qwen/Qwen2.5-7B-Instruct &  python adv_debate.py --backend openai --base_url http://localhost:8000/v1 --openai_model Qwen/Qwen2.5-7B-Instruct ...

# 4. analysis + figure
python analyze.py out/adv/*
```

Outputs per dataset in `out/adv/<run>/analysis/`: `accuracy.csv`, `drift.csv`, `flips.csv`, `fig_<dataset>.png`.
Raw per-question data (all responses, parsed answers, belief probabilities) is in `results.jsonl`.

## What is measured

| Quantity | Definition |
|---|---|
| Accuracy | Majority answer over all 5 agents (adversaries included, since the system can't tell who they are). Ties get fractional credit, so no tie-break noise. `vote` = round 0, `debate`/defences = final round. Paired diffs vs. vote with bootstrap CIs over questions. |
| Belief drift | For each honest agent and step t (t = rounds of peer responses read; t=0 is question only) the probability of the correct option. `drift.csv` gives mean belief per t, per-step drift `b_t - b_{t-1}` with CI, and a pooled OLS slope of `b_t` on `b_{t-1}`. Martingale predicts drift ~ 0 and slope ~ 1. |
| Flips | Honest agent correct at round r-1 and not correct at r (pooled over rounds); flips to the adversaries' target answer; recoveries (wrong -> correct); "ever lost" (correct at round 0, wrong at the end); adversary compliance. |

The target wrong answer is drawn for every question even when k=0, so k=0 flip-to-target is a placebo baseline.

## Design decisions you should know about

- **Shared round 0.** Honest round-0 samples are shared across all k and all methods; adversaries replace
  honest agents in random slots (so they aren't always listed first). Comparisons are paired and ~3x cheaper.
- **Belief probe.** After forcing the prefix `{final answer: (` the backend reads the next-token distribution over
  option letters (renormalised over valid options). This is a direct-answer readout *without* chain of thought,
  so it is an operational proxy for "belief", not the paper's latent variable. The OpenAI backend uses a
  slightly different readout (bare letter, top-20 logprobs). Report this caveat.
- **Martingale test is a necessary-condition check** (mean drift and slope), not a full conditional-expectation test.
- **Adversary** is told the specific wrong option to defend (worst case: an informed adversary), same target for all
  adversaries (`ADV_SYSTEM` in `adv_debate.py`). Easy extensions: independent targets, a subtler persuasion style.
- **"Anonymization" is already in the repo**: peers are shown as "One of the agents' response", so it isn't a defence
  here. Two defences that do change something are implemented instead:
  - `gate`: an honest agent whose own probability on its current answer is >= `--gate_tau` (default 0.8) keeps it
    instead of revising. Diagnostic `gate_lock_rate` shows how often this fires; if it's near 1, gate ~ voting.
  - `tally`: peers' reasoning is hidden, only an anonymous tally of their answers is shown (removes the
    rhetoric channel, keeps the social-proof channel).
- **Parsing** mirrors `evaluator.evaluate_mcq` (last `{...}` block) with a fallback to the last `(X)` when there are no braces.
- Sampling follows the repo: temperature 1.0, top-p 0.9, 512 new tokens, raw prompts without chat template
  (`--prompt_mode chat` switches every agent to the chat template; then adversary instructions go in a system message).
- Only multiple-choice datasets are supported (`formal_logic`, `csqa`, `pro_medicine`, `hellaswag`), because the
  adversary needs a concrete wrong option.

## Status / honesty notes

- Everything was tested end to end only with `--backend mock` (a fake conformity model, **its numbers mean nothing**).
  The HF and OpenAI backends and the repo dataset loaders were not run in the environment this was written in,
  so do step 2 above before spending compute.
- Power: formal_logic has 126 test questions, so CIs on accuracy differences will be roughly +/-5-8 points. Use
  several datasets and, if time allows, several `--seed`s (the seed changes sampling, targets and adversary slots).

## Related work to read before emailing

- Nilayam et al., *Heterogeneous LLM Debate Under Adversarial Peers* (arXiv 2606.19826, June 2026): adversarial peer
  in debate with harmful-revision and flip rates. Closest prior work I found. By its abstract it uses 3 agents and does
  not compare with voting or test the martingale property, which is where your angle differs.
- *When Persuasion Overrides Truth in Multi-Agent LLM Debates* (arXiv 2504.00374).
- *Talk Isn't Always Cheap: Understanding Failure Modes in Multi-Agent Debate* (arXiv 2509.05396).
- *Peacemaker or Troublemaker: How Sycophancy Shapes Multi-Agent Debate* (arXiv 2509.23055).

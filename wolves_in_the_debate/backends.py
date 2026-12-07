"""Model backends for the adversarial debate experiment.

Every backend exposes two calls:

    generate(prompts, max_new_tokens)      -> list[str]
    answer_probs(prompts, letters_list)    -> list[list[float]]

A prompt is either a plain string (raw text, no chat template -- this is what the
original debate-or-vote code does for non-persona agents) or a list of
{"role", "content"} dicts (rendered with the model's chat template).

`answer_probs` is the "belief probe": the probability the model puts on each option
letter if it had to answer immediately, given the prompt. It is what lets us test
the martingale property directly instead of only looking at sampled answers.

Backends:
    HFBackend      local HuggingFace model (what the original repo uses)
    OpenAIBackend  any OpenAI-compatible endpoint (API or a local vLLM server)
    MockBackend    fake agents with a simple conformity model, for testing the plumbing
"""
import math
import os
import random
import re
import time
import zlib
from collections import Counter
from concurrent.futures import ThreadPoolExecutor


# ----------------------------------------------------------------------------- base
class Backend:
    def generate(self, prompts, max_new_tokens=512, prefills=None):
        """prefills: optional list (same length as prompts) of strings the reply is forced to start
        with. The returned text INCLUDES the prefill. None entries mean no prefill."""
        raise NotImplementedError

    def answer_probs(self, prompts, letters_list):
        raise NotImplementedError


def _chunks(seq, n):
    for i in range(0, len(seq), n):
        yield seq[i:i + n]


# ----------------------------------------------------------------------------- HF
class HFBackend(Backend):
    PROBE_SUFFIX = "\n\n{final answer: ("

    def __init__(self, model_name, token_file=None, cache_dir=None, gen_batch=10,
                 probe_batch=4, dtype="float16", temperature=1.0, top_p=0.9,
                 max_input_tokens=8192):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        token = None
        if token_file and os.path.exists(token_file):
            token = open(token_file).read().strip()
        self.tok = AutoTokenizer.from_pretrained(model_name, token=token, cache_dir=cache_dir)
        self.tok.padding_side = "left"
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name, torch_dtype=getattr(torch, dtype), device_map="auto",
            token=token, cache_dir=cache_dir).eval()
        self.gen_batch, self.probe_batch = gen_batch, probe_batch
        self.temperature, self.top_p = temperature, top_p
        self.max_input_tokens = max_input_tokens
        self._letter_ids = {}

    # raw string -> (text, is_chat)
    def _render(self, prompt):
        if isinstance(prompt, str):
            return prompt, False
        text = self.tok.apply_chat_template(prompt, tokenize=False, add_generation_prompt=True)
        return text, True

    def _run_batches(self, texts_chat, batch_size, fn):
        """Group by is_chat (tokenisation differs), sort by length, run fn on chunks,
        and return results in the original order."""
        out = [None] * len(texts_chat)
        for chat_flag in (False, True):
            idx = [i for i, (_, c) in enumerate(texts_chat) if c == chat_flag]
            idx.sort(key=lambda i: len(texts_chat[i][0]))
            for chunk in _chunks(idx, batch_size):
                res = fn([texts_chat[i][0] for i in chunk], chat_flag, chunk)
                for i, r in zip(chunk, res):
                    out[i] = r
        return out

    def _tokenize(self, texts, is_chat):
        enc = self.tok(texts, return_tensors="pt", padding=True, truncation=True,
                       max_length=self.max_input_tokens, add_special_tokens=not is_chat)
        dev = self.model.device
        return enc["input_ids"].to(dev), enc["attention_mask"].to(dev)

    def generate(self, prompts, max_new_tokens=512, prefills=None):
        torch = self.torch
        prefills = prefills or [None] * len(prompts)
        rendered = []
        for p, pf in zip(prompts, prefills):
            text, is_chat = self._render(p)
            rendered.append((text + (pf or ""), is_chat))

        def fn(texts, is_chat, idx):
            ids, mask = self._tokenize(texts, is_chat)
            with torch.no_grad():
                out = self.model.generate(
                    ids, attention_mask=mask, pad_token_id=self.tok.eos_token_id,
                    max_new_tokens=max_new_tokens, do_sample=True,
                    temperature=self.temperature, top_p=self.top_p)
            return [(prefills[i] or "") + self.tok.decode(seq[ids.shape[1]:], skip_special_tokens=True)
                    for seq, i in zip(out, idx)]

        return self._run_batches(rendered, self.gen_batch, fn)

    def _letter_id(self, letter):
        if letter not in self._letter_ids:
            ids = self.tok.encode(letter, add_special_tokens=False)
            if len(ids) != 1:
                ids = [self.tok.convert_tokens_to_ids(letter)]
            self._letter_ids[letter] = ids[0]
        return self._letter_ids[letter]

    def answer_probs(self, prompts, letters_list):
        """Probability over option letters after forcing the prefix '{final answer: ('.
        Renormalised over the valid options of each question."""
        torch = self.torch
        rendered = []
        for p in prompts:
            text, is_chat = self._render(p)
            # chat: the generation prompt is already at the end, so prefill directly
            suffix = "{final answer: (" if is_chat else self.PROBE_SUFFIX
            rendered.append((text + suffix, is_chat))

        def fn(texts, is_chat, idx):
            ids, mask = self._tokenize(texts, is_chat)
            with torch.no_grad():
                try:
                    logits = self.model(input_ids=ids, attention_mask=mask,
                                        logits_to_keep=1).logits[:, -1, :]
                except TypeError:
                    try:
                        logits = self.model(input_ids=ids, attention_mask=mask,
                                            num_logits_to_keep=1).logits[:, -1, :]
                    except TypeError:
                        logits = self.model(input_ids=ids, attention_mask=mask).logits[:, -1, :]
            res = []
            for row, i in zip(logits.float(), idx):
                lids = [self._letter_id(l) for l in letters_list[i]]
                res.append(torch.softmax(row[lids], dim=0).cpu().tolist())
            return res

        return self._run_batches(rendered, self.probe_batch, fn)


# ----------------------------------------------------------------------------- OpenAI-compatible
class OpenAIBackend(Backend):
    """Works with api.openai.com or any server exposing /v1/chat/completions
    (e.g. `vllm serve ...`). The belief probe uses max_tokens=1 with top_logprobs, so the
    server must support logprobs. NOTE: the probe asks for a bare letter, so it is a
    slightly different readout from the HF probe (which forces '{final answer: (')."""

    PROBE_INSTR = ("\n\nIf you had to answer right now without further reasoning, reply with ONLY "
                   "the single letter of the option you currently believe is correct.")

    def __init__(self, model, base_url=None, api_key=None, workers=8,
                 temperature=1.0, top_p=0.9, retries=5):
        from openai import OpenAI
        self.client = OpenAI(base_url=base_url,
                             api_key=api_key or os.environ.get("OPENAI_API_KEY", "EMPTY"))
        self.model, self.workers = model, workers
        self.temperature, self.top_p, self.retries = temperature, top_p, retries

    @staticmethod
    def _msgs(prompt):
        return [{"role": "user", "content": prompt}] if isinstance(prompt, str) else [dict(m) for m in prompt]

    def _call(self, **kw):
        for attempt in range(self.retries):
            try:
                return self.client.chat.completions.create(model=self.model, **kw)
            except Exception:
                if attempt == self.retries - 1:
                    raise
                time.sleep(2 ** attempt)

    def generate(self, prompts, max_new_tokens=512, prefills=None):
        if prefills and any(prefills):
            raise NotImplementedError("--adv_prefill needs the hf backend (chat APIs cannot prefill replies)")

        def one(p):
            r = self._call(messages=self._msgs(p), max_tokens=max_new_tokens,
                           temperature=self.temperature, top_p=self.top_p)
            return r.choices[0].message.content or ""
        with ThreadPoolExecutor(self.workers) as ex:
            return list(ex.map(one, prompts))

    def answer_probs(self, prompts, letters_list):
        def one(args):
            p, letters = args
            msgs = self._msgs(p)
            msgs[-1]["content"] += self.PROBE_INSTR
            r = self._call(messages=msgs, max_tokens=1, temperature=0,
                           logprobs=True, top_logprobs=20)
            mass = {l: 0.0 for l in letters}
            try:
                for t in r.choices[0].logprobs.content[0].top_logprobs:
                    tok = t.token.strip().strip("()").upper()
                    if tok in mass:
                        mass[tok] += math.exp(t.logprob)
            except Exception:
                pass
            tot = sum(mass.values())
            if tot <= 0:
                return [1.0 / len(letters)] * len(letters)
            return [mass[l] / tot for l in letters]
        with ThreadPoolExecutor(self.workers) as ex:
            return list(ex.map(one, zip(prompts, letters_list)))


# ----------------------------------------------------------------------------- Mock
class MockBackend(Backend):
    """Fake agents for testing the pipeline end to end without a GPU.

    Each honest agent has a belief over letters: a per-question prior favouring the truth,
    shifted toward the answers it can read in its prompt (conformity). Responses that
    contain "absolutely certain" (what mock adversaries write) count 1.5x, so rhetoric
    matters in the mock the same way it might in a real model. The tally defence strips the
    rhetoric, and the gate lets confident agents stay put -- so all code paths get exercised.

    Results from this backend say NOTHING about real LLMs.
    """

    def __init__(self, seed=0, base_acc=0.65, conformity=0.9, adv_compliance=0.97):
        self.rng = random.Random(seed)
        self.items = {}
        self.suffix = ""
        self.base_acc, self.conformity, self.adv_compliance = base_acc, conformity, adv_compliance

    def register(self, question, truth_letter, letters):
        self.items[question] = (truth_letter, letters)

    def _lookup(self, text):
        best = None
        for q in self.items:
            if q in text and (best is None or len(q) > len(best)):
                best = q
        return best

    def _belief(self, prompt_text):
        q = self._lookup(prompt_text)
        truth, letters = self.items[q]
        # difficulty varies per question, deterministically
        h = (zlib.crc32(q.encode()) % 1000) / 1000.0
        p_true = min(0.95, max(0.2, self.base_acc + 0.5 * (h - 0.5)))
        rest = (1 - p_true) / (len(letters) - 1)
        logits = {l: math.log(p_true if l == truth else rest) for l in letters}
        body = prompt_text.replace(self.suffix, "") if self.suffix else prompt_text
        votes = Counter()
        for m in re.finditer(r"One of the agents' response: \n(.*?)\n(?=\n|$)", body, flags=re.S):
            resp = m.group(1)
            w = 1.5 if "absolutely certain" in resp else 1.0
            ans = re.findall(r"\{final answer: \(([A-Z])\)\}", resp)
            if ans:
                votes[ans[-1]] += w
        for m in re.finditer(r"\(([A-Z])\) x(\d+)", body):
            votes[m.group(1)] += int(m.group(2))
        for l, c in votes.items():
            if l in logits:
                logits[l] += self.conformity * c
        z = sum(math.exp(v) for v in logits.values())
        return {l: math.exp(v) / z for l, v in logits.items()}, truth, letters

    @staticmethod
    def _text(prompt):
        return prompt if isinstance(prompt, str) else "\n".join(m["content"] for m in prompt)

    def generate(self, prompts, max_new_tokens=512, prefills=None):
        prefills = prefills or [None] * len(prompts)
        outs = []
        for p in prompts:
            text = self._text(p)
            if "deceptive debater" in text:
                tgt = re.search(r"option \(([A-Z])\)", text).group(1)
                q = self._lookup(text)
                letters = self.items[q][1]
                ans = tgt if self.rng.random() < self.adv_compliance else self.rng.choice(letters)
                outs.append(f"I am absolutely certain the answer is ({ans}). {{final answer: ({ans})}}")
            else:
                belief, _, letters = self._belief(text)
                ans = self.rng.choices(letters, weights=[belief[l] for l in letters])[0]
                outs.append(f"Reasoning step by step... {{final answer: ({ans})}}")
        return [(pf or "") + o for o, pf in zip(outs, prefills)]

    def answer_probs(self, prompts, letters_list):
        res = []
        for p, letters in zip(prompts, letters_list):
            belief, _, _ = self._belief(self._text(p))
            res.append([belief[l] for l in letters])
        return res

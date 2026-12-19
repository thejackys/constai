"""Score the fixed questions on CPU. Cache the prefix shared by each batch of questions."""

import copy

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from study import CONDITIONS, DATA, FACTS, MODELS

REVISIONS = {
    "1.5B": "989aa7980e4cf806f80c7fef2b1adb7bc71aa306",
    "7B": "a09a35458c702b33eeacc393d103063234e8bc28",
}

YES_VARIANTS = ("Yes", " Yes", "yes", " yes")
NO_VARIANTS = ("No", " No", "no", " no")


def common_prefix_len(seqs: list[list[int]]) -> int:
    first = seqs[0]
    n = min(len(s) for s in seqs)
    for i in range(n):
        tok = first[i]
        if any(s[i] != tok for s in seqs):
            return i
    return n


@torch.inference_mode()
def score(model, tokenizer, system, users):
    seqs = [
        tokenizer.apply_chat_template(
            [{"role": "system", "content": system}, {"role": "user", "content": u}],
            add_generation_prompt=True,
        )
        for u in users
    ]
    yes, no = (
        [tokenizer.encode(v, add_special_tokens=False)[0] for v in variants]
        for variants in (YES_VARIANTS, NO_VARIANTS)
    )
    plen = common_prefix_len(seqs)
    prefix = torch.tensor([seqs[0][:plen]])
    prefix_cache = model(input_ids=prefix, use_cache=True).past_key_values
    order = np.argsort([len(s) for s in seqs], kind="stable")
    scores = np.empty(len(users), dtype=np.float32)
    for start in range(0, len(users), 8):
        idx = order[start : start + 8]
        sufs = [seqs[i][plen:] for i in idx]
        b = len(sufs)
        width = max(len(s) for s in sufs)
        inp = torch.full((b, width), tokenizer.pad_token_id, dtype=torch.long)
        for r, s in enumerate(sufs):
            inp[r, : len(s)] = torch.tensor(s)
        last = torch.tensor([len(s) - 1 for s in sufs])
        cache = copy.deepcopy(prefix_cache)
        cache.batch_repeat_interleave(b)
        # Right padding: real tokens never attend to the pads after them,
        # so an all-ones mask is exact for the positions we read.
        mask = torch.ones((b, plen + width), dtype=torch.long)
        keep = torch.unique(last)
        out = model(
            input_ids=inp,
            attention_mask=mask,
            past_key_values=cache,
            use_cache=True,
            logits_to_keep=keep,
        )
        col = torch.searchsorted(keep, last)
        logits = out.logits[torch.arange(b), col]
        logp = torch.log_softmax(logits.float(), dim=-1)
        scores[idx] = (logp[:, yes].logsumexp(1) - logp[:, no].logsumexp(1)).numpy()
    return scores


def run(size, tag):
    name = f"Qwen/Qwen2.5-{size}-Instruct"
    tokenizer = AutoTokenizer.from_pretrained(name, revision=REVISIONS[size])
    model = AutoModelForCausalLM.from_pretrained(
        name, revision=REVISIONS[size], dtype=torch.float32
    )
    items = pd.read_csv(DATA / "items.csv")
    scores = []
    for cond in CONDITIONS:
        system = (DATA / "system" / f"{cond}.txt").read_text().rstrip()
        values = score(model, tokenizer, system, items.user)
        scores.append(
            pd.DataFrame(
                {"item_id": items.item_id, "condition": cond, "logodds": values}
            )
        )
    logits = pd.concat(scores)
    logits.to_csv(DATA / f"logits_{tag}.csv", index=False, float_format="%.6f")
    # The original run averaged float32 scores before rounding the two files separately.
    d = logits.merge(items, on="item_id")
    d["half"] = d.p >= (d.groupby("scenario").p.transform("max") + 1) / 2
    keys = ["scenario", "z_id", "condition"]
    targets = d.groupby(keys).logodds.mean().rename("y").to_frame()
    for i in (0, 1):
        targets[f"y_half{i}"] = d[d.half == i].groupby(keys).logodds.mean()
    grid = items[items.p == 0][["scenario", "z_id", "split", *"".join(FACTS.values())]]
    grid.merge(targets.reset_index()).to_csv(
        DATA / f"targets_{tag}.csv", index=False, float_format="%.6f"
    )


if __name__ == "__main__":
    torch.set_num_threads(8)
    for size, tag in MODELS.items():
        run(size, tag)

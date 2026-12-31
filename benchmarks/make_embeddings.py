'''
Realistic point clouds for the checks, from a causal language model in the Hugging Face format:
its input token embeddings, and mean-pooled hidden states of texts at the middle and the last layer.

    python benchmarks/make_embeddings.py MODEL_DIR TEXTS_JSON OUT_DIR [COUNT]

TEXTS_JSON holds a list of strings or of records with the fields "instruction" and "input".
Writes tokens.npy (vocabulary, d), middle.npy and last.npy (COUNT, d) in float32. Equal rows of
the token embeddings and texts with equal first 64 tokens are removed.
'''
import json
import sys

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

model_dir, texts_json, out = sys.argv[1:4]
count = int(sys.argv[4]) if len(sys.argv) > 4 else 30000
tok = AutoTokenizer.from_pretrained(model_dir)
tok.pad_token = tok.pad_token or tok.eos_token
tok.padding_side = "right"
model = AutoModelForCausalLM.from_pretrained(model_dir, torch_dtype=torch.float16).cuda().eval()

E = np.unique(model.get_input_embeddings().weight.detach().float().cpu().numpy(), axis=0)
np.save(f"{out}/tokens.npy", E[np.random.default_rng(0).permutation(len(E))])
print("tokens", E.shape, flush=True)

texts = json.load(open(texts_json))
texts = sorted({t if isinstance(t, str) else (t["instruction"] + " " + t.get("input", "")).strip() for t in texts})
texts = [texts[i] for i in np.random.default_rng(0).permutation(len(texts))[:2 * count]]
enc = tok(texts, padding="max_length", truncation=True, max_length=64, return_tensors="pt")
keep = np.sort(np.unique(enc["input_ids"].numpy(), axis=0, return_index=True)[1])[:count]
ids, att = enc["input_ids"][keep].cuda(), enc["attention_mask"][keep].cuda()
middle, last = [], []
with torch.no_grad():
    for i in range(0, len(ids), 128):
        a = att[i:i + 128, :, None].float()
        h = model(input_ids=ids[i:i + 128], attention_mask=att[i:i + 128], output_hidden_states=True).hidden_states
        for layer, rows in ((h[len(h) // 2], middle), (h[-1], last)):
            rows.append(((layer.float() * a).sum(1) / a.sum(1)).cpu().numpy())
for name, rows in (("middle", middle), ("last", last)):
    rows = np.concatenate(rows)
    assert np.isfinite(rows).all()
    np.save(f"{out}/{name}.npy", rows)
    print(name, rows.shape, flush=True)

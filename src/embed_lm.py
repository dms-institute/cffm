"""Word vectors from a small LM's hidden states (the 'existing geometric world model' swapped in for GloVe)."""
import sys, os, numpy as np, torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from common import *
MODEL = os.environ.get('MODEL', 'Qwen/Qwen2.5-0.5B'); LAYER = int(os.environ.get('LAYER', '12')); NAME = os.environ.get('NAME', 'lm')
torch.set_num_threads(6)
vocab = hierarchy_vocab() if len(sys.argv) < 2 else [l.strip() for l in open(sys.argv[1])]
tok = AutoTokenizer.from_pretrained(MODEL); model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.float32).eval()
pre, post = 'This is about the', '.'
npre = len(tok(pre)['input_ids'])
out = []
with torch.no_grad():
    for i in range(0, len(vocab), 128):
        batch = vocab[i:i+128]; texts = [f'{pre} {w}{post}' for w in batch]
        enc = tok(texts, return_tensors='pt', padding=True)
        hs = model(**enc, output_hidden_states=True).hidden_states[LAYER]
        for j, w in enumerate(batch):
            nw = len(tok(f' {w}')['input_ids']); mask = enc['attention_mask'][j].bool()
            h = hs[j][mask]; out.append(h[npre:npre + nw].mean(0).numpy())      # mean over the word's own tokens
        if i % 2560 == 0: print(i, len(vocab), flush=True)
np.savez(f'{ROOT}/data/{NAME}.npz', w=np.array(vocab), E=np.stack(out).astype(np.float32))
print('saved', len(out), 'dim', out[0].shape)

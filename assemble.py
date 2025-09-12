#!/usr/bin/env python
# coding: utf-8
# evopkg/main.py
# assemble.py


import torch
import glob
import os

files = sorted(glob.glob('checkpoints/chunk_*.pt'))
thetas, xs = [], []
for fn in files:
    d = torch.load(fn)
    thetas.append(d['theta'])
    xs.append(d['x'])
θf = torch.cat(thetas)
xf = torch.cat(xs)
torch.save({'theta': θf, 'x': xf}, 'full_dataset_2M.pt')
print("Saved full_dataset_2M.pt with", θf.shape[0], "samples")

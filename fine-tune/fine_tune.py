import os

import numpy as np
import torch
import torch.nn as nn
from torch.nn import functional as F
import tiktoken

from transformers import GPT2LMHeadModel, get_linear_schedule_with_warmup

batch_size = 2
block_size = 256
max_iters = 2000
eval_interval = 200
eval_iters = 30
# Much smaller than the original pretraining learning rate
learning_rate = 5e-5

device = "cuda" if torch.cuda.is_available() else "cpu"

print(device)

torch.manual_seed(1337)

# enc = tiktoken.get_encoding("gpt2")
# vocab_size = enc.n_vocab



train_ids = torch.tensor(np.load("data/train_ids.npy"), dtype=torch.long)
train_mask = torch.tensor(np.load("data/train_mask.npy"), dtype=torch.long)
val_ids = torch.tensor(np.load("data/val_ids.npy"), dtype=torch.long)
val_mask = torch.tensor(np.load("data/val_mask.npy"), dtype=torch.long)

def get_batch(split):
    ids, mask = (train_ids, train_mask) if split == "train" else (val_ids, val_mask)
    ix = torch.randint(ids.shape[0], (batch_size,))

    x = ids[ix, :block_size]
    y = ids[ix, :block_size].clone()      # same slice as x, NOT shifted
    y_mask = mask[ix, :block_size]        # mask aligned with x/y, not with targets

    y = y.masked_fill(y_mask == 0, -100)

    x, y = x.to(device), y.to(device)
    return x, y

@torch.no_grad()
def estimate_loss():
    out = {}
    model.eval()
    for split in ['train', 'val']:
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            X, Y = get_batch(split)
            outputs = model(input_ids=X, labels=Y)
            losses[k] = outputs.loss.item()
        out[split] = losses.mean()
    model.train()
    return out

# load model
model = GPT2LMHeadModel.from_pretrained("gpt2")
model.to(device)
model.train()

optimizer = torch.optim.AdamW( model.parameters(), lr=learning_rate )
scaler = torch.cuda.amp.GradScaler()
checkpoint_path = "fine_tune_checkpoint.pt"
best_val_loss = float("inf")

for iter in range(max_iters):

    # sample a batch of data
    xb, yb = get_batch('train')

    # evaluate the loss
    with torch.autocast(device_type="cuda", dtype=torch.float16):
        outputs = model(input_ids=xb, labels=yb)
        loss = outputs.loss
    optimizer.zero_grad(set_to_none=True)
    scaler.scale(loss).backward()
    scaler.step(optimizer)
    scaler.update()

    if iter % 20 == 0:
        print(f"iter {iter} loss {loss.item():.4f}", flush=True)

    # every once in a while evaluate the loss on train and val sets
    if iter % eval_interval == 0 or iter == max_iters - 1:
        print(f"[running eval at step {iter}...]")
        losses = estimate_loss()
        print(f"step {iter}: train loss {losses['train']:.4f}, val loss {losses['val']:.4f}")

        # save checkpoint
        torch.save({
            'iter': iter,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'train_loss': losses['train'],
            'val_loss': losses['val'],
        }, checkpoint_path)

        if losses["val"] < best_val_loss:
            best_val_loss = losses["val"]
            torch.save({
                "iter": iter,
                "model_state_dict": model.state_dict(),
                "val_loss": losses["val"],
            }, "assistant_fine_tuned_best.pt")

# save final model
torch.save({
    'iter': iter,
    'model_state_dict': model.state_dict(),
    'optimizer_state_dict': optimizer.state_dict(),
    'train_loss': losses['train'],
    'val_loss': losses['val'],
}, 'assistant_fine_tuned_final.pt')

# import os
#
# import torch
# import torch.nn as nn
# from torch.nn import functional as F
# import tiktoken
#
# from pretrain.gpt import GPTLanguageModel
#
# batch_size = 8
# block_size = 512
# max_iters = 2000
# eval_interval = 200
# eval_iters = 100
# # Much smaller than the original pretraining learning rate
# learning_rate = 1e-5
#
# device = "cuda" if torch.cuda.is_available() else "cpu"
#
# torch.manual_seed(1337)
#
# enc = tiktoken.get_encoding("gpt2")
# vocab_size = enc.n_vocab
#
# with open("data/train.txt", "r", encoding="utf-8") as f:
#     train_text = f.read()
#
# with open("data/val.txt", "r", encoding="utf-8") as f:
#     val_text = f.read()
#
# train_data = torch.tensor(enc.encode(train_text), dtype=torch.long )
# val_data = torch.tensor(enc.encode(val_text), dtype=torch.long )
#
# checkpoint_path = 'fine_tune_checkpoint.pt'
#
# def get_batch(split):
#     # generate a small batch of data of inputs x and targets y
#     data = train_data if split == 'train' else val_data
#     ix = torch.randint(len(data) - block_size, (batch_size,))
#     x = torch.stack([data[i:i+block_size] for i in ix])
#     y = torch.stack([data[i+1:i+block_size+1] for i in ix])
#     x, y = x.to(device), y.to(device)
#     return x, y
#
# @torch.no_grad()
# def estimate_loss():
#     out = {}
#     model.eval()
#     for split in ['train', 'val']:
#         losses = torch.zeros(eval_iters)
#         for k in range(eval_iters):
#             X, Y = get_batch(split)
#             logits, loss = model(X, Y)
#             losses[k] = loss.item()
#         out[split] = losses.mean()
#     model.train()
#     return out
#
# # --- load model ---
# model = GPTLanguageModel()
# checkpoint = torch.load('../pretrain/tinystories_final.pt', map_location=device)
# model.load_state_dict(checkpoint['model_state_dict'])
# model.to(device)
# model.train()
#
# optimizer = torch.optim.AdamW( model.parameters(), lr=learning_rate )
#
# for iter in range(max_iters):
#
#     # every once in a while evaluate the loss on train and val sets
#     if iter % eval_interval == 0 or iter == max_iters - 1:
#         losses = estimate_loss()
#         print(f"step {iter}: train loss {losses['train']:.4f}, val loss {losses['val']:.4f}")
#
#         # save checkpoint
#         torch.save({
#             'iter': iter,
#             'model_state_dict': model.state_dict(),
#             'optimizer_state_dict': optimizer.state_dict(),
#             'train_loss': losses['train'],
#             'val_loss': losses['val'],
#         }, checkpoint_path)
#
#     # sample a batch of data
#     xb, yb = get_batch('train')
#
#     # evaluate the loss
#     logits, loss = model(xb, yb)
#     optimizer.zero_grad(set_to_none=True)
#     loss.backward()
#     optimizer.step()
#
# # save final model
# torch.save({
#     'iter': iter,
#     'model_state_dict': model.state_dict(),
#     'optimizer_state_dict': optimizer.state_dict(),
#     'train_loss': losses['train'],
#     'val_loss': losses['val'],
# }, 'assistant_fine_tuned.pt')
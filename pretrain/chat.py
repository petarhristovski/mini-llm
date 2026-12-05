import torch
import torch.nn as nn
from torch.nn import functional as F
import tiktoken

from pretrain.gpt import GPTLanguageModel

# --- must match training config exactly ---
block_size = 512
n_embd = 384
n_head = 6
n_layer = 6
dropout = 0.0
device = 'cuda' if torch.cuda.is_available() else 'cpu'

enc = tiktoken.get_encoding("gpt2")
vocab_size = enc.n_vocab

# load model
model = GPTLanguageModel()
checkpoint = torch.load('tinystories_final.pt', map_location=device)
model.load_state_dict(checkpoint['model_state_dict'])
model.to(device)
model.eval()

print("Type a prompt and press Enter. Type 'quit' to exit.\n")

# --- chat loop ---
while True:
    prompt = input("User: ").strip()
    if prompt.lower() in ('quit', 'exit'):
        break
    if not prompt:
        continue

    prompt = "User: " + prompt + "\nAssistant: "

    context = torch.tensor([enc.encode(prompt)], dtype=torch.long, device=device)
    with torch.no_grad():
        output = model.generate(context, max_new_tokens=200)[0].tolist()

    generated_text = enc.decode(output)
    print(f"Model: {generated_text}\n")
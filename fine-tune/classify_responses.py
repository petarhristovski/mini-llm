import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'response-classifier')))

from classifier_service import predict_pair

import torch
import torch.nn as nn
from torch.nn import functional as F
import tiktoken


from transformers import GPT2LMHeadModel, GPT2TokenizerFast

device = 'cuda' if torch.cuda.is_available() else 'cpu'

# enc = tiktoken.get_encoding("gpt2")
# vocab_size = enc.n_vocab

tokenizer = GPT2TokenizerFast.from_pretrained("gpt2")
model = GPT2LMHeadModel.from_pretrained("gpt2")
checkpoint = torch.load("assistant_fine_tuned_best.pt", map_location=device)
model.load_state_dict(checkpoint["model_state_dict"])
model.to(device)
model.eval()

print("Type a prompt and press Enter. Type 'quit' to exit.\n")

while True:
    prompt = input("User: ").strip()
    if prompt.lower() in ('quit', 'exit'):
        break
    if not prompt:
        continue

    prompt = "User: " + prompt + "\nAssistant: "

    input_ids = tokenizer.encode(prompt, return_tensors="pt").to(device)

    output1 = model.generate(
        input_ids,
        max_new_tokens=100,
        do_sample=True,
        top_k=50,
        top_p=0.9,
        temperature=0.8,
        pad_token_id=tokenizer.eos_token_id,
        eos_token_id=tokenizer.eos_token_id,
    )

    response1 = tokenizer.decode(output1[0], skip_special_tokens=True)

    output2 = model.generate(
        input_ids,
        max_new_tokens=100,
        do_sample=True,
        top_k=50,
        top_p=0.9,
        temperature=0.8,
        pad_token_id=tokenizer.eos_token_id,
        eos_token_id=tokenizer.eos_token_id,
    )

    response2 = tokenizer.decode(output2[0], skip_special_tokens=True)

    predict_pair(prompt=prompt, response_a=response1, response_b=response2)
import json
import random
import tiktoken
import numpy as np

from transformers import GPT2TokenizerFast

INPUT_FILE = "data/chatalpaca-10k.json"
VAL_RATIO = 0.1
BLOCK_SIZE = 512

random.seed(1337)

# enc = tiktoken.get_encoding("gpt2")

tokenizer = GPT2TokenizerFast.from_pretrained("gpt2")
EOT = tokenizer.eos_token_id  # 50256

conversations = []
with open(INPUT_FILE, "r", encoding="utf-8") as f:
    for line in f:
        line = line.strip()
        if not line:
            continue
        conversations.append(json.loads(line))

print("Total conversations:", len(conversations))
random.shuffle(conversations)

val_size = int(len(conversations) * VAL_RATIO)
val_conversations = conversations[:val_size]
train_conversations = conversations[val_size:]

def encode_conversation(conversation):
    ids, mask = [], []
    for message in conversation["conversations"]:
        if message["from"] == "human":
            header = "User:\n"
            body = message["value"].strip() + "\n\n"
            header_ids = tokenizer.encode(header)
            body_ids = tokenizer.encode(body)
            ids += header_ids + body_ids
            mask += [0] * (len(header_ids) + len(body_ids))
        elif message["from"] == "gpt":
            header = "Assistant:\n"
            body = message["value"].strip() + "\n\n"
            header_ids = tokenizer.encode(header)
            body_ids = tokenizer.encode(body)
            ids += header_ids + body_ids + [EOT]
            mask += [0] * len(header_ids) + [1] * len(body_ids) + [1]
    return ids, mask

def process_split(conversations, split_name):
    all_ids = []
    all_masks = []
    for c in conversations:
        ids, mask = encode_conversation(c)
        if len(ids) < 2:
            continue  # skip degenerate/empty conversations

        # truncate to BLOCK_SIZE+1 (need one extra token for the y shift)
        ids = ids[: BLOCK_SIZE + 1]
        mask = mask[: BLOCK_SIZE + 1]

        # pad to BLOCK_SIZE+1 with EOT id / mask=0
        pad_len = (BLOCK_SIZE + 1) - len(ids)
        ids = ids + [EOT] * pad_len
        mask = mask + [0] * pad_len

        all_ids.append(ids)
        all_masks.append(mask)

    ids_arr = np.array(all_ids, dtype=np.int64)
    mask_arr = np.array(all_masks, dtype=np.int64)

    np.save(f"data/{split_name}_ids.npy", ids_arr)
    np.save(f"data/{split_name}_mask.npy", mask_arr)

    print(f"{split_name}: {ids_arr.shape[0]} conversations, shape {ids_arr.shape}")

process_split(train_conversations, "train")
process_split(val_conversations, "val")


# import json
# import random
#
# INPUT_FILE = "data/chatalpaca-10k.json"
#
# TRAIN_FILE = "data/train.txt"
# VAL_FILE = "data/val.txt"
#
# VAL_RATIO = 0.1
#
# random.seed(1337)
#
# conversations = []
#
# with open(INPUT_FILE, "r", encoding="utf-8") as f:
#     for line in f:
#         line = line.strip()
#
#         if not line:
#             continue
#
#         conversations.append(json.loads(line))
#
#
# print("Total conversations:", len(conversations))
#
# random.shuffle(conversations)
#
# val_size = int(len(conversations) * VAL_RATIO)
#
# val_conversations = conversations[:val_size]
# train_conversations = conversations[val_size:]
#
# def conversation_to_text(conversation):
#
#     text = ""
#
#     for message in conversation["conversations"]:
#
#         if message["from"] == "human":
#             text += "User:\n"
#             text += message["value"].strip()
#             text += "\n\n"
#
#         elif message["from"] == "gpt":
#             text += "Assistant:\n"
#             text += message["value"].strip()
#             text += "\n\n"
#
#     return text
#
#
# # --------------------------------------------------
# # Convert datasets
# # --------------------------------------------------
#
# train_text = "\n".join(
#     conversation_to_text(c)
#     for c in train_conversations
# )
#
# val_text = "\n".join(
#     conversation_to_text(c)
#     for c in val_conversations
# )
#
# with open(TRAIN_FILE, "w", encoding="utf-8") as f:
#     f.write(train_text)
#
# with open(VAL_FILE, "w", encoding="utf-8") as f:
#     f.write(val_text)
#
# print("Training conversations:", len(train_conversations))
# print("Validation conversations:", len(val_conversations))
#
# print("Training characters:", len(train_text))
# print("Validation characters:", len(val_text))
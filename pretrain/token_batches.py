import numpy as np
import tiktoken

enc = tiktoken.get_encoding("gpt2")

CHUNK_SIZE = 100 * 1024 * 1024  # 100 MB

with open("data/TinyStoriesV2-GPT4-train.txt", "r", encoding="utf-8") as f, \
     open("train.bin", "wb") as out:

    while True:
        text = f.read(CHUNK_SIZE)
        if not text:
            break

        tokens = np.array(enc.encode_ordinary(text), dtype=np.uint16)
        tokens.tofile(out)

print("Done!")
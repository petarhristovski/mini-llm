import os

import numpy as np
import pandas as pd
import sentencepiece as spm
import tensorflow as tf
import keras
import keras_hub
from huggingface_hub import snapshot_download


class CFG:
    seed = 42  # Random seed
    preset = "hf://keras/deberta_v3_extra_small_en"
    sequence_length = 512  # Input sequence length
    epochs = 3  # Training epochs
    batch_size = 16  # Batch size
    scheduler = 'cosine'  # Learning rate scheduler
    label2name = {0: 'winner_model_a', 1: 'winner_model_b', 2: 'winner_tie'}
    name2label = {v: k for k, v in label2name.items()}
    class_labels = list(label2name.keys())
    class_names = list(label2name.values())

    # DeBERTaV3 / SentencePiece special-token IDs (fixed convention used by
    # every keras_hub DeBERTaV3 preset: pad=0, cls/bos=1, sep/eos=2, unk=3).
    pad_id = 0
    cls_id = 1
    sep_id = 2


# ---------------------------------------------------------------------------
# Download the preset locally (sidesteps the Windows path-separator bug in
# keras_hub's hf:// loader) and load the raw SentencePiece model directly,
# bypassing tensorflow-text entirely (no native Windows wheels for it).
# ---------------------------------------------------------------------------
local_preset_path = snapshot_download(repo_id="keras/deberta_v3_extra_small_en")

sp = spm.SentencePieceProcessor()
sp.load(os.path.join(local_preset_path, "assets", "tokenizer", "vocabulary.spm"))


# def encode_pair(prompt, response, seq_len=CFG.sequence_length):
#     """Tokenize a single (prompt, response) pair into fixed-length
#     token_ids / padding_mask arrays, replicating what
#     DebertaV3Preprocessor would have produced."""
#     text = f"Prompt: {prompt}\n\nResponse: {response}"
#     ids = sp.encode(text, out_type=int)
#     ids = ids[: seq_len - 2]  # leave room for CLS/SEP
#     ids = [CFG.cls_id] + ids + [CFG.sep_id]
#
#     padding_mask = [1] * len(ids)
#     pad_len = seq_len - len(ids)
#     if pad_len > 0:
#         ids = ids + [CFG.pad_id] * pad_len
#         padding_mask = padding_mask + [0] * pad_len
#
#     return np.array(ids, dtype=np.int32), np.array(padding_mask, dtype=np.int32)


def encode_options(options, seq_len=CFG.sequence_length):
    """options: list of 2 raw strings (already "Prompt: ...\n\nResponse: ...").
    Returns token_ids, padding_mask each shaped (2, seq_len)."""
    token_ids = np.zeros((2, seq_len), dtype=np.int32)
    padding_mask = np.zeros((2, seq_len), dtype=np.int32)
    for i, text in enumerate(options):
        ids = sp.encode(text, out_type=int)[: seq_len - 2]
        ids = [CFG.cls_id] + ids + [CFG.sep_id]
        token_ids[i, : len(ids)] = ids
        padding_mask[i, : len(ids)] = 1
    return token_ids, padding_mask


# ---------------------------------------------------------------------------
# Load test data
# ---------------------------------------------------------------------------
test_df = pd.read_csv('data/test.csv')

# Take the first prompt and response
test_df["prompt"] = test_df.prompt.map(lambda x: eval(x)[0])
test_df["response_a"] = test_df.response_a.map(lambda x: eval(x.replace("null", "''"))[0])
test_df["response_b"] = test_df.response_b.map(lambda x: eval(x.replace("null", "''"))[0])


def make_pairs(row):
    row["encode_fail"] = False
    try:
        prompt = row.prompt.encode("utf-8").decode("utf-8")
    except Exception:
        prompt = ""
        row["encode_fail"] = True

    try:
        response_a = row.response_a.encode("utf-8").decode("utf-8")
    except Exception:
        response_a = ""
        row["encode_fail"] = True

    try:
        response_b = row.response_b.encode("utf-8").decode("utf-8")
    except Exception:
        response_b = ""
        row["encode_fail"] = True

    row['options'] = [
        f"Prompt: {prompt}\n\nResponse: {response_a}",  # Response from Model A
        f"Prompt: {prompt}\n\nResponse: {response_b}",  # Response from Model B
    ]
    return row


test_df = test_df.apply(make_pairs, axis=1)


def build_dataset(options_series, batch_size=32):
    """Builds a tf.data.Dataset of {token_ids, padding_mask} batches,
    tokenized up-front in numpy (no tf.data .map / tensorflow-text needed)."""
    n = len(options_series)
    token_ids = np.zeros((n, 2, CFG.sequence_length), dtype=np.int32)
    padding_mask = np.zeros((n, 2, CFG.sequence_length), dtype=np.int32)

    for i, options in enumerate(options_series):
        ids, mask = encode_options(options)
        token_ids[i] = ids
        padding_mask[i] = mask

    ds = tf.data.Dataset.from_tensor_slices(
        {"token_ids": token_ids, "padding_mask": padding_mask}
    )
    ds = ds.batch(batch_size, drop_remainder=False)
    ds = ds.prefetch(tf.data.AUTOTUNE)
    return ds


# ---------------------------------------------------------------------------
# Build model (unchanged, still uses keras_hub for the backbone only —
# the backbone itself has no tensorflow-text dependency)
# ---------------------------------------------------------------------------
inputs = {
    "token_ids": keras.Input(shape=(2, None), dtype=tf.int32, name="token_ids"),
    "padding_mask": keras.Input(shape=(2, None), dtype=tf.int32, name="padding_mask"),
}

backbone = keras_hub.models.DebertaV3Backbone.from_preset(local_preset_path)

response_a = {k: v[:, 0, :] for k, v in inputs.items()}
embed_a = backbone(response_a)

response_b = {k: v[:, 1, :] for k, v in inputs.items()}
embed_b = backbone(response_b)

embeds = keras.layers.Concatenate(axis=-1)([embed_a, embed_b])
embeds = keras.layers.GlobalAveragePooling1D()(embeds)
outputs = keras.layers.Dense(3, activation="softmax", name="classifier")(embeds)

model = keras.Model(inputs, outputs)

model.load_weights('best_model.weights.h5')

test_ds = build_dataset(
    test_df.options.tolist(),
    batch_size=min(len(test_df), CFG.batch_size),
)

# preds = model.predict(test_ds)                 # shape: (n_samples, 3)
# pred_labels = np.argmax(preds, axis=1)          # 0 = model A, 1 = model B, 2 = tie
# test_df["prediction"] = [CFG.label2name[p] for p in pred_labels]
# test_df["confidence"] = preds.max(axis=1)
#
# # Look at a sample of rows
# sample = test_df.head(5)  # or test_df.head(5) for the first N
#
# def get_true_label(row):
#     if row.get("winner_model_a") == 1:
#         return "winner_model_a"
#     elif row.get("winner_model_b") == 1:
#         return "winner_model_b"
#     elif row.get("winner_tie") == 1:
#         return "winner_tie"
#     return None
#
# test_df["true_label"] = test_df.apply(get_true_label, axis=1)
#
# for _, row in sample.iterrows():
#     print("=" * 80)
#     print(f"PROMPT:\n{row.prompt}\n")
#     print(f"RESPONSE A:\n{row.response_a}\n")
#     print(f"RESPONSE B:\n{row.response_b}\n")
#     print(f"MODEL PICKED: {row.prediction}  (confidence: {row.confidence:.3f})")
#     print(f"ACTUAL LABEL: {row.true_label}")

def predict_pair(prompt, response_a, response_b):
    options = [
        f"Prompt: {prompt}\n\nResponse: {response_a}",
        f"Prompt: {prompt}\n\nResponse: {response_b}",
    ]
    token_ids, padding_mask = encode_options(options)

    # add a batch dimension of 1
    inputs = {
        "token_ids": np.expand_dims(token_ids, axis=0),
        "padding_mask": np.expand_dims(padding_mask, axis=0),
    }

    pred = model.predict(inputs, verbose=0)[0]  # shape: (3,)

    if pred[2] > 0.5:
        label = 'tie'
    else:
        label = CFG.label2name[np.argmax(pred[:2])]

    confidence = pred.max()

    print(f"PROMPT:\n{prompt}\n")
    print(f"RESPONSE A:\n{response_a}\n")
    print(f"RESPONSE B:\n{response_b}\n")
    print(f"MODEL PICKED: {label}  (confidence: {confidence:.3f})")
    print(f"Full probabilities: winner_a={pred[0]:.3f}  winner_b={pred[1]:.3f}  tie={pred[2]:.3f}")

    return label, pred

# predict_pair(prompt="How are you?", response_a="I'm miserable.", response_b="I'm ready to help.")
#
# predict_pair(prompt="What's 2+2?", response_a="5", response_b="4")
#
# predict_pair(prompt="Tell me a joke.", response_a="I don't want to do that.", response_b="Knock, knock. Who's there? Abbott. Abbott who? Abbott time you let me in!")
#
# predict_pair(prompt="Translate bonjour.", response_a="Hello.", response_b="Goodbye.")
#
# predict_pair(prompt="What is the capital of France?", response_a="Paris", response_b="London")
#
# predict_pair(prompt="Teach me something about limits in math.", response_a="Limits are observing functions and seeing what happens if the value specified below the lim symbol tends to a certain value (e.g. infinity)", response_b="Limits are something like derivatives, I really don't know what's the difference between them to be honest, I just know they are an integral part to Calculus.")
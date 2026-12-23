"""Fine-tune the Yoruba Whisper small checkpoint on YECS, on a Kaggle GPU.

Reads /kaggle/input/<dataset>/manifest-{train,validation}.jsonl, lines of
{"audio": "<relative flac path>", "text": "<transcript>"}, made by
train/yecs_prepare.py. Scores the validation set before and after with the
validator's own rule (ohun/scoring.py, copied in) and writes the model, in
CTranslate2 int8 form, plus results.json to /kaggle/working.

Preregistered (changing any of these starts a new, labelled run):
  base model oluwagbotty/whisper-small-yoruba, decode language yo, beam 5,
  learning rate 1e-5, 500 warm-up steps, batch 16 (8 x 2 accumulation),
  fp16, at most 4000 steps or 10.5 hours, eval on 600 validation clips.
"""

import subprocess
import sys

# Not in Kaggle's image: the validator's scorer and the CTranslate2 converter.
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "jiwer>=4", "ctranslate2"], check=True)

import glob
import json
import os
import random
import time

import numpy as np
import soundfile as sf
import torch
from transformers import (Seq2SeqTrainer, Seq2SeqTrainingArguments, TrainerCallback,
                          WhisperForConditionalGeneration, WhisperProcessor)

BASE = "oluwagbotty/whisper-small-yoruba"
# Run 2 sets this True (train/kaggle_push.py --augment): each training clip is
# made messier at random, wider than the validator's own changes, since natural
# voice notes are where the model is weakest.
AUGMENT = False
MAX_STEPS, LR, WARMUP, BATCH, ACCUM = 4000, 1e-5, 500, 8, 2
EVAL_CLIPS, TIME_LIMIT_S = 600, int(10.5 * 3600)
OUT = "/kaggle/working"
started = time.time()

root = os.path.dirname(glob.glob("/kaggle/input/**/manifest-train.jsonl", recursive=True)[0])
sys.path.insert(0, os.path.join(root, "code"))  # scoring.py and pairs.py, copied by the prepare step
from ohun.scoring import score  # noqa: E402


def load(split):
    return [json.loads(l) for l in open(os.path.join(root, f"manifest-{split}.jsonl"), encoding="utf-8")]


train, val = load("train"), load("validation")
random.Random(20261222).shuffle(val)
val = val[:EVAL_CLIPS]
print(f"{len(train)} training clips, {len(val)} validation clips for scoring", flush=True)

proc = WhisperProcessor.from_pretrained(BASE, language="yo", task="transcribe")
model = WhisperForConditionalGeneration.from_pretrained(BASE)
model.generation_config.language, model.generation_config.task = "yo", "transcribe"
model.generation_config.forced_decoder_ids = None


def wave(path):
    w, sr = sf.read(os.path.join(root, path), dtype="float32")
    assert sr == 16000, sr
    return w if w.ndim == 1 else w.mean(axis=1)


def messier(w, rng):
    """Random speed, loudness, noise, leading silence and sometimes a phone-line band."""
    speed = rng.uniform(0.85, 1.15)
    n = max(1, int(round(w.size / speed)))
    x = np.interp(np.linspace(0, w.size - 1, n), np.arange(w.size), w)
    x = x * 10 ** (rng.uniform(-8, 8) / 20)
    if rng.random() < 0.3:  # 300-3400 Hz, like a phone call
        f = np.fft.rfft(x)
        hz = np.fft.rfftfreq(x.size, 1 / 16000)
        f[(hz < 300) | (hz > 3400)] = 0
        x = np.fft.irfft(f, n=x.size)
    power = float(np.mean(x ** 2)) or 1e-12
    x = x + rng.normal(0, np.sqrt(power / 10 ** (rng.uniform(5, 30) / 10)), x.size)
    x = np.concatenate([np.zeros(int(rng.uniform(0, 0.5) * 16000)), x])
    return np.clip(x, -1, 1).astype(np.float32)


class Clips(torch.utils.data.Dataset):
    def __init__(self, rows):
        self.rows = rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        w = wave(r["audio"])
        if AUGMENT and random.random() < 0.8:
            w = messier(w, np.random.default_rng())
        feats = proc.feature_extractor(w[: 30 * 16000], sampling_rate=16000).input_features[0]
        labels = proc.tokenizer(r["text"]).input_ids
        return {"input_features": feats, "labels": labels}


def collate(batch):
    feats = proc.feature_extractor.pad([{"input_features": b["input_features"]} for b in batch], return_tensors="pt")
    labels = proc.tokenizer.pad([{"input_ids": b["labels"]} for b in batch], return_tensors="pt")
    ids = labels["input_ids"].masked_fill(labels.attention_mask.ne(1), -100)
    if (ids[:, 0] == model.config.decoder_start_token_id).all():
        ids = ids[:, 1:]
    return {"input_features": feats["input_features"], "labels": ids}


@torch.no_grad()
def evaluate(tag):
    model.eval()
    right, rewards = [], []
    for i in range(0, len(val), 16):
        rows = val[i:i + 16]
        feats = proc.feature_extractor([wave(r["audio"]) for r in rows], sampling_rate=16000, return_tensors="pt").input_features
        out = model.generate(feats.to(model.device, model.dtype), num_beams=5, max_new_tokens=225)
        for r, text in zip(rows, proc.batch_decode(out, skip_special_tokens=True)):
            s = score(r["text"], text)
            if s.other_tokens:
                right.append(1 - s.other_error)
            rewards.append(s.reward)
    res = {"tag": tag, "clips": len(val), "yoruba_right": float(np.mean(right)), "mean_reward": float(np.mean(rewards))}
    print(res, flush=True)
    model.train()
    return res


class Clock(TrainerCallback):
    def on_step_end(self, args, state, control, **kw):
        if time.time() - started > TIME_LIMIT_S:
            control.should_training_stop = True


model.to("cuda")
before = evaluate("before")
args = Seq2SeqTrainingArguments(
    output_dir=f"{OUT}/ckpt", per_device_train_batch_size=BATCH, gradient_accumulation_steps=ACCUM,
    learning_rate=LR, warmup_steps=WARMUP, max_steps=MAX_STEPS, fp16=True, gradient_checkpointing=True,
    logging_steps=50, save_strategy="no", report_to=[], dataloader_num_workers=2, remove_unused_columns=False,
)
trainer = Seq2SeqTrainer(model=model, args=args, train_dataset=Clips(train), data_collator=collate, callbacks=[Clock()])
trainer.train()
after = evaluate("after")

model.save_pretrained(f"{OUT}/hf")
proc.save_pretrained(f"{OUT}/hf")
os.system(f"ct2-transformers-converter --model {OUT}/hf --output_dir {OUT}/ct2 --quantization int8 --copy_files preprocessor_config.json")
json.dump({"base": BASE, "augment": AUGMENT, "train_clips": len(train), "steps": trainer.state.global_step, "before": before, "after": after,
           "hours": (time.time() - started) / 3600}, open(f"{OUT}/results.json", "w"), indent=1)
os.system(f"rm -rf {OUT}/ckpt")

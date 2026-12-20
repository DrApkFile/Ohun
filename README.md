# Ohùn

**You send a voice note in Lagos, half English and half Yoruba, and every big speech AI gets almost every Yoruba word wrong. Ohùn is a Bittensor subnet that pays miners only when they get those words right.**

[![ci](https://github.com/DrApkFile/ohun-subnet/actions/workflows/ci.yml/badge.svg)](https://github.com/DrApkFile/ohun-subnet/actions/workflows/ci.yml)

Demo video: — (coming)

## Try it in 30 seconds

Open the judge page: — (link after testnet launch). Press play on a voice note. On the left, a stock speech model; on the right, the best miner on the subnet, live on Bittensor testnet. Every Yoruba word is marked green when it was written correctly, tone marks included, and red when it wasn't. No wallet, no account.

Testnet NetUID: —

## The problem

Hundreds of millions of people switch languages inside one sentence: Yoruba and English in Lagos, Hindi and English in Delhi, Tagalog and English in Manila, Spanish and English in Los Angeles. Speech AI is trained mostly on one language at a time, so it keeps the English and drops the rest.

- On English-Yoruba code-switched speech, nearly every system tested, Whisper-large-v3 included, got **96.6% or more of the Yoruba words wrong**, while plain word error rates of 66 to 75% hid it ([arXiv 2609.11786](https://arxiv.org/pdf/2609.11786), Sep 2026).
- On a 120-hour Yoruba-English corpus, large multilingual models reached word error rates up to 320% zero-shot, while a small Whisper fine-tuned on the right data reached 19.5% ([YECS, NeurIPS 2026](https://neurips.cc/virtual/2026/179704)).

The gap is data and focus, not model size. That is what an open competition is good at.

## How it works

1. **Validators** draw a held-out clip with a published human transcript, change it slightly (speed, loudness, background noise, leading silence) so it can't be looked up, and send the same bytes to every miner with a signed request.
2. **Miners** transcribe it with whatever model they like. The reference miner runs Whisper; winning means fine-tuning for mixed speech.
3. **The score counts the hard words most.** Reward = 1 − (0.7 × error on the non-English words + 0.3 × error on the English words). A miner that transcribes only the English half caps at 0.3.
4. **Copies earn nothing extra.** If several hotkeys return the same transcript, they split one reward.
5. **Only validators can call miners.** Requests carry Bittensor's btauth/1 signature bound to the receiving miner, checked against the validator set on chain, so miners can't query each other to copy answers.
6. **Weights** follow a moving average of rewards and go on chain with `SetWeights` (commit-reveal on testnet).

Language pairs are data, not code: adding Hindi-English means adding a word tagger and a clip set. The incentive doesn't change.

## Proof

CI runs two jobs on every push. The first runs unit, adversarial and end-to-end tests. The second starts the official local Bittensor chain image, creates a subnet, registers a validator and two miners running real Whisper models, scores real FLEURS Yoruba clips over signed HTTP, submits weights and reads back what the chain recorded. The evidence file and a fingerprinted manifest (git commit, chain image, dataset revision, SHA-256 of each file) are uploaded with every run.

Run it yourself:

```bash
pip install -e ".[dev,miner]" huggingface_hub
docker run -d -p 9944:9944 ghcr.io/raofoundation/subtensor-localnet:devnet
./scripts/verify.sh
```

## Run a miner or validator

```bash
ohun-miner --netuid <N> --wallet <coldkey>/<hotkey> --public-ip <your ip> --model small
ohun-validator --netuid <N> --wallet <coldkey>/<hotkey> --manifest data/manifest.jsonl
```

## Business case

- **Who pays:** businesses that live on voice notes and calls in mixed languages: logistics and supplier networks, health lines, banks' customer service, media monitoring.
- **How:** the subnet sells transcripts as a subnet service priced in gamma, with signed requests, so revenue doesn't depend on emissions alone.
- **First market:** Nigeria, English-Yoruba, where the failure is largest and best measured. Then Pidgin, Hausa and Igbo, then other code-switched pairs worldwide.

## Use it as a library

```python
from ohun.scoring import score
s = score("Ẹ jọ̀ọ́ oga, I go send the money ní ọ̀la", "I go send the money")
s.reward        # 0.3: every Yoruba word was missed
s.other_error   # 1.0
s.wer           # plain WER looks much better than that
```

## Limits

- Public test sets can be memorised. Perturbation stops lookup by audio fingerprint, not a model trained on the test audio; the fix is fresh, evaluation-only clip sets.
- The English-Yoruba word tagger uses Yoruba spelling (sub-dots, tone marks) and a short list of common bare words; datasets with word-level language tags should pass them in.
- The open FLEURS clips used in CI are Yoruba read speech, not code-switched. Code-switched evaluation uses a gated set whose licence is non-commercial; whether a reward-paying subnet counts as commercial use is unresolved.
- Post-quantum hotkeys can't call miners yet in this build.

## Licence

MIT

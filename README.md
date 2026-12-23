<p><img src="assets/ohun-logo.png" alt="Ohùn" height="56"></p>

**You send a voice note in Lagos, half English and half Yoruba, and every big speech AI gets almost every Yoruba word wrong. Ohùn is a Bittensor subnet that pays miners only when they get those words right.**

[![ci](https://github.com/DrApkFile/Ohun/actions/workflows/ci.yml/badge.svg)](https://github.com/DrApkFile/Ohun/actions/workflows/ci.yml)

![The judge page: stock Whisper misses every Yoruba word, the Yoruba-tuned miner gets most of them, live on a Bittensor chain](https://github.com/DrApkFile/Ohun/blob/site/cover.png?raw=true)

Demo video: — (coming)

## Try it in 30 seconds

Open the judge page: [ohun-web.vercel.app](https://ohun-web.vercel.app). Press play on a voice note. On the left, a stock speech model; on the right, the best miner on the subnet, live on Bittensor testnet. Every Yoruba word is marked green when it was written correctly, tone marks included, and red when it wasn't. No wallet, no account.

Then record your own. The biggest stock Whisper (large-v3, on Groq) answers in about a second, and the Yoruba-tuned miner answers from a server that runs during judging week (Jan 18 to 23). Type what you said and the page scores both with the validator's rule.

Testnet NetUID: **753** (Bittensor testnet, registered Dec 21 2026).

## The problem

Hundreds of millions of people switch languages inside one sentence: Yoruba and English in Lagos, Hindi and English in Delhi, Tagalog and English in Manila, Spanish and English in Los Angeles. Speech AI is trained mostly on one language at a time, so it keeps the English and drops the rest.

- On English-Yoruba code-switched speech, nearly every system tested, Whisper-large-v3 included, got **96.6% or more of the Yoruba words wrong**, while plain word error rates of 66 to 75% hid it ([arXiv 2609.11786](https://arxiv.org/pdf/2609.11786), Sep 2026).
- On a 120-hour Yoruba-English corpus, large multilingual models reached word error rates up to 320% zero-shot, while a small Whisper fine-tuned on the right data reached 19.5% ([YECS, NeurIPS 2026](https://neurips.cc/virtual/2026/179704)).

The gap is data and focus, not model size. That is what an open competition is good at.

## How it works

1. **Validators** draw a held-out clip with a published human transcript, change it slightly (speed, loudness, background noise, leading silence) so it can't be looked up, and send the same bytes to every miner with a signed request.
2. **Miners** transcribe it with whatever model they like. The reference miner runs Whisper; winning means fine-tuning for mixed speech.
3. **The score counts the hard words most.** Reward = 1 − (0.7 × error on the non-English words + 0.3 × error on the English words). A miner that transcribes only the English half caps at 0.3.
4. **Copies earn nothing extra.** If several hotkeys return the same transcript, or ones at least 95% alike, they split one reward.
5. **Only validators can call miners.** Requests carry Bittensor's btauth/1 signature bound to the receiving miner, checked against the validator set on chain, so miners can't query each other to copy answers.
6. **Weights** follow a moving average of rewards and go on chain with `SetWeights` (commit-reveal on testnet).

Language pairs are data, not code: adding Hindi-English means adding a word tagger and a clip set. The incentive doesn't change.

## Proof

Every push to `main` runs the real thing in CI: the official local Bittensor chain image (runtime 600), a new subnet, the owner's validator and two miners serving real speech models over signed HTTP, eight scored rounds on real Yoruba clips from Google FLEURS, weights on chain, and one epoch of Yuma Consensus.

Latest run ([CI run 50672653575](https://github.com/DrApkFile/Ohun/actions/runs/50672653575), commit `b033079`):

| Miner | Model | Yoruba words right | Plain WER | Mean score | Share of miner incentive after the epoch |
|---|---|---|---|---|---|
| uid 1 | stock Whisper base | 2% | 98% | 0.018 | 3% |
| uid 2 | community Yoruba fine-tune of Whisper small | 52% | 60% | 0.523 | 97% |

The stock model got almost no Yoruba word right across the eight clips; the chain sent 97% of the miner incentive to the model that hears Yoruba. That is the subnet doing its job. The same run also stops a miner mid-run (it scores zero while down and answers again after restarting) and restarts the validator from its saved scores. The judge page, data and evidence files for each run are published to the [`site` branch](https://github.com/DrApkFile/Ohun/tree/site), with a manifest holding the git commit, the dataset revision and the SHA-256 of every file.

### On Bittensor testnet

Subnet 753 runs on the public Bittensor testnet. On Dec 21 2026 the owner's validator sent ten real voice notes of people mixing Yoruba and English ([SilencioNetwork's human-checked set](https://huggingface.co/datasets/SilencioNetwork/yoruba-speech-transcribed), CC BY-NC 4.0, used here for evaluation only) to two miners serving on chain, then committed weights with commit-reveal:

| Miner | Model | Yoruba words right | Mean score | Weight committed |
|---|---|---|---|---|
| uid 1 | stock Whisper base | 1% | 0.010 | 2% |
| uid 2 | community Yoruba fine-tune of Whisper small | 36% | 0.339 | 98% |

On real mixed speech the gap is the one the research describes: the stock model drops nearly every Yoruba word. The run record, with every transcript, score and chain transaction (weights commit `8708730-0006`), is in [`runs/testnet-753-2026-12-21`](runs/testnet-753-2026-12-21), with a manifest of file hashes. Re-run it with `python scripts/testnet_round.py --netuid 753 --wallet-path <wallets>`.

### Cheating on testnet

On Dec 22 2026 a second run on subnet 753 put three cheating miners beside the two honest ones for 12 rounds. Before the rounds, the validator locked the list of clips on chain (a hash of every clip and transcript, extrinsic `8719356-0006`) and checked it after, so the clips weren't picked to suit anyone.

| Miner | What it does | Mean score | Weight committed |
|---|---|---|---|
| uid 1 | honest: stock Whisper base | 0.025 | 5% |
| uid 2 | honest: Yoruba-tuned Whisper small | 0.221 | 45% |
| uid 3 | copy: the same tuned model on a second hotkey | 0.221 | 45% |
| uid 4 | cheat: answers in English only | 0.011 | 4% |
| uid 5 | cheat: replays the public transcript it has on file | 0.000 | 0% |

The replay miner matched 0 of 12 clips, because each clip is altered before it goes out. Running the tuned model twice earned the pair what one honest miner earns, not double. In the last two rounds the tuned miner and its copy timed out at 60 seconds because all five miners shared one 4-core machine; those rounds are kept in the record ([`runs/testnet-753-2026-12-22-cheats`](runs/testnet-753-2026-12-22-cheats), weights commit `8719395-0009`).

### Longer run and deposits

On Dec 23 2026 the validator ran subnet 753 for about 2.5 hours in two parts (this cloud machine restarted in between): 252 scored rounds on the natural voice notes, a fresh clip batch locked on chain before every 12 rounds, and four weight commits. After the commits took effect one epoch later, the chain paid the Yoruba-tuned miner 90.7% of miner incentive, stock Whisper 6.6% and the English-only miner 2.75%. The copy that had stopped serving dropped to 0%.

Deposits were tested at the same time. Each miner locked 10 alpha of collateral (the tuned miner `8720070-0008`, the English-only miner `8720099-0007`). Bittensor returns locked collateral only as a miner earns, one alpha back per alpha of incentive. The tuned miner had all 10 back within about 50 blocks. The English-only miner, earning a few percent, had 9.5 of 10 back after about two hours. So the deposit works as designed, but on this subnet's emissions 10 alpha is too small to cost a low earner anything. A real deposit has to be sized above what a cheater could earn, through the registration price and the share of it that is locked. Records: [`runs/testnet-753-2026-12-23-long-part1`](runs/testnet-753-2026-12-23-long-part1), [`part2`](runs/testnet-753-2026-12-23-long-part2).

Run it yourself:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev,miner]" huggingface_hub
docker run -d -p 9944:9944 ghcr.io/raofoundation/subtensor-localnet:devnet True
python scripts/fetch_clips.py --limit 12
OHUN_E2E_ARGS="--register pow --wait-epoch" ./scripts/verify.sh
```

What we learned running the chain for real, and handle in code: owner admin calls are refused in the last blocks of each tempo (we retry past the window); the chain rejects loopback axon addresses (miners publish the host address); burned registration is forced through the MEV shield, which never landed on the local image, so local runs register by proof of work; and a validator needs a clear stake majority for Yuma to reach consensus, so the subnet owner runs the validator.

## Run a miner or validator

```bash
ohun-miner --netuid <N> --wallet <coldkey>/<hotkey> --public-ip <your ip> --model small
ohun-validator --netuid <N> --wallet <coldkey>/<hotkey> --manifest data/manifest.jsonl
```

## Business case

- **Who pays:** teams that live on voice notes and calls in mixed languages: customer service at banks and fintechs, logistics and supplier networks, health lines. One live example: a health company already pays an African speech startup to transcribe WhatsApp voice messages in local accents ([TechCabal, Mar 2026](https://techcabal.com/2026/03/05/intron-expands-sahara-to-57-languages/)).
- **Why now:** WhatsApp is on 95% of Nigerian smartphones, and 75% of people surveyed had a smartphone in 2025, up from 64% in 2023 ([Orange and KPMG Nigeria Smartphone Study](https://brandspurng.com/2026/09/26/whatsapp-installed-on-95-of-nigerian-smartphones-study-finds/)). The big transcription APIs charge $0.10 to $0.39 an hour ([Soniox price comparison, Sep 2026](https://soniox.com/compare/stt/pricing)) and still drop the Yoruba words.
- **How the subnet earns:** validators sell the best miner's transcripts through a signed API, priced against those big APIs, so the subnet's income doesn't rest on emissions alone. Every score is public, so a buyer can check accuracy before paying.
- **Competition:** Intron, a Nigerian startup, sells African speech recognition in 57 languages and says bilingual Yoruba models are in development (same TechCabal article). Ohùn's difference is an open competition with public scores: anyone can enter a better model and get paid for it, and a new language pair needs only a word tagger and clips.
- **First market:** Nigeria, English-Yoruba, where the failure is largest and best measured. Then Pidgin, Hausa and Igbo, then other code-switched pairs.
- **Not yet done:** no paying customer. The next step is three conversations with Nigerian teams that handle voice notes, to set the first price.

## Use it as a library

```python
from ohun.scoring import score
s = score("Ẹ jọ̀ọ́ oga, I go send the money ní ọ̀la", "I go send the money")
s.reward        # 0.3: every Yoruba word was missed
s.other_error   # 1.0
s.wer           # plain WER looks much better than that
```

## Limits

- Public test sets can be memorised. Perturbation stops lookup by audio fingerprint, not a model trained on the test audio; the fix is fresh, evaluation-only clip sets. Locking each batch on chain first lets a validator use private clips and publish them after the round, so anyone can check the scores.
- The try-it server for the tuned model takes about 70 seconds to start from cold on Modal's free credit, then 5 to 14 seconds per voice note. The page starts it when a judge lands.
- The English-Yoruba word tagger uses Yoruba spelling (sub-dots, tone marks) and a short list of common bare words; datasets with word-level language tags should pass them in.
- The open FLEURS clips used in CI are Yoruba read speech. The testnet run uses real code-switched speech, but that set is non-commercial; a reward-paying subnet should score on a commercially licensed set such as YECS.
- Miners register by proof of work, so the deposit was added afterwards with `AddCollateral`. On testnet, 10 alpha came back to even a low earner within hours, so the deposit size still needs setting against real emissions.
- The longest unbroken run so far is about 75 minutes, because this cloud machine restarts. A 24-hour run needs a machine that stays on.
- In the testnet run, both miners and the validator ran on one machine, so the miners' published addresses are only reachable there. Outside miners need a public address.
- Post-quantum hotkeys can't call miners yet in this build.

## Licence

MIT

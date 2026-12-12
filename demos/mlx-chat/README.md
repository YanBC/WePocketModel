# Chat with WePM on Apple silicon (MLX)

A terminal chat for WePM 2B/4B on an M-series Mac, plus a script that checks each capability works and measures speed and memory on your machine.

- **`chat.py`**: multi-turn chat with streaming replies. Attach photos (HEIC works) and ask follow-up questions about them.
- **`run_tests.py`**: smoke tests for generation, embeddings and decisions on the repository's sample data, then timing and peak-memory measurements.

Both use the MLX runtime that ships inside the `-MLX` model repositories, loaded once per session. 8-bit weights are the default, so the 4B model also fits alongside other apps on a 16 GB Mac.

## Setup

Run from the repository root. Python 3.10–3.13 is required; this uses [uv](https://docs.astral.sh/uv/).

```bash
uv venv --python 3.13 .venv-mlx
uv pip install --python .venv-mlx huggingface_hub

# Download one or both models into checkpoints/ (git-ignored): 2B is 4.2 GiB, 4B is 8.5 GiB.
.venv-mlx/bin/hf download tencent/WePocketModel1.0-2B-MLX --local-dir checkpoints/WePocketModel1.0-2B-MLX
.venv-mlx/bin/hf download tencent/WePocketModel1.0-4B-MLX --local-dir checkpoints/WePocketModel1.0-4B-MLX

# The 2B and 4B runtimes pin the same dependencies.
uv pip install --python .venv-mlx -r checkpoints/WePocketModel1.0-2B-MLX/requirements.txt
```

If a download stalls, rerun it with `HF_HUB_DISABLE_XET=1` to use plain HTTP.

## Chat

```bash
.venv-mlx/bin/python demos/mlx-chat/chat.py                  # 2B, 8-bit (default)
.venv-mlx/bin/python demos/mlx-chat/chat.py --model 4B       # 4B, 8-bit
.venv-mlx/bin/python demos/mlx-chat/chat.py --bf16           # full-precision weights
.venv-mlx/bin/python demos/mlx-chat/chat.py --max-side 1024  # shrink photos: faster, less detail
.venv-mlx/bin/python demos/mlx-chat/chat.py --system "..."   # replace the system prompt ("" for none)
```

WePM is built on Qwen3.5, so without a system prompt it says it is Qwen when asked who it is. `chat.py` therefore sends a short system prompt that introduces it as WePM; replace it with `--system`, or pass `--system ""` to send none.

| Command | Effect |
| --- | --- |
| `/image <path> [<path> ...]` | Attach photos to your next message |
| `/reset` | Clear the conversation and attached photos |
| `/max <n>` | Maximum tokens per reply (1–512, default 512) |
| `/help`, `/quit` | Show commands, exit (Ctrl-D also exits, Ctrl-C stops a reply) |

Example session (2B, 8-bit, `--max-side 1024`):

```text
you> What is the capital of New Zealand? Answer in one sentence.
wepm> The capital of New Zealand is Wellington.
(0.5s)

you> /image examples/gpu/demo_data/images/img2.heic
(attached img2.heic; it goes with your next message)

you> What is happening in this photo?
(reading 1 photo ...)
wepm> In the image, a person wearing a hat is standing on the side of a road, gazing up at a vibrant double rainbow that spans the sky. ...
(6.2s)

you> What colours stand out in it?
(reading 1 photo ...)
wepm> The colours that stand out in the image are the vibrant rainbow, ... The blue sky and the green and white fence also add to the visual appeal of the scene.
(5.1s)
```

Limitations:

- Photos are processed again on every turn, so follow-up questions in a conversation with photos pay the photo cost again. Use `/reset` when you change topic.
- Decoding is greedy, as in the runtime's own `generate`, so the same question gets the same answer.

## Tests

```bash
.venv-mlx/bin/python demos/mlx-chat/run_tests.py --model 2B --quantize-bits 8
.venv-mlx/bin/python demos/mlx-chat/run_tests.py --model 4B --quantize-bits 8
.venv-mlx/bin/python demos/mlx-chat/run_tests.py --model 2B          # BF16
```

The script runs 8 checks and exits non-zero if any fail:

- **Generation:** text only, one image (HEIC) and two interleaved images each return text.
- **Embedding:** every dimension (64–2048) is present and L2-normalised. A "mountain" query ranks the mountain photo above the weather photo, and a "weather" query does the reverse.
- **Decision:** the sample wrong-item request picks `replace`.

Results are written to `results/mlx_tests/results-<model>-<weights>.json`.

### Measured results

Mac with Apple M2, 16 GB RAM, MLX 0.32.4. The sample photos are 12 MP (4032×3024), and each run passed all 8 checks.

| | 4B, 8-bit | 2B, 8-bit | 2B, BF16 |
| --- | --- | --- | --- |
| Load time / resident memory | 6.2 s / 5.1 GiB | 2.9 s / 2.7 GiB | 3.1 s / 4.2 GiB |
| Peak memory (2 photos) | 6.2 GiB | 3.5 GiB | 4.9 GiB |
| Text: first token / decode | 0.19 s / 15 tok/s | 0.08 s / 33 tok/s | 0.10 s / 21 tok/s |
| 1 photo: first token / decode | 8.6 s / 13 tok/s | 7.0 s / 27 tok/s | 6.1 s / 20 tok/s |
| 2 photos: first token | 17.1 s | 13.8 s | 12.1 s |
| Embed text / embed photo | 0.18 s / 8.8 s | 0.08 s / 6.8 s | 0.09 s / 6.0 s |
| Decision | 0.63 s | 0.25 s | 0.20 s |

Notes:

- **4B at BF16 (8.5 GiB of weights) did not fit** on this 16 GB machine with other apps open: it pushed the system into swap and stalled. Use 8-bit weights on 16 GB Macs.
- **Photos are dominated by the vision encoder.** A 12 MP photo becomes about 6,600 patches, which take about 5.5 s in the encoder (4B, 8-bit). Decoding the HEIC file and resizing it take about 0.2 s.
- **Downscaling photos is the biggest speed-up.** Embedding one photo with 4B at 8-bit took 8.5 s at full size, 5.1 s at a 1024 px long side and 3.3 s at 768 px, and the retrieval check still passed at each size.
- **8-bit vs BF16 on 2B:** 8-bit decodes text about 50% faster, but BF16 processes photos about 13% faster. On the sample data, 8-bit gave the same text answer and decision probabilities, and embedding similarities within 0.006.

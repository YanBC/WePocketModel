#!/usr/bin/env python3
"""Interactive multi-turn chat with WePM on MLX (Apple silicon).

Run from the repo root, in a normal terminal (not inside a sandbox, which hides the GPU):
    .venv-mlx/bin/python demos/mlx-chat/chat.py                 # 2B, 8-bit (default)
    .venv-mlx/bin/python demos/mlx-chat/chat.py --model 4B      # 4B, 8-bit
    .venv-mlx/bin/python demos/mlx-chat/chat.py --bf16          # full-precision weights
    .venv-mlx/bin/python demos/mlx-chat/chat.py --max-side 1024 # shrink photos: faster, less detail
    .venv-mlx/bin/python demos/mlx-chat/chat.py --system "..."  # replace the system prompt ("" for none)

Commands inside the chat:
    /image <path> [<path> ...]  attach photo(s) to your next message
    /reset                      forget the conversation (and attached photos)
    /max <n>                    max tokens per reply (1-512, default 512)
    /help                       show commands
    /quit                       exit (Ctrl-D also works)
"""

import argparse
import io
import readline  # noqa: F401  (gives input() line editing and history)
import shlex
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

# WePM is built on Qwen3.5. Without a system prompt it introduces itself as Qwen.
DEFAULT_SYSTEM = (
    "You are WePM (WePocketModel), a compact multimodal model from Tencent's WeChat Vision team "
    "that runs on-device. When asked who you are, say you are WePM."
)

parser = argparse.ArgumentParser(description="Chat with WePM on MLX.")
parser.add_argument("--model", choices=["2B", "4B"], default="2B")
parser.add_argument("--bf16", action="store_true", help="BF16 weights instead of 8-bit")
parser.add_argument("--max-side", type=int, help="downscale photos so the long side is at most this many pixels")
parser.add_argument("--system", default=DEFAULT_SYSTEM, help='system prompt sent before the conversation ("" for none)')
args = parser.parse_args()

MODEL = ROOT / f"checkpoints/WePocketModel1.0-{args.model}-MLX"
if not MODEL.is_dir():
    sys.exit(f"Model not found: {MODEL}")
sys.path.insert(0, str(MODEL / "runtime"))

import mlx.core as mx  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402
from wepm_mlx.image import load_image  # noqa: E402
from wepm_mlx.runtime import WePMRuntime  # noqa: E402


class ChatRuntime(WePMRuntime):
    """WePMRuntime that renders a whole conversation instead of one user message."""

    messages = None  # chat-template messages for the current request

    def _render_prompt(self, content, *, generation: bool) -> str:
        return self.tokenizer.apply_chat_template(
            self.messages,
            tokenize=False,
            add_generation_prompt=generation,
            enable_thinking=False,
        )

    def stream(self, history, max_new_tokens):
        """Greedy decoding over the full history, yielding text as it is produced.

        Mirrors WePMRuntime.generate, which returns only the final text.
        """
        system = [{"role": "system", "content": [{"type": "text", "text": args.system}]}] if args.system else []
        self.messages = system + [
            {"role": role, "content": [
                {"type": "image"} if item["type"] == "image" else {"type": "text", "text": item["text"]}
                for item in items
            ]}
            for role, items in history
        ]
        # Images are fed to the runtime in conversation order, matching the placeholders.
        content = [item for role, items in history if role == "user" for item in items]
        ids, embeddings, positions, _ = self._prepare_inputs(content, task="generate")
        cache = self.language_model.make_cache()
        hidden = self._forward(ids, embeddings, positions, cache=cache)
        rope_start = int(positions.max()) + 1
        generated, shown = [], ""
        for index in range(max_new_tokens):
            logits = self.embed_tokens.as_linear(hidden[:, -1:, :]).astype(mx.float32)
            token_id = int(mx.argmax(logits[:, -1, :], axis=-1).item())
            if token_id in self.eos_token_ids:
                break
            generated.append(token_id)
            text = self.tokenizer.decode(generated, skip_special_tokens=True)
            if not text.endswith("�"):  # hold back half-decoded multi-byte characters
                yield text[len(shown):]
                shown = text
            if index + 1 == max_new_tokens:
                break
            step = np.full((3, 1, 1), rope_start + index, dtype=np.int32)
            hidden = self._forward_step(np.asarray([[token_id]], dtype=np.int64), step, cache)
        text = self.tokenizer.decode(generated, skip_special_tokens=True)
        if text[len(shown):]:
            yield text[len(shown):]


def image_item(path: Path) -> dict:
    if not args.max_side:
        return {"type": "image", "path": path}
    image = load_image({"type": "image", "path": path}).convert("RGB")
    image.thumbnail((args.max_side, args.max_side), Image.Resampling.BICUBIC)
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return {"type": "image", "bytes": buffer.getvalue()}


label = f"{args.model}, {'BF16' if args.bf16 else '8-bit'}"
print(f"Loading WePM {label} ...", flush=True)
started = time.monotonic()
rt = ChatRuntime(MODEL, quantize_bits=None if args.bf16 else 8)
mx.eval(rt.model.parameters())
print(f"Ready in {time.monotonic() - started:.1f}s. Type /help for commands, /quit to exit.\n")

history: list[tuple[str, list[dict]]] = []
pending_images: list[tuple[Path, dict]] = []
max_tokens = 512

while True:
    try:
        line = input("you> ").strip()
    except (EOFError, KeyboardInterrupt):
        print()
        break
    if not line:
        continue

    if line.startswith("/"):
        command, _, rest = line.partition(" ")
        if command in ("/quit", "/exit"):
            break
        elif command == "/help":
            print(__doc__.split("Commands inside the chat:")[1].rstrip() + "\n")
        elif command == "/reset":
            history.clear()
            pending_images.clear()
            print("(conversation cleared)\n")
        elif command == "/max":
            try:
                max_tokens = max(1, min(512, int(rest)))
                print(f"(max tokens per reply: {max_tokens})\n")
            except ValueError:
                print("usage: /max <1-512>\n")
        elif command == "/image":
            try:
                paths = [Path(p).expanduser().resolve() for p in shlex.split(rest)]
            except ValueError as error:
                print(f"(could not parse paths: {error})\n")
                continue
            if not paths:
                print("usage: /image <path> [<path> ...]\n")
            for path in paths:
                if not path.is_file():
                    print(f"(not found: {path})")
                    continue
                try:
                    pending_images.append((path, image_item(path)))
                    print(f"(attached {path.name}; it goes with your next message)")
                except Exception as error:  # unreadable or unsupported image
                    print(f"(could not open {path.name}: {error})")
            print()
        else:
            print(f"unknown command {command}; type /help\n")
        continue

    items = [item for _, item in pending_images] + [{"type": "text", "text": line}]
    history.append(("user", items))
    pending_images.clear()
    photos = sum(item["type"] == "image" for _, turn in history for item in turn)
    if photos:
        print(f"(reading {photos} photo{'s' if photos > 1 else ''} ...)", flush=True)

    print("wepm> ", end="", flush=True)
    started, reply = time.monotonic(), ""
    try:
        for piece in rt.stream(history, max_tokens):
            reply += piece
            print(piece, end="", flush=True)
    except KeyboardInterrupt:
        print(" [stopped]", end="")
    except Exception as error:
        history.pop()  # drop the failed turn so the conversation stays usable
        print(f"\n(error: {error})\n")
        continue
    print(f"\n({time.monotonic() - started:.1f}s)\n")
    history.append(("assistant", [{"type": "text", "text": reply.strip() or "..."}]))

rt.close()

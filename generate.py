import argparse
from pathlib import Path

import torch

from benchmarks.common import configure, convert
from benchmarks.evaluate import load_model


@torch.inference_mode()
def generate(model, prompt, max_new_tokens, temperature, device):
    if temperature <= 0 or max_new_tokens < 0 or not prompt:
        raise ValueError("Check prompt length, token count and temperature")
    tokens = torch.tensor(list(prompt.encode()), device=device)[None, :]
    for _ in range(max_new_tokens):
        logits, _, _ = model(tokens[:, -64:])
        probs = (logits[:, -1, :] / temperature).softmax(-1)
        tokens = torch.cat((tokens, torch.multinomial(probs, 1)), dim=1)
    return bytes(tokens[0].tolist()).decode(errors="replace")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--moe", action="store_true")
    p.add_argument("--prompt", default="ROMEO:\n")
    p.add_argument("--tokens", type=int, default=200)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", choices=["cuda", "cpu"], default="cpu")
    p.add_argument(
        "--backend",
        choices=["reference", "packed", "batched", "triton"],
        default="reference",
    )
    p.add_argument("--checkpoints", type=Path, default=Path("checkpoints"))
    args = p.parse_args()
    if args.backend != "reference" and not args.moe:
        p.error("Select --moe for a non-default backend")
    configure(args.device)
    model, _ = load_model("moe" if args.moe else "dense", args.device, args.checkpoints)
    if args.moe:
        for layer in model.layers:
            layer.ffn = convert(layer.ffn, args.backend)
    torch.manual_seed(args.seed)
    print(generate(model, args.prompt, args.tokens, args.temperature, args.device))

import argparse

import torch

from src.models.transformer import TransformerLM


parser = argparse.ArgumentParser()

parser.add_argument("--moe", action="store_true")
parser.add_argument("--prompt", type=str, default="ROMEO:\n")
parser.add_argument("--tokens", type=int, default=200)
parser.add_argument("--temperature", type=float, default=0.8)

args = parser.parse_args()

device = "cuda" if torch.cuda.is_available() else "cpu"

block_size = 64
vocab_size = 256


model = TransformerLM(
    vocab_size=vocab_size,
    max_seq_len=block_size,
    d_model=64,
    d_ff=128,
    num_heads=4,
    num_layers=2,
    use_moe=args.moe,
    num_experts=4,
    top_k=2
).to(device)


checkpoint_path = (
    "checkpoints/moe.pt"
    if args.moe
    else "checkpoints/dense.pt"
)

checkpoint = torch.load(
    checkpoint_path,
    map_location=device,
    weights_only=True
)

model.load_state_dict(
    checkpoint["model_state_dict"]
)

model.eval()

print("Loaded:", checkpoint_path)

@torch.inference_mode()
def generate(
    model,
    prompt: str,
    max_new_tokens: int,
    temperature: float,
):

    if temperature <= 0:
        raise ValueError("Temperature must be positive")

    if not prompt:
        raise ValueError("Prompt must not be empty")

    tokens = torch.tensor(
        list(prompt.encode("utf-8")),
        dtype=torch.long,
        device=device
    ).unsqueeze(0)

    for _ in range(max_new_tokens):
        context = tokens[:, -block_size:]

        logits, aux, counts = model(context)

        last_logit = logits[:, -1, :]

        last_logit_temperatured = last_logit / temperature

        probs = torch.softmax(last_logit_temperatured, dim=-1)

        next_token = torch.multinomial(
                            probs,
                            num_samples=1
                            )
        tokens = torch.cat([tokens, next_token], dim=1)
        result = bytes(
                   tokens[0].tolist()
                 ).decode("utf-8", errors="replace")

    return result

text = generate(
    model=model,
    prompt=args.prompt,
    max_new_tokens=args.tokens,
    temperature=args.temperature
)

print("\nGenerated text:\n")
print(text)

import torch
import torch.nn.functional as F
import argparse

from pathlib import Path
from src.data import load_data, get_batch
from src.models.transformer import TransformerLM

parser = argparse.ArgumentParser()

parser.add_argument(
    "--moe",
    action="store_true",
    help="Use Mixture-of-Experts Transformer"
)

args = parser.parse_args()

torch.manual_seed(42)

device = "cuda" if torch.cuda.is_available() else "cpu"

batch_size = 8
block_size = 64
max_steps = 300

vocab_size = 256

train_data, val_data = load_data(
    "data/tiny_shakespeare.txt"
)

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

optimizer = torch.optim.AdamW(
                model.parameters(),
                lr=3e-4,
                weight_decay=0.01,
            )
model.train()

@torch.no_grad()
def estimate_loss(
    model,
    data,
    batch_size,
    block_size,
    device,
    vocab_size,
    eval_batches=10
) -> list: 
    model.eval()

    losses = []

    for _ in range(eval_batches):
        x, y = get_batch(
                data,
                batch_size,
                block_size,
                device
               )

        logits, aux, counts = model(x)

        logits_flat = logits.reshape(-1, vocab_size)
        targets_flat = y.reshape(-1)

        loss = F.cross_entropy(
                logits_flat,
                targets_flat
                )

        losses.append(loss.item())

    model.train()
    
    return sum(losses) / len(losses)
    
for step in range(max_steps):
    x, y = get_batch(
            train_data,
            batch_size,
            block_size,
            device
    )

    optimizer.zero_grad(set_to_none=True)

    logits, aux, counts = model(x) 
    logits_flat = logits.reshape(-1, 256)
    targets_flat = y.reshape(-1)

    lm_loss = F.cross_entropy(
                logits_flat,
                targets_flat
              )
    total_loss = lm_loss + 0.01 * aux

    total_loss.backward()

    optimizer.step()

    if step % 20 == 0:
        print(f"loss: {total_loss}") 
    if step % 50 == 0:
        mean_loss = estimate_loss(
                      model,
                      val_data,
                      batch_size,
                      block_size,
                      device,
                      vocab_size,
                    )
        print("=" * 30)
        print(f"step: {step}")
        print(f"train LM loss: {lm_loss.item():.4f}")
        print(f"validation LM loss: {mean_loss:.4f}")
        print(f"auxiliary loss: {aux:.4f}")
        if counts is not None:
            distribution = (
                counts.float()
                / counts.sum(dim=-1, keepdim=True)
            )

            print("Expert distribution:")
            print(distribution)
        print("=" * 30)

Path("checkpoints").mkdir(exist_ok=True)

model_name = "moe" if args.moe else "dense"

torch.save(
    {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "step": max_steps,
        "use_moe": args.moe,
    },
    f"checkpoints/{model_name}.pt"
)

print(f"Saved: checkpoints/{model_name}.pt")

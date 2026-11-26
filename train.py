import torch
import torch.nn.functional as F

from src.data import load_data, get_batch
from src.models.transformer import TransformerLM


torch.manual_seed(42)

device = "cuda" if torch.cuda.is_available() else "cpu"

batch_size = 8
block_size = 64
max_steps = 100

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
    use_moe=False,
    num_experts=4,
    top_k=2
).to(device)

optimizer = torch.optim.AdamW(
                model.parameters(),
                lr=3e-4,
                weight_decay=0.01,
            )
model.train()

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

    loss = F.cross_entropy(
                logits_flat,
                targets_flat
              )
    lm_loss = loss + 0.01 * aux

    lm_loss.backward()

    optimizer.step()

    if step % 20 == 0:
        print(f"loss: {lm_loss}") 


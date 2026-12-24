import copy
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn

SECONDS = 5
BATCH_SIZE = 64
LEARNING_RATE = 0.001
MAX_EPOCHS = 300
PATIENCE = 40
ANSWERS = ["apogee", "apogee_time", "max_speed", "downrange", "landing_east", "landing_north", "cd"]

torch.manual_seed(0)

file = np.load(Path("data") / f"prepared_{SECONDS}s.npz")
x_train = torch.tensor(file["x_train"])
x_train_clean = torch.tensor(file["x_train_clean"])
noise_size = torch.tensor(file["noise_size"])
y_train = torch.tensor(file["y_train"])
x_val = torch.tensor(file["x_val"])
y_val = torch.tensor(file["y_val"])
y_std = file["y_std"]


def real_error(predictions, truth):
    error = np.abs(np.asarray(predictions) - np.asarray(truth)).mean(axis=0)
    return error * y_std


average_guess = np.zeros(y_val.shape)
average_error = real_error(average_guess, y_val)

ones_train = np.ones((len(x_train), 1))
ones_val = np.ones((len(x_val), 1))
line_train = np.hstack([file["x_train"], ones_train])
line_val = np.hstack([file["x_val"], ones_val])
line_weights = np.linalg.lstsq(line_train, file["y_train"], rcond=None)[0]
line_error = real_error(line_val @ line_weights, y_val)

model = nn.Sequential(
    nn.Linear(x_train.shape[1], 512),
    nn.ReLU(),
    nn.Linear(512, 256),
    nn.ReLU(),
    nn.Linear(256, len(ANSWERS)),
)
loss_function = nn.MSELoss()
optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=0.01)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.5, patience=10)

train_losses = []
val_losses = []
best_loss = float("inf")
best_epoch = 0

for epoch in range(1, MAX_EPOCHS + 1):
    model.train()
    order = torch.randperm(len(x_train))
    total = 0

    for start in range(0, len(x_train), BATCH_SIZE):
        chosen = order[start:start + BATCH_SIZE]
        clean = x_train_clean[chosen]
        noisy = clean + torch.randn_like(clean) * noise_size
        predictions = model(noisy)
        loss = loss_function(predictions, y_train[chosen])

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total += loss.item() * len(chosen)

    model.eval()
    with torch.no_grad():
        val_loss = loss_function(model(x_val), y_val).item()
    scheduler.step(val_loss)

    train_losses.append(total / len(x_train))
    val_losses.append(val_loss)
    print(f"Epoch {epoch}: training loss {train_losses[-1]:.6f}, validation loss {val_loss:.6f}, learning rate {optimizer.param_groups[0]['lr']:.6f}")

    if val_loss < best_loss:
        best_loss = val_loss
        best_epoch = epoch
        best_weights = copy.deepcopy(model.state_dict())
    elif epoch - best_epoch >= PATIENCE:
        print("No improvement for", PATIENCE, "epochs, stopping")
        break

model.load_state_dict(best_weights)
model.eval()
with torch.no_grad():
    network_error = real_error(model(x_val), y_val)
    network_train_error = real_error(model(x_train), y_train)

Path("models").mkdir(exist_ok=True)
torch.save(best_weights, Path("models") / f"simple_{SECONDS}s.pt")

with torch.no_grad():
    val_predictions = model(x_val).numpy()
np.savez(
    Path("data") / f"results_{SECONDS}s.npz",
    predictions=val_predictions * y_std + file["y_mean"],
    truth=file["y_val"] * y_std + file["y_mean"],
)

print("\nBest epoch:", best_epoch)
print("\nAverage error on validation flights")
print(f"{'':15}{'Guess':>10}{'Line':>10}{'Network':>10}{'Net (train)':>13}")
for i, name in enumerate(ANSWERS):
    print(f"{name:15}{average_error[i]:10.3f}{line_error[i]:10.3f}{network_error[i]:10.3f}{network_train_error[i]:13.3f}")

plt.plot(range(1, len(train_losses) + 1), train_losses, label="Training")
plt.plot(range(1, len(val_losses) + 1), val_losses, label="Validation")
plt.axvline(best_epoch, color="grey", linestyle="--", label="Best epoch")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.savefig(f"loss_{SECONDS}s.png", dpi=150)
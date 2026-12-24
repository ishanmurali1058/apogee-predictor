from pathlib import Path

import numpy as np
import torch
from torch import nn

SECONDS = 5
ANSWERS = ["apogee", "apogee_time", "max_speed", "downrange", "landing_east", "landing_north", "cd"]

file = np.load(Path("data") / f"prepared_{SECONDS}s.npz")
y_std = file["y_std"]

model = nn.Sequential(
    nn.Linear(file["x_test"].shape[1], 512),
    nn.ReLU(),
    nn.Linear(512, 256),
    nn.ReLU(),
    nn.Linear(256, len(ANSWERS)),
)
model.load_state_dict(torch.load(Path("models") / f"simple_{SECONDS}s.pt"))
model.eval()


def network_errors(x, y):
    with torch.no_grad():
        predictions = model(torch.tensor(x)).numpy()
    return np.abs(predictions - y) * y_std


val_errors = network_errors(file["x_val"], file["y_val"])
test_errors = network_errors(file["x_test"], file["y_test"])

guess_errors = np.abs(file["y_test"]) * y_std

ones_train = np.ones((len(file["x_train"]), 1))
ones_test = np.ones((len(file["x_test"]), 1))
line_train = np.hstack([file["x_train"], ones_train])
line_test = np.hstack([file["x_test"], ones_test])
line_weights = np.linalg.lstsq(line_train, file["y_train"], rcond=None)[0]
line_errors = np.abs(line_test @ line_weights - file["y_test"]) * y_std

print("Test flights:", len(test_errors))
print(f"\n{'':15}{'Validation':>12}{'TEST':>10}{'Guess':>10}{'Line':>10}{'Half within':>13}{'90% within':>12}{'Worst':>10}")
for i, name in enumerate(ANSWERS):
    half = np.percentile(test_errors[:, i], 50)
    most = np.percentile(test_errors[:, i], 90)
    print(
        f"{name:15}{val_errors[:, i].mean():12.3f}{test_errors[:, i].mean():10.3f}"
        f"{guess_errors[:, i].mean():10.3f}{line_errors[:, i].mean():10.3f}"
        f"{half:13.3f}{most:12.3f}{test_errors[:, i].max():10.3f}"
    )
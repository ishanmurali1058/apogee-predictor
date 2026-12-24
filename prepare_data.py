from pathlib import Path

import numpy as np
import pandas as pd

FOLDER = Path("data") / "full"
SECONDS = 5
READINGS_PER_SECOND = 20
ROWS = SECONDS * READINGS_PER_SECOND

NOISE = np.array([2.0, 0.5, 0.5, 0.5, 0.01, 0.01, 0.01])
ANSWERS = ["apogee", "apogee_time", "max_speed", "downrange", "landing_east", "landing_north", "cd"]

rng = np.random.default_rng(0)

tables = []
sensor_list = []
for table_file in sorted(FOLDER.glob("flights_*.csv")):
    number = table_file.stem.split("_")[1]
    table = pd.read_csv(table_file)
    tables.append(table)
    with np.load(FOLDER / f"sensors_{number}.npz") as sensors:
        for flight in table["flight"]:
            sensor_list.append(sensors[f"flight_{flight}"][:ROWS])
    print("Loaded batch", number)

data = pd.concat(tables, ignore_index=True)
sensor_data = np.stack(sensor_list)

heading = np.radians(data["heading"])
known = np.column_stack([
    data["mass"],
    data["length"],
    data["diameter"],
    data["fin_span"],
    data["canard_span"],
    data["elevation"],
    data["ground_temperature"],
    data["pressure_factor"],
    data["launch_angle"],
    np.sin(heading),
    np.cos(heading),
    data["drogue_speed"],
    data["main_speed"],
    data["main_height"],
])

x_clean = np.column_stack([sensor_data.reshape(len(data), -1), known])
y = data[ANSWERS].to_numpy()

noise_size = np.zeros(x_clean.shape[1])
noise_size[:ROWS * 7] = np.tile(NOISE, ROWS)
noise_size[ROWS * 7] = 0.01 * data["mass"].mean()
x = x_clean + rng.normal(size = x_clean.shape) * noise_size

order = np.random.default_rng(1).permutation(len(data))
train_end = int(0.70 * len(data))
val_end = int(0.85 * len(data))
train = order[:train_end]
val = order[train_end:val_end]
test = order[val_end:]

x_mean, x_std = x[train].mean(axis=0), x[train].std(axis=0)
y_mean, y_std = y[train].mean(axis=0), y[train].std(axis=0)
x = ((x - x_mean) / x_std).astype(np.float32)
x_clean = ((x_clean - x_mean) / x_std).astype(np.float32)
noise_size = (noise_size / x_std).astype(np.float32)
y = ((y - y_mean) / y_std).astype(np.float32)

np.savez(
    Path("data") / f"prepared_{SECONDS}s.npz",
    x_train=x[train], y_train=y[train],
    x_train_clean=x_clean[train], noise_size=noise_size,
    x_val=x[val], y_val=y[val],
    x_test=x[test], y_test=y[test],
    x_mean=x_mean, x_std=x_std,
    y_mean=y_mean, y_std=y_std,
)

print("Data shape:", data.shape)
print("Sensor data:", sensor_data.shape)
print("Inputs:", x.shape)
print("Answers:", y.shape)
print("Train, validation, test:", len(train), len(val), len(test))
print("Average apogee:", round(y_mean[0]), "m, spread:", round(y_std[0]), "m")
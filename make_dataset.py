import time
from pathlib import Path

import numpy as np
import pandas as pd
from rocketpy import Environment, GenericMotor, Rocket, Flight, Function

RUN_NAME = "full"
NUM_BATCHES = 80
FLIGHTS_PER_BATCH = 500
READINGS_PER_SECOND = 20
FOLDER = Path("data") / RUN_NAME

NOSE_EXTRA_DRAG = {
    "vonKarman": 0.00,
    "lvhaack": 0.00,
    "ogive": 0.03,
    "parabolic": 0.03,
    "conical": 0.08,
    "elliptical": 0.10,
}


def pick_conditions(rng):
    has_canards = rng.random() < 0.3
    length = rng.uniform(2.0, 3.5)
    return {
        "wind_speed": rng.uniform(0, 10),
        "wind_direction": rng.uniform(0, 360),
        "wind_growth": rng.uniform(1, 2.5),
        "num_gusts": int(rng.integers(0, 9)),
        "gust_speed": rng.uniform(0, 5),
        "ground_temperature": rng.uniform(0, 45),
        "pressure_factor": rng.uniform(0.98, 1.02),
        "elevation": rng.uniform(0, 1500),
        "latitude": rng.uniform(0, 60),
        "mass": rng.uniform(12, 25),
        "length": length,
        "diameter": rng.uniform(0.10, 0.16),
        "balance_point": rng.uniform(0.50, 0.58),
        "fin_span": rng.uniform(0.09, 0.15),
        "nose": str(rng.choice(list(NOSE_EXTRA_DRAG))),
        "nose_drag_scale": rng.uniform(0.5, 1.5),
        "has_canards": has_canards,
        "canard_span": rng.uniform(0.03, 0.06) if has_canards else 0.0,
        "canard_position": rng.uniform(0.65, 1 - 0.52 / length) if has_canards else 0.0,
        "cd": rng.uniform(0.3, 0.7),
        "drag_rise": rng.uniform(1.3, 2.0),
        "thrust": rng.uniform(1500, 3000),
        "burn_time": rng.uniform(2.5, 4.5),
        "thrust_tilt": rng.uniform(-0.3, 0.3),
        "thrust_bulge": rng.uniform(0, 0.3),
        "specific_impulse": rng.uniform(180, 220),
        "launch_angle": rng.uniform(80, 90),
        "heading": rng.uniform(0, 360),
        "drogue_speed": rng.uniform(20, 30),
        "main_speed": rng.uniform(5, 8),
        "main_height": rng.uniform(200, 500),
    }


def build_environment(c, rng):
    above_ground = np.arange(0, 12001, 25)
    height = above_ground + c["elevation"]

    ground_temp = c["ground_temperature"] + 273.15
    temperature = np.maximum(ground_temp - 0.0065 * above_ground, 200)
    normal_pressure = 101325 * (1 - 0.0065 * c["elevation"] / 288.15) ** 5.256
    pressure = normal_pressure * c["pressure_factor"] * np.exp(
        -9.81 * above_ground / (287.05 * (ground_temp + temperature) / 2)
    )

    growth = 1 + (c["wind_growth"] - 1) * np.clip(above_ground / 5000, 0, 1)
    angle = np.radians(c["wind_direction"])
    wind_u = c["wind_speed"] * growth * np.sin(angle)
    wind_v = c["wind_speed"] * growth * np.cos(angle)

    for _ in range(c["num_gusts"]):
        centre = rng.uniform(0, 6000)
        width = rng.uniform(50, 200)
        gust_angle = rng.uniform(0, 2 * np.pi)
        gust = c["gust_speed"] * np.exp(-(((above_ground - centre) / width) ** 2))
        wind_u = wind_u + gust * np.sin(gust_angle)
        wind_v = wind_v + gust * np.cos(gust_angle)

    env = Environment(latitude=c["latitude"], longitude=0, elevation=c["elevation"])
    env.set_atmospheric_model(
        type="custom_atmosphere",
        pressure=np.column_stack([height, pressure]).tolist(),
        temperature=np.column_stack([height, temperature]).tolist(),
        wind_u=np.column_stack([height, wind_u]).tolist(),
        wind_v=np.column_stack([height, wind_v]).tolist(),
    )
    return env


def build_rocket(c):
    fuel_mass = c["thrust"] * c["burn_time"] / (c["specific_impulse"] * 9.81)
    burn_fraction = np.array([0, 0.05, 0.5, 0.9, 1])
    shape = np.array([0, 1 - c["thrust_tilt"], 1 + c["thrust_bulge"], 1 + c["thrust_tilt"], 0])
    shape = shape / np.trapezoid(shape, burn_fraction)
    thrust_curve = np.column_stack([burn_fraction * c["burn_time"], shape * c["thrust"]])

    motor = GenericMotor(
        thrust_source=thrust_curve.tolist(),
        burn_time=c["burn_time"],
        chamber_radius=0.045,
        chamber_height=0.6,
        chamber_position=0.35,
        propellant_initial_mass=fuel_mass,
        dry_mass=2.0,
        nozzle_radius=0.03,
    )

    peak_cd = c["cd"] * c["drag_rise"] + NOSE_EXTRA_DRAG[c["nose"]] * c["nose_drag_scale"]
    drag_points = [
        [0.0, c["cd"]],
        [0.8, c["cd"]],
        [1.1, peak_cd],
        [2.0, (c["cd"] + peak_cd) / 2],
        [4.0, c["cd"]],
    ]
    drag_curve = Function(drag_points, interpolation="linear", extrapolation="constant")

    radius = c["diameter"] / 2
    tilt_inertia = c["mass"] * c["length"] ** 2 / 12
    roll_inertia = c["mass"] * radius**2 / 2
    rocket = Rocket(
        radius=radius,
        mass=c["mass"],
        inertia=(tilt_inertia, tilt_inertia, roll_inertia),
        power_off_drag=drag_curve,
        power_on_drag=drag_curve,
        center_of_mass_without_motor=c["balance_point"] * c["length"],
        coordinate_system_orientation="tail_to_nose",
    )
    rocket.add_motor(motor, position=0)
    rocket.add_nose(length=0.5, kind=c["nose"], position=c["length"])
    rocket.add_trapezoidal_fins(
        n=4, root_chord=0.2, tip_chord=0.08, span=c["fin_span"], position=0.25
    )
    if c["has_canards"]:
        rocket.add_trapezoidal_fins(
            n=4,
            root_chord=0.08,
            tip_chord=0.04,
            span=c["canard_span"],
            position=c["canard_position"] * c["length"],
            name="Canards",
        )

    landing_weight = (c["mass"] + 2.0) * 9.81
    drogue_size = 2 * landing_weight / (1.225 * c["drogue_speed"] ** 2)
    main_size = 2 * landing_weight / (1.225 * c["main_speed"] ** 2)
    rocket.add_parachute("Drogue", cd_s=drogue_size, trigger="apogee", lag=1)
    rocket.add_parachute("Main", cd_s=main_size, trigger=c["main_height"], lag=1)
    return rocket


def read_sensors(flight, env):
    t = np.arange(0, flight.apogee_time, 1 / READINGS_PER_SECOND)

    altitude = flight.z(t) - env.elevation

    ax = flight.ax(t)
    ay = flight.ay(t)
    az = flight.az(t) + 9.81

    e0, e1, e2, e3 = flight.e0(t), flight.e1(t), flight.e2(t), flight.e3(t)
    accel_x = (
        (1 - 2 * (e2**2 + e3**2)) * ax
        + 2 * (e1 * e2 + e0 * e3) * ay
        + 2 * (e1 * e3 - e0 * e2) * az
    )
    accel_y = (
        2 * (e1 * e2 - e0 * e3) * ax
        + (1 - 2 * (e1**2 + e3**2)) * ay
        + 2 * (e2 * e3 + e0 * e1) * az
    )
    accel_z = (
        2 * (e1 * e3 + e0 * e2) * ax
        + 2 * (e2 * e3 - e0 * e1) * ay
        + (1 - 2 * (e1**2 + e2**2)) * az
    )

    readings = [altitude, accel_x, accel_y, accel_z, flight.w1(t), flight.w2(t), flight.w3(t)]
    return np.column_stack(readings).astype(np.float32)


def make_flight(rng):
    while True:
        c = pick_conditions(rng)
        env = build_environment(c, rng)
        rocket = build_rocket(c)

        stability = rocket.static_margin(0)
        if stability < 1.5:
            continue

        flight = Flight(
            rocket=rocket,
            environment=env,
            rail_length=5.2,
            inclination=c["launch_angle"],
            heading=c["heading"],
            max_time_step=0.05,
        )
        if flight.out_of_rail_velocity < 20:
            continue

        t = flight.apogee_time
        row = {
            **c,
            "stability": stability,
            "rail_speed": flight.out_of_rail_velocity,
            "lift_slope": rocket.total_lift_coeff_der(0.3),
            "apogee": flight.apogee - env.elevation,
            "apogee_time": t,
            "max_speed": flight.max_speed,
            "downrange": np.hypot(flight.x(t), flight.y(t)),
            "landing_east": flight.x_impact,
            "landing_north": flight.y_impact,
            "landing_time": flight.t_final,
            "landing_speed": abs(flight.impact_velocity),
        }
        return row, read_sensors(flight, env)


def make_batch(number):
    table_file = FOLDER / f"flights_{number:02d}.csv"
    sensor_file = FOLDER / f"sensors_{number:02d}.npz"
    if table_file.exists() and sensor_file.exists():
        print(f"Batch {number} already exists, skipping")
        return

    rng = np.random.default_rng(number)
    start = time.time()
    rows = []
    sensors = {}
    for i in range(1, FLIGHTS_PER_BATCH + 1):
        row, readings = make_flight(rng)
        rows.append({"flight": i, **row})
        sensors[f"flight_{i}"] = readings
        if i % 10 == 0:
            print(f"Batch {number}: {i}/{FLIGHTS_PER_BATCH} flights, {time.time() - start:.0f} s")

    np.savez_compressed(sensor_file, **sensors)
    pd.DataFrame(rows).to_csv(table_file, index=False)


FOLDER.mkdir(parents=True, exist_ok=True)
for number in range(1, NUM_BATCHES + 1):
    make_batch(number)

table = pd.read_csv(FOLDER / "flights_01.csv")
print(table[["flight", "mass", "length", "nose", "stability", "apogee", "max_speed", "downrange", "landing_east", "landing_north"]].round(2).to_string(index=False))
import numpy as np
import pandas as pd
from rocketpy import Environment, GenericMotor, Rocket, Flight

rng = np.random.default_rng(42)


def pick_conditions():
    return {
        "mass": rng.uniform(12, 25),
        "thrust": rng.uniform(1500, 3000),
        "burn_time": rng.uniform(2.5, 4.5),
        "cd": rng.uniform(0.3, 0.7),
        "diameter": rng.uniform(0.10, 0.16),
        "fin_span": rng.uniform(0.09, 0.15),
        "wind_speed": rng.uniform(0, 10),
        "wind_direction": rng.uniform(0, 360),
        "launch_angle": rng.uniform(80, 90),
    }


def simulate(c):
    wind_angle = np.radians(c["wind_direction"])
    env = Environment(latitude=32.99, longitude=-106.97, elevation=1400)
    env.set_atmospheric_model(
        type="custom_atmosphere",
        wind_u=c["wind_speed"] * np.sin(wind_angle),
        wind_v=c["wind_speed"] * np.cos(wind_angle),
    )

    motor = GenericMotor(
        thrust_source=c["thrust"],
        burn_time=c["burn_time"],
        chamber_radius=0.045,
        chamber_height=0.6,
        chamber_position=0.35,
        propellant_initial_mass=c["thrust"] * c["burn_time"] / (200 * 9.81), #assuming average specific impulse of 200s
        dry_mass=2.0,
        nozzle_radius=0.03,
    )

    radius = c["diameter"] / 2
    tilt_inertia = 6.0 * c["mass"] / 16
    roll_inertia = 0.5 * c["mass"] * radius**2
    rocket = Rocket(
        radius=radius,
        mass=c["mass"],
        inertia=(tilt_inertia, tilt_inertia, roll_inertia),
        power_off_drag=c["cd"],
        power_on_drag=c["cd"],
        center_of_mass_without_motor=1.4,
        coordinate_system_orientation="tail_to_nose",
    )
    rocket.add_motor(motor, position=0)
    rocket.add_nose(length=0.5, kind="vonKarman", position=2.6)
    rocket.add_trapezoidal_fins(
        n=4, root_chord=0.2, tip_chord=0.08, span=c["fin_span"], position=0.25
    )

    flight = Flight(
        rocket=rocket,
        environment=env,
        rail_length=5.2,
        inclination=c["launch_angle"],
        heading=90,
        terminate_on_apogee=True,
    )
    return env, rocket, flight


rows = []
rejected = 0

while len(rows) < 10:
    c = pick_conditions()
    env, rocket, flight = simulate(c)

    stability = rocket.static_margin(0)
    rail_speed = flight.out_of_rail_velocity
    if stability < 1.5 or rail_speed < 20:
        rejected += 1
        continue

    t = flight.apogee_time
    rows.append({
        **c,
        "stability": stability,
        "rail_speed": rail_speed,
        "apogee": flight.apogee - env.elevation,
        "apogee_time": t,
        "max_speed": flight.max_speed,
        "downrange": np.hypot(flight.x(t), flight.y(t)),
    })

table = pd.DataFrame(rows)
table.to_csv("ten_flights.csv", index=False)

print("Rejected:", rejected)
print(table[["mass", "thrust", "cd", "stability", "apogee", "apogee_time", "max_speed", "downrange"]].round(2))
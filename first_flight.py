from rocketpy import Environment, GenericMotor, Rocket, Flight

env = Environment(latitude=32.99, longitude=-106.97, elevation=1400)
env.set_atmospheric_model(type="custom_atmosphere", wind_u=3, wind_v=0)

motor = GenericMotor(
    thrust_source=2000,
    burn_time=3.5,
    chamber_radius=0.05,
    chamber_height=0.6,
    chamber_position=0.35,
    propellant_initial_mass=3.5,
    dry_mass=2.0,
    nozzle_radius=0.03,
)

rocket = Rocket(
    radius=0.065,
    mass=16,
    inertia=(6.0, 6.0, 0.04),
    power_off_drag=0.45,
    power_on_drag=0.45,
    center_of_mass_without_motor=1.4,
    coordinate_system_orientation="tail_to_nose",
)
rocket.add_motor(motor, position=0)
rocket.add_nose(length=0.5, kind="vonKarman", position=2.6)
rocket.add_trapezoidal_fins(n=4, root_chord=0.2, tip_chord=0.08, span=0.12, position=0.25)

flight = Flight(
    rocket=rocket,
    environment=env,
    rail_length=5.2,
    inclination=85,
    heading=90,
    terminate_on_apogee=True,
)

print("Stability margin (calibers):", round(rocket.static_margin(0), 2))
print("Rail exit speed (m/s):", round(flight.out_of_rail_velocity, 1))
print("Apogee (m above ground):", round(flight.apogee - env.elevation, 1))
print("Time to apogee (s):", round(flight.apogee_time, 1))

for t in range(0, int(flight.apogee_time) + 1):
    print(t, "s | altitude", round(flight.z(t) - env.elevation, 1), "| vertical speed", round(flight.vz(t), 1))
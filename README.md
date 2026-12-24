# Rocket Apogee Predictor

A neural network that watches the first **5 seconds** of a rocket launch and predicts how the rest of the flight will go: how high it will climb, when, how fast it went, where it will land, and its drag coefficient.

It was trained on 35,000 flights simulated with [RocketPy](https://github.com/RocketPy-Team/RocketPy). On 5,250 test flights it had never seen, its average apogee error is 38 m.

## Results

Average error on the 5,250 test flights:

| Output | Always guess the average | Straight-line model | **Neural network** | 90% of flights within |
|---|---|---|---|---|
| Apogee | 925 m | 103 m | **38 m** | 91 m |
| Time to apogee | 3.30 s | 0.38 s | **0.19 s** | 0.47 s |
| Max speed | 65.7 m/s | 3.5 m/s | **1.3 m/s** | 2.8 m/s |
| Downrange at apogee | 338 m | 97 m | **24 m** | 52 m |
| Landing east | 515 m | 391 m | **88 m** | 200 m |
| Landing north | 521 m | 397 m | **91 m** | 203 m |
| Drag coefficient | 0.100 | 0.082 | **0.022** | 0.051 |

The validation errors were almost the same (38.5 m for apogee), so the model was not tuned too closely to the validation flights.

## How it works

1. `make_dataset.py` flies thousands of random rockets in RocketPy. It varies 31 metrics, including mass, size, thrust curve, drag, nose shape, canards, wind, gusts, air temperature, launch angle, parachutes etc. The rockets with stability margin below 1.5 were rejected.
2. `prepare_data.py` keeps the first 5 seconds of each flight, scales the numbers (to make each output metric have equal weight), and splits the flights into 70% training, 15% validation and 15% test.
3. `train.py` trains the network and compares it with two other models, one which always guesses the average, and a straight line model.
4. `plot_results.py` plots the predicted against true values for the validation flights.
5. `evaluate.py` scores the final model on the test flight set.

### Inputs and network

The network sees 714 numbers for each flight:

- 700 sensor readings: 100 moments of altitude, acceleration (3 axes) and rotation rate (3 axes), with noise added
- 14 values known before launch: such as mass, length, launch angle, site elevation, parachute speeds etc

It is a fully connected network built in PyTorch: 714 → 512 → 256 → 7, with ReLU after each hidden layer. That is about 500,000 weights. 

## What made the biggest difference

Average apogee error on the validation flights:

| Version | Apogee error |
|---|---|
| First network, using 4 seconds of data | 132.5 m |
| 5 seconds instead of 4 | 50.4 m |
| New random sensor noise every epoch | 46.1 m |
| Learning rate that shrinks when progress stalls | 38.5 m |

- The fifth second mattered most. The longest burn is 4.5 s, so by 5 s every motor has finished and the network has seen all of the thrust.
- New noise every epoch stopped the network from memorising the exact noise on each training flight.
- A shrinking learning rate let the training settle instead of oscillating around the best answer.

## Limitations

- It has only seen simulations. It has not been tested on real flight data, where errors would probably be larger.
- The wind is simplified. The steady wind blows in the same direction at every height. Real wind often changes direction, so the landing predictions are probably optimistic.
- The sensors are simplified. Noise is random with estimated sizes (2 m, 0.5 m/s² and 0.01 rad/s). Real sensors also have constant offsets, which are not included.
- Extra drag for each nose shape is only a rough estimate.

## Run it yourself

```
pip install -r requirements.txt
python make_dataset.py
python prepare_data.py
python train.py
python plot_results.py
python evaluate.py
```
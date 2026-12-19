[← All courses](https://github.com/ryana79/coursework-portfolio)　/　[AI and algorithms](https://github.com/ryana79/coursework-portfolio#ai-and-algorithms)

# Introduction to Artificial Intelligence

**Rutgers CS 440 · Fall 2026 · Ryan Amir and Gian Cases**

What should a robot do when moving is more expensive than sensing? We built three experiments around the same randomly generated ship layouts, starting with a spreading fire and ending with a model that predicts how long a search will take.

![Two search policies on the same ship](results/trajectories.png)

## 01 · Navigate a spreading fire

The [four navigation policies](fire_ship/bots.py) range from following a fixed route to estimating the risk of fire reaching a cell before the robot arrives. With the fire spread parameter set to 0.5, the risk-aware policy reached the button in **757 of 1,000 trials**, compared with 721 for the fixed route.

[Simulation](fire_ship/core.py) · [Success rates](results/success_rates.png) · [Results by spread parameter](results/summary.csv)

## 02 · Find a stationary robot

The [locator](lost_bot/policies.py) updates a probability distribution after each sensor reading. We compared walking to the most likely cell against choosing a cell by estimated remaining cost. Each move costs one unit and each reading costs half a unit in the paid setting.

[Search implementation](lost_bot/search.py) · [Paid movement](results/paid_summary.csv) · [Free movement](results/free_summary.csv)

## 03 · Predict the remaining distance

We replayed the two noisy-sensor policies on 72 ships with two placements per ship. All 144 pairs finished. These averages count moves and sensor readings separately.

| Policy | Moves | Readings |
| --- | ---: | ---: |
| Most likely cell | 870.6 | 32.8 |
| Lowest expected cost | 198.3 | 95.2 |

![Average moves and sensor readings for the two search policies](../assets/robot-search.svg)

Taking more readings saved about 672 moves per search. We also implemented PCA, logistic regression, ridge regression and a small neural network in NumPy. We kept frames from the same ship together when splitting the data to test on unseen layouts.

[Models](project3/models.py) · [Episode statistics](results/analysis.json) · [Six-fold results](results/repeated_split.json)

## Run locally

Use Python 3.10 or newer from this directory.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests
```

To explore the experiment settings, run each module with `--help`. The third project uses the first two packages, so keep all three in the same directory.

```sh
python -m fire_ship experiment --help
python -m lost_bot --help
python -m project3 all --help
```

[All coursework](../)

### Try the trained predictor

The [inference service](https://ryanamir.online/api/ship) returns the feature
order and a sample request. It estimates remaining moves for the cost-aware
robot, with negative estimates clipped to zero.

```sh
url=https://ryanamir.online/api/ship
curl -fsS "$url" | jq '.example' | curl -fsS -H 'Content-Type: application/json' -d @- "$url"
```

After generating the dataset and features, run
`python -m project3.export_model results_p3 > ship.json` in this directory.
The exporter fits the scaler and ridge regression on 48 ships, selects the
penalty on 12 validation ships and checks the exported coefficients against
NumPy on 12 unseen ships. Mean absolute error on 1,808 test frames was 76.51
moves versus 79.74 for the constant training mean. Frames on a ship are correlated.
This is a modest gain, and predictions on unrelated layouts are unvalidated.

The [serving code](https://github.com/ryana79/ryan-amir-portfolio/blob/main/netlify/functions/ship.js)
logs request duration and status. Its local HTTP benchmark measured 564 requests
per second and 5.86 ms p95 over 1,000 sequential requests with logging disabled.

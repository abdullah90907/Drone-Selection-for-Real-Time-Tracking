# Reliability-Aware Drone Selection for Real-Time Tracking

A simulation study on Internet of Drones coordination, focused on one practical systems question:

How should a controller select active drones at each time step when visibility, link quality, and battery levels are all changing?

![Tracking Error Over Time](output/tracking_error_over_time.png)
![Average Tracking Error](output/avg_tracking_error.png)
![Communication Success Rate](output/success_rate.png)
![Selection Fairness](output/selection_fairness.png)

## Project Snapshot

This project models a fleet of drones observing a moving target under dynamic communication conditions. Instead of assuming perfect links or unlimited power, the simulation captures realistic pressure points:

1. network congestion and weather impact link reliability,
2. drone visibility changes with geometry and noise,
3. each transmission consumes drone energy,
4. only a subset of drones can be selected each round.

The main objective is to compare baseline scheduling policies against a contribution-aware policy that actively optimizes sensing quality and communication robustness.

## Strategies Compared

1. Random Selection
2. Round Robin Selection
3. Contribution-Aware Selection

Contribution-aware selection computes a score per available drone:

Score = 0.48 x visibility + 0.34 x link reliability + 0.18 x normalized energy

Top-scoring drones are selected each step.

## Experiment Configuration

Default run settings:

1. Number of drones: 12
2. Horizon: 80 time steps
3. Selected drones per step: 4
4. Random seed: 7

Each step includes:

1. target movement generation,
2. per-drone context estimation (visibility, link, energy),
3. strategy-based drone selection,
4. noisy observation fusion from successful links,
5. metric logging and energy updates.

## Key Metrics

1. Average tracking error
2. Median tracking error
3. Communication success rate
4. Average successful links per step
5. Average remaining energy
6. Selection fairness (Jain index)
7. Mean selected link quality
8. Mean selected visibility

## Results From Current Run

Source: output/summary_results.csv

| Strategy | Avg Error | Median Error | Success Rate | Avg Successful Links | Avg Remaining Energy | Fairness | Avg Selected Link | Avg Selected Visibility |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Random | 5.471 | 4.055 | 0.600 | 2.400 | 60.908 | 0.961 | 0.651 | 0.192 |
| Round Robin | 6.212 | 5.223 | 0.609 | 2.438 | 60.971 | 1.000 | 0.636 | 0.168 |
| Contribution-Aware | 5.126 | 4.160 | 0.597 | 2.388 | 57.612 | 0.886 | 0.658 | 0.410 |

## Analysis

### 1) Tracking Quality

Contribution-aware selection achieves the lowest average tracking error (5.126), improving over:

1. Random by about 6.3%
2. Round Robin by about 17.5%

This indicates that prioritizing visibility and link quality directly improves localization quality.

![Average Tracking Error](output/avg_tracking_error.png)

### 2) Temporal Stability

The rolling error plot shows strategy behavior over time and highlights where noisy periods hurt performance.

Contribution-aware remains consistently competitive and avoids many of the larger error spikes observed under non-adaptive selection.

![Tracking Error Over Time](output/tracking_error_over_time.png)

### 3) Communication Reliability

Round Robin has the highest raw success rate (0.609), but it does so with weaker visibility on average.

Contribution-aware stays close (0.597) while selecting substantially higher-visibility drones (0.410), which improves overall tracking accuracy despite a small success-rate gap.

![Communication Success Rate](output/success_rate.png)

### 4) Fairness vs Performance Tradeoff

Round Robin is almost perfectly fair (Jain index ~1.000) because it enforces uniform participation.

Contribution-aware is less fair (0.886) because it repeatedly prefers high-value drones. This is an expected systems tradeoff: better immediate estimation quality versus balanced long-term utilization.

![Selection Fairness](output/selection_fairness.png)

### 5) Energy Behavior

Contribution-aware ends with the lowest average remaining energy because it activates the most useful drones more frequently. This suggests a next optimization direction: adding explicit battery-balancing penalties to preserve lifetime without sacrificing too much accuracy.

## Repository Structure

1. drone_tracking_experiment.py: simulation engine, strategy logic, metric computation, and plot generation
2. project_summary.md: compact written summary of the study
3. requirements.txt: Python dependency list
4. output/detailed_results.csv: time-step level results
5. output/summary_results.csv: aggregated strategy metrics
6. output/*.png: generated comparison figures

## Run Instructions

Install dependencies:

```bash
pip install -r requirements.txt
```

Run with default parameters:

```bash
python drone_tracking_experiment.py --output_dir output
```

Optional parameters:

```bash
python drone_tracking_experiment.py --num_drones 12 --horizon 80 --selection_size 4 --seed 7 --output_dir output
```

## Practical Extensions

1. Add adaptive weighting for visibility-link-energy based on recent error trends
2. Add explicit fairness regularization in contribution scoring
3. Add energy-aware cooldown rules to reduce overuse of strong drones
4. Add communication scheduling latency and packet loss burst modeling
5. Replace heuristic scoring with reinforcement learning policy selection

# Stage 4 test results, 2025 (historical replay)

Freeze `results/bahrain/stage4_freeze.json` (sha256 `c554a600a555`). Rows: training circuit, seed and model; columns: test race. Compare within a column; raw km/h across columns is not a model ranking. Every number is in `metrics.csv` (one row per session; with one race per test season a session is the cell).

## Paired windows: traffic-aware windows, both variants

### MAE, full 2 s forecast (km/h)

| | Monza | Monaco | Silverstone | Bahrain |
|---|---|---|---|---|
| Bahrain seed 0 driver-only | 37.35 | 28.44 | 33.97 | 4.31 |
| Bahrain seed 0 traffic-aware | 46.70 | 28.74 | 35.09 | 4.57 |
| persistence (reference) | 23.74 | 28.79 | 23.32 | 29.16 |
| linear (reference) | 22.87 | 34.57 | 21.03 | 26.51 |
| track_profile (reference) | 14.61 | 9.97 | 16.45 | 8.64 |
| track_profile_offset (reference) | 5.53 | 7.88 | 7.97 | 6.70 |
| Monza seed 0 driver-only |  |  |  | 23.56 |
| Monza seed 0 traffic-aware |  |  |  | 20.67 |
| Monza seed 1 driver-only |  |  |  | 25.27 |
| Monza seed 1 traffic-aware |  |  |  | 21.01 |
| Monza seed 2 driver-only |  |  |  | 22.16 |
| Monza seed 2 traffic-aware |  |  |  | 19.41 |

### Skill vs persistence (1 - MAE / persistence MAE)

| | Monza | Monaco | Silverstone | Bahrain |
|---|---|---|---|---|
| Bahrain seed 0 driver-only | -0.57 | 0.01 | -0.46 | 0.85 |
| Bahrain seed 0 traffic-aware | -0.97 | 0.00 | -0.51 | 0.84 |
| Monza seed 0 driver-only |  |  |  | 0.19 |
| Monza seed 0 traffic-aware |  |  |  | 0.29 |
| Monza seed 1 driver-only |  |  |  | 0.13 |
| Monza seed 1 traffic-aware |  |  |  | 0.28 |
| Monza seed 2 driver-only |  |  |  | 0.24 |
| Monza seed 2 traffic-aware |  |  |  | 0.33 |

### Skill vs track_profile_offset (1 - MAE / track_profile_offset MAE)

| | Monza | Monaco | Silverstone | Bahrain |
|---|---|---|---|---|
| Bahrain seed 0 driver-only | -5.76 | -2.61 | -3.26 | 0.36 |
| Bahrain seed 0 traffic-aware | -7.45 | -2.65 | -3.40 | 0.32 |
| Monza seed 0 driver-only |  |  |  | -2.51 |
| Monza seed 0 traffic-aware |  |  |  | -2.08 |
| Monza seed 1 driver-only |  |  |  | -2.77 |
| Monza seed 1 traffic-aware |  |  |  | -2.13 |
| Monza seed 2 driver-only |  |  |  | -2.31 |
| Monza seed 2 traffic-aware |  |  |  | -1.89 |

## Driver-only windows: driver-only model only

### MAE, full 2 s forecast (km/h)

| | Monza | Monaco | Silverstone | Bahrain |
|---|---|---|---|---|
| Bahrain seed 0 driver-only | 37.10 | 28.33 | 33.80 | 4.60 |
| persistence (reference) | 23.82 | 28.77 | 23.30 | 28.98 |
| linear (reference) | 22.89 | 34.43 | 21.02 | 26.25 |
| track_profile (reference) | 16.05 | 9.93 | 16.83 | 10.50 |
| track_profile_offset (reference) | 6.14 | 7.94 | 8.04 | 7.56 |
| Monza seed 0 driver-only |  |  |  | 23.43 |
| Monza seed 1 driver-only |  |  |  | 25.08 |
| Monza seed 2 driver-only |  |  |  | 22.05 |

### Skill vs persistence (1 - MAE / persistence MAE)

| | Monza | Monaco | Silverstone | Bahrain |
|---|---|---|---|---|
| Bahrain seed 0 driver-only | -0.56 | 0.02 | -0.45 | 0.84 |
| Monza seed 0 driver-only |  |  |  | 0.19 |
| Monza seed 1 driver-only |  |  |  | 0.13 |
| Monza seed 2 driver-only |  |  |  | 0.24 |

### Skill vs track_profile_offset (1 - MAE / track_profile_offset MAE)

| | Monza | Monaco | Silverstone | Bahrain |
|---|---|---|---|---|
| Bahrain seed 0 driver-only | -5.04 | -2.57 | -3.21 | 0.39 |
| Monza seed 0 driver-only |  |  |  | -2.10 |
| Monza seed 1 driver-only |  |  |  | -2.32 |
| Monza seed 2 driver-only |  |  |  | -1.91 |

## MAE at 0.5s, paired windows (km/h)

| | Monza | Monaco | Silverstone | Bahrain |
|---|---|---|---|---|
| Bahrain seed 0 driver-only | 25.70 | 15.21 | 21.10 | 3.65 |
| Bahrain seed 0 traffic-aware | 29.71 | 16.03 | 20.89 | 4.00 |
| persistence (reference) | 11.59 | 14.70 | 11.22 | 14.00 |
| linear (reference) | 9.10 | 13.63 | 8.59 | 10.26 |
| track_profile (reference) | 14.11 | 9.80 | 16.10 | 8.57 |
| track_profile_offset (reference) | 4.00 | 5.54 | 4.94 | 4.80 |
| Monza seed 0 driver-only |  |  |  | 12.48 |
| Monza seed 0 traffic-aware |  |  |  | 10.79 |
| Monza seed 1 driver-only |  |  |  | 15.00 |
| Monza seed 1 traffic-aware |  |  |  | 12.08 |
| Monza seed 2 driver-only |  |  |  | 12.77 |
| Monza seed 2 traffic-aware |  |  |  | 10.78 |

## MAE at 1s, paired windows (km/h)

| | Monza | Monaco | Silverstone | Bahrain |
|---|---|---|---|---|
| Bahrain seed 0 driver-only | 35.24 | 25.24 | 31.33 | 4.14 |
| Bahrain seed 0 traffic-aware | 46.45 | 25.79 | 33.72 | 4.38 |
| persistence (reference) | 21.49 | 26.86 | 21.15 | 26.24 |
| linear (reference) | 18.55 | 28.52 | 17.33 | 21.27 |
| track_profile (reference) | 14.59 | 9.97 | 16.32 | 8.43 |
| track_profile_offset (reference) | 5.23 | 7.53 | 7.48 | 6.26 |
| Monza seed 0 driver-only |  |  |  | 20.59 |
| Monza seed 0 traffic-aware |  |  |  | 18.44 |
| Monza seed 1 driver-only |  |  |  | 22.94 |
| Monza seed 1 traffic-aware |  |  |  | 18.42 |
| Monza seed 2 driver-only |  |  |  | 20.02 |
| Monza seed 2 traffic-aware |  |  |  | 17.02 |

## MAE at 2s, paired windows (km/h)

| | Monza | Monaco | Silverstone | Bahrain |
|---|---|---|---|---|
| Bahrain seed 0 driver-only | 52.51 | 46.01 | 50.95 | 5.11 |
| Bahrain seed 0 traffic-aware | 66.11 | 45.84 | 53.00 | 5.30 |
| persistence (reference) | 39.97 | 46.45 | 39.40 | 49.57 |
| linear (reference) | 44.04 | 65.27 | 39.86 | 51.66 |
| track_profile (reference) | 15.31 | 10.14 | 17.03 | 8.83 |
| track_profile_offset (reference) | 7.63 | 10.74 | 11.87 | 9.29 |
| Monza seed 0 driver-only |  |  |  | 38.28 |
| Monza seed 0 traffic-aware |  |  |  | 34.20 |
| Monza seed 1 driver-only |  |  |  | 39.53 |
| Monza seed 1 traffic-aware |  |  |  | 33.57 |
| Monza seed 2 driver-only |  |  |  | 35.19 |
| Monza seed 2 traffic-aware |  |  |  | 31.52 |

## Windows per test race

| | paired | driver-only |
|---|---|---|
| Monza | 41434 | 43107 |
| Monaco | 44200 | 46274 |
| Silverstone | 23149 | 24059 |
| Bahrain | 48580 | 55461 |

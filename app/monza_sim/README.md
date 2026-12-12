# AIM Labs F1 Analyzer — Monza playground

A local two-second speed-forecasting demonstration, isolated from the shared race replay and other circuit tracks. The console follows the presentation style of the AIM Labs forecasting slides: white content, charcoal text, red accents, large headings and simple diagrams.

## Start the saved Monza models

From the project root on the configured Intel Mac:

```bash
MPLCONFIGDIR=/private/tmp/f1-monza-matplotlib OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 \
  /private/tmp/f1-monza-training-current/bin/python -m src.monza.simulate \
  --run monza-real-seed0-20261212
```

Open `http://127.0.0.1:8765`. The server loads the saved driver-only and traffic-aware weights. In this local browser, the app selects them automatically for Monza. On another machine, install compatible NumPy/PyTorch versions and copy the Git-ignored checkpoint folder separately. Without checkpoints, `python3 -m src.monza.simulate` serves the illustrative formulas only. No npm install or build is needed.

## Use the demo

1. Choose **Catch & pass**, **Clear track**, or **Braking experiment**.
2. Adjust each of the three opponents’ speed and corner caution.
3. Press **Play**. Any car can pass a slower same-lane car when the other lane has enough room, then merge after it has cleared the car and there is room to return.
4. Expand **See the speed predictions** for the speed chart and rolling errors. Open **Advanced settings** to select the forecaster, playback rate, step the simulation or test predicted-speed following.

The track renders the four simulated cars only. Colored prediction circles have been removed; prediction lines live in the optional chart. Monza uses the TUMFTM/racetrack-database GPS-derived centerline and its estimated left/right road widths, scaled to the published 5,793 m lap length. The source polyline measures about 5,790 m before this small normalization. Width estimates come from imagery and are not surveyed engineering measurements. Car length, width, lane offset and track width share the same metre-to-pixel scale. Dashed lane guides show the simulator’s two virtual lanes; they are not painted markings at Monza. The camera starts following the target car at 14× and can zoom to 20×; zoom and following only affect the drawing.

The opening screen places a small red car on a diagonal road. It glides in from off-screen and waits. Clicking **Start** sends it out through the opposite corner and opens the console. Reduced-motion settings skip the animation. Replay intro returns to the same sequence.

## Clear-track traffic

The app reports a nearby car only within **300 m** ahead, considering either lane. Otherwise it displays **Clear track**. In that state all eight traffic channels use zero-filled values with `ahead_valid=0`; the model must not interpret zero as a real gap. This 300 m cutoff is a user-facing simulator choice. The recorded-data training pipeline uses its own traffic-availability rule, so this scenario does not reproduce a recorded training example exactly. Other cars farther around the lap are excluded from nearby car following.

## Model boundary

The LSTMs predict eight speeds from a 40-step, 10-second history. They do not choose a lane or plan an overtake. The passing lane, other-car motion and telemetry displayed by the browser come from simulator rules. Even with the recorded-data weights loaded, browser forecast errors are measured on synthetic inputs, not on a held-out race.

The saved run `monza-real-seed0-20261212` trained on 742 paired 2022–23 windows and validated on 607 windows from 2024. The all-step validation MAE values are 9.851 km/h for driver-only, 10.059 km/h for traffic-aware and 26.661 km/h for constant-speed persistence. The traffic inputs did not improve this run. 2025 was not evaluated. See `/MONZA.md` in the project root for filtering details.

## Source map

- `engine.mjs` contains the deterministic vehicle simulation, passing state, traffic availability, forecasts and endpoint scores.
- `camera.mjs` transforms the track view without modifying the model inputs.
- `monza_geometry.mjs` contains the sampled Monza centerline and estimated road widths in metres. Source: [TUMFTM/racetrack-database](https://github.com/TUMFTM/racetrack-database).
- `app.mjs` draws cars, manages controls and sends 40 × 14 feature windows to the local predictor.
- `intro.mjs` contains the entrance and exit animation.
- `help.mjs` contains the plain-language help text.
- `simulate.py` serves the page and loads optional local checkpoints.

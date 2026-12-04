# Stationwatch handover report

Stationwatch estimates whether a bike-share station will run out of bikes in the
next hour. I am shipping version **v0002**, a logistic regression with
regularization setting C = 0.01. From the project root in PowerShell, run
`$env:MODEL_ROOT = "registry"; $env:MODEL_VERSION = "v0002"; python -m stationwatch.serve`.
The app opens locally and uses the saved model.

I chose on validation average precision (AP) because operations needs to see
likely stockouts near the top of the warning list. The most-common-label baseline
had 74.8% accuracy, but its recall was zero and its AP was 0.2517. The three
logistic settings (C = 0.01, 0.1 and 1.0) scored 0.7632, 0.7624 and 0.7618.
Their differences are below the 0.005 practical tie margin, so I chose the
more strongly regularized fit. The best forest scored 0.7232 and is saved as
v0001 for comparison.

Repeating the chosen settings with estimator seeds 42, 43 and 44 on the same
split gave a validation AP mean of 0.7632 and range of 0.7632 to 0.7632. The
deterministic fit repeated exactly on these rows. I scored the held-out test
rows once, for v0002 only. Test AP was 0.7988, accuracy 84.6%, recall 65.6%,
precision 71.0%, and F1 0.6816 at the 40% warning threshold. Accuracy hides
104 missed stockouts out of 302 actual positives. There were also 81 false
alarms in 1,200 test rows.

The CSV and validation log give each run's settings, code revision and training
fingerprint. Each registry version includes its library versions, model hash,
settings and scores in `metadata.json`. Run
`python -m stationwatch.cli --config configs/base.yaml` to regenerate the metrics
reports. `python -m tools.check_app` recreates the app evidence.

Treat the warning as a prompt to check the station before sending a van. I did
not test real stations, unusual weather, different seasons, probability
calibration or dispatch costs. Check missed events and false alarms on real
operating data before using these estimates for dispatch.

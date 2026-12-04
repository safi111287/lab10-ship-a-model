# Stationwatch v0002

## Intended use

Estimate whether a bike-share station will run empty in the next hour and help an operator prioritize a manual review before dispatch.

## Model

Logistic classifier; seed 42. Warning threshold: 40%.
Regularization C: 0.01. Full settings are in metadata.json.

## Data

6,000 invented station-hours with a stratified 60/20/20 split. Inputs describe time, weather, station inventory, events and restocking.
Training data fingerprint: `61eede01bdad3283dde63c830fcb820ae67275867e707d6b9f9df2f24e89e4d0`.

## Results

| Validation | Average precision | Accuracy | Recall at threshold |
| --- | ---: | ---: | ---: |
| Most common label | 0.2517 | 0.7483 | 0.0000 |
| This model | 0.7632 | 0.8400 | 0.6689 |

The held-out test rows were scored once, after this model was selected.
Test average precision: 0.7988; accuracy: 0.8458; recall: 0.6556; precision: 0.7097.
At the 40% warning threshold, it missed 104 empty events and raised 81 false alarms on test.

## Limits

The model has not seen real station records, extreme weather, or changes in rider behavior. We did not test new cities, seasonal drift or probability calibration. Review warnings before dispatching a van.

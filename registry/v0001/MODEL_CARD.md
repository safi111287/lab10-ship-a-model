# Stationwatch v0001

## Intended use

Estimate whether a bike-share station will run empty in the next hour and help an operator prioritize a manual review before dispatch.

## Model

Forest classifier; seed 42. Warning threshold: 40%.
Random forest with 80 trees and maximum depth 6. Full settings are in metadata.json.

## Data

6,000 invented station-hours with a stratified 60/20/20 split. Inputs describe time, weather, station inventory, events and restocking.
Training data fingerprint: `61eede01bdad3283dde63c830fcb820ae67275867e707d6b9f9df2f24e89e4d0`.

## Results

| Validation | Average precision | Accuracy | Recall at threshold |
| --- | ---: | ---: | ---: |
| Most common label | 0.2517 | 0.7483 | 0.0000 |
| This model | 0.7232 | 0.8317 | 0.7053 |

The test rows were scored once for the selected version only. This comparison version was evaluated on validation only.
At the 40% threshold it missed 89 empty events and raised 113 false alarms on validation.

## Limits

The model has not seen real station records, extreme weather, or changes in rider behavior. We did not test new cities, seasonal drift or probability calibration. Review warnings before dispatching a van.

# stationwatch: will this station run out of bikes?

Model card: [Stationwatch v0002](registry/v0002/MODEL_CARD.md)  
Run (PowerShell): `$env:MODEL_ROOT = "registry"; $env:MODEL_VERSION = "v0002"; conda run --no-capture-output -n lab10-ship-a-model python -m stationwatch.serve`

## What it does

Stationwatch estimates the chance that a Lakeshore Bike Share station runs out
of bikes in the next hour. It takes eight station inputs and shows a probability,
the warning threshold, and whether the prediction merits a review before
dispatching a van. The [handover report](REPORT.md) explains the evidence and limits.

## How to run it

Use Git and Conda on Windows. Run the steps below in PowerShell.

### 1. Clone the repository

Open PowerShell in the parent folder where you want the project to be saved:

```powershell
git clone https://github.com/safi111287/lab10-ship-a-model.git
cd lab10-ship-a-model
```

Run the remaining commands from this folder, where `environment.yml` and
`pyproject.toml` are located.

### 2. Create the Python 3.12 environment

```powershell
conda env create -f environment.yml
```

The environment file specifies Python 3.12 and installs the project and its
dependencies through `requirements-dev.txt`.

If the environment already exists, update it instead of recreating it:

```powershell
conda env update -n lab10-ship-a-model -f environment.yml
```

Confirm that the following command reports Python 3.12.x:

```powershell
conda run -n lab10-ship-a-model python --version
```

The remaining commands use this environment directly, so shell activation is
optional.

### 3. Reproduce the experiment results

```powershell
conda run -n lab10-ship-a-model python -m stationwatch.cli --config configs/base.yaml
```

This recreates `reports/results.csv` and `reports/final.json` and keeps the
committed model versions. The Git revision in the CSV can differ from the
bundled value of `unknown`, since it records the checkout that ran the command.

### 4. Run the checks

```powershell
conda run -n lab10-ship-a-model python -m ruff format --check .
conda run -n lab10-ship-a-model python -m ruff check .
conda run -n lab10-ship-a-model python -m pytest
```

### 5. Start the app

```powershell
$env:MODEL_ROOT = "registry"
$env:MODEL_VERSION = "v0002"
conda run --no-capture-output -n lab10-ship-a-model python -m stationwatch.serve
```

Open [Stationwatch on localhost](http://127.0.0.1:7860) and try the example
inputs. Press **Ctrl+C** in PowerShell to stop the server. To try the app
without rerunning experiments, complete steps 1 and 2 and then go directly
to step 5. The repository already includes both trained versions.

## Configuration

Defaults < YAML < `STATIONWATCH_*` environment variables < command-line
options. For example, `STATIONWATCH_THRESHOLD=0.45` overrides the YAML
threshold, and `--threshold 0.40` overrides both. Unknown settings and invalid
values fail before fitting. See [the environment template](.env.example) for
variable names; set them in the shell when needed. The app does not automatically
read a `.env` file. `configs/base.yaml` is the published experiment recipe;
`configs/forest.yaml` prioritizes the forest candidates in the sweep order.
List all command-line overrides with:

```powershell
conda run -n lab10-ship-a-model python -m stationwatch.cli --help
```

## Data and split

The supplied `bike_data.py` is unchanged. Its default generator produces
6,000 invented station-hours: 1,509 run empty and 4,491 do not. With seed 42
we stratify once into 3,600 training, 1,200 validation and 1,200 test rows.
All original candidates share the same rows. The training-row SHA-256 is
recorded with every run and saved model. The label is never an input.

## Experiments

We compare a most-common-label baseline, three logistic regressions with
different C values, and three random forests with different depths. Validation
average precision (AP) measures whether actual stockouts rank near the top of
the warning list. We treat differences of at most 0.005 from the best score as
practical ties, preferring logistic regression, then stronger regularization
within that family, or shallower depth among tied forests.

| Candidate | Validation AP |
| --- | ---: |
| Most common label | 0.2517 |
| Logistic, C = 0.01 | 0.7632 |
| Logistic, C = 0.1 | 0.7624 |
| Logistic, C = 1.0 | 0.7618 |
| Best forest, depth 6 | 0.7232 |

The three logistic candidates are effectively tied. The chosen settings produced
mean validation AP **0.7632**, range **0.7632–0.7632**, across estimator seeds
42, 43 and 44 with the split held fixed. This solver fit is deterministic, so
this checks reruns rather than variability across independent data. The chosen
model alone was scored on test: AP **0.7988**, accuracy **84.6%**, and recall
**65.6%** at the 40% warning threshold.

[Results CSV](reports/results.csv) and [final scores](reports/final.json) are
committed. Reruns append validation-only records to the ignored
`runs/runs.jsonl`.

## Versions

- [v0001](registry/v0001/MODEL_CARD.md): Best forest candidate, kept for comparison.
- [v0002](registry/v0002/MODEL_CARD.md): Selected logistic model, shipped with the app.

Each version contains a model, a card and metadata with scores, settings,
fingerprint, library versions, and the model file's SHA-256. To write two new
versions without replacing the bundled ones, add `--save-versions` to the
sweep command. Use the names it prints to select the new versions.

Only load trusted models you created or verified from this project's own
release. Joblib files are pickles. Loading a file from someone else can execute
code. The hash detects a changed file relative to the local metadata; it does
not establish who produced the file.

## Running the app

Set `MODEL_ROOT` to the registry path and `MODEL_VERSION` to the exact shipped
version, `v0002`. The app uses the requested version until you explicitly change
it and restart. An unknown version lists the available versions. The interface
checks missing values, numeric ranges and whether bikes exceed dock capacity.

See [the local app check](reports/app_check.txt) for startup, an example risk
and two error messages. Stop the running app before recreating the evidence:

```powershell
conda run --no-capture-output -n lab10-ship-a-model python -m tools.check_app
```

## Tests

```powershell
conda run -n lab10-ship-a-model python -m ruff format --check .
conda run -n lab10-ship-a-model python -m ruff check .
conda run -n lab10-ship-a-model python -m pytest
```

## Limitations

The model was fitted on invented rows, with no real stations or future season
held out. Independent station-hour rows cannot tell us how well the model
handles repeated observations from the same real station. The risk values have
not been calibrated against actual outcomes. A warning is a cue to review,
and the 40% threshold has not been optimized for dispatch costs.

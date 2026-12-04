"""Run a tracked validation sweep and optionally save two model versions."""

import argparse
import csv
import json
from dataclasses import asdict, fields, replace
from importlib.metadata import version
from pathlib import Path
from uuid import uuid4

from .config import Config, load_config
from .data import split_data
from .registry import save_version
from .tracking import RunLog, code_version
from .train import fit_model, score

TIE_MARGIN = 0.005


def configs_for_sweep(config):
    # Preserve the configured value and add two distinct alternatives per family.
    cs = list(dict.fromkeys([config.logistic_c, 0.01, 0.1, 10.0]))[:3]
    depths = list(dict.fromkeys([config.forest_depth, 3, 10, 14]))[:3]
    logistic = [replace(config, model_type="logistic", logistic_c=c) for c in cs]
    forest = [replace(config, model_type="forest", forest_depth=d) for d in depths]
    return forest + logistic if config.model_type == "forest" else logistic + forest


def _ap(run):
    return run["validation"]["average_precision"]


def _simplicity(run):
    spec = run["settings"]
    if spec["model_type"] == "logistic":
        return (0, spec["logistic_c"])
    return (1, spec["forest_depth"])


def sweep(config, output, *, save=False):
    parts = split_data(config)
    log = RunLog(config.runs_dir)
    batch = uuid4().hex
    revision = code_version()
    count = 0

    def evaluate(spec, stage):
        nonlocal count
        count += 1
        fitted = fit_model(spec, parts.train, baseline=stage == "baseline")
        record = {
            "batch": batch,
            "run_id": f"run-{count:02d}",
            "stage": stage,
            "split_seed": config.seed,
            "settings": asdict(spec),
            "data_fingerprint": parts.fingerprint,
            "code_version": revision,
            "validation": score(fitted, parts.validation, spec.threshold),
        }
        log.record(record)
        return record, fitted

    baseline, _ = evaluate(config, "baseline")
    fitted = [evaluate(spec, "candidate") for spec in configs_for_sweep(config)]
    best = log.best(batch)
    tied = [pair for pair in fitted if _ap(best) - _ap(pair[0]) <= TIE_MARGIN]
    chosen, model = min(tied, key=lambda pair: _simplicity(pair[0]))
    chosen_config = Config(**chosen["settings"])
    seeds = [(config.seed + offset) % (2**32) for offset in (0, 1, 2)]
    repeats = [
        evaluate(replace(chosen_config, seed=seed), "seed_repeat")[0] for seed in seeds
    ]
    scores = [_ap(run) for run in repeats]
    if repeats[0]["validation"] != chosen["validation"]:
        raise RuntimeError("The repeat using the original seed gave different metrics.")

    # This is the only scoring call on the held-out test partition.
    test = score(model, parts.test, chosen_config.threshold)
    final = {
        "baseline_validation": baseline["validation"],
        "validation": chosen["validation"],
        "selection_metric": "average_precision",
        "tie_margin": TIE_MARGIN,
        "top_validation_run": best["run_id"],
        "tied_runs": [run["run_id"] for run, _ in tied],
        "chosen_run": chosen["run_id"],
        "settings": chosen["settings"],
        "split_seed": config.seed,
        "data_fingerprint": parts.fingerprint,
        "seed_stability": {
            "runs": [
                {"seed": seed, "average_precision": value}
                for seed, value in zip(seeds, scores, strict=True)
            ],
            "mean": sum(scores) / len(scores),
            "min": min(scores),
            "max": max(scores),
        },
        "test": test,
    }
    if save:
        other_run, other_model = max(
            (
                pair
                for pair in fitted
                if pair[0]["settings"]["model_type"] != chosen_config.model_type
            ),
            key=lambda pair: _ap(pair[0]),
        )
        common = {
            "baseline": baseline["validation"],
            "data_fingerprint": parts.fingerprint,
            "split_seed": config.seed,
            "code_version": revision,
            "library_versions": {
                name: version(name)
                for name in (
                    "numpy",
                    "pandas",
                    "scipy",
                    "scikit-learn",
                    "joblib",
                    "PyYAML",
                    "gradio",
                )
            },
        }
        for run, estimator, metrics in [
            (other_run, other_model, None),
            (chosen, model, test),
        ]:
            saved = save_version(
                config.registry_dir,
                estimator,
                {
                    **common,
                    "run_id": run["run_id"],
                    "settings": run["settings"],
                    "validation": run["validation"],
                    "test": metrics,
                },
            )
            print(f"Saved {saved} ({run['settings']['model_type']})")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    (output / "final.json").write_text(
        json.dumps(final, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    rows = []
    for record in log.read(batch):
        rows.append(
            {
                **{
                    key: value
                    for key, value in record.items()
                    if key not in ("batch", "settings", "validation")
                },
                **record["settings"],
                **record["validation"],
            }
        )
    with (output / "results.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(
        f"Selected {chosen['run_id']} ({chosen_config.model_type}), "
        f"validation AP {_ap(chosen):.4f}"
    )
    return final


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", help="YAML settings file")
    parser.add_argument("--reports-dir", default="reports")
    parser.add_argument("--save-versions", action="store_true")
    for field in fields(Config):
        parser.add_argument(
            "--" + field.name.replace("_", "-"),
            type=type(field.default),
            default=argparse.SUPPRESS,
        )
    args = vars(parser.parse_args(argv))
    path = args.pop("config")
    output = args.pop("reports_dir")
    save = args.pop("save_versions")
    try:
        config = load_config(path, overrides=args)
    except ValueError as exc:
        parser.error(str(exc))
    sweep(config, output, save=save)


if __name__ == "__main__":
    main()

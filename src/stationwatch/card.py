"""Render the model card from the metadata saved with a version."""


def render_card(metadata):
    settings = metadata["settings"]
    baseline = metadata["baseline"]
    validation = metadata["validation"]
    test = metadata.get("test")
    results = [
        "| Validation | Average precision | Accuracy | Recall at threshold |",
        "| --- | ---: | ---: | ---: |",
        f"| Most common label | {baseline['average_precision']:.4f} | "
        f"{baseline['accuracy']:.4f} | {baseline['recall']:.4f} |",
        f"| This model | {validation['average_precision']:.4f} | "
        f"{validation['accuracy']:.4f} | {validation['recall']:.4f} |",
        "",
    ]
    if test is not None:
        results.extend(
            [
                "The held-out test rows were scored once, after this model "
                "was selected.",
                f"Test average precision: {test['average_precision']:.4f}; "
                f"accuracy: {test['accuracy']:.4f}; recall: {test['recall']:.4f}; "
                f"precision: {test['precision']:.4f}.",
                f"At the {settings['threshold']:.0%} warning threshold, it missed "
                f"{test['fn']} empty events and raised {test['fp']} false "
                "alarms on test.",
            ]
        )
    else:
        results.extend(
            [
                "The test rows were scored once for the selected version only. "
                "This comparison version was evaluated on validation only.",
                f"At the {settings['threshold']:.0%} threshold it missed "
                f"{validation['fn']} empty events and raised {validation['fp']} false "
                "alarms on validation.",
            ]
        )
    return "\n".join(
        [
            f"# Stationwatch {metadata['version']}",
            "",
            "## Intended use",
            "",
            "Estimate whether a bike-share station will run empty in the next hour "
            "and help an operator prioritize a manual review before dispatch.",
            "",
            "## Model",
            "",
            f"{settings['model_type'].capitalize()} classifier; "
            f"seed {settings['seed']}. "
            f"Warning threshold: {settings['threshold']:.0%}.",
            (
                f"Regularization C: {settings['logistic_c']}."
                if settings["model_type"] == "logistic"
                else f"Random forest with 80 trees and maximum depth "
                f"{settings['forest_depth']}."
            )
            + " Full settings are in metadata.json.",
            "",
            "## Data",
            "",
            "6,000 invented station-hours with a stratified 60/20/20 split. "
            "Inputs describe time, weather, station inventory, events and restocking.",
            f"Training data fingerprint: `{metadata['data_fingerprint']}`.",
            "",
            "## Results",
            "",
            *results,
            "",
            "## Limits",
            "",
            "The model has not seen real station records, extreme weather, or changes "
            "in rider behavior. We did not test new cities, seasonal drift or "
            "probability calibration. Review warnings before dispatching a van.",
            "",
        ]
    )

"""Serve a local, versioned station risk model through Gradio."""

import math
import os

import gradio as gr
import pandas as pd

from bike_data import FEATURES

from .registry import load_version

INPUTS = (
    ("Hour of day (5–22)", 5, 22, True),
    ("Weekday (Monday 0 to Sunday 6)", 0, 6, True),
    ("Temperature (°C)", -50, 60, False),
    ("Rainfall in the hour (mm)", 0, 100, False),
    ("Dock capacity", 1, 100, True),
    ("Bikes currently available", 0, 100, True),
    ("Nearby event (0 = no, 1 = yes)", 0, 1, True),
    ("Minutes since last restock", 0, 719, True),
)
EXAMPLE = (8, 2, 18.0, 0.0, 23, 3, 1, 480)


def validate_inputs(*values):
    if len(values) != len(FEATURES):
        raise ValueError("Provide all eight station inputs.")
    clean = {}
    for feature, (_, lower, upper, integer), value in zip(
        FEATURES, INPUTS, values, strict=True
    ):
        label = feature.replace("_", " ")
        if value is None or value == "":
            raise ValueError(f"{label.capitalize()} is required.")
        try:
            number = float(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{label.capitalize()} must be a number.") from exc
        if not math.isfinite(number) or not lower <= number <= upper:
            raise ValueError(
                f"{label.capitalize()} must be between {lower} and {upper}."
            )
        if integer and not number.is_integer():
            raise ValueError(f"{label.capitalize()} must be a whole number.")
        clean[feature] = int(number) if integer else number
    if clean["bikes_now"] > clean["capacity"]:
        raise ValueError("Bikes now cannot exceed dock capacity.")
    return pd.DataFrame([clean], columns=FEATURES)


def predict_station(model, metadata, *values):
    try:
        row = validate_inputs(*values)
    except ValueError as exc:
        return None, str(exc)
    column = list(model.classes_).index(1)
    probability = float(model.predict_proba(row)[0, column])
    threshold = metadata["settings"]["threshold"]
    warning = (
        "Review before dispatch"
        if probability >= threshold
        else "Below warning threshold"
    )
    return (
        probability,
        f"{probability:.1%} risk · {warning} · Threshold {threshold:.0%}",
    )


def build_app(model, metadata):
    version = metadata["version"]

    def predict(*values):
        return predict_station(model, metadata, *values)

    with gr.Blocks(title="Stationwatch", analytics_enabled=False) as app:
        gr.Markdown(
            f"# Stationwatch\nEstimate next-hour bike stockout risk. "
            f"Model version: **{version}**. Trained on invented station records."
        )
        inputs = [gr.Number(label=label) for label, *_ in INPUTS]
        button = gr.Button("Estimate risk", variant="primary")
        outputs = [gr.Number(label="Probability (0 to 1)"), gr.Textbox(label="Result")]
        button.click(predict, inputs, outputs, api_name="predict")
        gr.Examples([list(EXAMPLE)], inputs=inputs)
    return app


def main():
    root = os.getenv("MODEL_ROOT", "registry")
    requested = os.getenv("MODEL_VERSION", "v0002")
    try:
        model, metadata = load_version(root, requested)
    except ValueError as exc:
        raise SystemExit(f"Stationwatch cannot start: {exc}") from None
    address = "http://127.0.0.1:7860"
    print(f"Stationwatch serving {metadata['version']} at {address}", flush=True)
    build_app(model, metadata).launch(server_name="127.0.0.1", server_port=7860)


if __name__ == "__main__":
    main()

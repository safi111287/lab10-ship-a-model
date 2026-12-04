"""Create one stratified holdout split and identify its training rows."""

import hashlib
from dataclasses import dataclass

import pandas as pd
from sklearn.model_selection import train_test_split

from bike_data import FEATURES, TARGET, make_station_hours


@dataclass(frozen=True)
class Split:
    train: pd.DataFrame
    validation: pd.DataFrame
    test: pd.DataFrame
    fingerprint: str


def fingerprint(frame):
    columns = [*FEATURES, TARGET]
    csv = frame.sort_index()[columns].to_csv(index=True, lineterminator="\n")
    return hashlib.sha256(csv.encode("utf-8")).hexdigest()


def split_data(config):
    frame = make_station_hours()
    train, holdout = train_test_split(
        frame, test_size=0.4, random_state=config.seed, stratify=frame[TARGET]
    )
    validation, test = train_test_split(
        holdout, test_size=0.5, random_state=config.seed, stratify=holdout[TARGET]
    )
    train = train.sort_index()
    return Split(train, validation.sort_index(), test.sort_index(), fingerprint(train))

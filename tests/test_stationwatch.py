from dataclasses import asdict, replace

import pytest

from bike_data import TARGET
from stationwatch.config import Config, load_config
from stationwatch.data import split_data
from stationwatch.registry import load_version, save_version
from stationwatch.serve import EXAMPLE, predict_station
from stationwatch.tracking import RunLog
from stationwatch.train import fit_model, score


@pytest.mark.parametrize(
    ("use_file", "env", "overrides", "expected"),
    [
        (False, {}, {}, 42),
        (True, {}, {}, 12),
        (True, {"STATIONWATCH_SEED": "13"}, {}, 13),
        (True, {"STATIONWATCH_SEED": "13"}, {"seed": 14}, 14),
    ],
)
def test_configuration_precedence(tmp_path, use_file, env, overrides, expected):
    settings = tmp_path / "settings.yaml"
    settings.write_text("seed: 12\n", encoding="utf-8")
    assert load_config(settings if use_file else None, env, overrides).seed == expected


def test_bad_and_misspelled_settings(tmp_path):
    with pytest.raises(ValueError, match="threshold"):
        load_config(environ={"STATIONWATCH_THRESHOLD": "1.2"})
    with pytest.raises(ValueError, match="Invalid value for seed"):
        load_config(environ={"STATIONWATCH_SEED": "maybe"})
    with pytest.raises(ValueError, match="Unknown setting 'threshod'"):
        load_config(environ={"STATIONWATCH_THRESHOD": "0.4"})
    settings = tmp_path / "bad.yaml"
    settings.write_text("seed: true\n", encoding="utf-8")
    with pytest.raises(ValueError, match="seed must be"):
        load_config(settings, {}, {"seed": 42})


@pytest.fixture(scope="module")
def trained():
    config = Config(logistic_c=0.01)
    parts = split_data(config)
    model = fit_model(config, parts.train)
    baseline = fit_model(config, parts.train, baseline=True)
    metadata = {
        "settings": asdict(config),
        "validation": score(model, parts.validation, config.threshold),
        "baseline": score(baseline, parts.validation, config.threshold),
        "library_versions": {},
        "data_fingerprint": parts.fingerprint,
    }
    return config, parts, model, metadata


def test_stratified_holdout_sizes_and_nonoverlap(trained):
    _, parts, _, _ = trained
    groups = (parts.train, parts.validation, parts.test)
    assert [len(group) for group in groups] == [3600, 1200, 1200]
    assert len(set().union(*(set(group.index) for group in groups))) == 6000
    shares = [group[TARGET].mean() for group in groups]
    assert max(shares) - min(shares) < 0.002


def test_fit_and_split_are_reproducible(trained):
    config, original, _, metadata = trained
    repeat = split_data(config)
    changed = split_data(replace(config, seed=config.seed + 1))
    assert repeat.fingerprint == original.fingerprint
    assert changed.fingerprint != original.fingerprint
    repeat_model = fit_model(config, repeat.train)
    assert (
        score(repeat_model, repeat.validation, config.threshold)
        == metadata["validation"]
    )


def test_logistic_beats_most_common_label(trained):
    _, _, _, metadata = trained
    assert metadata["baseline"]["recall"] == 0
    assert metadata["validation"]["average_precision"] > (
        metadata["baseline"]["average_precision"] + 0.1
    )


def test_log_appends_and_queries_best_candidate(tmp_path):
    log = RunLog(tmp_path)
    for run_id, stage, ap in [
        ("01", "candidate", 0.60),
        ("02", "candidate", 0.71),
        ("03", "seed_repeat", 0.90),
    ]:
        log.record(
            {
                "batch": "A",
                "run_id": run_id,
                "stage": stage,
                "validation": {"average_precision": ap},
            }
        )
    reopened = RunLog(tmp_path)
    assert len(reopened.read()) == 3
    assert reopened.best("A")["run_id"] == "02"
    assert reopened.best("B") is None


def test_registry_keeps_versions_and_loads_latest(tmp_path, trained):
    _, _, model, metadata = trained
    assert save_version(tmp_path, model, metadata) == "v0001"
    model_path = tmp_path / "v0001" / "model.joblib"
    snapshot = model_path.read_bytes()
    assert save_version(tmp_path, model, metadata) == "v0002"
    assert model_path.read_bytes() == snapshot
    _, first = load_version(tmp_path, "v0001")
    _, latest = load_version(tmp_path, "latest")
    assert first["version"] == "v0001"
    assert latest["version"] == "v0002"
    with pytest.raises(ValueError, match="v9999.*Available versions: v0001, v0002"):
        load_version(tmp_path, "v9999")


def test_tampered_model_refused_before_deserialization(tmp_path, trained, monkeypatch):
    _, _, model, metadata = trained
    name = save_version(tmp_path, model, metadata)
    path = tmp_path / name / "model.joblib"
    path.write_bytes(path.read_bytes() + b"tamper")

    def unexpected_load(*args, **kwargs):
        pytest.fail("Deserialization must not run if the hash does not match")

    monkeypatch.setattr("stationwatch.registry.joblib.load", unexpected_load)
    with pytest.raises(ValueError, match="SHA-256 integrity check"):
        load_version(tmp_path, name)


def test_generated_card_has_sections_and_baseline(tmp_path, trained):
    _, _, model, metadata = trained
    name = save_version(tmp_path, model, metadata)
    card = (tmp_path / name / "MODEL_CARD.md").read_text(encoding="utf-8")
    for heading in ("Intended use", "Model", "Data", "Results", "Limits"):
        assert f"## {heading}" in card.splitlines()
    assert (
        f"| Most common label | {metadata['baseline']['average_precision']:.4f}" in card
    )
    assert "validation only" in card
    assert "false alarms" in card


def test_app_predicts_and_rejects_bad_input(trained):
    _, _, model, metadata = trained
    probability, result = predict_station(model, metadata, *EXAMPLE)
    assert 0 < probability < 1
    assert "Threshold 40%" in result
    assert predict_station(model, metadata, 23, *EXAMPLE[1:]) == (
        None,
        "Hour must be between 5 and 22.",
    )
    assert predict_station(model, metadata, None, *EXAMPLE[1:]) == (
        None,
        "Hour is required.",
    )
    assert predict_station(model, metadata, 8, 2, 18, 0, 5, 6, 0, 50) == (
        None,
        "Bikes now cannot exceed dock capacity.",
    )


import pytest

from scripts.assignment_report import summarize_errors


def test_error_directions_counts_and_rates():
    report = summarize_errors(["N1", "N1", "N2", "N2"], ["N2", "N2", "N1", "N2"])
    assert report["samples"] == 4
    assert report["errors"] == 3
    assert report["accuracy"] == 0.25
    assert report["confusions"] == [
        {"actual": "N1", "predicted": "N2", "count": 2, "rate_within_actual": 1.0},
        {"actual": "N2", "predicted": "N1", "count": 1, "rate_within_actual": 0.5},
    ]


def test_perfect_predictions_do_not_invent_confusions():
    report = summarize_errors(["N1", "N2"], ["N1", "N2"])
    assert report["errors"] == 0
    assert report["accuracy"] == 1.0
    assert report["confusions"] == []


@pytest.mark.parametrize("actual,predicted", [([], []), (["N1"], []), (["bad"], ["N1"])])
def test_invalid_report_inputs(actual, predicted):
    with pytest.raises(ValueError):
        summarize_errors(actual, predicted)


def test_report_keeps_deployment_artifacts_unchanged(large_survey_df, tmp_path, monkeypatch):
    from scripts import assignment_report as report
    from src.preprocess import SurveyPreprocessor, stratified_train_val_test_split

    raw_path = tmp_path / "raw.csv"
    large_survey_df.to_csv(raw_path, index=False)
    train, validation, test = stratified_train_val_test_split(large_survey_df)
    prep = SurveyPreprocessor().fit(train)
    for name, value in (
        ("RAW_SURVEY_PATH", raw_path), ("REPORTS_DIR", tmp_path / "reports"),
        ("MODELS_DIR", tmp_path / "models"),
        ("ID3_MODEL_PATH", tmp_path / "models" / "id3.joblib"),
    ):
        monkeypatch.setattr(report.config, name, value)
    for name, split in (("TRAIN_DATA_PATH", train), ("VAL_DATA_PATH", validation), ("TEST_DATA_PATH", test)):
        path = tmp_path / f"{name}.csv"
        prep.transform(split)[[*report.schema.FEATURE_COLUMNS, report.schema.TARGET_COLUMN]].to_csv(path, index=False)
        monkeypatch.setattr(report.config, name, path)
    monkeypatch.setattr(report.SurveyPreprocessor, "load", lambda: SurveyPreprocessor.from_dict(prep.to_dict()))
    monkeypatch.setattr(report, "MAX_BATCH_SIZE", 10)
    report.config.MODELS_DIR.mkdir()
    artifact = report.config.ID3_MODEL_PATH
    manifest = report.config.MODELS_DIR / "manifest.json"
    artifact.write_bytes(b"deployment-model-must-not-change")
    manifest.write_bytes(b"deployment-manifest-must-not-change")
    report.main()
    assert artifact.read_bytes() == b"deployment-model-must-not-change"
    assert manifest.read_bytes() == b"deployment-manifest-must-not-change"
    assert (tmp_path / "reports" / "assignment" / "id3_baseline.joblib").is_file()

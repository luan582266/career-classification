"""Kiểm thử cache artifact và các API endpoint của ứng dụng Flask."""

import pytest

pytest.importorskip("flask")

from app import create_app  # noqa: E402
from src import artifacts, schema  # noqa: E402


@pytest.fixture(scope="module")
def client():
    return create_app().test_client()


def test_artifact_cache_returns_same_object():
    first = artifacts.get_cached_artifact("id3")
    assert artifacts.get_cached_artifact("id3") is first
    assert artifacts.get_cached_artifact("id3", reload=True) is not first


def test_template_has_16_columns(client):
    response = client.get("/api/template")
    assert response.status_code == 200
    header = response.data.decode("utf-8-sig").splitlines()[0].split(",")
    assert header == schema.FEATURE_COLUMNS


def test_reports_contain_confusion_matrix(client):
    data = client.get("/api/reports").get_json()
    for report in data["reports"].values():
        assert len(report["confusion_matrix"]["matrix"]) == 4


def test_predict_rejects_invalid_and_accepts_valid(client):
    assert client.post("/api/predict", json={}).status_code == 400
    profile = {c: 3 for c in schema.NUMERIC_FEATURES}
    profile[schema.WORK_OBJECT_COL] = schema.VALID_WORK_OBJECTS[0]
    profile[schema.ENVIRONMENT_COL] = schema.VALID_ENVIRONMENTS[0]
    response = client.post("/api/predict", json=profile)
    assert response.status_code == 200
    assert response.get_json()["prediction"] in schema.VALID_TARGET_LABELS

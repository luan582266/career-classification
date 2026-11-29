
"""Kiểm thử suy luận hồ sơ và giải thích bằng mô hình được huấn luyện thật."""

from math import log

import joblib
import pandas as pd
import pytest

from src import schema
from src.id3 import ID3Classifier
from src.naive_bayes import CategoricalNaiveBayes
from src.predict import PredictionPipeline, explain_id3, explain_naive_bayes, load_pipeline
from src.preprocess import SurveyPreprocessor


# Fixture tạo bộ dữ liệu nhỏ 6 mẫu, fit sẵn SurveyPreprocessor và trả về dữ liệu để huấn luyện mô hình test.
@pytest.fixture
def training_data():
    records = []
    for score in [1, 1, 2, 4, 5, 5]:
        record = {}
        for feature in schema.NUMERIC_FEATURES:
            record[feature] = score
        for feature in schema.CATEGORICAL_FEATURES:
            record[feature] = schema.VALID_CATEGORIES[feature][0]
        records.append(record)
    frame = pd.DataFrame(records)
    preprocessor = SurveyPreprocessor()
    preprocessor.fit(frame)
    rows = preprocessor.transform(frame).to_dict(orient="records")
    labels = ["N1", "N1", "N1", "N2", "N2", "N2"]
    return frame, preprocessor, rows, labels


# Kiểm tra suy luận hồ sơ thô (gồm ô thiếu và danh mục mới), xếp hạng Top-K và lưu/nạp artifact qua load_pipeline.
@pytest.mark.parametrize("model_type", [ID3Classifier, CategoricalNaiveBayes])
def test_raw_profile_prediction_and_artifact_round_trip(training_data, tmp_path, model_type):
    frame, preprocessor, rows, labels = training_data
    model = model_type()
    model.fit(rows, labels)
    pipeline = PredictionPipeline(model, preprocessor)
    profile = frame.iloc[0].to_dict()
    profile[schema.NUMERIC_FEATURES[1]] = None
    profile[schema.CATEGORICAL_FEATURES[0]] = "Danh mục mới"

    result = pipeline.predict(profile, top_k=2)

    assert result["prediction"] == "N1"
    assert [item["label"] for item in result["top_groups"]] == ["N1", "N2"]
    assert result["top_groups"][0]["name"] == schema.CAREER_GROUP_NAMES["N1"]
    total_probability = 0
    for group in result["top_groups"]:
        total_probability += group["probability"]
    assert total_probability == pytest.approx(1)
    assert pipeline.predict(profile, top_k=99)["top_groups"] == result["top_groups"]
    model_path = tmp_path / "model.joblib"
    preprocessor_path = preprocessor.save(tmp_path / "preprocessor.json")
    joblib.dump(model, model_path)
    if model_type is ID3Classifier:
        model_name = "id3"
    else:
        model_name = "naive_bayes"
    loaded = load_pipeline(model_name, model_path=model_path, preprocessor_path=preprocessor_path)
    assert loaded.predict(profile, top_k=2) == result


# Kiểm tra hàm explain_id3 sinh đúng luật "NẾU ... THÌ ..." và ghi nhận fallback khi gặp nhánh lạ hoặc thiếu đặc trưng.
def test_id3_path_and_local_fallback():
    rows = [
        {"a": 0, "b": 0},
        {"a": 0, "b": 0},
        {"a": 0, "b": 1},
        {"a": 1, "b": 0},
        {"a": 1, "b": 1},
        {"a": 1, "b": 2},
    ]
    labels = ["N1", "N1", "N2", "N2", "N2", "N2"]
    model = ID3Classifier(["a", "b"])
    model.fit(rows, labels)

    result = explain_id3(model, {"a": 0, "b": 1})
    assert result["prediction"] == "N2"
    assert result["path"] == [{"feature": "a", "value": 0}, {"feature": "b", "value": 1}]
    expected_rule = (
        "NẾU [a = 0] VÀ [b = 1] THÌ "
        "[Nhóm nghề = N2 (Kinh doanh - Tài chính - Quản lý)]"
    )
    assert result["rule"] == expected_rule

    for record in ({"a": 0, "b": 99}, {"a": 0}):
        fallback = explain_id3(model, record)
        assert fallback["prediction"] == "N1"
        assert fallback["fallback"] is True
        assert fallback["path"] == [{"feature": "a", "value": 0}]
        assert fallback["unmatched_feature"] == "b"
        assert "nhãn đa số" in fallback["rule"]


# Kiểm tra khi cây chỉ có 1 nút lá gốc thì explain_id3 không tự bịa thêm điều kiện "NẾU".
def test_id3_leaf_explanation_has_no_invented_condition():
    model = ID3Classifier(["a"]).fit([{"a": 1}], ["N1"])
    result = explain_id3(model, {})
    assert result["path"] == []
    assert result["fallback"] is False
    assert "NẾU" not in result["rule"]


# Kiểm tra explain_naive_bayes tính đúng log-odds so với lớp á quân và chỉ đưa đặc trưng dương vào top_features.
def test_nb_log_odds_are_against_runner_up_and_only_positive_supports():
    rows = [
        {"a": 1, "b": 1, "c": 1, "d": 1},
        {"a": 1, "b": 1, "c": 1, "d": 1},
        {"a": 1, "b": 1, "c": 1, "d": 1},
        {"a": 0, "b": 0, "c": 0, "d": 0},
        {"a": 0, "b": 0, "c": 0, "d": 0},
        {"a": 0, "b": 0, "c": 0, "d": 0},
    ]
    labels = ["N1", "N1", "N1", "N2", "N2", "N2"]
    model = CategoricalNaiveBayes(["a", "b", "c", "d"])
    model.fit(rows, labels)

    result = explain_naive_bayes(model, {"a": 1, "b": 1, "c": 1, "d": 0})

    assert result["prediction"] == "N1"
    assert result["comparison_label"] == "N2"
    assert [item["feature"] for item in result["top_features"]] == ["a", "b", "c"]
    assert [item["log_odds"] for item in result["top_features"]] == pytest.approx([log(4)] * 3)
    assert result["contributions"][-1]["log_odds"] == pytest.approx(-log(4))
    assert result["log_odds"] == pytest.approx(log(16))


# Kiểm tra explain_naive_bayes xử lý an toàn giá trị chưa gặp và trường hợp mô hình chỉ học 1 lớp duy nhất.
def test_nb_unknown_values_and_single_class():
    model = CategoricalNaiveBayes(["a"]).fit([{"a": 0}, {"a": 1}], ["N1", "N2"])
    result = explain_naive_bayes(model, {"a": 99})
    assert result["top_features"] == []
    assert result["log_odds"] == pytest.approx(0)
    single_class_model = CategoricalNaiveBayes(["a"])
    single_class_model.fit([{"a": 0}], ["N1"])
    result = explain_naive_bayes(single_class_model, {})
    assert result["comparison_label"] is None
    assert result["top_features"] == []


# Kiểm tra tham số top_k không hợp lệ (<= 0, bool, float) phải báo lỗi ValueError.
@pytest.mark.parametrize("top_k", [0, -1, True, 1.5])
def test_invalid_top_k(training_data, top_k):
    frame, preprocessor, rows, labels = training_data
    pipeline = PredictionPipeline(ID3Classifier().fit(rows, labels), preprocessor)
    with pytest.raises(ValueError):
        pipeline.predict(frame.iloc[0].to_dict(), top_k=top_k)


# Kiểm tra bắt lỗi hồ sơ rỗng/sai thang điểm và lỗi truyền mô hình hoặc preprocessor chưa fit vào pipeline.
def test_profile_validation_and_unfitted_models(training_data):
    frame, preprocessor, rows, labels = training_data
    with pytest.raises(RuntimeError):
        explain_id3(ID3Classifier(["a"]), {})
    with pytest.raises(RuntimeError):
        explain_naive_bayes(CategoricalNaiveBayes(["a"]), {})
    pipeline = PredictionPipeline(ID3Classifier().fit(rows, labels), preprocessor)
    with pytest.raises(ValueError):
        pipeline.predict({})
    profile = frame.iloc[0].to_dict()
    profile[schema.NUMERIC_FEATURES[0]] = 6
    with pytest.raises(ValueError):
        pipeline.predict(profile)
    with pytest.raises(RuntimeError):
        PredictionPipeline(ID3Classifier(), preprocessor)
    with pytest.raises(RuntimeError):
        PredictionPipeline(ID3Classifier().fit(rows, labels), SurveyPreprocessor())


# Kiểm tra load_pipeline báo lỗi ValueError khi sai tên mô hình và FileNotFoundError khi thiếu tệp artifact.
def test_loading_errors(tmp_path):
    with pytest.raises(ValueError):
        load_pipeline("invalid")
    with pytest.raises(FileNotFoundError):
        load_pipeline("id3", model_path=tmp_path / "missing.joblib")


@pytest.mark.parametrize("model_type", [ID3Classifier, CategoricalNaiveBayes])
def test_batch_matches_single_and_strips_identifiers(training_data, model_type, monkeypatch):
    frame, preprocessor, rows, labels = training_data
    pipeline = PredictionPipeline(model_type().fit(rows, labels), preprocessor)
    expected = [pipeline.predict(row) for row in frame.to_dict("records")]
    supplied = frame.copy()
    supplied["MSSV"] = "must never reach preprocessing"
    supplied["Email"] = "private@example.com"
    supplied[schema.TARGET_COLUMN] = "N4"
    supplied = supplied.loc[:, supplied.columns[::-1]]
    original = supplied.copy(deep=True)
    transform = preprocessor.transform
    calls = []

    def checked_transform(data):
        calls.append(list(data.columns))
        return transform(data)

    monkeypatch.setattr(preprocessor, "transform", checked_transform)
    actual = pipeline.predict_batch(supplied)
    assert actual == expected
    assert [result["prediction"] for result in actual] == ["N1", "N1", "N1", "N2", "N2", "N2"]
    assert calls == [list(schema.FEATURE_COLUMNS)]
    assert all(result["confidence"] == result["top_groups"][0]["probability"] for result in actual)
    assert all(set(result["processed_profile"]) == set(schema.FEATURE_COLUMNS) for result in actual)
    pd.testing.assert_frame_equal(supplied, original)


def test_batch_limits_and_validation(training_data):
    frame, preprocessor, rows, labels = training_data
    pipeline = PredictionPipeline(ID3Classifier().fit(rows, labels), preprocessor)
    large = pd.concat([frame.iloc[[0]]] * 5000, ignore_index=True)
    assert len(pipeline.predict_batch(large)) == 5000
    for invalid in (frame.iloc[:0], pd.concat([large, frame.iloc[[0]]])):
        with pytest.raises(ValueError):
            pipeline.predict_batch(invalid)
    missing = schema.FEATURE_COLUMNS[0]
    with pytest.raises(ValueError, match=missing):
        pipeline.predict_batch(frame.drop(columns=missing))
    with pytest.raises(ValueError, match="trùng"):
        pipeline.predict_batch(pd.concat([frame, frame.iloc[:, [0]]], axis=1))
    with pytest.raises(TypeError):
        pipeline.predict_batch([])
    with pytest.raises(ValueError):
        pipeline.predict_batch(frame, top_k=True)
    invalid = frame.copy()
    invalid.iloc[0, 0] = 6
    with pytest.raises(ValueError):
        pipeline.predict_batch(invalid)


def test_csv_bom_reordering_missing_and_duplicate_headers(training_data, tmp_path):
    frame, preprocessor, rows, labels = training_data
    pipeline = PredictionPipeline(ID3Classifier().fit(rows, labels), preprocessor)
    path = tmp_path / "input.csv"
    frame.loc[:, frame.columns[::-1]].to_csv(path, index=False, encoding="utf-8-sig")
    assert pipeline.predict_csv(path) == pipeline.predict_batch(frame)
    frame.drop(columns=frame.columns[0]).to_csv(path, index=False)
    with pytest.raises(ValueError, match=frame.columns[0]):
        pipeline.predict_csv(path)
    path.write_text("a,a\n1,2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="trùng"):
        pipeline.predict_csv(path)
    for contents in ("", "a\n", 'a,b\n"unterminated'):
        path.write_text(contents, encoding="utf-8")
        with pytest.raises(ValueError):
            pipeline.predict_csv(path)
    path.write_bytes(b"\xff\xfe\x00")
    with pytest.raises(ValueError, match="UTF-8"):
        pipeline.predict_csv(path)
    with pytest.raises(FileNotFoundError):
        pipeline.predict_csv(tmp_path / "missing.csv")


def test_batch_missing_cells_follow_training_statistics(training_data):
    frame, preprocessor, rows, labels = training_data
    pipeline = PredictionPipeline(ID3Classifier().fit(rows, labels), preprocessor)
    missing = frame.copy()
    missing.iloc[0, 0] = float("nan")
    missing.loc[0, schema.CATEGORICAL_FEATURES[0]] = None
    assert pipeline.predict_batch(missing)[0] == pipeline.predict(missing.iloc[0].to_dict())


def test_csv_row_limit_and_uneven_records(training_data, tmp_path):
    frame, preprocessor, rows, labels = training_data
    pipeline = PredictionPipeline(ID3Classifier().fit(rows, labels), preprocessor)
    path = tmp_path / "batch.csv"
    large = pd.concat([frame.iloc[[0]]] * 5000, ignore_index=True)
    large.to_csv(path, index=False)
    assert len(pipeline.predict_csv(path)) == 5000
    pd.concat([large, frame.iloc[[0]]]).to_csv(path, index=False)
    with pytest.raises(ValueError, match="5000"):
        pipeline.predict_csv(path)
    for contents in ("a,b\n1\n", "a,b\n1,2,3\n", " a ,a\n1,2\n"):
        path.write_text(contents, encoding="utf-8")
        with pytest.raises(ValueError):
            pipeline.predict_csv(path)


def test_id3_confidence_uses_terminal_node_frequencies(training_data):
    frame, preprocessor, rows, labels = training_data
    pipeline = PredictionPipeline(ID3Classifier(max_depth=0).fit(rows, labels), preprocessor)
    result = pipeline.predict_batch(frame, top_k=1)[0]
    assert result["prediction"] == "N1"
    assert result["group_name"] == schema.CAREER_GROUP_NAMES["N1"]
    assert result["confidence"] == 0.5
    assert result["top_groups"][0]["probability"] == 0.5
    assert result["probability_kind"] == "node_class_frequency"

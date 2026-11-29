"""Unit test cho src/train.py: lưới siêu tham số, chọn cấu hình tốt nhất và quy trình huấn luyện."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from src import config, schema
from src.artifacts import file_sha256, load_manifest, load_model_artifact
from src.evaluate import evaluate_predictions
from src.id3 import ID3Classifier
from src.preprocess import SurveyPreprocessor, run_preprocessing
from src.train import (
    ID3_PARAM_GRID,
    NB_PARAM_GRID,
    GridResult,
    ModelSearchResult,
    expand_grid,
    grid_search,
    load_processed_split,
    run_training,
    select_best_model,
)


# Tạo kết quả Grid Search giả với Macro F1 cho trước để test logic chọn mô hình.
def _fake_search(name: str, macro_f1: float) -> ModelSearchResult:
    labels = list(schema.VALID_TARGET_LABELS)
    # Dự đoán đúng đủ số mẫu để Macro F1 = macro_f1 không cần thiết; thay vào đó đặt trực tiếp qua metrics.
    metrics = evaluate_predictions(labels, labels, model_name=name)
    metrics.macro_f1 = macro_f1
    return ModelSearchResult(name, {}, object(), metrics, [GridResult({}, macro_f1, macro_f1)])


# Fixture: dựng dữ liệu đã tiền xử lý (train/validation/test + preprocessor.json) trong thư mục tạm.
@pytest.fixture
def processed_dir(large_survey_df: pd.DataFrame, tmp_path: Path) -> dict[str, Path]:
    raw_path = tmp_path / "raw.csv"
    large_survey_df.to_csv(raw_path, index=False, encoding="utf-8")
    out_dir = tmp_path / "processed"
    prep_path = tmp_path / "preprocessor.json"
    run_preprocessing(raw_path, out_dir, preprocessor_path=prep_path)
    return {
        "dir": out_dir,
        "train": out_dir / "train.csv",
        "val": out_dir / "validation.csv",
        "test": out_dir / "test.csv",
        "prep": prep_path,
        "raw": raw_path,
    }


class TestParamGrids:
    # Kiểm tra lưới ID3 đúng đề bài: max_depth ∈ [4, 6, None] x min_samples_split ∈ [2, 5] = 6 cấu hình.
    def test_id3_grid_matches_specification(self) -> None:
        combos = expand_grid(ID3_PARAM_GRID)
        assert len(combos) == 6
        assert {(c["max_depth"], c["min_samples_split"]) for c in combos} == {
            (4, 2), (4, 5), (6, 2), (6, 5), (None, 2), (None, 5)
        }

    # Kiểm tra lưới Naive Bayes đúng đề bài: alpha ∈ [0.5, 1.0, 2.0].
    def test_naive_bayes_grid_matches_specification(self) -> None:
        assert expand_grid(NB_PARAM_GRID) == [{"alpha": 0.5}, {"alpha": 1.0}, {"alpha": 2.0}]

    # Kiểm tra expand_grid giữ thứ tự khai báo và xử lý lưới rỗng.
    def test_expand_grid_order_and_empty(self) -> None:
        assert expand_grid({"a": [1, 2], "b": ["x"]}) == [{"a": 1, "b": "x"}, {"a": 2, "b": "x"}]
        assert expand_grid({}) == [{}]


class TestSelection:
    # Kiểm tra mô hình có Macro F1 cao hơn thắng.
    def test_higher_macro_f1_wins(self) -> None:
        winner = select_best_model([_fake_search("id3", 0.80), _fake_search("naive_bayes", 0.90)])
        assert winner.model_name == "naive_bayes"
        winner = select_best_model([_fake_search("naive_bayes", 0.70), _fake_search("id3", 0.60)])
        assert winner.model_name == "naive_bayes"

    # Kiểm tra khi hòa Macro F1 thì ưu tiên ID3, bất kể thứ tự truyền vào.
    def test_tie_prefers_id3(self) -> None:
        assert select_best_model([_fake_search("id3", 0.9), _fake_search("naive_bayes", 0.9)]).model_name == "id3"
        assert select_best_model([_fake_search("naive_bayes", 0.9), _fake_search("id3", 0.9)]).model_name == "id3"

    # Kiểm tra chênh lệch nhỏ hơn sai số số thực được coi là hòa.
    def test_float_noise_counts_as_tie(self) -> None:
        winner = select_best_model([_fake_search("id3", 0.9), _fake_search("naive_bayes", 0.9 + 1e-15)])
        assert winner.model_name == "id3"

    # Kiểm tra báo lỗi khi không có kết quả nào để chọn.
    def test_empty_selection_raises(self) -> None:
        with pytest.raises(ValueError):
            select_best_model([])


class TestGridSearch:
    # Kiểm tra Grid Search đánh giá đủ mọi cấu hình, chọn Macro F1 cao nhất và hòa thì giữ cấu hình đứng trước.
    def test_picks_best_params_and_keeps_first_on_ties(self, processed_dir) -> None:
        prep = SurveyPreprocessor.load(processed_dir["prep"])
        train_rows, train_labels = load_processed_split(processed_dir["train"], prep)
        val_rows, val_labels = load_processed_split(processed_dir["val"], prep)

        search = grid_search("naive_bayes", NB_PARAM_GRID, train_rows, train_labels, val_rows, val_labels)

        assert [r.params for r in search.grid_results] == expand_grid(NB_PARAM_GRID)
        best_score = max(r.macro_f1 for r in search.grid_results)
        first_best = next(r for r in search.grid_results if r.macro_f1 >= best_score - 1e-12)
        assert search.best_params == first_best.params
        assert search.best_metrics.macro_f1 == pytest.approx(best_score)
        assert search.best_model.alpha == first_best.params["alpha"]

    # Kiểm tra Grid Search ID3 áp dụng đúng siêu tham số của cấu hình tốt nhất cho mô hình trả về.
    def test_id3_best_model_uses_best_params(self, processed_dir) -> None:
        prep = SurveyPreprocessor.load(processed_dir["prep"])
        train_rows, train_labels = load_processed_split(processed_dir["train"], prep)
        val_rows, val_labels = load_processed_split(processed_dir["val"], prep)

        search = grid_search("id3", ID3_PARAM_GRID, train_rows, train_labels, val_rows, val_labels)

        assert len(search.grid_results) == 6
        assert isinstance(search.best_model, ID3Classifier)
        assert search.best_model.max_depth == search.best_params["max_depth"]
        assert search.best_model.min_samples_split == search.best_params["min_samples_split"]

    # Kiểm tra tên mô hình không hợp lệ và lưới rỗng báo lỗi.
    def test_invalid_inputs(self) -> None:
        with pytest.raises(ValueError):
            grid_search("khong_co", {"a": [1]}, [], [], [], [])


class TestLoadProcessedSplit:
    # Kiểm tra đọc dữ liệu đã tiền xử lý thành bản ghi 16 đặc trưng và nhãn.
    def test_loads_records_and_labels(self, processed_dir) -> None:
        prep = SurveyPreprocessor.load(processed_dir["prep"])
        rows, labels = load_processed_split(processed_dir["train"], prep)
        assert len(rows) == len(labels) == 48
        assert set(rows[0]) == set(schema.FEATURE_COLUMNS)
        assert set(labels) == set(schema.VALID_TARGET_LABELS)

    # Kiểm tra từ chối dữ liệu thô (chưa rời rạc hóa/mã hóa) và tệp thiếu cột.
    def test_rejects_unprocessed_or_incomplete_data(self, processed_dir, tmp_path: Path) -> None:
        prep = SurveyPreprocessor.load(processed_dir["prep"])
        with pytest.raises(ValueError, match="python -m src.preprocess"):
            load_processed_split(processed_dir["raw"], prep)

        frame = pd.read_csv(processed_dir["train"]).drop(columns=[schema.TARGET_COLUMN])
        incomplete = tmp_path / "incomplete.csv"
        frame.to_csv(incomplete, index=False)
        with pytest.raises(ValueError, match="thiếu"):
            load_processed_split(incomplete, prep)

    # Kiểm tra từ chối nhãn không hợp lệ và giá trị thiếu.
    def test_rejects_bad_labels_and_missing_values(self, processed_dir, tmp_path: Path) -> None:
        prep = SurveyPreprocessor.load(processed_dir["prep"])
        frame = pd.read_csv(processed_dir["train"])

        bad_label = frame.copy()
        bad_label.loc[0, schema.TARGET_COLUMN] = "N9"
        bad_label_path = tmp_path / "bad_label.csv"
        bad_label.to_csv(bad_label_path, index=False)
        with pytest.raises(ValueError, match="Nhãn"):
            load_processed_split(bad_label_path, prep)

        with_nan = frame.copy()
        with_nan.loc[0, schema.NUMERIC_FEATURES[0]] = None
        nan_path = tmp_path / "nan.csv"
        with_nan.to_csv(nan_path, index=False)
        with pytest.raises(ValueError, match="thiếu"):
            load_processed_split(nan_path, prep)


class TestRunTraining:
    # Kiểm tra quy trình đầu-cuối: tạo 2 artifact + manifest, chọn mô hình theo Macro F1 Validation và không cần tập Test.
    def test_end_to_end_creates_artifacts_and_consistent_manifest(
        self, processed_dir, tmp_path: Path
    ) -> None:
        processed_dir["test"].unlink()  # chứng minh quá trình huấn luyện không dùng tập Test
        models_dir = tmp_path / "models"

        result = run_training(
            processed_dir["train"], processed_dir["val"], processed_dir["prep"], models_dir
        )

        assert sorted(p.name for p in models_dir.iterdir()) == [
            "id3.joblib", "manifest.json", "naive_bayes.joblib"
        ]
        manifest = load_manifest(result.manifest_path)
        assert manifest == load_manifest(models_dir / "manifest.json")
        assert manifest["selected_model"] == result.selected_model_name
        assert manifest["selection"]["metric"] == "macro_f1"
        assert manifest["selection"]["split"] == "validation"
        assert manifest["selection"]["tie_break"] == "id3"
        assert len(manifest["models"]["id3"]["grid_results"]) == 6
        assert len(manifest["models"]["naive_bayes"]["grid_results"]) == 3

        scores = manifest["selection"]["scores"]
        assert scores[manifest["selected_model"]] == pytest.approx(max(scores.values()))
        if scores["id3"] >= scores["naive_bayes"] - 1e-12:
            assert manifest["selected_model"] == "id3"  # hòa thì ưu tiên ID3

        # Mã băm trong manifest khớp tệp thật (artifact, dữ liệu, preprocessor).
        for name, path in result.artifact_paths.items():
            assert manifest["models"][name]["artifact_sha256"] == file_sha256(path)
        assert manifest["data"]["train"]["sha256"] == file_sha256(processed_dir["train"])
        assert manifest["data"]["validation"]["sha256"] == file_sha256(processed_dir["val"])
        assert manifest["preprocessor"]["sha256"] == file_sha256(processed_dir["prep"])
        assert manifest["data"]["train"]["rows"] == 48
        assert manifest["data"]["validation"]["rows"] == 16

    # Kiểm tra artifact lưu ra chứa mô hình tốt nhất: Macro F1 tính lại trên Validation bằng đúng giá trị ghi trong manifest.
    def test_saved_artifacts_reproduce_recorded_validation_scores(self, processed_dir, tmp_path: Path) -> None:
        result = run_training(
            processed_dir["train"], processed_dir["val"], processed_dir["prep"], tmp_path / "models"
        )
        prep = SurveyPreprocessor.load(processed_dir["prep"])
        val_rows, val_labels = load_processed_split(processed_dir["val"], prep)

        for name, path in result.artifact_paths.items():
            artifact = load_model_artifact(path)
            metrics = evaluate_predictions(val_labels, artifact.model.predict(val_rows), model_name=name)
            recorded = result.manifest["models"][name]["validation"]["macro_f1"]
            assert metrics.macro_f1 == pytest.approx(recorded)
            assert artifact.metadata["params"] == result.manifest["models"][name]["params"]
            assert artifact.metadata["selected"] == (name == result.selected_model_name)
            assert artifact.preprocessor.to_dict() == prep.to_dict()

    # Kiểm tra lưới siêu tham số tùy chỉnh được áp dụng và ghi vào manifest.
    def test_custom_param_grids(self, processed_dir, tmp_path: Path) -> None:
        result = run_training(
            processed_dir["train"], processed_dir["val"], processed_dir["prep"], tmp_path / "models",
            param_grids={"id3": {"max_depth": [2]}, "naive_bayes": {"alpha": [1.0]}},
        )
        assert result.manifest["param_grids"] == {"id3": {"max_depth": [2]}, "naive_bayes": {"alpha": [1.0]}}
        assert len(result.searches["id3"].grid_results) == 1
        assert result.searches["naive_bayes"].best_params == {"alpha": 1.0}

    # Kiểm tra báo lỗi khi thiếu preprocessor.json hoặc dữ liệu chưa tiền xử lý, và không tạo tệp nào.
    def test_error_cases_leave_no_outputs(self, processed_dir, tmp_path: Path) -> None:
        models_dir = tmp_path / "models"
        with pytest.raises(FileNotFoundError):
            run_training(processed_dir["train"], processed_dir["val"], tmp_path / "khong_co.json", models_dir)
        with pytest.raises(ValueError):
            run_training(processed_dir["raw"], processed_dir["val"], processed_dir["prep"], models_dir)
        assert not models_dir.exists()


class TestRealData:
    # Kiểm thử tích hợp trên dữ liệu thật data/processed (ghi ra thư mục tạm, không đụng vào models/ của dự án).
    def test_run_training_on_real_processed_data(self, tmp_path: Path) -> None:
        needed = [config.TRAIN_DATA_PATH, config.VAL_DATA_PATH, config.PREPROCESSOR_PATH]
        if not all(path.exists() for path in needed):
            pytest.skip("Chưa chạy `python -m src.preprocess` để tạo dữ liệu đã xử lý.")

        result = run_training(models_dir=tmp_path / "models")

        assert len(result.searches["id3"].grid_results) == 6
        assert len(result.searches["naive_bayes"].grid_results) == 3
        assert result.selected_model_name in {"id3", "naive_bayes"}
        assert result.manifest["data"]["train"]["rows"] == 2400
        assert result.manifest["data"]["validation"]["rows"] == 800
        for search in result.searches.values():
            assert search.best_metrics.macro_f1 > 0.5  # 4 lớp cân bằng: ngẫu nhiên chỉ khoảng 0.25

"""Unit test cho src/artifacts.py: lưu/tải tệp .joblib, kiểm tra hợp lệ và manifest.json."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import joblib
import pandas as pd
import pytest

from src import config, schema
from src.artifacts import (
    ARTIFACT_FORMAT_VERSION,
    MODEL_TYPES,
    artifact_from_payload,
    file_sha256,
    is_artifact_payload,
    load_manifest,
    load_model_artifact,
    save_manifest,
    save_model_artifact,
    schema_snapshot,
)
from src.id3 import ID3Classifier
from src.naive_bayes import CategoricalNaiveBayes
from src.predict import PredictionPipeline, load_pipeline
from src.preprocess import SurveyPreprocessor


# Fixture: bộ tiền xử lý đã fit cùng danh sách bản ghi/nhãn đã biến đổi từ dữ liệu khảo sát mẫu.
@pytest.fixture
def prepared(large_survey_df: pd.DataFrame):
    preprocessor = SurveyPreprocessor()
    clean = preprocessor.fit_transform(large_survey_df)
    rows = clean[list(schema.FEATURE_COLUMNS)].to_dict("records")
    labels = clean[schema.TARGET_COLUMN].tolist()
    return preprocessor, rows, labels


# Tạo và huấn luyện mô hình theo tên (id3 hoặc naive_bayes).
def _fit_model(name: str, rows, labels):
    if name == "id3":
        return ID3Classifier(feature_order=schema.FEATURES, max_depth=6).fit(rows, labels)
    return CategoricalNaiveBayes(feature_order=schema.FEATURES, alpha=0.5).fit(rows, labels)


# Tạo một manifest tối thiểu hợp lệ để test lưu/tải.
def _minimal_manifest() -> dict:
    return {
        "format_version": 1,
        "created_at": "2026-01-01T00:00:00+00:00",
        "selected_model": "id3",
        "selection": {"metric": "macro_f1", "split": "validation", "tie_break": "id3"},
        "models": {"id3": {"artifact": "models/id3.joblib", "params": {"max_depth": None}}},
        "data": {},
        "preprocessor": {},
        "schema": schema_snapshot(),
    }


class TestSaveLoadArtifact:
    # Kiểm tra lưu rồi tải lại cho kết quả dự đoán, bộ tiền xử lý, schema và siêu dữ liệu giống hệt.
    @pytest.mark.parametrize("model_name", ["id3", "naive_bayes"])
    def test_round_trip_preserves_model_preprocessor_schema_and_metadata(
        self, prepared, tmp_path: Path, model_name: str
    ) -> None:
        preprocessor, rows, labels = prepared
        model = _fit_model(model_name, rows, labels)
        metadata = {"params": {"max_depth": 6}, "validation_metrics": {"macro_f1": 0.9}}

        path = save_model_artifact(
            model_name, model, preprocessor, tmp_path / "models" / f"{model_name}.joblib",
            metadata=metadata,
        )
        loaded = load_model_artifact(path)

        assert path.is_file()
        assert loaded.model_name == model_name
        assert isinstance(loaded.model, MODEL_TYPES[model_name])
        assert loaded.model.predict(rows) == model.predict(rows)
        assert loaded.preprocessor.to_dict() == preprocessor.to_dict()
        assert loaded.schema == schema_snapshot()
        assert loaded.metadata == metadata
        assert loaded.format_version == ARTIFACT_FORMAT_VERSION
        assert loaded.created_at

    # Kiểm tra xác suất hậu nghiệm của Naive Bayes không đổi sau khi lưu/tải.
    def test_naive_bayes_probabilities_survive_round_trip(self, prepared, tmp_path: Path) -> None:
        preprocessor, rows, labels = prepared
        model = _fit_model("naive_bayes", rows, labels)
        path = save_model_artifact("naive_bayes", model, preprocessor, tmp_path / "nb.joblib")
        loaded = load_model_artifact(path)
        assert loaded.model.predict_proba(rows[:10]) == model.predict_proba(rows[:10])

    # Kiểm tra cây ID3 tải lại có cấu trúc (to_dict) giống hệt cây gốc.
    def test_id3_tree_structure_survives_round_trip(self, prepared, tmp_path: Path) -> None:
        preprocessor, rows, labels = prepared
        model = _fit_model("id3", rows, labels)
        path = save_model_artifact("id3", model, preprocessor, tmp_path / "id3.joblib")
        assert load_model_artifact(path).model.to_dict() == model.to_dict()

    # Kiểm tra lưu thành công không để lại tệp tạm .tmp và tự tạo thư mục cha.
    def test_save_creates_parent_dir_and_leaves_no_temp_file(self, prepared, tmp_path: Path) -> None:
        preprocessor, rows, labels = prepared
        model = _fit_model("id3", rows, labels)
        target = tmp_path / "a" / "b" / "id3.joblib"
        save_model_artifact("id3", model, preprocessor, target)
        assert sorted(p.name for p in target.parent.iterdir()) == ["id3.joblib"]

    # Kiểm tra ghi đè artifact cũ vẫn thành công và nạp ra bản mới.
    def test_save_overwrites_existing_artifact(self, prepared, tmp_path: Path) -> None:
        preprocessor, rows, labels = prepared
        model = _fit_model("id3", rows, labels)
        target = tmp_path / "id3.joblib"
        save_model_artifact("id3", model, preprocessor, target, metadata={"v": 1})
        save_model_artifact("id3", model, preprocessor, target, metadata={"v": 2})
        assert load_model_artifact(target).metadata == {"v": 2}


class TestSaveValidation:
    # Kiểm tra từ chối mô hình chưa fit, bộ tiền xử lý chưa fit, sai tên và sai loại mô hình.
    def test_rejects_unfitted_or_mismatched_inputs(self, prepared, tmp_path: Path) -> None:
        preprocessor, rows, labels = prepared
        fitted = _fit_model("id3", rows, labels)
        target = tmp_path / "x.joblib"

        with pytest.raises(RuntimeError):
            save_model_artifact("id3", ID3Classifier(feature_order=schema.FEATURES), preprocessor, target)
        with pytest.raises(RuntimeError):
            save_model_artifact(
                "naive_bayes", CategoricalNaiveBayes(feature_order=schema.FEATURES), preprocessor, target
            )
        with pytest.raises(RuntimeError):
            save_model_artifact("id3", fitted, SurveyPreprocessor(), target)
        with pytest.raises(ValueError):
            save_model_artifact("khong_co", fitted, preprocessor, target)
        with pytest.raises(TypeError):
            save_model_artifact("naive_bayes", fitted, preprocessor, target)
        assert not target.exists()

    # Kiểm tra từ chối mô hình dùng đặc trưng không có trong bộ tiền xử lý.
    def test_rejects_model_features_not_in_preprocessor(self, prepared, tmp_path: Path) -> None:
        preprocessor, _, _ = prepared
        model = ID3Classifier(["khong_ton_tai"]).fit([{"khong_ton_tai": 1}, {"khong_ton_tai": 2}], ["N1", "N2"])
        with pytest.raises(ValueError):
            save_model_artifact("id3", model, preprocessor, tmp_path / "x.joblib")


class TestLoadValidation:
    # Kiểm tra báo lỗi FileNotFoundError khi tệp artifact không tồn tại.
    def test_missing_file_raises_file_not_found(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError):
            load_model_artifact(tmp_path / "khong_ton_tai.joblib")

    # Kiểm tra tệp rác (không phải joblib) báo lỗi ValueError thay vì ngoại lệ khó hiểu.
    def test_corrupted_file_raises_value_error(self, tmp_path: Path) -> None:
        bad = tmp_path / "bad.joblib"
        bad.write_bytes(b"day khong phai tep joblib")
        with pytest.raises(ValueError, match="hỏng"):
            load_model_artifact(bad)

    # Kiểm tra joblib hợp lệ nhưng không phải gói artifact của dự án bị từ chối.
    def test_non_artifact_payloads_are_rejected(self, prepared, tmp_path: Path) -> None:
        _, rows, labels = prepared
        raw_model = tmp_path / "raw_model.joblib"
        joblib.dump(_fit_model("id3", rows, labels), raw_model)
        with pytest.raises(ValueError):
            load_model_artifact(raw_model)

        plain_dict = tmp_path / "dict.joblib"
        joblib.dump({"model": 1}, plain_dict)
        with pytest.raises(ValueError):
            load_model_artifact(plain_dict)

    # Chép artifact hợp lệ, sửa nội dung bằng hàm `mutate` rồi ghi ra tệp mới để test các lỗi cấu trúc.
    @staticmethod
    def _tampered(prepared, tmp_path: Path, mutate) -> Path:
        preprocessor, rows, labels = prepared
        source = save_model_artifact(
            "id3", _fit_model("id3", rows, labels), preprocessor, tmp_path / "source.joblib"
        )
        payload = joblib.load(source)
        mutate(payload)
        target = tmp_path / "tampered.joblib"
        joblib.dump(payload, target)
        return target

    # Kiểm tra từ chối artifact có phiên bản định dạng không được hỗ trợ.
    def test_unsupported_format_version(self, prepared, tmp_path: Path) -> None:
        path = self._tampered(prepared, tmp_path, lambda p: p.update(format_version=999))
        with pytest.raises(ValueError, match="không được hỗ trợ"):
            load_model_artifact(path)

    # Kiểm tra từ chối artifact thiếu khóa bắt buộc.
    def test_missing_required_key(self, prepared, tmp_path: Path) -> None:
        path = self._tampered(prepared, tmp_path, lambda p: p.pop("preprocessor"))
        with pytest.raises(ValueError, match="thiếu"):
            load_model_artifact(path)

    # Kiểm tra từ chối artifact có tên mô hình không khớp loại mô hình thực tế bên trong.
    def test_model_name_mismatch(self, prepared, tmp_path: Path) -> None:
        path = self._tampered(prepared, tmp_path, lambda p: p.update(model_name="naive_bayes"))
        with pytest.raises(TypeError):
            load_model_artifact(path)

    # Kiểm tra phát hiện schema trong artifact khác schema hiện tại; verify_schema=False cho phép bỏ qua.
    def test_schema_mismatch_is_detected(self, prepared, tmp_path: Path) -> None:
        def mutate(payload) -> None:
            payload["schema"]["feature_columns"] = payload["schema"]["feature_columns"][:-1]

        path = self._tampered(prepared, tmp_path, mutate)
        with pytest.raises(ValueError, match="feature_columns"):
            load_model_artifact(path)
        assert load_model_artifact(path, verify_schema=False).model_name == "id3"

    # Kiểm tra từ chối artifact có dữ liệu bộ tiền xử lý bị hỏng.
    def test_broken_preprocessor_data(self, prepared, tmp_path: Path) -> None:
        path = self._tampered(prepared, tmp_path, lambda p: p.update(preprocessor={"sai": 1}))
        with pytest.raises(ValueError, match="bộ tiền xử lý"):
            load_model_artifact(path)

    # Kiểm tra hàm nhận diện gói artifact hoạt động đúng với các kiểu dữ liệu khác nhau.
    def test_is_artifact_payload(self, prepared, tmp_path: Path) -> None:
        preprocessor, rows, labels = prepared
        path = save_model_artifact("id3", _fit_model("id3", rows, labels), preprocessor, tmp_path / "a.joblib")
        assert is_artifact_payload(joblib.load(path))
        assert not is_artifact_payload({"artifact_type": "khac"})
        assert not is_artifact_payload("chuoi")
        with pytest.raises(ValueError):
            artifact_from_payload(None)


class TestLoadPipeline:
    # Một hồ sơ thô (chưa tiền xử lý) gồm 16 đặc trưng lấy từ dòng đầu tiên của dữ liệu khảo sát.
    @staticmethod
    def _raw_profile(frame: pd.DataFrame) -> dict:
        return frame.iloc[0][list(schema.FEATURE_COLUMNS)].to_dict()

    # Kiểm tra load_pipeline dùng bộ tiền xử lý đóng gói sẵn trong artifact và cho kết quả giống pipeline dựng tay.
    @pytest.mark.parametrize("model_name", ["id3", "naive_bayes"])
    def test_bundle_pipeline_matches_direct_pipeline(
        self, prepared, large_survey_df: pd.DataFrame, tmp_path: Path, model_name: str
    ) -> None:
        preprocessor, rows, labels = prepared
        model = _fit_model(model_name, rows, labels)
        path = save_model_artifact(model_name, model, preprocessor, tmp_path / "m.joblib")

        loaded = load_pipeline(model_name, model_path=path)
        direct = PredictionPipeline(model, preprocessor)
        profile = self._raw_profile(large_survey_df)

        assert loaded.predict(profile) == direct.predict(profile)

    # Kiểm tra truyền preprocessor_path riêng vẫn được ưu tiên hơn bộ tiền xử lý đóng gói.
    def test_explicit_preprocessor_path_overrides_bundle(
        self, prepared, large_survey_df: pd.DataFrame, tmp_path: Path
    ) -> None:
        preprocessor, rows, labels = prepared
        model = _fit_model("id3", rows, labels)
        path = save_model_artifact("id3", model, preprocessor, tmp_path / "m.joblib")
        prep_path = preprocessor.save(tmp_path / "preprocessor.json")

        loaded = load_pipeline("id3", model_path=path, preprocessor_path=prep_path)
        assert loaded.predict(self._raw_profile(large_survey_df))["prediction"] in schema.VALID_TARGET_LABELS

    # Kiểm tra nạp artifact sai tên mô hình báo lỗi TypeError.
    def test_wrong_model_name_raises(self, prepared, tmp_path: Path) -> None:
        preprocessor, rows, labels = prepared
        path = save_model_artifact("id3", _fit_model("id3", rows, labels), preprocessor, tmp_path / "m.joblib")
        with pytest.raises(TypeError):
            load_pipeline("naive_bayes", model_path=path)

    # Kiểm tra tệp joblib kiểu cũ (chỉ chứa mô hình) vẫn nạp được khi có preprocessor_path.
    def test_legacy_raw_model_still_supported(
        self, prepared, large_survey_df: pd.DataFrame, tmp_path: Path
    ) -> None:
        preprocessor, rows, labels = prepared
        model = _fit_model("id3", rows, labels)
        legacy = tmp_path / "legacy.joblib"
        joblib.dump(model, legacy)
        prep_path = preprocessor.save(tmp_path / "preprocessor.json")

        pipeline = load_pipeline("id3", model_path=legacy, preprocessor_path=prep_path)
        assert pipeline.predict(self._raw_profile(large_survey_df))["prediction"] in schema.VALID_TARGET_LABELS


class TestManifest:
    # Kiểm tra lưu rồi đọc lại manifest cho kết quả giống hệt (kể cả tiếng Việt và giá trị null).
    def test_round_trip(self, tmp_path: Path) -> None:
        manifest = _minimal_manifest()
        manifest["selection"]["reason"] = "ID3 có Macro F1 cao nhất"
        path = save_manifest(manifest, tmp_path / "sub" / "manifest.json")

        assert load_manifest(path) == manifest
        assert "ID3 có Macro F1 cao nhất" in path.read_text(encoding="utf-8")
        assert sorted(p.name for p in path.parent.iterdir()) == ["manifest.json"]

    # Kiểm tra từ chối manifest thiếu khóa, sai phiên bản hoặc chọn mô hình không có trong danh sách.
    def test_validation_rejects_bad_manifests(self, tmp_path: Path) -> None:
        for key in ("selected_model", "models", "schema"):
            broken = _minimal_manifest()
            del broken[key]
            with pytest.raises(ValueError, match="thiếu"):
                save_manifest(broken, tmp_path / "m.json")

        wrong_version = _minimal_manifest() | {"format_version": 99}
        with pytest.raises(ValueError, match="không được hỗ trợ"):
            save_manifest(wrong_version, tmp_path / "m.json")

        wrong_selection = _minimal_manifest() | {"selected_model": "naive_bayes"}
        with pytest.raises(ValueError, match="selected_model"):
            save_manifest(wrong_selection, tmp_path / "m.json")

        unknown_model = _minimal_manifest()
        unknown_model["models"]["khong_co"] = {}
        with pytest.raises(ValueError, match="không hợp lệ"):
            save_manifest(unknown_model, tmp_path / "m.json")
        assert not (tmp_path / "m.json").exists()

    # Kiểm tra từ chối giá trị NaN/Infinity vì không phải JSON hợp lệ.
    def test_rejects_non_finite_numbers(self, tmp_path: Path) -> None:
        manifest = _minimal_manifest()
        manifest["selection"]["macro_f1"] = float("nan")
        with pytest.raises(ValueError):
            save_manifest(manifest, tmp_path / "m.json")
        assert not (tmp_path / "m.json").exists()

    # Kiểm tra đọc manifest báo lỗi khi tệp thiếu hoặc không phải JSON.
    def test_load_errors(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError):
            load_manifest(tmp_path / "khong_ton_tai.json")
        broken = tmp_path / "broken.json"
        broken.write_text("{khong phai json", encoding="utf-8")
        with pytest.raises(ValueError):
            load_manifest(broken)
        empty = tmp_path / "empty.json"
        empty.write_text("{}", encoding="utf-8")
        with pytest.raises(ValueError, match="thiếu"):
            load_manifest(empty)

    # Kiểm tra mã băm SHA-256 khớp với hashlib chuẩn.
    def test_file_sha256(self, tmp_path: Path) -> None:
        path = tmp_path / "data.bin"
        path.write_bytes(b"career-classification" * 100000)
        assert file_sha256(path) == hashlib.sha256(path.read_bytes()).hexdigest()


class TestRepositoryArtifacts:
    # Kiểm tra các artifact thật trong models/ nhất quán với manifest (tồn tại, đúng mã băm, nạp được).
    def test_repo_artifacts_match_manifest(self) -> None:
        if not config.MANIFEST_PATH.stat().st_size > 2:
            pytest.skip("Chưa chạy `python -m src.train` để tạo models/manifest.json")
        manifest = load_manifest(config.MANIFEST_PATH)

        assert manifest["selected_model"] in MODEL_TYPES
        for name, info in manifest["models"].items():
            artifact_path = config.BASE_DIR / info["artifact"]
            assert artifact_path.is_file()
            assert file_sha256(artifact_path) == info["artifact_sha256"]
            artifact = load_model_artifact(artifact_path)
            assert artifact.model_name == name
            assert artifact.metadata["params"] == info["params"]
        assert file_sha256(config.BASE_DIR / manifest["preprocessor"]["path"]) == manifest["preprocessor"]["sha256"]

"""Đóng gói, lưu và nạp artifact mô hình (``.joblib``) và manifest (``.json``).

Mỗi tệp ``models/<tên_mô_hình>.joblib`` là một gói tự chứa (self-contained) gồm:
    - mô hình đã fit (``ID3Classifier`` hoặc ``CategoricalNaiveBayes``);
    - bộ tiền xử lý đã fit (median, mode, bảng mã hóa danh mục), lưu dưới dạng dict;
    - ảnh chụp schema (16 đặc trưng, nhãn N1-N4) tại thời điểm huấn luyện;
    - siêu dữ liệu thực nghiệm (siêu tham số, chỉ số trên tập Validation, ...).

``models/manifest.json`` ghi lại cấu hình và mô hình được chọn cùng mã băm SHA-256
của các tệp liên quan để kiểm tra các artifact đến từ cùng một lần huấn luyện.

Lưu ý bảo mật: ``joblib`` dùng pickle, chỉ nạp artifact từ nguồn tin cậy.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import threading
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime, timezone
from importlib import metadata as importlib_metadata
from pathlib import Path
from typing import Any

import joblib

from . import config, schema
from .id3 import ID3Classifier
from .naive_bayes import CategoricalNaiveBayes
from .preprocess import SurveyPreprocessor

ARTIFACT_TYPE = "career_classification_model"
ARTIFACT_FORMAT_VERSION = 1
MANIFEST_FORMAT_VERSION = 1

# Tên mô hình hợp lệ và lớp tương ứng.
MODEL_TYPES: dict[str, type] = {
    "id3": ID3Classifier,
    "naive_bayes": CategoricalNaiveBayes,
}

_REQUIRED_PAYLOAD_KEYS = (
    "artifact_type",
    "format_version",
    "model_name",
    "model",
    "preprocessor",
    "schema",
    "metadata",
    "created_at",
)

_REQUIRED_MANIFEST_KEYS = (
    "format_version",
    "created_at",
    "selected_model",
    "selection",
    "models",
    "data",
    "preprocessor",
    "schema",
)

# Các khóa schema bắt buộc phải khớp khi nạp artifact.
_SCHEMA_COMPARED_KEYS = (
    "feature_columns",
    "numeric_features",
    "categorical_features",
    "target_column",
    "target_labels",
)


@dataclass
class ModelArtifact:
    """Nội dung của một artifact sau khi nạp và kiểm tra hợp lệ."""

    model_name: str
    model: Any
    preprocessor: SurveyPreprocessor
    schema: dict[str, Any]
    metadata: dict[str, Any] = field(default_factory=dict)
    created_at: str = ""
    format_version: int = ARTIFACT_FORMAT_VERSION


# ----------------------------------------------------------------------
# Tiện ích dùng chung
# ----------------------------------------------------------------------
# Thời điểm hiện tại theo UTC dạng chuỗi ISO 8601 (làm tròn đến giây).
def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


# Tính mã băm SHA-256 của một tệp để kiểm tra tính toàn vẹn / cùng nguồn gốc.
def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


# Đường dẫn dạng chuỗi tương đối so với thư mục gốc dự án (nếu nằm ngoài thì dùng đường dẫn tuyệt đối).
def project_relative_path(path: str | Path) -> str:
    resolved = Path(path).resolve()
    try:
        return resolved.relative_to(config.BASE_DIR).as_posix()
    except ValueError:
        return resolved.as_posix()


# Phiên bản Python và các thư viện chính, ghi vào siêu dữ liệu để tái lập thực nghiệm.
def runtime_versions() -> dict[str, str]:
    versions = {"python": sys.version.split()[0]}
    for package in ("pandas", "numpy", "scikit-learn", "joblib"):
        try:
            versions[package] = importlib_metadata.version(package)
        except importlib_metadata.PackageNotFoundError:
            versions[package] = "unknown"
    return versions


# Ảnh chụp schema hiện tại (đặc trưng, nhãn, danh mục hợp lệ) để lưu cùng mô hình.
def schema_snapshot() -> dict[str, Any]:
    return {
        "feature_columns": list(schema.FEATURE_COLUMNS),
        "numeric_features": list(schema.NUMERIC_FEATURES),
        "categorical_features": list(schema.CATEGORICAL_FEATURES),
        "target_column": schema.TARGET_COLUMN,
        "target_labels": list(schema.VALID_TARGET_LABELS),
        "valid_categories": {
            column: list(values) for column, values in schema.VALID_CATEGORIES.items()
        },
        "career_group_names": dict(schema.CAREER_GROUP_NAMES),
    }


# Ghi nội dung ra tệp tạm rồi đổi tên, tránh để lại tệp dở dang nếu quá trình ghi bị lỗi.
def _atomic_write(path: Path, writer) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = path.with_name(path.name + ".tmp")
    try:
        writer(temp_path)
        os.replace(temp_path, path)
    except BaseException:
        temp_path.unlink(missing_ok=True)
        raise


# ----------------------------------------------------------------------
# Artifact mô hình (.joblib)
# ----------------------------------------------------------------------
# Kiểm tra mô hình và bộ tiền xử lý đã fit, đúng loại và dùng đặc trưng khớp nhau.
def _validate_model_and_preprocessor(
    model_name: str, model: Any, preprocessor: SurveyPreprocessor
) -> None:
    if model_name not in MODEL_TYPES:
        raise ValueError("model_name phải là 'id3' hoặc 'naive_bayes'.")
    if not isinstance(model, MODEL_TYPES[model_name]):
        raise TypeError(f"Mô hình không thuộc loại '{model_name}'.")
    if isinstance(model, ID3Classifier):
        if model.root is None:
            raise RuntimeError("Mô hình ID3 chưa được huấn luyện.")
    elif not model.is_fitted:
        raise RuntimeError("Mô hình Naive Bayes chưa được huấn luyện.")
    if not preprocessor.is_fitted:
        raise RuntimeError("Bộ tiền xử lý chưa được fit.")
    available = set(preprocessor.numeric_features) | set(preprocessor.categorical_features)
    if not set(model.feature_order).issubset(available):
        raise ValueError("Đặc trưng của mô hình không khớp bộ tiền xử lý.")


# Đóng gói mô hình đã fit, bộ tiền xử lý, schema và siêu dữ liệu vào một tệp .joblib duy nhất.
def save_model_artifact(
    model_name: str,
    model: Any,
    preprocessor: SurveyPreprocessor,
    path: str | Path,
    *,
    metadata: Mapping[str, Any] | None = None,
) -> Path:
    _validate_model_and_preprocessor(model_name, model, preprocessor)
    payload = {
        "artifact_type": ARTIFACT_TYPE,
        "format_version": ARTIFACT_FORMAT_VERSION,
        "model_name": model_name,
        "model": model,
        "preprocessor": preprocessor.to_dict(),
        "schema": schema_snapshot(),
        "metadata": dict(metadata or {}),
        "created_at": utc_now_iso(),
    }
    out_path = Path(path)
    _atomic_write(out_path, lambda temp: joblib.dump(payload, temp, compress=3))
    return out_path


# Kiểm tra một đối tượng vừa nạp từ joblib có phải gói artifact của dự án hay không.
def is_artifact_payload(obj: Any) -> bool:
    return isinstance(obj, Mapping) and obj.get("artifact_type") == ARTIFACT_TYPE


# Báo lỗi nếu schema lưu trong artifact không khớp schema hiện tại của dự án.
def verify_schema_compatibility(stored: Mapping[str, Any]) -> None:
    current = schema_snapshot()
    for key in _SCHEMA_COMPARED_KEYS:
        if stored.get(key) != current[key]:
            raise ValueError(f"Schema của artifact không khớp schema hiện tại ở '{key}'.")


# Kiểm tra cấu trúc gói đã nạp và dựng lại ModelArtifact (mô hình + bộ tiền xử lý đã fit).
def artifact_from_payload(payload: Any, *, verify_schema: bool = True) -> ModelArtifact:
    if not is_artifact_payload(payload):
        raise ValueError("Tệp không phải artifact mô hình hợp lệ của dự án.")
    missing = [key for key in _REQUIRED_PAYLOAD_KEYS if key not in payload]
    if missing:
        raise ValueError(f"Artifact thiếu các khóa: {missing}.")
    if payload["format_version"] != ARTIFACT_FORMAT_VERSION:
        raise ValueError(
            f"Phiên bản artifact {payload['format_version']} không được hỗ trợ "
            f"(cần {ARTIFACT_FORMAT_VERSION})."
        )

    model_name = payload["model_name"]
    if model_name not in MODEL_TYPES:
        raise ValueError(f"Artifact chứa mô hình không hợp lệ: '{model_name}'.")
    model = payload["model"]
    if not isinstance(model, MODEL_TYPES[model_name]):
        raise TypeError(f"Artifact không chứa mô hình {model_name}.")

    try:
        preprocessor = SurveyPreprocessor.from_dict(payload["preprocessor"])
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError("Dữ liệu bộ tiền xử lý trong artifact bị lỗi.") from error

    stored_schema = dict(payload["schema"])
    if verify_schema:
        verify_schema_compatibility(stored_schema)
    _validate_model_and_preprocessor(model_name, model, preprocessor)

    return ModelArtifact(
        model_name=model_name,
        model=model,
        preprocessor=preprocessor,
        schema=stored_schema,
        metadata=dict(payload["metadata"]),
        created_at=str(payload["created_at"]),
        format_version=int(payload["format_version"]),
    )


# Nạp artifact .joblib từ đĩa, kiểm tra hợp lệ và trả về ModelArtifact.
def load_model_artifact(path: str | Path, *, verify_schema: bool = True) -> ModelArtifact:
    in_path = Path(path)
    if not in_path.is_file():
        raise FileNotFoundError(f"Không tìm thấy artifact: {in_path}")
    try:
        payload = joblib.load(in_path)
    except Exception as error:  # joblib/pickle có thể ném nhiều loại lỗi với tệp hỏng
        raise ValueError(f"Không thể đọc artifact (tệp hỏng?): {in_path}") from error
    return artifact_from_payload(payload, verify_schema=verify_schema)


# ----------------------------------------------------------------------
# Manifest (.json)
# ----------------------------------------------------------------------
# Kiểm tra manifest có đủ khóa bắt buộc, đúng phiên bản và mô hình được chọn có trong danh sách mô hình.
def validate_manifest(manifest: Any) -> None:
    if not isinstance(manifest, Mapping):
        raise ValueError("Manifest phải là một đối tượng JSON.")
    missing = [key for key in _REQUIRED_MANIFEST_KEYS if key not in manifest]
    if missing:
        raise ValueError(f"Manifest thiếu các khóa: {missing}.")
    if manifest["format_version"] != MANIFEST_FORMAT_VERSION:
        raise ValueError(f"Phiên bản manifest {manifest['format_version']} không được hỗ trợ.")
    models = manifest["models"]
    if not isinstance(models, Mapping) or not models:
        raise ValueError("Manifest phải liệt kê ít nhất một mô hình.")
    unknown = [name for name in models if name not in MODEL_TYPES]
    if unknown:
        raise ValueError(f"Manifest chứa mô hình không hợp lệ: {unknown}.")
    if manifest["selected_model"] not in models:
        raise ValueError("selected_model không nằm trong danh sách mô hình của manifest.")


# Ghi manifest ra tệp JSON (UTF-8) sau khi kiểm tra hợp lệ; từ chối NaN/Infinity.
def save_manifest(manifest: Mapping[str, Any], path: str | Path = config.MANIFEST_PATH) -> Path:
    validate_manifest(manifest)
    text = json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False)
    out_path = Path(path)
    _atomic_write(out_path, lambda temp: temp.write_text(text + "\n", encoding="utf-8"))
    return out_path


# Đọc manifest từ tệp JSON và kiểm tra hợp lệ.
def load_manifest(path: str | Path = config.MANIFEST_PATH) -> dict[str, Any]:
    in_path = Path(path)
    if not in_path.is_file():
        raise FileNotFoundError(f"Không tìm thấy manifest: {in_path}")
    manifest = json.loads(in_path.read_text(encoding="utf-8"))
    validate_manifest(manifest)
    return manifest


# ----------------------------------------------------------------------
# Bộ nhớ đệm (caching): nạp sẵn artifact lúc khởi động, không đọc lại đĩa mỗi request
# ----------------------------------------------------------------------
_CACHE_LOCK = threading.RLock()
_ARTIFACT_CACHE: dict[str, ModelArtifact] = {}
# Cache JSON báo cáo: khóa là đường dẫn, giá trị là (mtime_ns, kích thước, dữ liệu).
_JSON_CACHE: dict[str, tuple[int, int, Any]] = {}


# Đường dẫn artifact mặc định của một mô hình ('id3' hoặc 'naive_bayes').
def default_model_path(model_name: str) -> Path:
    if model_name == "id3":
        return config.ID3_MODEL_PATH
    if model_name == "naive_bayes":
        return config.NAIVE_BAYES_MODEL_PATH
    raise ValueError("model_name phải là 'id3' hoặc 'naive_bayes'.")


# Lấy artifact từ cache; chỉ đọc đĩa lần đầu (hoặc khi reload=True). An toàn với nhiều luồng.
def get_cached_artifact(
    model_name: str, path: str | Path | None = None, *, reload: bool = False
) -> ModelArtifact:
    resolved = Path(path) if path is not None else default_model_path(model_name)
    key = f"{model_name}:{resolved.resolve()}"
    if not reload:
        cached = _ARTIFACT_CACHE.get(key)
        if cached is not None:
            return cached
    with _CACHE_LOCK:
        if not reload and key in _ARTIFACT_CACHE:
            return _ARTIFACT_CACHE[key]
        artifact = load_model_artifact(resolved)
        if artifact.model_name != model_name:
            raise TypeError(f"Artifact không chứa mô hình {model_name}.")
        _ARTIFACT_CACHE[key] = artifact
        return artifact


# Nạp sẵn các mô hình vào bộ nhớ lúc khởi động ứng dụng. Mô hình lỗi/thiếu được ghi vào `errors`.
def preload_artifacts(
    model_names: tuple[str, ...] = tuple(MODEL_TYPES), *, reload: bool = False
) -> tuple[dict[str, ModelArtifact], dict[str, str]]:
    loaded: dict[str, ModelArtifact] = {}
    errors: dict[str, str] = {}
    for name in model_names:
        try:
            loaded[name] = get_cached_artifact(name, reload=reload)
        except (OSError, ValueError, TypeError, RuntimeError) as error:
            errors[name] = str(error)
    return loaded, errors


# Xóa toàn bộ cache (dùng cho test hoặc khi huấn luyện lại mô hình).
def clear_artifact_cache() -> None:
    with _CACHE_LOCK:
        _ARTIFACT_CACHE.clear()
        _JSON_CACHE.clear()


# Đọc tệp JSON báo cáo, chỉ đọc lại khi tệp thay đổi (so sánh mtime và kích thước).
def read_json_cached(path: str | Path) -> Any:
    in_path = Path(path)
    if not in_path.is_file():
        raise FileNotFoundError(f"Không tìm thấy tệp JSON: {in_path}")
    stat = in_path.stat()
    key = str(in_path.resolve())
    cached = _JSON_CACHE.get(key)
    if cached is not None and cached[0] == stat.st_mtime_ns and cached[1] == stat.st_size:
        return cached[2]
    with _CACHE_LOCK:
        data = json.loads(in_path.read_text(encoding="utf-8-sig"))
        _JSON_CACHE[key] = (stat.st_mtime_ns, stat.st_size, data)
        return data

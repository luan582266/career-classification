"""Huấn luyện ID3 và Naive Bayes bằng Grid Search, chọn cấu hình tốt nhất và lưu artifact.

Quy trình (``python -m src.train``):
    0. Cố định seed (``config.RANDOM_SEED = 42``) rồi chạy tiền xử lý từ ``data/raw/survey.csv``
       (chia 60/20/20 phân tầng, fit preprocessor chỉ trên Train). Dùng ``--skip-preprocess``
       để bỏ qua bước này và huấn luyện trực tiếp trên ``data/processed/``.
    1. Đọc ``data/processed/train.csv`` và ``validation.csv`` (đã tiền xử lý) cùng bộ tiền
       xử lý đã fit ``models/preprocessor.json``. Tập Test **không** được dùng ở bước này.
    2. Grid Search trên tập Train, chấm điểm bằng Macro F1 trên tập Validation:
         - ID3: ``max_depth`` ∈ [4, 6, None], ``min_samples_split`` ∈ [2, 5]
         - Naive Bayes: ``alpha`` ∈ [0.5, 1.0, 2.0]
       Trong cùng một lưới, cấu hình xuất hiện trước được giữ lại khi hòa điểm.
    3. Chọn mô hình tốt nhất giữa ID3 và Naive Bayes theo Macro F1 trên Validation;
       nếu hòa thì ưu tiên ID3.
    4. Lưu ``models/id3.joblib``, ``models/naive_bayes.joblib`` (mô hình tốt nhất của từng
       thuật toán, đóng gói cùng bộ tiền xử lý, schema và siêu dữ liệu) và
       ``models/manifest.json`` (cấu hình + mô hình được chọn).

Kiểm tra bổ sung:
    - ``python -m src.train --verify-reproducibility``: chạy lại toàn bộ luồng từ dữ liệu
      raw trong các tiến trình độc lập với ``seed=42`` và kiểm tra tái lập 100%.
    - ``python -m src.train --benchmark``: đo thời gian suy luận đơn lẻ (< 50 ms) và dự
      đoán tệp 5.000 dòng (< 2 s).
"""

from __future__ import annotations

import argparse
import copy
import gc
import json
import os
import random
import statistics
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from itertools import product
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from . import config, schema
from .artifacts import (
    MANIFEST_FORMAT_VERSION,
    file_sha256,
    load_model_artifact,
    project_relative_path,
    runtime_versions,
    save_manifest,
    save_model_artifact,
    schema_snapshot,
    utc_now_iso,
)
from .data_io import read_csv_safe
from .evaluate import EvaluationMetrics, evaluate_predictions
from .id3 import ID3Classifier
from .naive_bayes import CategoricalNaiveBayes
from .predict import PredictionPipeline
from .preprocess import SCORE_BINS, UNKNOWN_CATEGORY_CODE, SurveyPreprocessor, run_preprocessing

# Lưới siêu tham số theo yêu cầu đề bài.
ID3_PARAM_GRID: dict[str, list[Any]] = {
    "max_depth": [4, 6, None],
    "min_samples_split": [2, 5],
}
NB_PARAM_GRID: dict[str, list[Any]] = {
    "alpha": [0.5, 1.0, 2.0],
}

SELECTION_METRIC = "macro_f1"
TIE_BREAK_MODEL = "id3"
_EPSILON = 1e-12

Record = dict[str, Any]


@dataclass
class GridResult:
    """Kết quả của một cấu hình siêu tham số trên tập Validation."""

    params: dict[str, Any]
    macro_f1: float
    accuracy: float

    # Chuyển kết quả sang dict để ghi JSON.
    def to_dict(self) -> dict[str, Any]:
        return {"params": dict(self.params), "macro_f1": self.macro_f1, "accuracy": self.accuracy}


@dataclass
class ModelSearchResult:
    """Kết quả Grid Search của một thuật toán: cấu hình tốt nhất và toàn bộ bảng điểm."""

    model_name: str
    best_params: dict[str, Any]
    best_model: Any
    best_metrics: EvaluationMetrics
    grid_results: list[GridResult] = field(default_factory=list)


@dataclass
class TrainingResult:
    """Kết quả toàn bộ quá trình huấn luyện."""

    selected_model_name: str
    searches: dict[str, ModelSearchResult]
    manifest: dict[str, Any]
    artifact_paths: dict[str, Path]
    manifest_path: Path


# Tạo mô hình ID3 với đặc trưng theo schema và các siêu tham số của một cấu hình lưới.
def _make_id3(params: Mapping[str, Any]) -> ID3Classifier:
    return ID3Classifier(feature_order=schema.FEATURES, **params)


# Tạo mô hình Categorical Naive Bayes với đặc trưng theo schema và hệ số làm trơn alpha.
def _make_naive_bayes(params: Mapping[str, Any]) -> CategoricalNaiveBayes:
    return CategoricalNaiveBayes(feature_order=schema.FEATURES, **params)


MODEL_FACTORIES: dict[str, Callable[[Mapping[str, Any]], Any]] = {
    "id3": _make_id3,
    "naive_bayes": _make_naive_bayes,
}
PARAM_GRIDS: dict[str, dict[str, list[Any]]] = {
    "id3": ID3_PARAM_GRID,
    "naive_bayes": NB_PARAM_GRID,
}


# Liệt kê mọi tổ hợp siêu tham số của lưới (tích Descartes theo đúng thứ tự khai báo).
def expand_grid(param_grid: Mapping[str, Sequence[Any]]) -> list[dict[str, Any]]:
    names = list(param_grid)
    return [dict(zip(names, values)) for values in product(*(param_grid[n] for n in names))]


# Đọc tập dữ liệu đã tiền xử lý thành (danh sách bản ghi, danh sách nhãn) và kiểm tra khớp với preprocessor.
def load_processed_split(
    path: str | Path, preprocessor: SurveyPreprocessor
) -> tuple[list[Record], list[str]]:
    frame = read_csv_safe(path, validate=False)
    expected = [*schema.FEATURE_COLUMNS, schema.TARGET_COLUMN]
    missing = [column for column in expected if column not in frame.columns]
    if missing:
        raise ValueError(f"Tệp {path} thiếu các cột: {missing}.")
    frame = frame[expected]
    if frame.empty:
        raise ValueError(f"Tệp {path} không có bản ghi nào.")
    if frame.isna().any().any():
        raise ValueError(f"Tệp {path} còn giá trị thiếu; hãy chạy `python -m src.preprocess`.")

    hint = "Dữ liệu chưa được tiền xử lý đúng cách; hãy chạy `python -m src.preprocess`."
    for column in schema.NUMERIC_FEATURES:
        if not set(frame[column].unique()) <= set(SCORE_BINS):
            raise ValueError(f"Cột '{column}' trong {path} không phải low/medium/high. {hint}")
    for column in schema.CATEGORICAL_FEATURES:
        allowed = set(preprocessor.category_mappings_[column].values()) | {UNKNOWN_CATEGORY_CODE}
        if not set(frame[column].unique()) <= allowed:
            raise ValueError(f"Cột '{column}' trong {path} không khớp bộ tiền xử lý. {hint}")
    invalid_labels = sorted(set(frame[schema.TARGET_COLUMN]) - set(schema.VALID_TARGET_LABELS))
    if invalid_labels:
        raise ValueError(f"Nhãn không hợp lệ trong {path}: {invalid_labels}")

    rows = frame[list(schema.FEATURE_COLUMNS)].to_dict("records")
    labels = frame[schema.TARGET_COLUMN].tolist()
    return rows, labels


# Chạy Grid Search cho một thuật toán: fit trên Train, chấm Macro F1 trên Validation, giữ cấu hình tốt nhất.
def grid_search(
    model_name: str,
    param_grid: Mapping[str, Sequence[Any]],
    train_rows: Sequence[Record],
    train_labels: Sequence[str],
    val_rows: Sequence[Record],
    val_labels: Sequence[str],
) -> ModelSearchResult:
    if model_name not in MODEL_FACTORIES:
        raise ValueError("model_name phải là 'id3' hoặc 'naive_bayes'.")
    factory = MODEL_FACTORIES[model_name]

    grid_results: list[GridResult] = []
    best: tuple[Any, EvaluationMetrics, GridResult] | None = None
    for params in expand_grid(param_grid):
        model = factory(params).fit(train_rows, train_labels)
        metrics = evaluate_predictions(val_labels, model.predict(val_rows), model_name=model_name)
        result = GridResult(params, metrics.macro_f1, metrics.accuracy)
        grid_results.append(result)
        # Chỉ thay thế khi tốt hơn rõ rệt, nên khi hòa cấu hình đứng trước được giữ lại.
        if best is None or result.macro_f1 > best[2].macro_f1 + _EPSILON:
            best = (model, metrics, result)

    if best is None:
        raise ValueError("Lưới siêu tham số rỗng.")
    return ModelSearchResult(
        model_name=model_name,
        best_params=dict(best[2].params),
        best_model=best[0],
        best_metrics=best[1],
        grid_results=grid_results,
    )


# Chọn mô hình tốt nhất giữa các thuật toán theo Macro F1 trên Validation; hòa thì ưu tiên ID3.
def select_best_model(searches: Sequence[ModelSearchResult]) -> ModelSearchResult:
    if not searches:
        raise ValueError("Cần ít nhất một kết quả Grid Search để chọn mô hình.")
    ordered = sorted(searches, key=lambda search: search.model_name != TIE_BREAK_MODEL)
    winner = ordered[0]
    for candidate in ordered[1:]:
        if candidate.best_metrics.macro_f1 > winner.best_metrics.macro_f1 + _EPSILON:
            winner = candidate
    return winner


# Mô tả bằng tiếng Việt lý do chọn mô hình, ghi vào manifest.
def _selection_reason(winner: ModelSearchResult, searches: Sequence[ModelSearchResult]) -> str:
    scores = {s.model_name: s.best_metrics.macro_f1 for s in searches}
    others = [name for name in scores if name != winner.model_name]
    if others and all(abs(scores[winner.model_name] - scores[n]) <= _EPSILON for n in others):
        return (
            f"Macro F1 trên Validation hòa nhau ({scores[winner.model_name]:.4f}); "
            f"ưu tiên {TIE_BREAK_MODEL}."
        )
    return f"{winner.model_name} có Macro F1 cao nhất trên Validation ({scores[winner.model_name]:.4f})."


# Cố định seed ngẫu nhiên toàn cục (Python random và NumPy) để tái lập kết quả 100%.
def set_global_seed(seed: int = config.RANDOM_SEED) -> int:
    random.seed(seed)
    np.random.seed(seed)
    return seed


# Chạy toàn bộ quy trình huấn luyện: Grid Search, chọn mô hình, lưu 2 artifact .joblib và manifest.json.
def run_training(
    train_path: str | Path = config.TRAIN_DATA_PATH,
    val_path: str | Path = config.VAL_DATA_PATH,
    preprocessor_path: str | Path = config.PREPROCESSOR_PATH,
    models_dir: str | Path = config.MODELS_DIR,
    *,
    param_grids: Mapping[str, Mapping[str, Sequence[Any]]] | None = None,
    seed: int = config.RANDOM_SEED,
) -> TrainingResult:
    set_global_seed(seed)
    grids = dict(PARAM_GRIDS if param_grids is None else param_grids)
    preprocessor = SurveyPreprocessor.load(preprocessor_path)
    train_rows, train_labels = load_processed_split(train_path, preprocessor)
    val_rows, val_labels = load_processed_split(val_path, preprocessor)

    searches = {
        name: grid_search(name, grids[name], train_rows, train_labels, val_rows, val_labels)
        for name in MODEL_FACTORIES
    }
    winner = select_best_model(list(searches.values()))

    out_dir = Path(models_dir)
    artifact_paths = {
        "id3": out_dir / config.ID3_MODEL_PATH.name,
        "naive_bayes": out_dir / config.NAIVE_BAYES_MODEL_PATH.name,
    }
    manifest_path = out_dir / config.MANIFEST_PATH.name

    models_info: dict[str, Any] = {}
    for name, search in searches.items():
        validation = search.best_metrics.to_dict()
        grid_dump = [result.to_dict() for result in search.grid_results]
        save_model_artifact(
            name,
            search.best_model,
            preprocessor,
            artifact_paths[name],
            metadata={
                "params": search.best_params,
                "selection_metric": SELECTION_METRIC,
                "validation_metrics": validation,
                "grid_results": grid_dump,
                "train_rows": len(train_rows),
                "validation_rows": len(val_rows),
                "random_seed": seed,
                "selected": name == winner.model_name,
            },
        )
        models_info[name] = {
            "artifact": project_relative_path(artifact_paths[name]),
            "artifact_sha256": file_sha256(artifact_paths[name]),
            "params": search.best_params,
            "validation": validation,
            "grid_results": grid_dump,
        }

    manifest = {
        "format_version": MANIFEST_FORMAT_VERSION,
        "created_at": utc_now_iso(),
        "selected_model": winner.model_name,
        "selection": {
            "metric": SELECTION_METRIC,
            "split": "validation",
            "tie_break": TIE_BREAK_MODEL,
            "scores": {name: s.best_metrics.macro_f1 for name, s in searches.items()},
            "selected_params": winner.best_params,
            "reason": _selection_reason(winner, list(searches.values())),
            "note": "Tập Test không được dùng khi huấn luyện hoặc chọn mô hình.",
        },
        "param_grids": {name: {k: list(v) for k, v in grid.items()} for name, grid in grids.items()},
        "models": models_info,
        "data": {
            "train": {
                "path": project_relative_path(train_path),
                "rows": len(train_rows),
                "sha256": file_sha256(train_path),
            },
            "validation": {
                "path": project_relative_path(val_path),
                "rows": len(val_rows),
                "sha256": file_sha256(val_path),
            },
        },
        "preprocessor": {
            "path": project_relative_path(preprocessor_path),
            "sha256": file_sha256(preprocessor_path),
        },
        "schema": schema_snapshot(),
        "random_seed": seed,
        "environment": runtime_versions(),
    }
    save_manifest(manifest, manifest_path)

    return TrainingResult(
        selected_model_name=winner.model_name,
        searches=searches,
        manifest=manifest,
        artifact_paths=artifact_paths,
        manifest_path=manifest_path,
    )


# Chạy toàn bộ luồng từ dữ liệu raw: tiền xử lý + chia 60/20/20 -> huấn luyện Grid Search -> lưu artifact và manifest.
def run_full_pipeline(
    raw_path: str | Path = config.RAW_SURVEY_PATH,
    processed_dir: str | Path = config.PROCESSED_DATA_DIR,
    preprocessor_path: str | Path = config.PREPROCESSOR_PATH,
    models_dir: str | Path = config.MODELS_DIR,
    *,
    param_grids: Mapping[str, Mapping[str, Sequence[Any]]] | None = None,
    seed: int = config.RANDOM_SEED,
) -> TrainingResult:
    set_global_seed(seed)
    proc_dir = Path(processed_dir)
    run_preprocessing(
        raw_path=raw_path,
        output_dir=proc_dir,
        preprocessor_path=preprocessor_path,
        random_state=seed,
    )
    return run_training(
        train_path=proc_dir / config.TRAIN_DATA_PATH.name,
        val_path=proc_dir / config.VAL_DATA_PATH.name,
        preprocessor_path=preprocessor_path,
        models_dir=models_dir,
        param_grids=param_grids,
        seed=seed,
    )


# Chuẩn hóa manifest trước khi so khớp tái lập: loại bỏ timestamp và đường dẫn thư mục tạm.
def normalize_manifest_for_comparison(manifest: Mapping[str, Any]) -> dict[str, Any]:
    normalized = copy.deepcopy(dict(manifest))
    normalized.pop("created_at", None)
    for model_info in normalized.get("models", {}).values():
        if isinstance(model_info, dict):
            # File .joblib đóng gói kèm trường created_at nên SHA-256 thay đổi theo giây.
            model_info.pop("artifact_sha256", None)
            if "artifact" in model_info:
                model_info["artifact"] = Path(str(model_info["artifact"])).name
    for split_info in normalized.get("data", {}).values():
        if isinstance(split_info, dict) and "path" in split_info:
            split_info["path"] = Path(str(split_info["path"])).name
    prep_info = normalized.get("preprocessor")
    if isinstance(prep_info, dict) and "path" in prep_info:
        prep_info["path"] = Path(str(prep_info["path"])).name
    return normalized


# Kiểm tra tính tái lập 100%: chạy lại toàn bộ luồng `python -m src.train` từ dữ liệu raw trong tiến trình độc lập.
def verify_reproducibility(
    raw_path: str | Path = config.RAW_SURVEY_PATH,
    *,
    seed: int = config.RANDOM_SEED,
    repeats: int = config.REPRODUCIBILITY_REPEATS,
    reference_manifest_path: str | Path | None = config.MANIFEST_PATH,
) -> dict[str, Any]:
    if repeats < 2:
        raise ValueError("repeats phải >= 2 để đối chiếu tái lập giữa các lần chạy.")

    runs: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="repro_train_") as tmp_root:
        root_path = Path(tmp_root)
        env = os.environ.copy()
        env["PYTHONHASHSEED"] = str(seed)

        for idx in range(1, repeats + 1):
            run_dir = root_path / f"run_{idx}"
            proc_dir = run_dir / "processed"
            models_dir = run_dir / "models"
            prep_path = models_dir / config.PREPROCESSOR_PATH.name

            cmd = [
                sys.executable,
                "-m",
                "src.train",
                "--raw-path",
                str(Path(raw_path).resolve()),
                "--processed-dir",
                str(proc_dir),
                "--preprocessor-path",
                str(prep_path),
                "--models-dir",
                str(models_dir),
                "--seed",
                str(seed),
            ]
            completed = subprocess.run(
                cmd,
                cwd=str(config.BASE_DIR),
                env=env,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                check=False,
            )
            if completed.returncode != 0:
                raise RuntimeError(
                    f"Lần chạy tái lập #{idx} thất bại (exit={completed.returncode}):\n"
                    f"{completed.stderr or completed.stdout}"
                )

            manifest_file = models_dir / config.MANIFEST_PATH.name
            manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
            prep = SurveyPreprocessor.load(prep_path)
            val_rows, _ = load_processed_split(proc_dir / config.VAL_DATA_PATH.name, prep)
            test_rows, _ = load_processed_split(proc_dir / config.TEST_DATA_PATH.name, prep)

            model_checks: dict[str, Any] = {}
            for name in MODEL_FACTORIES:
                artifact_file = models_dir / (
                    config.ID3_MODEL_PATH.name if name == "id3" else config.NAIVE_BAYES_MODEL_PATH.name
                )
                artifact = load_model_artifact(artifact_file)
                model_checks[name] = {
                    "metadata": artifact.metadata,
                    "preprocessor": artifact.preprocessor.to_dict(),
                    "val_predictions": artifact.model.predict(val_rows),
                    "test_predictions": artifact.model.predict(test_rows),
                }

            runs.append({
                "run": idx,
                "file_hashes": {
                    "train.csv": file_sha256(proc_dir / config.TRAIN_DATA_PATH.name),
                    "validation.csv": file_sha256(proc_dir / config.VAL_DATA_PATH.name),
                    "test.csv": file_sha256(proc_dir / config.TEST_DATA_PATH.name),
                    "preprocessor.json": file_sha256(prep_path),
                },
                "manifest": manifest,
                "normalized_manifest": normalize_manifest_for_comparison(manifest),
                "models": model_checks,
            })

    baseline = runs[0]
    hashes_match = all(r["file_hashes"] == baseline["file_hashes"] for r in runs[1:])
    manifest_match = all(
        r["normalized_manifest"] == baseline["normalized_manifest"] for r in runs[1:]
    )
    models_match = all(r["models"] == baseline["models"] for r in runs[1:])

    reference_match: bool | None = None
    if reference_manifest_path is not None and Path(reference_manifest_path).is_file():
        ref_manifest = json.loads(Path(reference_manifest_path).read_text(encoding="utf-8"))
        reference_match = (
            normalize_manifest_for_comparison(ref_manifest) == baseline["normalized_manifest"]
        )

    reproducible = hashes_match and manifest_match and models_match and (reference_match is not False)
    base_manifest = baseline["manifest"]
    return {
        "reproducible": reproducible,
        "seed": seed,
        "repeats": repeats,
        "checks": {
            "processed_and_preprocessor_sha256_match": hashes_match,
            "manifest_exact_match": manifest_match,
            "model_metadata_and_predictions_match": models_match,
            "matches_saved_manifest": reference_match,
        },
        "file_hashes": baseline["file_hashes"],
        "selected_model": base_manifest["selected_model"],
        "selection_scores": base_manifest["selection"]["scores"],
        "selected_params": base_manifest["selection"]["selected_params"],
    }


# Tính phân vị (percentile) bằng nội suy tuyến tính trên danh sách đã sắp xếp.
def _percentile(sorted_values: Sequence[float], pct: float) -> float:
    if not sorted_values:
        return 0.0
    if len(sorted_values) == 1:
        return float(sorted_values[0])
    pos = (len(sorted_values) - 1) * (pct / 100.0)
    low = int(pos)
    high = min(low + 1, len(sorted_values) - 1)
    weight = pos - low
    return float(sorted_values[low] * (1.0 - weight) + sorted_values[high] * weight)


# Đo thời gian suy luận đơn lẻ (< 50 ms) và dự đoán cả tệp 5.000 dòng (< 2 s) cho ID3 và Naive Bayes.
def benchmark_latency(
    raw_path: str | Path = config.RAW_SURVEY_PATH,
    models_dir: str | Path = config.MODELS_DIR,
    *,
    single_repeats: int = config.SINGLE_BENCHMARK_REPEATS,
    batch_rows: int = config.BATCH_BENCHMARK_ROWS,
    batch_repeats: int = config.BATCH_BENCHMARK_REPEATS,
    single_max_ms: float = config.SINGLE_PREDICTION_MAX_MS,
    batch_max_s: float = config.BATCH_PREDICTION_MAX_S,
    seed: int = config.RANDOM_SEED,
) -> dict[str, Any]:
    raw_df = read_csv_safe(raw_path, validate=False)
    feature_df = raw_df[list(schema.FEATURE_COLUMNS)].reset_index(drop=True)

    single_sample = feature_df.sample(
        n=single_repeats, replace=single_repeats > len(feature_df), random_state=seed
    )
    single_profiles = single_sample.to_dict("records")

    batch_sample = feature_df.sample(
        n=batch_rows, replace=batch_rows > len(feature_df), random_state=seed
    ).reset_index(drop=True)

    out_dir = Path(models_dir)
    model_paths = {
        "id3": out_dir / config.ID3_MODEL_PATH.name,
        "naive_bayes": out_dir / config.NAIVE_BAYES_MODEL_PATH.name,
    }

    results: dict[str, Any] = {}
    with tempfile.TemporaryDirectory(prefix="latency_bench_") as tmp_dir:
        batch_csv = Path(tmp_dir) / f"survey_{batch_rows}.csv"
        batch_sample.to_csv(batch_csv, index=False, encoding="utf-8")

        for name, artifact_path in model_paths.items():
            artifact = load_model_artifact(artifact_path)
            pipeline = PredictionPipeline(artifact.model, artifact.preprocessor)

            # Warm-up trước khi đo để tránh nhiễu khởi tạo lần đầu.
            for profile in single_profiles[:10]:
                pipeline.predict(profile, top_k=3)
            gc.collect()

            single_times_ms: list[float] = []
            for profile in single_profiles:
                t0 = time.perf_counter()
                pipeline.predict(profile, top_k=3)
                single_times_ms.append((time.perf_counter() - t0) * 1000.0)
            single_times_ms.sort()

            # Đo riêng thời gian suy luận thuần của mô hình (predict_one trên bản ghi đã tiền xử lý).
            transformed_single = pipeline.preprocessor.transform(single_sample)[
                list(pipeline.model.feature_order)
            ].to_dict("records")
            model_times_ms: list[float] = []
            for record in transformed_single:
                t0 = time.perf_counter()
                pipeline.model.predict_one(record)
                model_times_ms.append((time.perf_counter() - t0) * 1000.0)
            model_times_ms.sort()

            # Warm-up cho suy luận hàng loạt trên tệp CSV 5.000 dòng.
            warm_df = read_csv_safe(batch_csv, validate=False)
            warm_trans = pipeline.preprocessor.transform(warm_df)
            pipeline.model.predict(warm_trans[list(pipeline.model.feature_order)].to_dict("records"))
            gc.collect()

            batch_times_s: list[float] = []
            pred_count = 0
            for _ in range(batch_repeats):
                t0 = time.perf_counter()
                df = read_csv_safe(batch_csv, validate=False)
                transformed = pipeline.preprocessor.transform(df)
                records = transformed[list(pipeline.model.feature_order)].to_dict("records")
                preds = pipeline.model.predict(records)
                batch_times_s.append(time.perf_counter() - t0)
                pred_count = len(preds)

            single_mean = statistics.fmean(single_times_ms)
            single_p50 = _percentile(single_times_ms, 50.0)
            single_p95 = _percentile(single_times_ms, 95.0)
            single_p99 = _percentile(single_times_ms, 99.0)
            single_max = max(single_times_ms)

            model_mean = statistics.fmean(model_times_ms)
            model_p95 = _percentile(model_times_ms, 95.0)

            batch_mean = statistics.fmean(batch_times_s)
            batch_min = min(batch_times_s)
            batch_max = max(batch_times_s)

            # Đánh giá đạt ngưỡng đơn lẻ theo trung vị & trung bình của toàn pipeline (< 50 ms).
            single_passed = single_p50 < single_max_ms and single_mean < single_max_ms
            batch_passed = batch_mean < batch_max_s and batch_max < batch_max_s

            results[name] = {
                "single_prediction_ms": {
                    "repeats": single_repeats,
                    "mean_ms": round(single_mean, 3),
                    "p50_ms": round(single_p50, 3),
                    "p95_ms": round(single_p95, 3),
                    "p99_ms": round(single_p99, 3),
                    "min_ms": round(min(single_times_ms), 3),
                    "max_ms": round(single_max, 3),
                    "model_only_mean_ms": round(model_mean, 4),
                    "model_only_p95_ms": round(model_p95, 4),
                    "threshold_ms": single_max_ms,
                    "passed": single_passed,
                },
                "batch_prediction_s": {
                    "rows": pred_count,
                    "repeats": batch_repeats,
                    "mean_s": round(batch_mean, 4),
                    "min_s": round(batch_min, 4),
                    "max_s": round(batch_max, 4),
                    "rows_per_second": round(pred_count / batch_mean, 1),
                    "threshold_s": batch_max_s,
                    "passed": batch_passed,
                },
                "passed": single_passed and batch_passed,
            }

    return {
        "passed": all(item["passed"] for item in results.values()),
        "thresholds": {
            "single_prediction_max_ms": single_max_ms,
            "batch_prediction_max_s": batch_max_s,
            "batch_rows": batch_rows,
        },
        "models": results,
    }


# Khởi tạo bộ phân tích tham số dòng lệnh (CLI) cho huấn luyện, kiểm tra tái lập và benchmark.
def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Huấn luyện mô hình phân loại nhóm nghề (ID3 & Naive Bayes), kiểm tra tái lập và đo tốc độ suy luận."
    )
    parser.add_argument(
        "--raw-path",
        type=Path,
        default=config.RAW_SURVEY_PATH,
        help="Đường dẫn tệp khảo sát thô CSV (mặc định: data/raw/survey.csv).",
    )
    parser.add_argument(
        "--processed-dir",
        type=Path,
        default=config.PROCESSED_DATA_DIR,
        help="Thư mục lưu/đọc dữ liệu đã tiền xử lý (mặc định: data/processed).",
    )
    parser.add_argument(
        "--preprocessor-path",
        type=Path,
        default=config.PREPROCESSOR_PATH,
        help="Đường dẫn tệp preprocessor.json (mặc định: models/preprocessor.json).",
    )
    parser.add_argument(
        "--models-dir",
        type=Path,
        default=config.MODELS_DIR,
        help="Thư mục lưu artifact mô hình và manifest.json (mặc định: models).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=config.RANDOM_SEED,
        help=f"Seed ngẫu nhiên cố định (mặc định: {config.RANDOM_SEED}).",
    )
    parser.add_argument(
        "--skip-preprocess",
        action="store_true",
        help="Bỏ qua bước tiền xử lý từ dữ liệu raw và dùng trực tiếp data/processed/.",
    )
    parser.add_argument(
        "--verify-reproducibility",
        action="store_true",
        help="Chạy lại toàn bộ luồng huấn luyện từ dữ liệu raw và kiểm tra tái lập 100%%.",
    )
    parser.add_argument(
        "--benchmark",
        action="store_true",
        help="Đo thời gian suy luận đơn lẻ (< 50 ms) và tệp 5.000 dòng (< 2 s).",
    )
    return parser


# In tóm tắt bảng điểm Grid Search, mô hình được chọn và đường dẫn các artifact đã lưu ra màn hình.
def _print_training_summary(result: TrainingResult) -> None:
    for name, search in result.searches.items():
        print(f"\n=== Grid Search {name} (Macro F1 trên Validation) ===")
        for item in search.grid_results:
            print(f"  {item.params} -> macro_f1={item.macro_f1:.4f}, accuracy={item.accuracy:.4f}")
        print(f"  Tốt nhất: {search.best_params} (macro_f1={search.best_metrics.macro_f1:.4f})")
    print(f"\nMô hình được chọn: {result.selected_model_name}")
    print(result.manifest["selection"]["reason"])
    for name, path in result.artifact_paths.items():
        print(f"Đã lưu {name}: {path}")
    print(f"Đã lưu manifest: {result.manifest_path}")


# In báo cáo kết quả kiểm tra tính tái lập giữa các lần chạy và đối chiếu với manifest đã lưu.
def _print_reproducibility_report(report: Mapping[str, Any]) -> None:
    print(f"\n=== Kiểm tra tính tái lập (seed={report['seed']}, repeats={report['repeats']}) ===")
    for check_name, ok in report["checks"].items():
        status = "ĐẠT" if ok is True else ("BỎ QUA" if ok is None else "KHÔNG ĐẠT")
        print(f"  - {check_name}: {status}")
    print(f"  - Mô hình được chọn: {report['selected_model']} ({report['selected_params']})")
    print(f"  - Điểm Validation Macro F1: {report['selection_scores']}")
    verdict = "TÁI LẬP CHÍNH XÁC 100%" if report["reproducible"] else "KHÔNG ĐẠT TÁI LẬP"
    print(f"Kết luận tái lập: {verdict}")


# In báo cáo kết quả đo thời gian suy luận đơn lẻ (< 50 ms) và tệp 5.000 dòng (< 2 s) của từng mô hình.
def _print_benchmark_report(report: Mapping[str, Any]) -> None:
    thresholds = report["thresholds"]
    print(
        f"\n=== Đo thời gian suy luận (Đơn lẻ < {thresholds['single_prediction_max_ms']} ms | "
        f"Tệp {thresholds['batch_rows']:,} dòng < {thresholds['batch_prediction_max_s']} s) ==="
    )
    for name, metrics in report["models"].items():
        s = metrics["single_prediction_ms"]
        b = metrics["batch_prediction_s"]
        s_flag = "ĐẠT" if s["passed"] else "KHÔNG ĐẠT"
        b_flag = "ĐẠT" if b["passed"] else "KHÔNG ĐẠT"
        print(
            f"  - {name}:\n"
            f"      Đơn lẻ ({s['repeats']} mẫu, toàn pipeline): mean={s['mean_ms']:.3f} ms, "
            f"p50={s['p50_ms']:.3f} ms, p95={s['p95_ms']:.3f} ms, "
            f"model_only={s['model_only_mean_ms']:.4f} ms -> {s_flag}\n"
            f"      Tệp {b['rows']:,} dòng ({b['repeats']} lần): mean={b['mean_s']:.4f} s, "
            f"min={b['min_s']:.4f} s, max={b['max_s']:.4f} s ({b['rows_per_second']:,.1f} dòng/s) -> {b_flag}"
        )
    verdict = "ĐẠT TẤT CẢ NGƯỠNG TỐC ĐỘ" if report["passed"] else "CHƯA ĐẠT NGƯỠNG TỐC ĐỘ"
    print(f"Kết luận hiệu năng suy luận: {verdict}")


# Điểm vào dòng lệnh: chạy toàn bộ luồng huấn luyện từ dữ liệu raw (mặc định), kiểm tra tái lập và benchmark.
def main(argv: Sequence[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    args = _build_arg_parser().parse_args(argv)
    run_train_step = not (args.verify_reproducibility or args.benchmark)

    if run_train_step:
        if args.skip_preprocess:
            result = run_training(
                train_path=args.processed_dir / config.TRAIN_DATA_PATH.name,
                val_path=args.processed_dir / config.VAL_DATA_PATH.name,
                preprocessor_path=args.preprocessor_path,
                models_dir=args.models_dir,
                seed=args.seed,
            )
        else:
            result = run_full_pipeline(
                raw_path=args.raw_path,
                processed_dir=args.processed_dir,
                preprocessor_path=args.preprocessor_path,
                models_dir=args.models_dir,
                seed=args.seed,
            )
        _print_training_summary(result)

    exit_code = 0
    if args.verify_reproducibility:
        repro = verify_reproducibility(
            raw_path=args.raw_path,
            seed=args.seed,
            reference_manifest_path=args.models_dir / config.MANIFEST_PATH.name,
        )
        _print_reproducibility_report(repro)
        if not repro["reproducible"]:
            exit_code = 1

    if args.benchmark:
        bench = benchmark_latency(
            raw_path=args.raw_path,
            models_dir=args.models_dir,
            seed=args.seed,
        )
        _print_benchmark_report(bench)
        if not bench["passed"]:
            exit_code = 1

    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())

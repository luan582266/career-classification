"""Ứng dụng Flask: dự đoán nhóm nghề, tải CSV mẫu và xem báo cáo đánh giá mô hình.

Các artifact ``.joblib`` được nạp sẵn vào bộ nhớ một lần lúc khởi động (xem
``src/artifacts.py``), mỗi request chỉ dùng lại mô hình trong cache.
"""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any

import pandas as pd
from flask import Flask, Response, jsonify, render_template, request

from src import artifacts, config, schema
from src.predict import PredictionPipeline

TEMPLATE_SURVEY_PATH: Path = config.DATA_DIR / "template_survey.csv"

# Báo cáo JSON của từng mô hình (kèm ma trận nhầm lẫn).
REPORT_PATHS: dict[str, Path] = {
    "id3": config.ID3_METRICS_PATH,
    "naive_bayes": config.NB_METRICS_PATH,
}


# Dựng DataFrame mẫu: đủ 16 cột đặc trưng chuẩn, theo đúng thứ tự schema (không có cột nhãn).
def build_template_dataframe() -> pd.DataFrame:
    try:
        raw = pd.read_csv(config.RAW_SURVEY_PATH, encoding="utf-8-sig")
        sample = raw.groupby(schema.TARGET_COLUMN, sort=True).head(1)
        return sample[schema.FEATURE_COLUMNS].reset_index(drop=True)
    except (OSError, KeyError, ValueError):
        row = {col: 3 for col in schema.NUMERIC_FEATURES}
        row[schema.WORK_OBJECT_COL] = schema.VALID_WORK_OBJECTS[0]
        row[schema.ENVIRONMENT_COL] = schema.VALID_ENVIRONMENTS[0]
        return pd.DataFrame([row], columns=schema.FEATURE_COLUMNS)


# Ghi tệp template_survey.csv (UTF-8 BOM để Excel hiển thị đúng tiếng Việt).
def write_template_csv(path: Path = TEMPLATE_SURVEY_PATH) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    build_template_dataframe().to_csv(path, index=False, encoding="utf-8-sig")
    return path


def create_app(*, preload: bool = True) -> Flask:
    app = Flask(
        __name__,
        template_folder=str(config.BASE_DIR / "web" / "templates"),
        static_folder=str(config.BASE_DIR / "web" / "static"),
    )
    app.config["JSON_AS_ASCII"] = False
    app.json.ensure_ascii = False

    # Nạp sẵn mô hình vào bộ nhớ khi khởi động ứng dụng (chỉ một lần).
    pipelines: dict[str, PredictionPipeline] = {}
    load_errors: dict[str, str] = {}
    if preload:
        loaded, load_errors = artifacts.preload_artifacts()
        for name, artifact in loaded.items():
            pipelines[name] = PredictionPipeline(artifact.model, artifact.preprocessor)
    app.extensions["pipelines"] = pipelines
    app.extensions["load_errors"] = load_errors

    @app.get("/")
    def index() -> str:
        return render_template("index.html")

    @app.get("/api/health")
    def health() -> Response:
        return jsonify(
            status="ok" if pipelines else "degraded",
            models_loaded=sorted(pipelines),
            errors=load_errors,
        )

    # Tải tệp CSV mẫu gồm 16 cột đặc trưng chuẩn.
    @app.get("/api/template")
    def download_template() -> Response:
        if not TEMPLATE_SURVEY_PATH.is_file():
            write_template_csv()
        data = TEMPLATE_SURVEY_PATH.read_bytes()
        return Response(
            data,
            mimetype="text/csv",
            headers={"Content-Disposition": "attachment; filename=template_survey.csv"},
        )

    # Đọc các tệp báo cáo JSON và ma trận nhầm lẫn của từng mô hình.
    @app.get("/api/reports")
    def reports() -> tuple[Response, int] | Response:
        result: dict[str, Any] = {}
        missing: dict[str, str] = {}
        for name, path in REPORT_PATHS.items():
            try:
                report = artifacts.read_json_cached(path)
            except FileNotFoundError:
                missing[name] = "Chưa có báo cáo. Hãy chạy huấn luyện/đánh giá trước."
                continue
            except ValueError as error:
                missing[name] = f"Tệp báo cáo không hợp lệ: {error}"
                continue
            result[name] = {
                "metrics": {
                    key: report.get(key)
                    for key in (
                        "model_name", "accuracy", "macro_precision",
                        "macro_recall", "macro_f1", "weighted_f1", "per_class",
                    )
                },
                "confusion_matrix": {
                    "labels": report.get("labels", schema.VALID_TARGET_LABELS),
                    "matrix": report.get("confusion_matrix"),
                },
            }
        if not result:
            return jsonify(error="Không tìm thấy báo cáo nào.", details=missing), 404
        return jsonify(reports=result, missing=missing)

    # Dự đoán một hồ sơ (JSON gồm 16 đặc trưng) bằng mô hình đã nạp sẵn.
    @app.post("/api/predict")
    def predict() -> tuple[Response, int] | Response:
        payload = request.get_json(silent=True)
        if not isinstance(payload, dict):
            return jsonify(error="Body phải là JSON object."), 400
        model_name = payload.pop("model", "id3")
        pipeline = pipelines.get(model_name)
        if pipeline is None:
            return jsonify(error=f"Mô hình '{model_name}' không khả dụng."), 400
        errors = schema.validate_input_record(payload)
        if errors:
            return jsonify(error="Hồ sơ không hợp lệ.", details=errors), 400
        return jsonify(pipeline.predict(payload, top_k=3))

    return app


app = create_app()

if __name__ == "__main__":
    app.run(debug=False)

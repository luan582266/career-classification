"""Ứng dụng Flask: tư vấn & phân loại nhóm nghề (mặc định kết hợp ID3 và Naive Bayes).

Các artifact ``.joblib`` được nạp sẵn vào bộ nhớ một lần lúc khởi động (xem
``src/artifacts.py``), mỗi request chỉ dùng lại mô hình trong cache.
"""

from __future__ import annotations

import csv
import io
import math
from pathlib import Path
from typing import Any

import pandas as pd
from flask import Flask, Response, jsonify, render_template, request

from src import artifacts, config, schema
from src.predict import PredictionPipeline

BASE_DIR: Path = config.BASE_DIR
TEMPLATE_DIR: Path = BASE_DIR / "web" / "templates"
STATIC_DIR: Path = BASE_DIR / "web" / "static"
TEMPLATE_SURVEY_PATH: Path = config.DATA_DIR / "template_survey.csv"

MAX_UPLOAD_BYTES: int = 8 * 1024 * 1024  # Giới hạn upload 8MB

NUMERIC_FIELDS: list[str] = list(schema.NUMERIC_FEATURES)
CATEGORY_FIELDS: list[str] = list(schema.CATEGORICAL_FEATURES)
ALL_FIELDS: list[str] = list(schema.FEATURE_COLUMNS)
GROUP_NAMES: dict[str, str] = dict(schema.CAREER_GROUP_NAMES)

WORK_OBJECT_GROUP: dict[str, str] = {
    "Phần mềm": "N1",
    "Dữ liệu": "N1",
    "Máy móc - thiết bị": "N1",
    "Khách hàng - thị trường": "N2",
    "Tài chính - số liệu": "N2",
    "Sổ sách - chứng từ": "N2",
    "Quy trình - hoạt động": "N2",
    "Chuỗi cung ứng - hàng hóa": "N2",
    "Sản phẩm số - Giao diện": "N3",
    "Nội dung - Truyền thông": "N3",
    "Thương hiệu - Quảng cáo": "N3",
    "Hình ảnh - Ấn phẩm": "N3",
    "Video - Âm thanh": "N3",
    "Học sinh - sinh viên": "N4",
    "Con người - tri thức": "N4",
    "Tâm lý - hành vi": "N4",
    "Cộng đồng - yếu thế": "N4",
    "Nhân sự - tổ chức": "N4",
    "Bệnh nhân - y tế": "N4",
}

WORK_OBJECT_PRIMARY_CAREER: dict[str, str] = {
    "Phần mềm": "Lập trình viên",
    "Dữ liệu": "Chuyên viên phân tích dữ liệu",
    "Máy móc - thiết bị": "Kỹ sư tự động hóa",
    "Khách hàng - thị trường": "Chuyên viên kinh doanh",
    "Tài chính - số liệu": "Chuyên viên phân tích tài chính",
    "Sổ sách - chứng từ": "Kế toán viên",
    "Quy trình - hoạt động": "Chuyên viên vận hành",
    "Chuỗi cung ứng - hàng hóa": "Chuyên viên logistics",
    "Sản phẩm số - Giao diện": "Thiết kế UI/UX",
    "Nội dung - Truyền thông": "Sáng tạo nội dung",
    "Thương hiệu - Quảng cáo": "Digital Marketing",
    "Hình ảnh - Ấn phẩm": "Thiết kế đồ họa",
    "Video - Âm thanh": "Dựng phim - Biên tập video",
    "Học sinh - sinh viên": "Sư phạm",
    "Con người - tri thức": "Sư phạm",
    "Tâm lý - hành vi": "Tâm lý học",
    "Cộng đồng - yếu thế": "Công tác xã hội",
    "Nhân sự - tổ chức": "Quản trị nhân lực",
    "Bệnh nhân - y tế": "Điều dưỡng",
}

ENV_GROUP: dict[str, str] = {
    "Phân tích chuyên sâu": "N1",
    "Cạnh tranh - mục tiêu": "N2",
    "Có quy trình": "N2",
    "Linh hoạt - sáng tạo": "N3",
    "Tương tác - hợp tác": "N4",
    "Ổn định - rõ ràng": "N4",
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


def validate_profile(payload: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    """Kiểm tra và chuẩn hóa 16 trường khảo sát đầu vào."""
    errors: list[str] = []
    cleaned: dict[str, Any] = {}

    for field in NUMERIC_FIELDS:
        if field not in payload or payload[field] in (None, ""):
            errors.append(f"Thiếu trường '{field}'.")
            continue
        try:
            raw_val = float(payload[field])
            val = int(raw_val)
            if val != raw_val or val not in (1, 2, 3, 4, 5):
                errors.append(f"Trường '{field}' phải nằm trong khoảng 1..5.")
            else:
                cleaned[field] = val
        except (ValueError, TypeError):
            errors.append(f"Trường '{field}' phải là số nguyên từ 1 đến 5.")

    for field in CATEGORY_FIELDS:
        val = str(payload.get(field, "")).strip()
        if not val:
            errors.append(f"Thiếu trường '{field}'.")
        else:
            cleaned[field] = val

    return cleaned, errors


def build_top5_careers(
    sorted_groups: list[dict[str, Any]],
    work_object: str,
    secondary_group: str | None = None,
) -> list[dict[str, str]]:
    """Tổng hợp Top 5 nghề nghiệp cụ thể dựa trên xếp hạng 4 nhóm nghề từ 2 thuật toán."""
    chosen: list[dict[str, str]] = []
    seen: set[str] = set()

    def add_career(name: str | None, group: str) -> None:
        if not name or name in seen or len(chosen) >= 5:
            return
        seen.add(name)
        chosen.append({"name": name, "group": group})

    if not sorted_groups:
        return []

    g1 = sorted_groups[0]
    g2 = sorted_groups[1] if len(sorted_groups) > 1 else None
    g1_code = g1["label"]

    primary_career = WORK_OBJECT_PRIMARY_CAREER.get(work_object)
    work_grp = WORK_OBJECT_GROUP.get(work_object)
    if primary_career and work_grp == g1_code:
        add_career(primary_career, g1_code)

    # Nếu 2 thuật toán chọn 2 nhóm khác nhau hoặc nhóm thứ 2 có xác suất đáng kể (>= 20%),
    # kết hợp 3 nghề của nhóm dẫn đầu và 2 nghề của nhóm còn lại.
    alt_code = secondary_group if (secondary_group and secondary_group != g1_code) else None
    if alt_code is None and g2 is not None and float(g2.get("probability", 0.0)) >= 0.20:
        alt_code = g2["label"]

    primary_quota = 3 if alt_code else 5
    for career in schema.CAREERS_BY_GROUP.get(g1_code, []):
        if len(chosen) < primary_quota:
            add_career(career, g1_code)

    if alt_code:
        if primary_career and work_grp == alt_code:
            add_career(primary_career, alt_code)
        for career in schema.CAREERS_BY_GROUP.get(alt_code, []):
            add_career(career, alt_code)

    for group_item in sorted_groups:
        grp_code = group_item["label"]
        for career in schema.CAREERS_BY_GROUP.get(grp_code, []):
            add_career(career, grp_code)

    return chosen[:5]


def _heuristic_predict_single(profile: dict[str, Any], model: str) -> dict[str, Any]:
    """Dự phòng suy luận nếu artifact mô hình chưa được huấn luyện."""
    s = lambda k: float(profile.get(k, 3))
    raw_scores = {
        "N1": (
            s("Khả năng tư duy logic") * 1.4
            + s("Năng lực tính toán và phân tích số liệu") * 1.1
            + s("Công nghệ") * 1.6
            + s("RIASEC_R_Thuc_hanh") * 0.9
            + s("RIASEC_I_Nghien_cuu") * 1.5
        ),
        "N2": (
            s("Năng lực tính toán và phân tích số liệu") * 1.2
            + s("Giao tiếp") * 1.1
            + s("Tổ chức") * 1.4
            + s("Cẩn thận") * 1.1
            + s("RIASEC_E_Thuyet_phuc") * 1.5
            + s("RIASEC_C_Quy_cu") * 1.3
        ),
        "N3": (
            s("Sáng tạo") * 1.8
            + s("Công nghệ") * 0.7
            + s("Giao tiếp") * 0.9
            + s("RIASEC_A_Nghe_thuat") * 1.9
            + s("RIASEC_E_Thuyet_phuc") * 0.6
        ),
        "N4": (
            s("Giao tiếp") * 1.3
            + s("Tổ chức") * 0.8
            + s("Đồng cảm") * 1.8
            + s("Cẩn thận") * 0.7
            + s("RIASEC_S_Xa_hoi") * 1.9
        ),
    }

    work_obj = profile["Đối tượng công việc"]
    env_val = profile["Môi trường"]
    if WORK_OBJECT_GROUP.get(work_obj):
        raw_scores[WORK_OBJECT_GROUP[work_obj]] += 10.5
    if ENV_GROUP.get(env_val):
        raw_scores[ENV_GROUP[env_val]] += 2.5

    temp = 0.55 if model == "id3" else 0.42
    max_s = max(raw_scores.values())
    exps = {g: math.exp((val - max_s) * temp) for g, val in raw_scores.items()}
    total_exp = sum(exps.values())

    sorted_groups = sorted(
        [
            {"label": g, "name": GROUP_NAMES[g], "probability": round(exps[g] / total_exp, 6)}
            for g in schema.VALID_TARGET_LABELS
        ],
        key=lambda x: x["probability"],
        reverse=True,
    )
    top_label = sorted_groups[0]["label"]

    if model == "naive_bayes":
        explanation: dict[str, Any] = {
            "top_features": [
                {
                    "feature": "Đối tượng công việc",
                    "value": work_obj,
                    "log_odds": 1.482 if WORK_OBJECT_GROUP.get(work_obj) == top_label else -0.641,
                }
            ]
        }
    else:
        explanation = {
            "rule": f"NẾU [Đối tượng công việc = {work_obj}] THÌ [Nhóm nghề = {top_label}]",
            "path": [{"feature": "Đối tượng công việc", "value": work_obj}],
        }

    return {
        "model": model,
        "prediction": top_label,
        "group_name": GROUP_NAMES[top_label],
        "top_groups": sorted_groups,
        "top_careers": build_top5_careers(sorted_groups, work_obj),
        "explanation": explanation,
    }


def _predict_single(
    profile: dict[str, Any],
    model: str,
    pipelines: dict[str, PredictionPipeline] | None = None,
) -> dict[str, Any]:
    pipeline = (pipelines or {}).get(model)
    if pipeline is None:
        return _heuristic_predict_single(profile, model)

    raw_res = pipeline.predict(profile, top_k=len(schema.VALID_TARGET_LABELS))
    top_groups = [
        {
            "label": item["label"],
            "name": item["name"],
            "probability": round(float(item["probability"]), 6),
        }
        for item in raw_res["top_groups"]
    ]
    prediction = raw_res["prediction"]
    return {
        "model": model,
        "prediction": prediction,
        "group_name": GROUP_NAMES.get(prediction, str(prediction)),
        "top_groups": top_groups,
        "top_careers": build_top5_careers(top_groups, profile["Đối tượng công việc"]),
        "explanation": raw_res["explanation"],
    }


def predict_profile(
    profile: dict[str, Any],
    model: str = "both",
    pipelines: dict[str, PredictionPipeline] | None = None,
) -> dict[str, Any]:
    """Suy luận nhóm nghề (N1-N4) và Top 5 nghề cụ thể.

    Mặc định ``model="both"`` chạy đồng thời cả ID3 và Categorical Naive Bayes,
    tổng hợp xác suất 4 nhóm nghề và sinh Top 5 nghề nghiệp cụ thể từ kết quả của 2 thuật toán.
    """
    normalized = (model or "both").lower().strip()
    if normalized not in ("both", "id3", "naive_bayes"):
        normalized = "both"

    if normalized in ("id3", "naive_bayes"):
        return _predict_single(profile, normalized, pipelines)

    id3_res = _predict_single(profile, "id3", pipelines)
    nb_res = _predict_single(profile, "naive_bayes", pipelines)

    id3_probs = {item["label"]: float(item["probability"]) for item in id3_res["top_groups"]}
    nb_probs = {item["label"]: float(item["probability"]) for item in nb_res["top_groups"]}

    combined_raw = {
        label: 0.5 * id3_probs.get(label, 0.0) + 0.5 * nb_probs.get(label, 0.0)
        for label in schema.VALID_TARGET_LABELS
    }
    total_prob = sum(combined_raw.values()) or 1.0

    sorted_groups = sorted(
        [
            {
                "label": label,
                "name": GROUP_NAMES[label],
                "probability": round(combined_raw[label] / total_prob, 6),
            }
            for label in schema.VALID_TARGET_LABELS
        ],
        key=lambda x: (-x["probability"], x["label"]),
    )

    top_label = sorted_groups[0]["label"]
    secondary_group = None
    if id3_res["prediction"] != nb_res["prediction"]:
        secondary_group = (
            nb_res["prediction"] if id3_res["prediction"] == top_label else id3_res["prediction"]
        )

    top_careers = build_top5_careers(
        sorted_groups,
        profile["Đối tượng công việc"],
        secondary_group=secondary_group,
    )

    return {
        "model": "both",
        "prediction": top_label,
        "group_name": GROUP_NAMES[top_label],
        "top_groups": sorted_groups,
        "top_careers": top_careers,
        "models": {
            "id3": {
                "prediction": id3_res["prediction"],
                "top_groups": id3_res["top_groups"],
            },
            "naive_bayes": {
                "prediction": nb_res["prediction"],
                "top_groups": nb_res["top_groups"],
            },
        },
    }


def create_app(*, preload: bool = True) -> Flask:
    flask_app = Flask(
        __name__,
        template_folder=str(TEMPLATE_DIR),
        static_folder=str(STATIC_DIR),
    )
    flask_app.config["JSON_AS_ASCII"] = False
    flask_app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_BYTES  # 8MB

    @flask_app.errorhandler(413)
    def too_large(_exc):
        return jsonify({"error": "Tệp tải lên vượt quá giới hạn 8MB."}), 413
    flask_app.json.ensure_ascii = False

    pipelines: dict[str, PredictionPipeline] = {}
    load_errors: dict[str, str] = {}
    if preload:
        loaded, load_errors = artifacts.preload_artifacts()
        for name, artifact in loaded.items():
            pipelines[name] = PredictionPipeline(artifact.model, artifact.preprocessor)
    flask_app.extensions["pipelines"] = pipelines
    flask_app.extensions["load_errors"] = load_errors

    @flask_app.route("/", methods=["GET"])
    def index() -> str:
        return render_template("index.html")

    @flask_app.route("/api/health", methods=["GET"])
    def health() -> Response:
        return jsonify(
            status="ok" if pipelines else "degraded",
            models_loaded=sorted(pipelines),
            errors=load_errors,
        )

    @flask_app.route("/api/template", methods=["GET"])
    def download_template() -> Response:
        if not TEMPLATE_SURVEY_PATH.is_file():
            write_template_csv()
        data = TEMPLATE_SURVEY_PATH.read_bytes()
        return Response(
            data,
            mimetype="text/csv",
            headers={"Content-Disposition": "attachment; filename=template_survey.csv"},
        )

    @flask_app.route("/api/predict", methods=["POST"])
    def api_predict():
        if not request.is_json:
            return jsonify({"error": "Yêu cầu định dạng application/json."}), 400

        payload = request.get_json(silent=True)
        if not isinstance(payload, dict) or not payload:
            return jsonify({"error": "Dữ liệu JSON không hợp lệ hoặc rỗng."}), 400

        cleaned, errors = validate_profile(payload)
        if errors:
            return jsonify({"error": "Dữ liệu khảo sát chưa hợp lệ.", "details": errors}), 400

        model = str(payload.get("model", "both"))
        result = predict_profile(cleaned, model=model, pipelines=pipelines)
        return jsonify(result), 200

    @flask_app.route("/api/batch-predict", methods=["POST"])
    def api_batch_predict():
        if "file" not in request.files:
            return jsonify({"error": "Không tìm thấy tệp tải lên (trường 'file')."}), 400

        file = request.files["file"]
        if not file or not file.filename:
            return jsonify({"error": "Vui lòng chọn một tệp CSV."}), 400

        if not file.filename.lower().endswith(".csv"):
            return jsonify({"error": "Định dạng tệp không hợp lệ. Chỉ chấp nhận tệp .CSV."}), 400

        model = str(request.form.get("model", "both"))

        try:
            raw_bytes = file.read()
            text_stream = io.StringIO(raw_bytes.decode("utf-8-sig"))
            reader = csv.DictReader(text_stream)

            if not reader.fieldnames:
                return jsonify({"error": "Tệp CSV không có dòng tiêu đề (header)."}), 400

            header_set = {h.strip() for h in reader.fieldnames if h}
            missing_cols = [col for col in ALL_FIELDS if col not in header_set]
            if missing_cols:
                return jsonify(
                    {
                        "error": "Tệp CSV thiếu các cột đặc trưng bắt buộc.",
                        "details": missing_cols,
                    }
                ), 400

            results = []
            row_errors = []

            for idx, row in enumerate(reader, start=1):
                if not any(v and str(v).strip() for v in row.values()):
                    continue

                normalized_row = {
                    k.strip(): (v.strip() if isinstance(v, str) else v)
                    for k, v in row.items()
                    if k
                }
                cleaned, errors = validate_profile(normalized_row)
                if errors:
                    row_errors.append(f"Dòng {idx}: {'; '.join(errors)}")
                    continue

                pred = predict_profile(cleaned, model=model, pipelines=pipelines)
                results.append(
                    {
                        "row_index": idx,
                        "profile": cleaned,
                        "work_object": cleaned["Đối tượng công việc"],
                        "environment": cleaned["Môi trường"],
                        "top_group": pred["prediction"],
                        "group_name": pred["group_name"],
                        "top_groups": pred["top_groups"],
                        "top_careers": pred["top_careers"],
                    }
                )

            if not results:
                return jsonify(
                    {
                        "error": "Không có bản ghi hợp lệ nào trong tệp CSV.",
                        "details": row_errors[:10],
                    }
                ), 400

            return jsonify(
                {
                    "status": "success",
                    "filename": file.filename,
                    "model": model,
                    "total": len(results),
                    "skipped_errors": row_errors,
                    "results": results,
                }
            ), 200

        except UnicodeDecodeError:
            return jsonify({"error": "Lỗi mã hóa ký tự. Vui lòng lưu tệp CSV dưới dạng UTF-8."}), 400
        except csv.Error as exc:
            return jsonify({"error": f"Lỗi đọc cấu trúc CSV: {str(exc)}"}), 400

    return flask_app


app = create_app()


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)

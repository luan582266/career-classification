"""Tái lập phân tích sai số ID3 và benchmark 5.000 hồ sơ.

Chạy từ thư mục gốc: python -m scripts.assignment_report
Không thay dữ liệu đã chia; kiểm tra sự khớp giữa dữ liệu thô, preprocessor
và các tập đã lưu trước khi huấn luyện. Chỉ dùng Train để fit ID3.
"""

from __future__ import annotations

import json
import platform
from collections import Counter
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter

import joblib
import pandas as pd

from src import config, schema
from src.data_io import read_csv_safe
from src.id3 import ID3Classifier
from src.predict import MAX_BATCH_SIZE, PredictionPipeline, explain_id3
from src.preprocess import SurveyPreprocessor, stratified_train_val_test_split


def summarize_errors(actual: list[str], predicted: list[str]) -> dict:
    """Đếm từng chiều nhầm lẫn và tỷ lệ sai trong nhóm nhãn thật.

    Args:
        actual: Nhãn thật N1–N4, không rỗng.
        predicted: Nhãn dự đoán tương ứng, cùng số lượng với actual.

    Returns:
        samples, errors, accuracy, confusions; confusions giảm dần theo số lỗi.

    Raises:
        ValueError: Nhãn không hợp lệ, rỗng hoặc độ dài khác nhau.
    """
    if not actual or len(actual) != len(predicted):
        raise ValueError("Hai danh sách nhãn phải cùng độ dài và không rỗng.")
    if not set(actual + predicted).issubset(schema.VALID_TARGET_LABELS):
        raise ValueError("Nhãn phải thuộc N1–N4.")
    support = Counter(actual)
    counts = Counter((a, p) for a, p in zip(actual, predicted, strict=True) if a != p)
    errors = sum(counts.values())
    return {
        "samples": len(actual),
        "errors": errors,
        "accuracy": (len(actual) - errors) / len(actual),
        "confusions": [
            {"actual": a, "predicted": p, "count": count,
             "rate_within_actual": count / support[a]}
            for (a, p), count in sorted(counts.items(), key=lambda item: (-item[1], item[0]))
        ],
    }


def main() -> None:
    """Huấn luyện, kiểm tra dữ liệu, ghi mô hình và báo cáo vào đường dẫn cấu hình."""
    output = config.REPORTS_DIR / "assignment"
    raw = read_csv_safe(config.RAW_SURVEY_PATH)
    raw_train, raw_validation, raw_test = stratified_train_val_test_split(raw)
    preprocessor = SurveyPreprocessor.load()
    fresh = SurveyPreprocessor().fit(raw_train)
    if preprocessor.to_dict() != fresh.to_dict():
        raise ValueError("Preprocessor đã lưu không khớp thống kê Train hiện tại.")

    splits = []
    columns = [*schema.FEATURE_COLUMNS, schema.TARGET_COLUMN]
    for raw_split, path in (
        (raw_train, config.TRAIN_DATA_PATH),
        (raw_validation, config.VAL_DATA_PATH),
        (raw_test, config.TEST_DATA_PATH),
    ):
        processed = pd.read_csv(path, encoding="utf-8-sig")
        pd.testing.assert_frame_equal(
            preprocessor.transform(raw_split)[columns].reset_index(drop=True),
            processed[columns], check_dtype=False,
        )
        splits.append(processed)
    train, validation, test = splits
    train_rows = train[schema.FEATURE_COLUMNS].to_dict("records")
    test_rows = test[schema.FEATURE_COLUMNS].to_dict("records")
    started = perf_counter()
    model = ID3Classifier().fit(train_rows, train[schema.TARGET_COLUMN].tolist())
    training_seconds = perf_counter() - started
    pipeline = PredictionPipeline(model, preprocessor)
    predicted = model.predict(test_rows)
    actual = test[schema.TARGET_COLUMN].tolist()
    summary = summarize_errors(actual, predicted)
    summary.update({"train_samples": len(train), "validation_samples": len(validation),
                    "training_seconds": training_seconds, "seed": config.RANDOM_SEED})

    predictions = []
    error_examples = []
    for position, (a, p, record) in enumerate(zip(actual, predicted, test_rows, strict=True)):
        explanation = explain_id3(model, record)
        # CSV record numbers include the header; no student identity is exported.
        item = {"test_csv_record": position + 2, "actual": a, "predicted": p,
                "correct": a == p, "fallback": explanation["fallback"],
                "rule": explanation["rule"]}
        predictions.append(item)
        if a != p:
            error_examples.append({**item, **record})
    summary["fallback_count"] = sum(item["fallback"] for item in predictions)
    summary["fallback_errors"] = sum(item["fallback"] and not item["correct"] for item in predictions)

    # Benchmark repeats raw records only to measure speed, not prediction quality.
    batch = pd.concat([raw[schema.FEATURE_COLUMNS]] * (MAX_BATCH_SIZE // len(raw) + 1),
                      ignore_index=True).iloc[:MAX_BATCH_SIZE].copy()
    profiles = batch.to_dict("records")
    pipeline.predict_batch(batch.iloc[:10])  # warm-up excluded from timing
    batch_times = []
    for _ in range(3):
        started = perf_counter()
        batch_results = pipeline.predict_batch(batch)
        batch_times.append(perf_counter() - started)
    started = perf_counter()
    single_results = [pipeline.predict(profile) for profile in profiles]
    single_seconds = perf_counter() - started
    assert batch_results == single_results, "Batch và dự đoán đơn lẻ khác nhau."
    with TemporaryDirectory() as temp_dir:
        csv_path = Path(temp_dir) / "benchmark.csv"
        batch.to_csv(csv_path, index=False, encoding="utf-8-sig")
        started = perf_counter()
        csv_results = pipeline.predict_csv(csv_path)
        csv_seconds = perf_counter() - started
    assert csv_results == batch_results, "Kết quả đọc CSV không nhất quán."
    benchmark = {
        "rows": len(batch), "batch_seconds_runs": batch_times,
        "batch_seconds_median": median(batch_times), "single_seconds": single_seconds,
        "csv_seconds": csv_seconds, "speedup": single_seconds / median(batch_times),
        "rows_per_second": len(batch) / median(batch_times),
        "python": platform.python_version(), "platform": platform.platform(),
        "pandas": pd.__version__, "model": "ID3 default parameters",
        "note": "5.000 dòng lặp từ raw survey để đo tốc độ; không phải tập đánh giá mới. "
                "Batch: trung vị 3 lần; đơn lẻ và CSV: 1 lần; không tính nạp mô hình/ghi CSV.",
    }
    output.mkdir(parents=True, exist_ok=True)
    # Mô hình mặc định chỉ dùng cho phân tích, không ghi đè artifact triển khai
    # đã được chọn trên Validation và kiểm chứng bằng manifest.
    joblib.dump(model, output / "id3_baseline.joblib")
    for name, data in (("error_analysis.json", summary), ("benchmark.json", benchmark)):
        (output / name).write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    pd.DataFrame(predictions).to_csv(output / "test_predictions.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(error_examples, columns=[*predictions[0], *schema.FEATURE_COLUMNS]).to_csv(
        output / "id3_errors.csv", index=False, encoding="utf-8-sig")

    lines = ["# Phân tích sai số ID3 và benchmark", "",
             f"Train: {len(train)}; Validation: {len(validation)}; Test: {len(test)}. Seed: {config.RANDOM_SEED}.",
             "Fit ID3 mặc định trên Train; không điều chỉnh tham số theo Test. Đã đối chiếu cả ba tập với raw survey và preprocessor.",
             "", f"Accuracy: {summary['accuracy']:.2%}. Sai: {summary['errors']}/{summary['samples']}.",
             f"Fallback: {summary['fallback_count']} mẫu, trong đó {summary['fallback_errors']} mẫu sai.", "",
             "| Nhãn thật | Dự đoán | Số lỗi | Tỷ lệ trên nhóm thật |",
             "|---|---|---:|---:|"]
    for item in summary["confusions"]:
        lines.append(f"| {item['actual']} | {item['predicted']} | {item['count']} | {item['rate_within_actual']:.2%} |")
    if not summary["confusions"]:
        lines.extend(["", "Không có mẫu sai trên tập Test này; không thể kết luận nhóm nào dễ nhầm hoặc tạo ví dụ nhầm N1/N2."])
    else:
        top = summary["confusions"][0]
        lines.extend(["", f"Chiều nhầm nhiều nhất: {top['actual']} → {top['predicted']} ({top['count']} mẫu).",
                      "Các mẫu sai, đặc trưng đã xử lý và luật thực tế nằm trong id3_errors.csv.",
                      "Số đếm chỉ mô tả lỗi; sự tương đồng kỹ năng là giả thuyết cần đối chiếu từng hồ sơ, không phải nguyên nhân đã được chứng minh."])
    lines.extend(["", "## Benchmark 5.000 hồ sơ", "",
                  f"- Batch (trung vị 3 lần): {median(batch_times):.4f} giây.",
                  f"- Đơn lẻ 5.000 lần: {single_seconds:.4f} giây.",
                  f"- Đọc CSV và dự đoán: {csv_seconds:.4f} giây.",
                  f"- Tỷ số thời gian đơn lẻ/batch: {benchmark['speedup']:.2f} lần.",
                  "- Đã kiểm tra toàn bộ kết quả batch, đơn lẻ và CSV bằng nhau.",
                  "", benchmark["note"],
                  f"Môi trường: Python {benchmark['python']}, pandas {benchmark['pandas']}, {benchmark['platform']}.",
                  "", "## Nội dung đưa vào slide", "",
                  f"- ID3 đúng {summary['samples'] - summary['errors']}/{summary['samples']} mẫu Test ({summary['accuracy']:.2%}).",
                  "- Trình bày chiều nhầm nhiều nhất ở bảng trên nếu có; dùng luật trong CSV để giải thích từng mẫu.",
                  "- Kết quả chỉ áp dụng cho bộ dữ liệu hiện có, cần dữ liệu độc lập để đánh giá khả năng tổng quát."])
    (output / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(output), "analysis": summary, "benchmark": benchmark},
                     ensure_ascii=True, indent=2))


if __name__ == "__main__":
    main()


"""Suy luận hồ sơ thô bằng bộ tiền xử lý đã fit và giải thích nhóm nghề.

Ví dụ sử dụng::

    pipeline = load_pipeline("id3")
    result = pipeline.predict(profile, top_k=3)

Chỉ nạp artifact joblib từ nguồn tin cậy. ID3 xếp hạng theo phân bố nhãn
tại nút kết thúc, Naive Bayes dùng xác suất hậu nghiệm đã chuẩn hóa.
"""

from __future__ import annotations

import csv
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from . import config, schema
from .artifacts import artifact_from_payload, is_artifact_payload
from .id3 import ID3Classifier
from .data_io import check_duplicate_columns
from .naive_bayes import UNKNOWN_VALUE, CategoricalNaiveBayes
from .preprocess import SurveyPreprocessor

MAX_BATCH_SIZE = 5000


# Quy đổi mã nhóm nghề (N1-N4) sang tên nhóm nghề đầy đủ bằng tiếng Việt.
def _group_name(label: Any) -> str:
    return schema.CAREER_GROUP_NAMES.get(label, str(label))


# Đi theo nhánh của cây ID3 từ gốc đến nút dừng, ghi lại đường đi và đặc trưng không khớp (nếu có).
def _trace_id3(model: ID3Classifier, record: Mapping[str, Any]):
    if model.root is None:
        raise RuntimeError("Mô hình ID3 chưa được huấn luyện.")
    node = model.root
    path = []
    unmatched_feature = None
    while not node.is_leaf:
        feature = node.feature
        if feature not in record or record[feature] not in node.children:
            unmatched_feature = feature
            break
        value = record[feature]
        path.append({"feature": feature, "value": value})
        node = node.children[value]
    return node, path, unmatched_feature


# Tạo lời giải thích dạng luật "NẾU ... THÌ ..." cho kết quả dự đoán của mô hình cây quyết định ID3.
def explain_id3(model: ID3Classifier, record: Mapping[str, Any]) -> dict[str, Any]:
    """Truy vết trên bản ghi đã tiền xử lý, dùng cùng fallback với predict_one.

    Các điều kiện là giá trị thực tế mô hình sử dụng. low ứng với 1–2,
    medium ứng với 3, high ứng với 4–5. Nhánh chưa gặp được ghi riêng,
    chỉ các nhánh đã đi qua mới xuất hiện trong chuỗi điều kiện.

    Args:
        model: ID3 đã fit, có class_counts tại mỗi nút.
        record: Mapping đặc trưng đã tiền xử lý.

    Returns:
        prediction, path, fallback, unmatched_feature và luật NẾU–THÌ.

    Raises:
        RuntimeError: ID3 chưa được huấn luyện.
    """
    node, path, unmatched_feature = _trace_id3(model, record)
    outcome = f"[Nhóm nghề = {node.prediction} ({_group_name(node.prediction)})]"
    conditions = []
    for step in path:
        conditions.append(f"[{step['feature']} = {step['value']}]")

    if conditions:
        condition_text = " VÀ ".join(conditions)
        rule = f"NẾU {condition_text} THÌ {outcome}"
    else:
        rule = f"Dự đoán {outcome}"
    if unmatched_feature is not None:
        rule += (
            f". Dùng nhãn đa số tại nút hiện tại vì đặc trưng "
            f"'{unmatched_feature}' bị thiếu hoặc có giá trị chưa gặp."
        )
    return {
        "prediction": node.prediction,
        "path": path,
        "fallback": unmatched_feature is not None,
        "unmatched_feature": unmatched_feature,
        "rule": rule,
    }


# Giải thích quyết định của Naive Bayes bằng đóng góp log-odds của từng đặc trưng so với nhóm nghề đứng thứ hai.
def explain_naive_bayes(
    model: CategoricalNaiveBayes, record: Mapping[str, Any]
) -> dict[str, Any]:
    """Giải thích log-odds so với nhóm có điểm log-joint cao thứ hai.

    Đóng góp của đặc trưng j là log P(x_j|nhóm dự đoán) trừ
    log P(x_j|nhóm so sánh), dùng đúng Laplace và unknown của mô hình.
    top_features chứa tối đa ba đóng góp dương theo thứ tự giảm dần.
    Tổng prior_log_odds và mọi contributions bằng log_odds hậu nghiệm.

    Args:
        model: Naive Bayes đã fit.
        record: Mapping đặc trưng đã tiền xử lý.

    Returns:
        Nhãn dự đoán, đối thủ, log-odds và đóng góp của từng đặc trưng.
        Mô hình một lớp không có đối thủ, các log-odds tương ứng là None.
    """
    prediction = model.predict_one(record)
    competitors = [label for label in model.classes_ if label != prediction]
    if not competitors:
        return {
            "prediction": prediction,
            "comparison_label": None,
            "prior_log_odds": None,
            "log_odds": None,
            "contributions": [],
            "top_features": [],
        }
    comparison = competitors[0]
    best_score = model.compute_log_joint_score(record, comparison)
    for label in competitors[1:]:
        score = model.compute_log_joint_score(record, label)
        if score > best_score:
            comparison = label
            best_score = score

    contributions = []
    for feature in model.feature_order:
        value = record.get(feature, UNKNOWN_VALUE)
        encoded_value = value
        if value not in model.feature_known_values_[feature]:
            encoded_value = UNKNOWN_VALUE
        log_likelihoods = {}
        for label in (prediction, comparison):
            log_likelihoods[label] = model.compute_log_conditional_probability(
                value_count=model.feature_value_counts_[feature][label].get(encoded_value, 0),
                class_total=model.feature_class_totals_[feature][label],
                cardinality=model.feature_cardinality_[feature],
                alpha=model.alpha,
            )
        contributions.append({
            "feature": feature,
            "value": value,
            "log_odds": log_likelihoods[prediction] - log_likelihoods[comparison],
        })
    prior_log_odds = model.log_priors_[prediction] - model.log_priors_[comparison]
    total_log_odds = prior_log_odds
    supports = []
    for contribution in contributions:
        total_log_odds += contribution["log_odds"]
        if contribution["log_odds"] > 0:
            supports.append(contribution)
    supports.sort(key=lambda item: item["log_odds"], reverse=True)

    return {
        "prediction": prediction,
        "comparison_label": comparison,
        "prior_log_odds": prior_log_odds,
        "log_odds": total_log_odds,
        "contributions": contributions,
        "top_features": supports[:3],
    }


class PredictionPipeline:
    """Dùng lại preprocessor đã fit, trả xếp hạng và giải thích cho hồ sơ.

    Hồ sơ cần đủ khóa đặc trưng. Giá trị None hoặc ô trống được bộ tiền
    xử lý điền theo thống kê huấn luyện. Danh mục mới được mã hóa thành -1.
    """

    # Khởi tạo pipeline dự đoán bằng cách ghép cặp mô hình đã huấn luyện với bộ tiền xử lý đã fit.
    def __init__(
        self,
        model: ID3Classifier | CategoricalNaiveBayes,
        preprocessor: SurveyPreprocessor,
    ) -> None:
        """Khởi tạo pipeline với các artifact từ cùng một lần huấn luyện.

        Args:
            model: ID3 hoặc Naive Bayes đã fit.
            preprocessor: Bộ tiền xử lý đã fit trên Train của mô hình.

        Raises:
            TypeError: Loại mô hình không được hỗ trợ.
            RuntimeError: Mô hình hoặc preprocessor chưa fit.
            ValueError: Đặc trưng mô hình không có trong preprocessor.
        """
        if not isinstance(model, (ID3Classifier, CategoricalNaiveBayes)):
            raise TypeError("Mô hình phải là ID3Classifier hoặc CategoricalNaiveBayes.")
        if not preprocessor.is_fitted:
            raise RuntimeError("Bộ tiền xử lý chưa được fit.")
        if isinstance(model, ID3Classifier):
            if model.root is None:
                raise RuntimeError("Mô hình ID3 chưa được huấn luyện.")
        elif not model.is_fitted:
            raise RuntimeError("Mô hình Naive Bayes chưa được huấn luyện.")
        available_features = set(preprocessor.numeric_features)
        available_features.update(preprocessor.categorical_features)
        if not set(model.feature_order).issubset(available_features):
            raise ValueError("Đặc trưng mô hình không khớp bộ tiền xử lý.")
        self.model = model
        self.preprocessor = preprocessor

    # Tiền xử lý hồ sơ thô, dự đoán nhóm nghề, xếp hạng Top-K nhóm phù hợp nhất kèm lời giải thích chi tiết.
    def predict(self, profile: Mapping[str, Any], *, top_k: int = 3) -> dict[str, Any]:
        """Trả prediction, top_groups, explanation và bản ghi đã xử lý.

        probability của ID3 là tỷ lệ nhãn ở nút kết thúc. Danh sách vẫn
        chứa các lớp học được có tỷ lệ 0 khi top_k lớn hơn số lớp tại nút.

        Args:
            profile: Hồ sơ thô đủ các khóa trong schema.FEATURE_COLUMNS.
            top_k: Số nhóm đứng đầu cần trả về, là số nguyên dương.

        Returns:
            Nhãn, tên nhóm, confidence, top_groups, giải thích và đặc trưng đã xử lý.

        Raises:
            TypeError: profile không phải mapping.
            ValueError: top_k hoặc dữ liệu đặc trưng không hợp lệ.
        """
        if not isinstance(profile, Mapping):
            raise TypeError("Hồ sơ phải là một mapping tên đặc trưng tới giá trị.")
        return self.predict_batch(pd.DataFrame([dict(profile)]), top_k=top_k)[0]

    def predict_batch(self, frame: pd.DataFrame, *, top_k: int = 3) -> list[dict[str, Any]]:
        """Dự đoán 1–5.000 hồ sơ, tiền xử lý toàn bộ lô đúng một lần.

        Args:
            frame: Dữ liệu thô. Thứ tự cột tùy ý; chỉ FEATURE_COLUMNS được
                chuyển tới preprocessor. Cột định danh, nhãn và cột dư bị loại.
                Ô trống được điền theo Train; thiếu cả cột là lỗi.
            top_k: Số nhóm đứng đầu, nguyên dương, cắt ở số lớp mô hình đã học.

        Returns:
            Danh sách kết quả cùng cấu trúc predict, theo thứ tự vị trí dòng.
            Không sửa frame và không sao chép thông tin định danh vào kết quả.

        Raises:
            TypeError: frame không phải DataFrame.
            ValueError: Lô rỗng, quá 5.000 dòng, cột trùng/thiếu hoặc điểm sai.
        """
        if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1:
            raise ValueError("top_k phải là số nguyên dương.")
        if not isinstance(frame, pd.DataFrame):
            raise TypeError("Lô hồ sơ phải là một DataFrame.")
        if not 1 <= len(frame) <= MAX_BATCH_SIZE:
            raise ValueError(f"Lô phải chứa từ 1 đến {MAX_BATCH_SIZE} hồ sơ.")
        check_duplicate_columns(frame.columns)
        missing = [col for col in schema.FEATURE_COLUMNS if col not in frame.columns]
        if missing:
            raise ValueError(f"Thiếu các cột bắt buộc: {missing}")
        features = frame.loc[:, schema.FEATURE_COLUMNS].copy()
        transformed = self.preprocessor.transform(features)
        records = transformed.loc[:, list(self.model.feature_order)].to_dict(orient="records")
        return [self._predict_processed(record, top_k=top_k) for record in records]

    def predict_csv(self, file_path: str | Path, *, top_k: int = 3) -> list[dict[str, Any]]:
        """Đọc CSV UTF-8/BOM và dự đoán tối đa 5.000 hồ sơ.

        Args:
            file_path: Đường dẫn CSV phân cách bằng dấu phẩy, dòng đầu là tên cột.
                Khoảng trắng quanh tên cột được loại. Ô rỗng được coi là thiếu.
            top_k: Số nhóm đứng đầu trong mỗi kết quả (như predict_batch).

        Returns:
            Kết quả theo thứ tự dòng CSV, không chứa định danh.

        Raises:
            FileNotFoundError: Không tìm thấy file.
            ValueError: CSV rỗng, sai mã hóa/định dạng, trùng/thiếu cột hoặc
                có quá 5.000 hồ sơ. Dừng đọc ngay khi gặp hồ sơ thứ 5.001.
        """
        try:
            with Path(file_path).open(encoding="utf-8-sig", newline="") as handle:
                reader = csv.reader(handle, strict=True)
                header = next(reader, None)
                if not header or not any(name.strip() for name in header):
                    raise ValueError("File CSV không có tiêu đề.")
                header = [name.strip() for name in header]
                check_duplicate_columns(header)
                rows = []
                for row in reader:
                    if not row:
                        continue
                    if len(row) != len(header):
                        raise ValueError(f"Dòng CSV {reader.line_num} có số cột không khớp tiêu đề.")
                    rows.append([value if value != "" else None for value in row])
                    if len(rows) > MAX_BATCH_SIZE:
                        raise ValueError(f"CSV không được vượt quá {MAX_BATCH_SIZE} hồ sơ.")
        except UnicodeDecodeError as error:
            raise ValueError("Không thể đọc file CSV với mã hóa UTF-8.") from error
        except csv.Error as error:
            raise ValueError(f"File CSV sai định dạng: {error}") from error
        return self.predict_batch(pd.DataFrame(rows, columns=header), top_k=top_k)

    def _predict_processed(self, record: Mapping[str, Any], *, top_k: int) -> dict[str, Any]:
        """Đóng gói kết quả một bản ghi đã xử lý; top_k đã được kiểm tra."""
        if isinstance(self.model, ID3Classifier):
            node, _, _ = _trace_id3(self.model, record)
            total = sum(node.class_counts.values())
            if total <= 0:
                raise ValueError("Artifact ID3 thiếu thống kê nhãn tại nút kết thúc.")
            probabilities = {}
            for label in self.model.root.class_counts:
                label_count = node.class_counts.get(label, 0)
                probabilities[label] = label_count / total
            explanation = explain_id3(self.model, record)
            probability_kind = "node_class_frequency"
        else:
            probabilities = self.model.predict_proba([record])[0]
            explanation = explain_naive_bayes(self.model, record)
            probability_kind = "posterior"
        prediction = explanation["prediction"]
        # Ưu tiên nhãn predict_one chọn khi xác suất hòa để hai kết quả nhất quán.
        ranked = sorted(probabilities, key=lambda label: (
            -probabilities[label], label != prediction, str(label)
        ))
        top_groups = []
        for label in ranked[:top_k]:
            top_groups.append({
                "label": label,
                "name": _group_name(label),
                "probability": probabilities[label],
            })

        return {
            "prediction": prediction,
            "group_name": _group_name(prediction),
            "confidence": probabilities[prediction],
            "top_groups": top_groups,
            "probability_kind": probability_kind,
            "explanation": explanation,
            "processed_profile": record,
        }


# Nạp mô hình đã lưu (.joblib) cùng bộ tiền xử lý (.json) từ đĩa và đóng gói thành PredictionPipeline sẵn sàng chạy.
def load_pipeline(
    model_name: str = "id3",
    *,
    model_path: str | Path | None = None,
    preprocessor_path: str | Path | None = None,
) -> PredictionPipeline:
    """Nạp artifact mô hình và dựng PredictionPipeline sẵn sàng dự đoán.

    model_name nhận id3 hoặc naive_bayes. Có thể truyền đường dẫn artifact riêng khi
    triển khai. Artifact đóng gói bởi src/artifacts.py đã chứa sẵn bộ tiền xử lý đã fit
    nên preprocessor_path để None sẽ dùng chính bộ tiền xử lý đó (đảm bảo cùng lần huấn
    luyện). Với tệp joblib kiểu cũ chỉ chứa mô hình, bộ tiền xử lý được nạp từ
    preprocessor_path (mặc định models/preprocessor.json).

    Args:
        model_name: 'id3' hoặc 'naive_bayes'.
        model_path: Artifact joblib tùy chọn; None dùng src.config.
        preprocessor_path: JSON trạng thái SurveyPreprocessor đã fit.

    Returns:
        PredictionPipeline sẵn sàng dự đoán đơn lẻ hoặc CSV hàng loạt.

    Raises:
        ValueError: model_name không hợp lệ.
        FileNotFoundError: Thiếu một trong các artifact.
        TypeError: Artifact không chứa đúng loại mô hình đã yêu cầu.
    """
    model_types = {"id3": ID3Classifier, "naive_bayes": CategoricalNaiveBayes}
    if model_name not in model_types:
        raise ValueError("model_name phải là 'id3' hoặc 'naive_bayes'.")
    if model_path is None:
        if model_name == "id3":
            model_path = config.ID3_MODEL_PATH
        else:
            model_path = config.NAIVE_BAYES_MODEL_PATH
    path = Path(model_path)
    if not path.is_file():
        raise FileNotFoundError(f"Không tìm thấy mô hình: {path}")
    loaded = joblib.load(path)
    if is_artifact_payload(loaded):
        artifact = artifact_from_payload(loaded)
        if artifact.model_name != model_name:
            raise TypeError(f"Artifact không chứa mô hình {model_name}.")
        if preprocessor_path is None:
            preprocessor = artifact.preprocessor
        else:
            preprocessor = SurveyPreprocessor.load(preprocessor_path)
        return PredictionPipeline(artifact.model, preprocessor)
    if not isinstance(loaded, model_types[model_name]):
        raise TypeError(f"Artifact không chứa mô hình {model_name}.")
    legacy_preprocessor_path = config.PREPROCESSOR_PATH if preprocessor_path is None else preprocessor_path
    preprocessor = SurveyPreprocessor.load(legacy_preprocessor_path)
    return PredictionPipeline(loaded, preprocessor)

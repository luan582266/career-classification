"""Bộ phân lớp Categorical Naive Bayes tự xây dựng từ đầu cho bài toán phân loại nhóm nghề.

Mô-đun cài đặt đầy đủ Naive Bayes rời rạc (Categorical Naive Bayes):
    - Xác suất tiên nghiệm (prior) ``P(c)`` của từng nhóm nghề (N1, N2, N3, N4).
    - Xác suất có điều kiện (likelihood) ``P(x_j | c)`` của từng đặc trưng rời
      rạc, có áp dụng hệ số làm trơn Laplace ``alpha`` để tránh xác suất
      bằng 0 khi gặp tổ hợp (giá trị, lớp) chưa từng xuất hiện trong tập
      huấn luyện.
    - Công thức tính điểm phân loại trong không gian Log để chống tràn số
      dưới (underflow) khi nhân nhiều xác suất nhỏ với nhau:

          log P(c | x) ∝ log P(c) + Σ_j log P(x_j | c)

    - ``fit``: thống kê bảng tần suất 2 chiều giữa 16 đặc trưng và 4 nhóm
      nghề N1-N4 từ dữ liệu huấn luyện.
    - ``predict`` / ``predict_proba``: suy luận nhóm nghề dựa trên điểm
      log-joint, có xử lý danh mục mới (``__unknown__``) kết hợp làm trơn
      Laplace cho những giá trị chưa từng xuất hiện lúc huấn luyện.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Hashable, Iterable, Mapping, Sequence
from math import exp, log
from typing import TypeAlias

import numpy as np

FeatureValue: TypeAlias = Hashable
Label: TypeAlias = Hashable
Record: TypeAlias = Mapping[str, FeatureValue]

# Mã định danh dùng khi gặp một giá trị đặc trưng chưa từng xuất hiện trong
# tập huấn luyện lúc dự đoán. Giá trị này được tính là một "danh mục" riêng
# (đã được dự trù sẵn trong |V_j| lúc fit) để làm trơn Laplace vẫn áp dụng
# đúng công thức mà không làm sai lệch cardinality của các danh mục đã biết.
UNKNOWN_VALUE = "__unknown__"

# Sai số nhỏ khi so sánh điểm log-joint dạng số thực (dùng khi phá thế hòa).
_EPSILON = 1e-12


# Lấy danh sách thứ tự 16 đặc trưng từ src/schema.py khi người dùng không truyền riêng.
def _schema_feature_order() -> tuple[str, ...]:
    """Lấy thứ tự 16 đặc trưng từ schema (import muộn để tránh phụ thuộc vòng)."""
    from .schema import FEATURES

    return tuple(FEATURES)


class CategoricalNaiveBayes:
    """Bộ phân lớp Naive Bayes cho đặc trưng rời rạc (Categorical Naive Bayes).

    Thuật toán giả định các đặc trưng độc lập có điều kiện với nhau khi biết
    nhãn lớp ``c`` (giả định "naive"):

        P(c | x_1, ..., x_n) ∝ P(c) * Π_j P(x_j | c)

    Thuộc tính sau khi huấn luyện (``fit``):
        classes_: Các nhãn lớp đã học được, sắp xếp tăng dần (ví dụ
            ``("N1", "N2", "N3", "N4")``) để đảm bảo thứ tự xác định khi
            phá vỡ thế hòa (tie-breaking) trong ``predict``.
        class_counts_: Số lượng mẫu huấn luyện của từng lớp.
        log_priors_: Log xác suất tiên nghiệm ``log P(c)`` của từng lớp.
        feature_value_counts_: Bảng tần suất 2 chiều dạng
            ``{feature: {class: {value: count}}}`` dùng để tính ``P(x_j | c)``.
        feature_class_totals_: Tổng số mẫu của từng lớp ứng với từng đặc
            trưng (mẫu số khi tính xác suất có điều kiện).
        feature_cardinality_: Số lượng giá trị khác nhau ``|V_j|`` đã quan sát
            được của mỗi đặc trưng, cộng thêm 1 để dự trù cho danh mục mới
            (``__unknown__``) có thể gặp lúc dự đoán.
        feature_known_values_: Tập các giá trị đã quan sát được của từng đặc
            trưng trong tập huấn luyện; dùng để nhận diện danh mục mới lúc
            dự đoán và ánh xạ về ``__unknown__``.
    """

    # Khởi tạo bộ phân lớp Categorical Naive Bayes với danh sách đặc trưng và hệ số làm trơn Laplace alpha (> 0).
    def __init__(
        self,
        feature_order: Sequence[str] | None = None,
        *,
        alpha: float = 1.0,
    ) -> None:
        self.feature_order: tuple[str, ...] = (
            tuple(feature_order) if feature_order is not None else _schema_feature_order()
        )
        if not self.feature_order:
            raise ValueError("feature_order phải chứa ít nhất một đặc trưng.")
        if len(set(self.feature_order)) != len(self.feature_order):
            raise ValueError("feature_order không được chứa đặc trưng trùng lặp.")
        # alpha phải > 0: với alpha = 0 các tổ hợp (giá trị, lớp) chưa từng gặp
        # (kể cả __unknown__) có xác suất 0 và log(0) sẽ làm predict bị lỗi.
        if alpha <= 0:
            raise ValueError("alpha (hệ số làm trơn Laplace) phải > 0.")

        self.alpha = alpha

        # Các thuộc tính sẽ được điền bởi fit().
        self.classes_: tuple[Label, ...] = ()
        self.class_counts_: dict[Label, int] = {}
        self.log_priors_: dict[Label, float] = {}
        self.feature_value_counts_: dict[str, dict[Label, Counter[FeatureValue]]] = {}
        self.feature_class_totals_: dict[str, dict[Label, int]] = {}
        self.feature_cardinality_: dict[str, int] = {}
        self.feature_known_values_: dict[str, frozenset[FeatureValue]] = {}

        # Các cấu trúc tối ưu hóa ma trận phục vụ suy luận siêu tốc (Matrix Vectorization)
        self._log_prob_cache: dict[str, dict[Label, dict[FeatureValue, float]]] | None = None
        self._log_prob_unknown: dict[str, dict[Label, float]] | None = None
        self._log_likelihood_matrices: list[np.ndarray] | None = None
        self._feature_val_to_idx: list[dict[FeatureValue, int]] | None = None
        self._log_priors_vec: np.ndarray | None = None

    # Kiểm tra mô hình đã được huấn luyện (gọi fit) hay chưa.
    @property
    def is_fitted(self) -> bool:
        """Trả về ``True`` nếu mô hình đã được huấn luyện (đã có ``classes_``)."""
        return bool(self.classes_)

    # ------------------------------------------------------------------
    # 1. Xác suất tiên nghiệm P(c)
    # ------------------------------------------------------------------
    # Đếm số lượng mẫu xuất hiện của từng nhóm nghề (N1-N4) trong tập nhãn huấn luyện.
    @staticmethod
    def compute_class_counts(labels: Sequence[Label]) -> dict[Label, int]:
        """Đếm số lượng mẫu của từng nhóm nghề (N1, N2, N3, N4) trong ``labels``."""
        if not labels:
            raise ValueError("Không thể tính tần suất lớp từ tập nhãn rỗng.")
        return dict(Counter(labels))

    # Tính log xác suất tiên nghiệm log P(c) cho từng nhóm nghề dựa trên tỷ lệ xuất hiện.
    @staticmethod
    def compute_log_priors(class_counts: Mapping[Label, int]) -> dict[Label, float]:
        """Tính log xác suất tiên nghiệm ``log P(c)`` cho từng lớp.

        Công thức: ``P(c) = count(c) / N`` với ``N`` là tổng số mẫu huấn
        luyện, sau đó chuyển sang không gian Log:

            log P(c) = log(count(c)) - log(N) = log(count(c) / N)

        Không áp dụng làm trơn Laplace ở bước này vì theo thiết kế dữ liệu,
        cả 4 nhóm nghề N1-N4 đều xuất hiện trong tập huấn luyện nên không có
        vấn đề xác suất tiên nghiệm bằng 0.
        """
        total = sum(class_counts.values())
        if total == 0:
            raise ValueError("Tổng số mẫu phải lớn hơn 0 để tính xác suất tiên nghiệm.")
        return {label: log(count / total) for label, count in class_counts.items()}

    # ------------------------------------------------------------------
    # 2. Xác suất có điều kiện P(x_j | c) với làm trơn Laplace
    # ------------------------------------------------------------------
    # Tính xác suất có điều kiện P(x_j = v | c) có áp dụng làm trơn Laplace để tránh xác suất bằng 0.
    @staticmethod
    def compute_conditional_probability(
        value_count: int,
        class_total: int,
        cardinality: int,
        alpha: float = 1.0,
    ) -> float:
        """Tính ``P(x_j = v | c)`` có làm trơn Laplace (additive smoothing).

        Công thức:

            P(x_j = v | c) = (count(x_j = v, c) + alpha) /
                              (count(c) + alpha * |V_j|)

        Trong đó:
            value_count: Số mẫu thuộc lớp ``c`` có đặc trưng ``x_j = v``,
                tức ``count(x_j = v, c)``.
            class_total: Tổng số mẫu thuộc lớp ``c``, tức ``count(c)``.
            cardinality: Số lượng giá trị khác nhau ``|V_j|`` mà đặc trưng
                ``x_j`` có thể nhận (số danh mục quan sát được trong tập
                huấn luyện, ví dụ 5 đối với thang Likert 1-5).
            alpha: Hệ số làm trơn Laplace. ``alpha = 0`` nghĩa là không làm
                trơn (có thể gây xác suất bằng 0 với tổ hợp chưa từng gặp).

        Việc cộng thêm ``alpha`` vào tử số và ``alpha * |V_j|`` vào mẫu số
        đảm bảo ``P(x_j = v | c)`` không bao giờ bằng 0, kể cả khi
        ``value_count = 0`` (tổ hợp (giá trị, lớp) chưa từng xuất hiện trong
        tập huấn luyện) — tránh làm toàn bộ tích xác suất bằng 0.
        """
        if value_count < 0 or class_total < 0:
            raise ValueError("value_count và class_total phải >= 0.")
        if cardinality <= 0:
            raise ValueError("cardinality (|V_j|) phải lớn hơn 0.")
        if alpha < 0:
            raise ValueError("alpha phải >= 0.")

        numerator = value_count + alpha
        denominator = class_total + alpha * cardinality
        return numerator / denominator

    # Tính log xác suất có điều kiện log P(x_j = v | c) để cộng dồn an toàn trong không gian Log.
    @classmethod
    def compute_log_conditional_probability(
        cls,
        value_count: int,
        class_total: int,
        cardinality: int,
        alpha: float = 1.0,
    ) -> float:
        """Giống ``compute_conditional_probability`` nhưng trả về giá trị Log.

        Dùng khi cộng dồn nhiều xác suất có điều kiện trong không gian Log
        (xem ``compute_log_joint_score``) thay vì nhân trực tiếp.
        """
        probability = cls.compute_conditional_probability(
            value_count=value_count,
            class_total=class_total,
            cardinality=cardinality,
            alpha=alpha,
        )
        return log(probability)

    # ------------------------------------------------------------------
    # 3. Chuyển đổi công thức tính điểm phân loại sang không gian Log
    # ------------------------------------------------------------------
    # Tính tổng điểm log-joint = log P(c) + Σ log P(x_j | c) cho 1 bản ghi với 1 nhóm nghề (tự xử lý giá trị lạ __unknown__).
    def compute_log_joint_score(self, record: Record, label: Label) -> float:
        """Tính điểm log-joint cho một lớp ``label`` ứng với bản ghi ``record``.

        Thay vì nhân trực tiếp nhiều xác suất nhỏ với nhau (dễ gây tràn số
        dưới - underflow khi có 16 đặc trưng), ta cộng các giá trị Log lại
        với nhau theo công thức:

            log P(c | x) ∝ log P(c) + Σ_j log P(x_j | c)

        Lớp dự đoán cuối cùng (``predict``) là lớp có ``compute_log_joint_score``
        lớn nhất trong 4 nhóm nghề N1-N4.

        Hàm này yêu cầu mô hình đã được huấn luyện (``fit``) để có sẵn
        ``log_priors_`` và các bảng tần suất
        ``feature_value_counts_`` / ``feature_class_totals_`` /
        ``feature_cardinality_``.
        """
        if not self.is_fitted:
            raise RuntimeError("Mô hình chưa được huấn luyện. Hãy gọi fit() trước.")
        if label not in self.log_priors_:
            raise KeyError(f"Lớp '{label}' không tồn tại trong mô hình đã huấn luyện.")

        # Tối ưu hóa: tra bảng log-likelihood đã tính trước thay vì tính log và chia số thực lặp lại
        if self._log_prob_cache is not None and self._log_prob_unknown is not None:
            log_score = self.log_priors_[label]
            f_cache = self._log_prob_cache
            f_unknown = self._log_prob_unknown
            for feature in self.feature_order:
                val = record.get(feature, UNKNOWN_VALUE)
                log_score += f_cache[feature][label].get(val, f_unknown[feature][label])
            return log_score

        log_score = self.log_priors_[label]
        for feature in self.feature_order:
            value = record.get(feature, UNKNOWN_VALUE)
            known_values = self.feature_known_values_.get(feature, frozenset())
            if value not in known_values:
                # Danh mục chưa từng xuất hiện trong tập huấn luyện: ánh xạ
                # về __unknown__ (count = 0, đã được dự trù trong cardinality
                # của feature_cardinality_ ở bước fit) thay vì phát sinh lỗi.
                value = UNKNOWN_VALUE
            value_count = self.feature_value_counts_[feature][label].get(value, 0)
            class_total = self.feature_class_totals_[feature][label]
            cardinality = self.feature_cardinality_[feature]
            log_score += self.compute_log_conditional_probability(
                value_count=value_count,
                class_total=class_total,
                cardinality=cardinality,
                alpha=self.alpha,
            )
        return log_score

    # ------------------------------------------------------------------
    # 4. Huấn luyện: thống kê bảng tần suất 2 chiều cho 16 đặc trưng x N1-N4
    # ------------------------------------------------------------------
    # Huấn luyện mô hình: tính prior và lập bảng tần suất 2 chiều (lớp x giá trị) cho từng đặc trưng, dự trù thêm 1 slot __unknown__.
    def fit(self, rows: Sequence[Record], labels: Sequence[Label]) -> "CategoricalNaiveBayes":
        """Huấn luyện mô hình từ các bản ghi rời rạc và nhãn nhóm nghề tương ứng.

        Với mỗi đặc trưng trong ``feature_order``, thống kê bảng tần suất 2
        chiều ``{lớp: {giá trị: số lần xuất hiện}}`` để phục vụ tính
        ``P(x_j | c)`` ở bước dự đoán, đồng thời tính xác suất tiên nghiệm
        ``log P(c)`` từ phân bố nhãn.

        Args:
            rows: Danh sách bản ghi đầu vào, mỗi bản ghi phải có đủ các khóa
                trong ``feature_order``.
            labels: Nhãn nhóm nghề tương ứng với từng bản ghi trong ``rows``.

        Returns:
            Chính đối tượng ``self`` (cho phép gọi nối tiếp kiểu
            ``model = CategoricalNaiveBayes().fit(rows, labels)``).
        """
        rows = list(rows)
        labels = list(labels)
        if len(rows) != len(labels):
            raise ValueError(
                "Số lượng bản ghi và số lượng nhãn phải bằng nhau "
                f"(nhận được {len(rows)} và {len(labels)})."
            )
        if not rows:
            raise ValueError("Không thể huấn luyện Naive Bayes với tập dữ liệu rỗng.")

        for row in rows:
            missing_features = [f for f in self.feature_order if f not in row]
            if missing_features:
                missing_text = ", ".join(missing_features)
                raise KeyError(f"Bản ghi thiếu đặc trưng: {missing_text}.")
            # __unknown__ được dành riêng cho danh mục chưa từng gặp lúc dự đoán,
            # nên không được xuất hiện như một giá trị thật trong dữ liệu huấn luyện.
            if any(row[f] == UNKNOWN_VALUE for f in self.feature_order):
                raise ValueError(
                    f"Giá trị '{UNKNOWN_VALUE}' được dành riêng, "
                    "không được dùng trong dữ liệu huấn luyện."
                )

        self.class_counts_ = self.compute_class_counts(labels)
        # Sắp xếp để classes_ có thứ tự xác định (N1 < N2 < N3 < N4), dùng
        # làm thứ tự duyệt khi phá vỡ thế hòa (tie-breaking) trong predict().
        # Lưu ý: sắp xếp theo chuỗi nên chỉ đúng với nhãn một chữ số (N1-N4);
        # nếu có nhãn như N10 thì "N10" sẽ đứng trước "N2".
        self.classes_ = tuple(sorted(self.class_counts_, key=str))
        self.log_priors_ = self.compute_log_priors(self.class_counts_)

        self.feature_value_counts_ = {}
        self.feature_class_totals_ = {}
        self.feature_cardinality_ = {}
        self.feature_known_values_ = {}

        for feature in self.feature_order:
            value_counts: dict[Label, Counter[FeatureValue]] = {
                label: Counter() for label in self.classes_
            }
            observed_values: set[FeatureValue] = set()
            for row, label in zip(rows, labels, strict=True):
                value = row[feature]
                observed_values.add(value)
                value_counts[label][value] += 1

            self.feature_value_counts_[feature] = value_counts
            # Giả định dữ liệu đầy đủ (không có giá trị khuyết) nên tổng số
            # mẫu của một lớp là như nhau ở mọi đặc trưng, chính là
            # class_counts_[label].
            self.feature_class_totals_[feature] = dict(self.class_counts_)
            self.feature_known_values_[feature] = frozenset(observed_values)
            # +1 để dự trù một "danh mục" cho các giá trị chưa từng gặp
            # (__unknown__) sẽ xuất hiện lúc dự đoán.
            self.feature_cardinality_[feature] = len(observed_values) + 1

        # ------------------------------------------------------------------
        # Xây dựng bảng tra cứu và ma trận xác suất (Matrix Vectorization)
        # ------------------------------------------------------------------
        self._log_prob_cache = {}
        self._log_prob_unknown = {}
        self._log_likelihood_matrices = []
        self._feature_val_to_idx = []
        num_classes = len(self.classes_)
        self._log_priors_vec = np.array([self.log_priors_[c] for c in self.classes_], dtype=np.float64)

        for feature in self.feature_order:
            self._log_prob_cache[feature] = {}
            self._log_prob_unknown[feature] = {}
            cardinality = self.feature_cardinality_[feature]
            known_vals = sorted(self.feature_known_values_[feature], key=lambda v: str(v))
            val_to_idx = {val: idx for idx, val in enumerate(known_vals)}
            self._feature_val_to_idx.append(val_to_idx)

            feature_matrix = np.empty((len(known_vals) + 1, num_classes), dtype=np.float64)

            for c_idx, label in enumerate(self.classes_):
                class_total = self.feature_class_totals_[feature][label]
                counts = self.feature_value_counts_[feature][label]

                prob_dict = {}
                for idx, val in enumerate(known_vals):
                    cnt = counts.get(val, 0)
                    log_p = self.compute_log_conditional_probability(
                        value_count=cnt,
                        class_total=class_total,
                        cardinality=cardinality,
                        alpha=self.alpha,
                    )
                    prob_dict[val] = log_p
                    feature_matrix[idx, c_idx] = log_p

                unknown_log_p = self.compute_log_conditional_probability(
                    value_count=0,
                    class_total=class_total,
                    cardinality=cardinality,
                    alpha=self.alpha,
                )
                self._log_prob_cache[feature][label] = prob_dict
                self._log_prob_unknown[feature][label] = unknown_log_p
                feature_matrix[len(known_vals), c_idx] = unknown_log_p

            self._log_likelihood_matrices.append(feature_matrix)

        return self

    # Hàm trợ giúp: tính ma trận điểm log-joint cho tập mẫu đầu vào bằng vector hóa ma trận
    def _compute_log_scores_matrix(self, rows: Sequence[Record]) -> np.ndarray:
        """Tính ma trận điểm log-joint kích thước (N, C) bằng phép cộng ma trận vector hóa."""
        n_samples = len(rows)
        if n_samples == 0:
            return np.empty((0, len(self.classes_)), dtype=np.float64)

        num_features = len(self.feature_order)
        indices_matrix = np.empty((n_samples, num_features), dtype=np.int32)
        for j, feature in enumerate(self.feature_order):
            val_to_idx = self._feature_val_to_idx[j]
            unknown_idx = len(val_to_idx)
            indices_matrix[:, j] = [
                val_to_idx.get(row.get(feature, UNKNOWN_VALUE), unknown_idx)
                for row in rows
            ]

        log_scores = np.tile(self._log_priors_vec, (n_samples, 1))
        for j in range(num_features):
            log_scores += self._log_likelihood_matrices[j][indices_matrix[:, j], :]

        return log_scores

    # 5. Suy luận: predict_proba() và predict()
    # Tính xác suất hậu nghiệm P(c | x) chuẩn hóa về tổng bằng 1 cho từng bản ghi bằng kỹ thuật log-sum-exp.
    def predict_proba(self, rows: Iterable[Record]) -> list[dict[Label, float]]:
        """Trả về xác suất hậu nghiệm (đã chuẩn hóa) của từng lớp cho mỗi bản ghi.

        Dùng kỹ thuật log-sum-exp (trừ đi điểm log lớn nhất trước khi mũ hóa
        lại bằng ``exp``) để chuẩn hóa tổng xác suất về 1 mà không gây tràn
        số khi ``exp`` của một log-score rất âm.
        """
        if not self.is_fitted:
            raise RuntimeError("Mô hình chưa được huấn luyện. Hãy gọi fit() trước.")

        row_list = list(rows)
        if not row_list:
            return []

        if len(row_list) == 1:
            log_scores = {
                label: self.compute_log_joint_score(row_list[0], label) for label in self.classes_
            }
            max_log_score = max(log_scores.values())
            exp_scores = {
                label: exp(score - max_log_score) for label, score in log_scores.items()
            }
            total = sum(exp_scores.values())
            return [{label: value / total for label, value in exp_scores.items()}]

        # Tối ưu hóa ma trận vector hóa log-sum-exp
        log_scores = self._compute_log_scores_matrix(row_list)
        max_log = np.max(log_scores, axis=1, keepdims=True)
        exp_scores = np.exp(log_scores - max_log)
        probs = exp_scores / np.sum(exp_scores, axis=1, keepdims=True)

        classes = self.classes_
        return [
            {cls: float(row_probs[c_idx]) for c_idx, cls in enumerate(classes)}
            for row_probs in probs
        ]

    # Dự đoán 1 bản ghi: chọn nhóm nghề có điểm log-joint cao nhất (phá hòa theo thứ tự N1 < N2 < N3 < N4).
    def predict_one(self, row: Record) -> Label:
        """Dự đoán nhóm nghề cho một bản ghi: lớp có điểm log-joint cao nhất.

        Nếu nhiều lớp cùng đạt điểm cao nhất (thế hòa), lớp xuất hiện trước
        trong ``classes_`` (đã sắp xếp N1 < N2 < N3 < N4) được chọn, giống
        cơ chế phá vỡ thế hòa theo thứ tự định nghĩa của ``id3.py``.
        """
        if not self.is_fitted:
            raise RuntimeError("Mô hình chưa được huấn luyện. Hãy gọi fit() trước.")

        # Duyệt theo thứ tự classes_ và chỉ đổi lớp tốt nhất khi điểm cao hơn
        # rõ rệt (vượt sai số float), nên khi hòa lớp đứng trước được giữ lại.
        best_label = self.classes_[0]
        best_score = self.compute_log_joint_score(row, best_label)
        for label in self.classes_[1:]:
            score = self.compute_log_joint_score(row, label)
            if score > best_score + _EPSILON:
                best_label = label
                best_score = score
        return best_label

    # Dự đoán nhãn nhóm nghề cho một danh sách nhiều bản ghi đầu vào (tối ưu hóa ma trận vector hóa).
    def predict(self, rows: Iterable[Record]) -> list[Label]:
        """Dự đoán nhóm nghề có điểm log-joint cao nhất cho nhiều bản ghi."""
        if not self.is_fitted:
            raise RuntimeError("Mô hình chưa được huấn luyện. Hãy gọi fit() trước.")

        row_list = list(rows)
        if not row_list:
            return []

        if len(row_list) == 1:
            return [self.predict_one(row_list[0])]

        # Tối ưu hóa tính toán ma trận vector hóa siêu tốc
        log_scores = self._compute_log_scores_matrix(row_list)
        # argmax chọn chỉ số đầu tiên khi hòa -> khớp quy tắc tie-breaking N1 < N2 < N3 < N4
        best_indices = np.argmax(log_scores, axis=1)
        return [self.classes_[idx] for idx in best_indices]
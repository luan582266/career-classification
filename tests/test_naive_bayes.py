"""Unit test cho src/naive_bayes.py: xác suất tiên nghiệm, xác suất có điều
kiện (làm trơn Laplace), bảng tần suất sau fit(), và kết quả phân loại.
"""

from __future__ import annotations

import math

import pytest

from src.naive_bayes import UNKNOWN_VALUE, CategoricalNaiveBayes


# ----------------------------------------------------------------------
# Dữ liệu mẫu dùng chung: 2 đặc trưng rời rạc, 2 lớp, tách biệt rõ ràng để
# dễ kiểm chứng bằng tay.
# ----------------------------------------------------------------------
TOY_ROWS = [
    {"mon": "Toan", "ky": "A"},
    {"mon": "Toan", "ky": "A"},
    {"mon": "Toan", "ky": "B"},
    {"mon": "Van", "ky": "A"},
    {"mon": "Van", "ky": "B"},
    {"mon": "Van", "ky": "B"},
]
TOY_LABELS = ["N1", "N1", "N1", "N2", "N2", "N2"]


@pytest.fixture
# Fixture huấn luyện sẵn mô hình Naive Bayes nhỏ (2 đặc trưng, 2 lớp) để dùng chung cho các test.
def toy_model() -> CategoricalNaiveBayes:
    model = CategoricalNaiveBayes(feature_order=["mon", "ky"], alpha=1.0)
    model.fit(TOY_ROWS, TOY_LABELS)
    return model


# ----------------------------------------------------------------------
# 1. Xác suất tiên nghiệm P(c)
# ----------------------------------------------------------------------
class TestPriors:
    # Kiểm tra đếm đúng số lượng mẫu cho từng lớp N1, N2, N3.
    def test_compute_class_counts(self) -> None:
        counts = CategoricalNaiveBayes.compute_class_counts(["N1", "N1", "N2", "N3"])
        assert counts == {"N1": 2, "N2": 1, "N3": 1}

    # Kiểm tra báo lỗi ValueError khi đếm lớp từ danh sách nhãn rỗng.
    def test_compute_class_counts_rejects_empty(self) -> None:
        with pytest.raises(ValueError):
            CategoricalNaiveBayes.compute_class_counts([])

    # So khớp kết quả tính log P(c) với giá trị tính tay log(3/4) và log(1/4).
    def test_compute_log_priors_matches_hand_computation(self) -> None:
        counts = {"N1": 3, "N2": 1}
        priors = CategoricalNaiveBayes.compute_log_priors(counts)
        assert priors["N1"] == pytest.approx(math.log(3 / 4))
        assert priors["N2"] == pytest.approx(math.log(1 / 4))

    # Kiểm tra tổng các xác suất tiên nghiệm exp(log P(c)) của 4 nhóm nghề luôn bằng 1.0.
    def test_log_priors_sum_to_one_after_exponentiating(self) -> None:
        counts = {"N1": 5, "N2": 3, "N3": 2, "N4": 10}
        priors = CategoricalNaiveBayes.compute_log_priors(counts)
        total_probability = sum(math.exp(value) for value in priors.values())
        assert total_probability == pytest.approx(1.0)


# ----------------------------------------------------------------------
# 2. Xác suất có điều kiện P(x_j | c) với làm trơn Laplace
# ----------------------------------------------------------------------
class TestConditionalProbability:
    # So khớp công thức làm trơn Laplace P(x=v|c) = (3+1)/(10+1*5) = 4/15 với tính tay.
    def test_matches_hand_computation(self) -> None:
        # P(x=v|c) = (3 + 1) / (10 + 1*5) = 4/15
        p = CategoricalNaiveBayes.compute_conditional_probability(
            value_count=3, class_total=10, cardinality=5, alpha=1.0
        )
        assert p == pytest.approx(4 / 15)

    # Kiểm tra tổ hợp chưa xuất hiện (value_count=0) vẫn có xác suất > 0 nhờ làm trơn Laplace.
    def test_unseen_combination_is_nonzero(self) -> None:
        # value_count = 0 (chưa từng gặp tổ hợp (giá trị, lớp) này trong train)
        p = CategoricalNaiveBayes.compute_conditional_probability(
            value_count=0, class_total=10, cardinality=5, alpha=1.0
        )
        assert p > 0.0

    # Kiểm tra khi alpha=0 (không làm trơn) thì tổ hợp chưa gặp cho xác suất bằng 0.
    def test_zero_alpha_can_produce_zero_probability(self) -> None:
        # alpha = 0 (không làm trơn) => xác suất có thể bằng 0 cho tổ hợp
        # chưa từng gặp, đúng như lý do cần Laplace smoothing.
        p = CategoricalNaiveBayes.compute_conditional_probability(
            value_count=0, class_total=10, cardinality=5, alpha=0.0
        )
        assert p == 0.0

    # Kiểm tra từ chối tham số âm hoặc cardinality <= 0 trong hàm tính xác suất có điều kiện.
    def test_rejects_negative_inputs(self) -> None:
        with pytest.raises(ValueError):
            CategoricalNaiveBayes.compute_conditional_probability(
                value_count=-1, class_total=10, cardinality=5, alpha=1.0
            )
        with pytest.raises(ValueError):
            CategoricalNaiveBayes.compute_conditional_probability(
                value_count=1, class_total=10, cardinality=0, alpha=1.0
            )

    # Kiểm tra hàm compute_log_conditional_probability khớp chính xác với math.log(P).
    def test_log_conditional_probability_matches_log_of_probability(self) -> None:
        p = CategoricalNaiveBayes.compute_conditional_probability(
            value_count=2, class_total=8, cardinality=4, alpha=1.0
        )
        log_p = CategoricalNaiveBayes.compute_log_conditional_probability(
            value_count=2, class_total=8, cardinality=4, alpha=1.0
        )
        assert log_p == pytest.approx(math.log(p))


# ----------------------------------------------------------------------
# 3. fit(): bảng tần suất 2 chiều
# ----------------------------------------------------------------------
class TestFit:
    # Kiểm tra danh sách lớp đã sắp xếp và số mẫu mỗi lớp sau khi fit.
    def test_classes_and_class_counts(self, toy_model: CategoricalNaiveBayes) -> None:
        assert toy_model.classes_ == ("N1", "N2")
        assert toy_model.class_counts_ == {"N1": 3, "N2": 3}

    # Kiểm tra bảng tần suất 2 chiều feature_value_counts_[đặc_trưng][lớp] khớp chính xác dữ liệu mẫu.
    def test_feature_value_counts_table(self, toy_model: CategoricalNaiveBayes) -> None:
        assert toy_model.feature_value_counts_["mon"]["N1"] == {"Toan": 3}
        assert toy_model.feature_value_counts_["mon"]["N2"] == {"Van": 3}
        assert toy_model.feature_value_counts_["ky"]["N1"] == {"A": 2, "B": 1}
        assert toy_model.feature_value_counts_["ky"]["N2"] == {"A": 1, "B": 2}

    # Kiểm tra tổng số mẫu của từng lớp ứng với từng đặc trưng trong feature_class_totals_.
    def test_feature_class_totals(self, toy_model: CategoricalNaiveBayes) -> None:
        assert toy_model.feature_class_totals_["mon"] == {"N1": 3, "N2": 3}
        assert toy_model.feature_class_totals_["ky"] == {"N1": 3, "N2": 3}

    # Kiểm tra cardinality mỗi đặc trưng đã cộng thêm 1 slot dự phòng cho __unknown__.
    def test_feature_cardinality_includes_unknown_slot(
        self, toy_model: CategoricalNaiveBayes
    ) -> None:
        # "mon" có 2 giá trị quan sát được (Toan, Van) -> cardinality = 2 + 1.
        assert toy_model.feature_cardinality_["mon"] == 3
        # "ky" có 2 giá trị quan sát được (A, B) -> cardinality = 2 + 1.
        assert toy_model.feature_cardinality_["ky"] == 3

    # Kiểm tra tập giá trị đã quan sát feature_known_values_ được lưu đúng cho từng đặc trưng.
    def test_feature_known_values(self, toy_model: CategoricalNaiveBayes) -> None:
        assert toy_model.feature_known_values_["mon"] == frozenset({"Toan", "Van"})
        assert toy_model.feature_known_values_["ky"] == frozenset({"A", "B"})

    # Kiểm tra fit() báo lỗi ValueError khi số bản ghi và số nhãn không bằng nhau.
    def test_rejects_mismatched_lengths(self) -> None:
        model = CategoricalNaiveBayes(feature_order=["mon"])
        with pytest.raises(ValueError):
            model.fit([{"mon": "Toan"}], ["N1", "N2"])

    # Kiểm tra fit() báo lỗi ValueError khi tập dữ liệu huấn luyện rỗng.
    def test_rejects_empty_dataset(self) -> None:
        model = CategoricalNaiveBayes(feature_order=["mon"])
        with pytest.raises(ValueError):
            model.fit([], [])

    # Kiểm tra fit() báo lỗi KeyError khi bản ghi thiếu đặc trưng đã khai báo.
    def test_rejects_rows_missing_declared_feature(self) -> None:
        model = CategoricalNaiveBayes(feature_order=["mon", "ky"])
        with pytest.raises(KeyError):
            model.fit([{"mon": "Toan"}], ["N1"])

    # Kiểm tra khi không truyền feature_order, mô hình tự lấy đủ 16 đặc trưng từ schema.FEATURE_COLUMNS.
    def test_default_feature_order_comes_from_schema(self) -> None:
        from src.schema import FEATURE_COLUMNS

        model = CategoricalNaiveBayes()
        assert model.feature_order == tuple(FEATURE_COLUMNS)


# ----------------------------------------------------------------------
# 4. predict() / predict_proba(): phân loại dựa trên điểm log-joint
# ----------------------------------------------------------------------
class TestPredict:
    # Kiểm tra predict() dự đoán đúng nhãn rõ ràng trên dữ liệu mẫu TOY_ROWS.
    def test_predict_picks_obvious_class(self, toy_model: CategoricalNaiveBayes) -> None:
        preds = toy_model.predict([{"mon": "Toan", "ky": "A"}, {"mon": "Van", "ky": "B"}])
        assert preds == ["N1", "N2"]

    # Kiểm tra xác suất hậu nghiệm do predict_proba() trả về có tổng bằng 1.0 và đủ các lớp.
    def test_predict_proba_sums_to_one(self, toy_model: CategoricalNaiveBayes) -> None:
        proba = toy_model.predict_proba([{"mon": "Toan", "ky": "A"}])[0]
        assert sum(proba.values()) == pytest.approx(1.0)
        assert set(proba) == {"N1", "N2"}

    # Kiểm tra lớp chiếm ưu thế (N1) luôn có xác suất hậu nghiệm cao hơn lớp còn lại (N2).
    def test_predict_proba_favours_dominant_class(
        self, toy_model: CategoricalNaiveBayes
    ) -> None:
        proba = toy_model.predict_proba([{"mon": "Toan", "ky": "A"}])[0]
        assert proba["N1"] > proba["N2"]

    # Kiểm tra danh mục mới chưa từng gặp được xử lý qua __unknown__ mà không lỗi và tổng xác suất vẫn bằng 1.
    def test_predict_handles_unseen_category_via_unknown(
        self, toy_model: CategoricalNaiveBayes
    ) -> None:
        # "Ly" và "C" chưa từng xuất hiện trong tập huấn luyện của 2 đặc
        # trưng này: không được phép phát sinh lỗi (KeyError/ZeroDivision),
        # và vẫn phải trả về một phân phối xác suất hợp lệ.
        proba = toy_model.predict_proba([{"mon": "Ly", "ky": "C"}])[0]
        assert sum(proba.values()) == pytest.approx(1.0)
        assert all(value > 0 for value in proba.values())
        prediction = toy_model.predict([{"mon": "Ly", "ky": "C"}])
        assert prediction[0] in toy_model.classes_

    # Kiểm tra __unknown__ không lẫn vào tập danh mục đã biết nhưng có đủ 1 slot dự trù trong cardinality.
    def test_unknown_slot_is_reserved_in_cardinality_only(
        self, toy_model: CategoricalNaiveBayes
    ) -> None:
        # __unknown__ không nằm trong danh mục đã biết, nhưng đã được dự trù
        # đúng 1 slot trong cardinality (số giá trị quan sát + 1).
        for feature in ("mon", "ky"):
            known = toy_model.feature_known_values_[feature]
            assert UNKNOWN_VALUE not in known
            assert toy_model.feature_cardinality_[feature] == len(known) + 1

    # Kiểm tra gọi predict() trước khi huấn luyện phải báo lỗi RuntimeError.
    def test_predict_before_fit_raises(self) -> None:
        model = CategoricalNaiveBayes(feature_order=["mon"])
        with pytest.raises(RuntimeError):
            model.predict([{"mon": "Toan"}])

    # Kiểm tra khi 2 lớp hòa điểm tuyệt đối, mô hình luôn chọn lớp đứng trước theo thứ tự sắp xếp (N1 < N2).
    def test_tie_break_prefers_earlier_class_in_sorted_order(self) -> None:
        # Dữ liệu đối xứng tuyệt đối giữa N1 và N2 => điểm log-joint bằng
        # nhau cho mọi bản ghi => phải chọn lớp xuất hiện trước theo thứ tự
        # đã sắp xếp trong classes_ (N1 < N2), tương tự cơ chế tie-break
        # theo thứ tự đặc trưng trong id3.py.
        rows = [{"mon": "Toan"}, {"mon": "Van"}]
        labels = ["N1", "N2"]
        model = CategoricalNaiveBayes(feature_order=["mon"], alpha=1.0)
        model.fit(rows, labels)
        assert model.classes_ == ("N1", "N2")

        proba = model.predict_proba([{"mon": "Pho_thong_khong_ton_tai"}])[0]
        assert proba["N1"] == pytest.approx(proba["N2"])
        assert model.predict([{"mon": "Pho_thong_khong_ton_tai"}]) == ["N1"]


# ----------------------------------------------------------------------
# 4b. Kiểm chứng công thức bằng tay, giá trị lạ, chống underflow
# ----------------------------------------------------------------------
class TestHandComputedScores:
    # TOY: P(N1) = 1/2; |V| = 2 giá trị quan sát + 1 slot unknown = 3;
    # mỗi lớp có 3 mẫu; alpha = 1.
    # So khớp kết quả compute_log_joint_score() với công thức tính tay log P(c) + Σ log P(x_j|c).
    def test_log_joint_score_matches_hand_computation(
        self, toy_model: CategoricalNaiveBayes
    ) -> None:
        record = {"mon": "Toan", "ky": "A"}
        # P(Toan|N1) = (3+1)/(3+3) = 4/6 ; P(A|N1) = (2+1)/(3+3) = 3/6
        expected_n1 = math.log(1 / 2) + math.log(4 / 6) + math.log(3 / 6)
        # P(Toan|N2) = (0+1)/(3+3) = 1/6 ; P(A|N2) = (1+1)/(3+3) = 2/6
        expected_n2 = math.log(1 / 2) + math.log(1 / 6) + math.log(2 / 6)
        assert toy_model.compute_log_joint_score(record, "N1") == pytest.approx(expected_n1)
        assert toy_model.compute_log_joint_score(record, "N2") == pytest.approx(expected_n2)

    # So khớp kết quả xác suất chuẩn hóa của predict_proba() với giá trị tính tay.
    def test_predict_proba_matches_hand_computation(
        self, toy_model: CategoricalNaiveBayes
    ) -> None:
        proba = toy_model.predict_proba([{"mon": "Toan", "ky": "A"}])[0]
        s1 = (1 / 2) * (4 / 6) * (3 / 6)
        s2 = (1 / 2) * (1 / 6) * (2 / 6)
        assert proba["N1"] == pytest.approx(s1 / (s1 + s2))
        assert proba["N2"] == pytest.approx(s2 / (s1 + s2))

    # So khớp điểm log cho danh mục lạ __unknown__ với đúng công thức làm trơn Laplace α / (n_c + α*(|V|+1)).
    def test_unknown_value_uses_laplace_formula(
        self, toy_model: CategoricalNaiveBayes
    ) -> None:
        # Giá trị lạ: count = 0 => P = alpha / (n_c + alpha * (|V|+1)) = 1/6.
        record = {"mon": "Ly", "ky": "C"}
        expected = math.log(1 / 2) + math.log(1 / 6) + math.log(1 / 6)
        assert toy_model.compute_log_joint_score(record, "N1") == pytest.approx(expected)
        assert toy_model.compute_log_joint_score(record, "N2") == pytest.approx(expected)

    # Kiểm tra bản ghi bị thiếu đặc trưng lúc dự đoán cho kết quả giống hệt khi truyền __unknown__.
    def test_missing_feature_at_predict_is_treated_as_unknown(
        self, toy_model: CategoricalNaiveBayes
    ) -> None:
        with_missing = toy_model.compute_log_joint_score({"mon": "Toan"}, "N1")
        explicit_unknown = toy_model.compute_log_joint_score(
            {"mon": "Toan", "ky": UNKNOWN_VALUE}, "N1"
        )
        assert with_missing == pytest.approx(explicit_unknown)

    # Kiểm tra tính trong không gian Log tránh tràn số dưới (underflow) ngay cả với 500 đặc trưng.
    def test_log_space_avoids_underflow_with_many_features(self) -> None:
        # 500 đặc trưng, mỗi đặc trưng có 2 giá trị; tích trực tiếp các xác suất
        # sẽ về 0.0 trong float, nhưng điểm log phải hữu hạn.
        features = [f"f{i}" for i in range(500)]
        rows = [{f: "a" for f in features}, {f: "b" for f in features}]
        model = CategoricalNaiveBayes(feature_order=features, alpha=1.0)
        model.fit(rows, ["N1", "N2"])

        score = model.compute_log_joint_score(rows[0], "N1")
        assert math.isfinite(score)
        assert score < -300  # tương đương xác suất nhỏ hơn 1e-130
        proba = model.predict_proba([rows[0]])[0]
        assert all(math.isfinite(v) for v in proba.values())
        assert sum(proba.values()) == pytest.approx(1.0)
        assert model.predict([rows[0]]) == ["N1"]


class TestValidation:
    @pytest.mark.parametrize("alpha", [0, 0.0, -1.0])
    # Kiểm tra constructor bắt buộc hệ số làm trơn Laplace alpha > 0 (từ chối 0 và số âm).
    def test_constructor_requires_positive_alpha(self, alpha: float) -> None:
        with pytest.raises(ValueError):
            CategoricalNaiveBayes(feature_order=["mon"], alpha=alpha)

    # Kiểm tra với alpha rất nhỏ (1e-9), dự đoán danh mục chưa gặp vẫn chạy ổn không bị lỗi log(0).
    def test_predict_with_unseen_value_does_not_crash_for_small_alpha(self) -> None:
        model = CategoricalNaiveBayes(feature_order=["mon"], alpha=1e-9)
        model.fit([{"mon": "Toan"}, {"mon": "Van"}], ["N1", "N2"])
        assert model.predict([{"mon": "Ly"}])[0] in model.classes_

    # Kiểm tra từ chối feature_order rỗng khi khởi tạo mô hình.
    def test_rejects_empty_feature_order(self) -> None:
        with pytest.raises(ValueError):
            CategoricalNaiveBayes(feature_order=[])

    # Kiểm tra từ chối feature_order chứa tên đặc trưng trùng lặp.
    def test_rejects_duplicate_feature_order(self) -> None:
        with pytest.raises(ValueError):
            CategoricalNaiveBayes(feature_order=["mon", "mon"])

    # Kiểm tra compute_log_priors() báo lỗi ValueError khi tổng số mẫu bằng 0.
    def test_compute_log_priors_rejects_zero_total(self) -> None:
        with pytest.raises(ValueError):
            CategoricalNaiveBayes.compute_log_priors({"N1": 0})

    # Kiểm tra compute_log_joint_score() báo lỗi KeyError khi truyền tên lớp không tồn tại.
    def test_log_joint_score_rejects_unknown_class(
        self, toy_model: CategoricalNaiveBayes
    ) -> None:
        with pytest.raises(KeyError):
            toy_model.compute_log_joint_score({"mon": "Toan", "ky": "A"}, "N9")

    # Kiểm tra fit() từ chối dữ liệu huấn luyện chứa từ khóa dành riêng "__unknown__".
    def test_fit_rejects_reserved_unknown_value(self) -> None:
        model = CategoricalNaiveBayes(feature_order=["mon"])
        with pytest.raises(ValueError):
            model.fit([{"mon": UNKNOWN_VALUE}, {"mon": "Van"}], ["N1", "N2"])


# ----------------------------------------------------------------------
# 5. Kiểm thử tích hợp trên dữ liệu khảo sát thực tế (data/raw/survey.csv)
# ----------------------------------------------------------------------
class TestIntegrationWithSurveyData:
    # Kiểm thử tích hợp fit và dự đoán trực tiếp trên tập dữ liệu khảo sát gốc data/raw/survey.csv.
    def test_fit_predict_on_real_survey_data(self) -> None:
        pd = pytest.importorskip("pandas")
        from src import schema
        from src.config import RAW_SURVEY_PATH

        df = pd.read_csv(RAW_SURVEY_PATH)
        X, y, _ref = schema.split_features_and_labels(df)
        rows = X.to_dict(orient="records")
        labels = y.tolist()

        model = CategoricalNaiveBayes(alpha=1.0)
        model.fit(rows, labels)

        assert set(model.classes_) <= set(schema.VALID_TARGET_LABELS)

        predictions = model.predict(rows[:20])
        assert len(predictions) == 20
        assert all(pred in schema.VALID_TARGET_LABELS for pred in predictions)

        proba_list = model.predict_proba(rows[:5])
        for proba in proba_list:
            assert sum(proba.values()) == pytest.approx(1.0)


# ----------------------------------------------------------------------
# 6. Bổ sung: lỗi khi chưa fit, bảng tần suất 16 đặc trưng x N1-N4 và độ chính xác
# ----------------------------------------------------------------------
class TestNotFittedErrors:
    # Kiểm tra gọi predict_proba() trước khi fit phải báo lỗi RuntimeError.
    def test_predict_proba_before_fit_raises(self) -> None:
        model = CategoricalNaiveBayes(feature_order=["mon"])
        with pytest.raises(RuntimeError):
            model.predict_proba([{"mon": "Toan"}])

    # Kiểm tra gọi compute_log_joint_score() trước khi fit phải báo lỗi RuntimeError.
    def test_compute_log_joint_score_before_fit_raises(self) -> None:
        model = CategoricalNaiveBayes(feature_order=["mon"])
        with pytest.raises(RuntimeError):
            model.compute_log_joint_score({"mon": "Toan"}, "N1")

    # Kiểm tra gọi predict_one() trước khi fit phải báo lỗi RuntimeError.
    def test_predict_one_before_fit_raises(self) -> None:
        model = CategoricalNaiveBayes(feature_order=["mon"])
        with pytest.raises(RuntimeError):
            model.predict_one({"mon": "Toan"})


class TestProcessedSurveyData:
    @staticmethod
    # Hàm phụ trợ đọc tệp CSV đã xử lý trong data/processed/ thành danh sách dict đặc trưng và nhãn.
    def _load(path):
        pd = pytest.importorskip("pandas")
        from src import schema

        if not path.exists():
            pytest.skip("Chưa có data/processed/*.csv (chạy `python -m src.preprocess`).")
        frame = pd.read_csv(path)
        features = list(schema.FEATURE_COLUMNS)
        return frame[features].to_dict("records"), frame[schema.TARGET_COLUMN].tolist()

    # Kiểm tra bảng tần suất 2 chiều sau fit trên train.csv phủ đủ 16 đặc trưng x 4 nhóm nghề N1-N4 (600 mẫu/lớp).
    def test_frequency_table_covers_16_features_by_4_classes(self) -> None:
        from src import config, schema

        rows, labels = self._load(config.TRAIN_DATA_PATH)
        model = CategoricalNaiveBayes().fit(rows, labels)

        assert len(model.feature_order) == 16
        assert model.classes_ == tuple(schema.VALID_TARGET_LABELS)
        assert set(model.feature_value_counts_) == set(schema.FEATURE_COLUMNS)

        for feature in schema.FEATURE_COLUMNS:
            by_class = model.feature_value_counts_[feature]
            assert set(by_class) == set(schema.VALID_TARGET_LABELS)
            for label in schema.VALID_TARGET_LABELS:
                # Tổng tần suất của mỗi (đặc trưng, lớp) bằng số mẫu của lớp đó.
                assert sum(by_class[label].values()) == model.class_counts_[label]
                assert model.feature_class_totals_[feature][label] == model.class_counts_[label]
            assert model.feature_cardinality_[feature] == len(
                model.feature_known_values_[feature]
            ) + 1

        # Tập Train phân tầng: mỗi nhóm nghề N1-N4 có 600 mẫu, tổng 2400.
        assert model.class_counts_ == {label: 600 for label in schema.VALID_TARGET_LABELS}
        assert sum(math.exp(v) for v in model.log_priors_.values()) == pytest.approx(1.0)

    # Kiểm tra độ chính xác của Naive Bayes trên tập validation.csv vượt xa mức đoán ngẫu nhiên (> 50%).
    def test_accuracy_on_validation_set_beats_chance(self) -> None:
        from src import config, schema

        train_rows, train_labels = self._load(config.TRAIN_DATA_PATH)
        val_rows, val_labels = self._load(config.VAL_DATA_PATH)
        model = CategoricalNaiveBayes(alpha=1.0).fit(train_rows, train_labels)

        predictions = model.predict(val_rows)

        assert len(predictions) == len(val_labels)
        assert set(predictions) <= set(schema.VALID_TARGET_LABELS)
        accuracy = sum(p == t for p, t in zip(predictions, val_labels)) / len(val_labels)
        assert accuracy > 0.5  # 4 lớp cân bằng: ngẫu nhiên chỉ khoảng 0.25

        for proba in model.predict_proba(val_rows[:20]):
            assert sum(proba.values()) == pytest.approx(1.0)

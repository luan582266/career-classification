
"""Kiểm thử tính toán, huấn luyện và dự đoán của cây ID3."""

import pytest

from src.id3 import ID3Classifier, entropy, information_gain, select_best_feature
from src.schema import FEATURES


@pytest.mark.parametrize(
    "labels, expected",
    [
        ([], 0),
        (["a", "a", "a"], 0),
        (["a", "b"], 1),
        (["a", "a", "a", "b"], 0.8112781244591328),
    ],
)
# Kiểm tra tính Entropy cho các trường hợp tập rỗng, thuần nhất, cân bằng và lệch.
def test_entropy(labels, expected):
    assert entropy(iter(labels)) == pytest.approx(expected)


# Kiểm tra tính Information Gain và chọn đúng đặc trưng có độ lợi thông tin cao nhất.
def test_information_gain_and_best_feature():
    rows = [
        {"signal": 0, "constant": 0},
        {"signal": 0, "constant": 0},
        {"signal": 1, "constant": 0},
        {"signal": 1, "constant": 0},
    ]
    labels = ["a", "a", "b", "b"]

    assert information_gain(rows, labels, "signal") == pytest.approx(1)
    assert information_gain(rows, labels, "constant") == pytest.approx(0)
    assert select_best_feature(rows, labels, ["constant", "signal"]) == "signal"


# Kiểm tra khi không truyền feature_order, mô hình dùng đúng thứ tự schema.FEATURES để phá hòa.
def test_default_features_follow_schema():
    rows = []
    for value in [1, 2]:
        row = {feature: value for feature in FEATURES}
        rows.append(row)

    model = ID3Classifier().fit(rows, ["a", "b"])

    assert select_best_feature(rows, ["a", "b"]) == FEATURES[0]
    assert model.predict(rows) == ["a", "b"]


# Kiểm tra phân nhánh nhiều tầng và cơ chế fallback về nhãn đa số nút cha khi gặp giá trị lạ hoặc thiếu cột.
def test_multilevel_branching_and_local_fallback():
    rows = [
        {"a": 0, "b": 0},
        {"a": 0, "b": 0},
        {"a": 0, "b": 1},
        {"a": 1, "b": 0},
        {"a": 1, "b": 1},
        {"a": 1, "b": 2},
    ]
    labels = ["x", "x", "y", "y", "y", "y"]
    model = ID3Classifier(["a", "b"]).fit(rows, labels)
    assert model.root.feature == "a"
    assert model.predict(rows) == labels
    assert model.predict_one({"a": 0, "b": 99}) == "x"
    assert model.predict_one({"a": 0}) == "x"
    assert model.predict_one({"a": 99}) == "y"
    assert model.predict_one({}) == "y"


@pytest.mark.parametrize(
    "options",
    [{"max_depth": 0}, {"min_samples_split": 4}, {"min_gain": 1.1}],
)
# Kiểm tra các giới hạn dừng (max_depth=0, min_samples_split, min_gain) trả về nút lá mang nhãn đa số.
def test_training_limits_return_majority_leaf(options):
    rows = [{"a": 0}, {"a": 1}, {"a": 1}]
    labels = ["x", "y", "y"]
    model = ID3Classifier(["a"], **options)

    model.fit(rows, labels)

    assert model.root.is_leaf
    assert model.predict_one({"a": 0}) == "y"


# Kiểm tra tại ngưỡng biên len(rows) == min_samples_split = 2, nút vẫn được phép phân nhánh.
def test_min_samples_split_allows_split_at_boundary():
    rows = [{"a": 0}, {"a": 1}]
    model = ID3Classifier(["a"], min_samples_split=2)

    model.fit(rows, ["x", "y"])

    assert model.predict(rows) == ["x", "y"]


# Kiểm tra khi Information Gain bằng 0, cây dừng chia nhánh ngay cả khi đặt min_gain=0.
def test_zero_gain_stops_even_with_zero_min_gain():
    rows = [
        {"a": 0, "b": 0},
        {"a": 0, "b": 1},
        {"a": 1, "b": 0},
        {"a": 1, "b": 1},
    ]
    labels = ["x", "y", "y", "x"]
    model = ID3Classifier(["a", "b"], min_gain=0)

    model.fit(rows, labels)

    assert model.root.is_leaf


# Kiểm tra điều kiện dừng khi tập nhãn đã thuần nhất hoặc khi đã sử dụng hết đặc trưng.
def test_pure_labels_and_exhausted_features_stop():
    pure_model = ID3Classifier(["a"])
    pure_model.fit([{"a": 0}, {"a": 1}], ["x", "x"])
    assert pure_model.root.is_leaf

    model = ID3Classifier(["a"])
    model.fit([{"a": 0}, {"a": 0}, {"a": 1}], ["x", "y", "y"])
    assert model.root.children[0].is_leaf
    assert model.predict_one({"a": 0}) == "x"


# Kiểm tra to_dict() xuất đúng từ điển lồng nhau và bản sao độc lập với cây gốc.
def test_export_nested_tree_is_independent():
    model = ID3Classifier(["a"]).fit([{"a": 0}, {"a": 1}], ["x", "y"])
    exported = model.to_dict()
    expected_tree = {
        "prediction": "x",
        "feature": "a",
        "class_counts": {"x": 1, "y": 1},
        "depth": 0,
        "children": {
            0: {
                "prediction": "x",
                "feature": None,
                "class_counts": {"x": 1},
                "depth": 1,
                "children": {},
            },
            1: {
                "prediction": "y",
                "feature": None,
                "class_counts": {"y": 1},
                "depth": 1,
                "children": {},
            },
        },
    }
    assert exported == expected_tree

    exported["children"][0]["class_counts"]["x"] = 99
    assert model.root.children[0].class_counts == {"x": 1}


@pytest.mark.parametrize("value", [0, 1, -1, 2.5, True])
# Kiểm tra từ chối các giá trị min_samples_split không hợp lệ (< 2, số thực, boolean).
def test_invalid_min_samples_split(value):
    with pytest.raises(ValueError):
        ID3Classifier(["a"], min_samples_split=value)


# Kiểm tra báo lỗi khi dự đoán/xuất cây trước lúc fit và khi dữ liệu huấn luyện rỗng, lệch độ dài hoặc thiếu cột.
def test_untrained_and_invalid_training_inputs():
    model = ID3Classifier(["a"])
    with pytest.raises(RuntimeError):
        model.predict_one({"a": 0})
    with pytest.raises(RuntimeError):
        model.to_dict()
    with pytest.raises(ValueError):
        model.fit([], [])
    with pytest.raises(ValueError):
        model.fit([{"a": 0}], [])
    with pytest.raises(KeyError):
        model.fit([{}], ["x"])


# ----------------------------------------------------------------------
# Bổ sung: nhánh đa giá trị, max_depth trung gian, validate, phá hòa, from_dict
# ----------------------------------------------------------------------
# Kiểm tra một nút có thể chia thành từ 3 nhánh con trở lên (phân nhánh đa giá trị low/medium/high).
def test_node_splits_into_three_or_more_branches():
    levels = ["low", "medium", "high"]
    rows = [{"level": level} for level in levels for _ in range(2)]
    labels = ["N1", "N1", "N2", "N2", "N3", "N3"]
    model = ID3Classifier(["level"]).fit(rows, labels)

    assert model.root.feature == "level"
    assert set(model.root.children) == set(levels)
    assert len(model.root.children) >= 3
    assert model.predict([{"level": level} for level in levels]) == ["N1", "N2", "N3"]


# Tạo dữ liệu mẫu cần ít nhất 2 tầng chia nhánh để test giới hạn độ sâu max_depth=1.
def _two_level_data():
    rows, labels = [], []
    pattern = {
        (0, 0): "x", (0, 1): "y",
        (1, 0): "y", (1, 1): "x",
    }
    for (a, b), label in pattern.items():
        rows += [{"a": a, "b": b}, {"a": a, "b": b}, {"a": a, "b": b}]
        labels += [label] * 3
    # Thêm chút nhiễu để "a" có gain dương ở gốc nhưng chưa thuần nhất
    rows += [{"a": 0, "b": 0}, {"a": 1, "b": 0}]
    labels += ["x", "y"]
    return rows, labels


# Kiểm tra max_depth=1 cho phép chia tầng 1 rồi dừng toàn bộ nút con ở độ sâu 1.
def test_max_depth_one_stops_after_first_split():
    rows, labels = _two_level_data()
    shallow = ID3Classifier(["a", "b"], max_depth=1).fit(rows, labels)
    deep = ID3Classifier(["a", "b"]).fit(rows, labels)

    assert not shallow.root.is_leaf
    assert all(child.is_leaf for child in shallow.root.children.values())
    assert all(child.depth == 1 for child in shallow.root.children.values())
    # Cây không giới hạn độ sâu phải tách tiếp ít nhất một nhánh con.
    assert any(not child.is_leaf for child in deep.root.children.values())


# Kiểm tra chiều sâu lớn nhất trong từ điển cây to_dict() không vượt quá max_depth.
def test_exports_depth_never_exceeds_max_depth():
    rows, labels = _two_level_data()
    tree = ID3Classifier(["a", "b"], max_depth=1).fit(rows, labels).to_dict()

    # Hàm đệ quy tìm độ sâu lớn nhất của cây dạng từ điển lồng nhau.
    def max_depth_of(node):
        return max([node["depth"], *(max_depth_of(c) for c in node["children"].values())])

    assert max_depth_of(tree) <= 1


# Kiểm tra min_gain=0 vẫn chặn được các nhánh có gain bằng 0 (hoặc nhiễu số thực rất nhỏ).
def test_zero_min_gain_ignores_floating_point_noise():
    # Gain lý thuyết bằng 0 nhưng phép tính số thực có thể lệch cỡ 1e-16.
    # Mỗi giá trị của "a" và "b" đều có đúng 1/3 nhãn "x" => gain lý thuyết = 0.
    rows, labels = [], []
    for a in range(3):
        for b in range(3):
            rows.append({"a": a, "b": b})
            labels.append("x" if (a + b) % 3 == 0 else "y")
    rows = rows * 7
    labels = labels * 7
    model = ID3Classifier(["a", "b"], min_gain=0).fit(rows, labels)
    assert information_gain(rows, labels, "a") < 1e-9
    assert information_gain(rows, labels, "b") < 1e-9
    assert model.root.is_leaf


# Kiểm tra báo lỗi ValueError khi truyền min_gain hoặc max_depth âm.
@pytest.mark.parametrize(
    "kwargs",
    [{"min_gain": -0.1}, {"max_depth": -1}],
)
def test_invalid_numeric_options(kwargs):
    with pytest.raises(ValueError):
        ID3Classifier(["a"], **kwargs)


# Kiểm tra báo lỗi ValueError khi danh sách feature_order rỗng hoặc chứa đặc trưng trùng lặp.
@pytest.mark.parametrize("order", [[], ["a", "a"]])
def test_invalid_feature_order(order):
    with pytest.raises(ValueError):
        ID3Classifier(order)
    with pytest.raises(ValueError):
        select_best_feature([{"a": 0}], ["x"], order)


# Kiểm tra phá hòa nhãn đa số luôn chọn nhãn đầu bảng chữ cái, không phụ thuộc thứ tự dòng.
@pytest.mark.parametrize(
    "labels",
    [["N2", "N1"], ["N1", "N2"], ["N2", "N2", "N1", "N1"], ["N4", "N3", "N3", "N4"]],
)
def test_majority_tie_break_does_not_depend_on_row_order(labels):
    model = ID3Classifier(["a"], max_depth=0)
    rows = [{"a": i} for i in range(len(labels))]
    expected = min(set(labels))  # N1 < N2 < N3 < N4
    assert model.fit(rows, labels).root.prediction == expected
    assert model.fit(rows[::-1], labels[::-1]).root.prediction == expected


# Kiểm tra xuất to_dict() rồi nạp lại bằng from_dict() cho kết quả dự đoán giống hệt mô hình gốc.
def test_from_dict_roundtrip_gives_same_predictions():
    rows = [
        {"a": 0, "b": 0}, {"a": 0, "b": 1}, {"a": 1, "b": 0},
        {"a": 1, "b": 1}, {"a": 2, "b": 0}, {"a": 2, "b": 1},
    ]
    labels = ["x", "x", "y", "y", "z", "z"]
    model = ID3Classifier(["a", "b"]).fit(rows, labels)

    restored = ID3Classifier.from_dict(model.to_dict(), feature_order=["a", "b"])

    assert restored.to_dict() == model.to_dict()
    probes = [*rows, {"a": 9, "b": 0}, {"b": 1}, {}]
    assert restored.predict(probes) == model.predict(probes)


# Kiểm tra from_dict() từ chối các cấu trúc cây lỗi (thiếu khóa, nút lá có con, nút nhánh không có con).
def test_from_dict_rejects_malformed_tree():
    with pytest.raises(ValueError):
        ID3Classifier.from_dict({"prediction": "x"})
    leaf_with_child = {
        "prediction": "x", "feature": None, "class_counts": {"x": 1}, "depth": 0,
        "children": {0: {"prediction": "x", "feature": None,
                         "class_counts": {"x": 1}, "depth": 1, "children": {}}},
    }
    with pytest.raises(ValueError):
        ID3Classifier.from_dict(leaf_with_child)
    split_without_child = {
        "prediction": "x", "feature": "a", "class_counts": {"x": 1}, "depth": 0,
        "children": {},
    }
    with pytest.raises(ValueError):
        ID3Classifier.from_dict(split_without_child)


# Kiểm tra huấn luyện ID3 trên dữ liệu khảo sát đã tiền xử lý đạt độ chính xác > 50% trên tập validation.
def test_accuracy_on_processed_survey_data():
    pd = pytest.importorskip("pandas")
    from src import config, schema

    if not (config.TRAIN_DATA_PATH.exists() and config.VAL_DATA_PATH.exists()):
        pytest.skip("Chưa có data/processed/*.csv (chạy `python -m src.preprocess`).")

    train = pd.read_csv(config.TRAIN_DATA_PATH)
    val = pd.read_csv(config.VAL_DATA_PATH)
    features = list(schema.FEATURE_COLUMNS)

    model = ID3Classifier(features, max_depth=6).fit(
        train[features].to_dict("records"), train[schema.TARGET_COLUMN].tolist()
    )
    predictions = model.predict(val[features].to_dict("records"))

    assert set(predictions) <= set(schema.VALID_TARGET_LABELS)
    accuracy = sum(p == t for p, t in zip(predictions, val[schema.TARGET_COLUMN])) / len(val)
    assert accuracy > 0.5  # ngẫu nhiên với 4 lớp cân bằng chỉ đạt khoảng 0.25

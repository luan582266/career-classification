"""Cây quyết định ID3 cho dữ liệu phân loại rời rạc."""
from __future__ import annotations

from collections import Counter
from collections.abc import Hashable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from math import log2
from typing import TypeAlias


FeatureValue: TypeAlias = Hashable
Label: TypeAlias = Hashable
Record: TypeAlias = Mapping[str, FeatureValue]

_EPSILON = 1e-12
_MISSING = object()


@dataclass(slots=True)
class Node:
    """Một nút của cây ID3.

    ``children`` là từ điển ``giá trị đặc trưng -> Node`` nên hỗ trợ trực tiếp
    phân nhánh đa giá trị, ví dụ Holland có thể tách thành R, I, A, S, E, C.
    ``prediction`` lưu nhãn đa số tại nút để dự phòng khi dự đoán gặp giá trị
    đặc trưng chưa xuất hiện trong dữ liệu huấn luyện.

    Attributes:
        prediction: Nhãn đa số; hòa phiếu chọn nhãn xuất hiện trước trong Train.
        feature: Tên đặc trưng dùng phân nhánh, None nếu là lá.
        children: Ánh xạ giá trị đặc trưng tới nút con.
        class_counts: Số mẫu của từng nhãn tại nút; dùng tính confidence.
        depth: Độ sâu tính từ gốc (gốc bằng 0).
    """

    prediction: Label
    feature: str | None = None
    children: dict[FeatureValue, "Node"] = field(default_factory=dict)
    class_counts: dict[Label, int] = field(default_factory=dict)
    depth: int = 0

    # Kiểm tra nút hiện tại có phải nút lá (không chia nhánh tiếp) hay không.
    @property
    def is_leaf(self) -> bool:
        """Trả về ``True`` nếu nút không còn tách theo đặc trưng nào."""
        return self.feature is None


# Tính độ hỗn loạn Entropy (log cơ số 2) của một tập nhãn; bằng 0 nếu tập rỗng hoặc thuần nhất.
def entropy(labels: Iterable[Label]) -> float:
    """Tính entropy cơ số 2 của một tập nhãn.

    Với tập rỗng hoặc chỉ có một nhãn, entropy bằng 0.

    Args:
        labels: Iterable nhãn hashable, có thể là generator.

    Returns:
        H(S) = -sum(p * log2(p)), đơn vị bit, không âm.
    """
    label_list = list(labels)
    if not label_list:
        return 0.0

    counts = Counter(label_list)
    total = len(label_list)
    result = 0.0
    for count in counts.values():
        probability = count / total
        result -= probability * log2(probability)
    return result


# Tính độ lợi thông tin (Information Gain) khi phân tách tập dữ liệu theo một đặc trưng cụ thể.
def information_gain(
    rows: Sequence[Record],
    labels: Sequence[Label],
    feature: str,
) -> float:
    """Tính Information Gain khi tách ``rows`` theo ``feature``.

    Công thức: ``IG(S, A) = H(S) - Σ(|S_v| / |S|) * H(S_v)``.

    Args:
        rows: Các mapping đặc trưng rời rạc; phải có khóa feature.
        labels: Nhãn cùng thứ tự và cùng số lượng với rows.
        feature: Tên đặc trưng cần đánh giá.

    Returns:
        Mức giảm entropy (bit); trả 0 cho tập rỗng.

    Raises:
        ValueError: Số dòng và số nhãn khác nhau.
        KeyError: Một dòng thiếu feature.
    """
    _validate_rows_and_labels(rows, labels)
    if not rows:
        return 0.0

    partitions: dict[FeatureValue, list[Label]] = {}
    for row, label in zip(rows, labels, strict=True):
        if feature not in row:
            raise KeyError(f"Không tìm thấy đặc trưng '{feature}' trong một bản ghi.")
        partitions.setdefault(row[feature], []).append(label)

    total = len(labels)
    weighted_entropy = 0.0
    for partition_labels in partitions.values():
        weight = len(partition_labels) / total
        weighted_entropy += weight * entropy(partition_labels)
    return entropy(labels) - weighted_entropy


# Lấy thứ tự chuẩn của 16 đặc trưng từ src/schema.py để dùng khi phá thế hòa.
def _schema_feature_order() -> tuple[str, ...]:
    """Lấy thứ tự đặc trưng từ schema (import muộn để tránh kéo pandas khi không cần)."""
    from .schema import FEATURES

    return tuple(FEATURES)


# Chọn tên đặc trưng có Information Gain lớn nhất; nếu bằng nhau thì ưu tiên đặc trưng đứng trước trong thứ tự quy định.
def select_best_feature(
    rows: Sequence[Record],
    labels: Sequence[Label],
    feature_order: Sequence[str] | None = None,
) -> str:
    """Chọn đặc trưng có gain cao nhất theo thứ tự schema khi hòa điểm.

    Các đặc trưng được duyệt đúng theo ``feature_order`` (mặc định là
    ``schema.FEATURES``). Khi gain bằng nhau trong sai số số thực, đặc trưng
    xuất hiện trước sẽ được giữ lại.

    Args:
        rows: Các bản ghi có đủ đặc trưng ứng viên.
        labels: Nhãn tương ứng với từng bản ghi.
        feature_order: Danh sách ứng viên không trùng, mặc định schema.FEATURES.

    Returns:
        Tên đặc trưng có Information Gain lớn nhất (sai số hòa 1e-12).

    Raises:
        ValueError: Danh sách ứng viên rỗng/trùng hoặc số nhãn không khớp.
        KeyError: Một dòng thiếu đặc trưng ứng viên.
    """
    best_feature, _ = _select_best_feature_with_gain(rows, labels, feature_order)
    return best_feature


# Hàm nội bộ vừa chọn đặc trưng tốt nhất vừa trả kèm giá trị Gain để tránh tính lặp lại khi dựng cây.
def _select_best_feature_with_gain(
    rows: Sequence[Record],
    labels: Sequence[Label],
    feature_order: Sequence[str] | None = None,
) -> tuple[str, float]:
    """Giống ``select_best_feature`` nhưng trả thêm gain để tránh tính lại."""
    _validate_rows_and_labels(rows, labels)
    if feature_order is None:
        ordered_features = _schema_feature_order()
    else:
        ordered_features = tuple(feature_order)
    if not ordered_features:
        raise ValueError("feature_order phải chứa ít nhất một đặc trưng.")
    if len(set(ordered_features)) != len(ordered_features):
        raise ValueError("feature_order không được chứa đặc trưng trùng lặp.")

    best_feature = ordered_features[0]
    best_gain = information_gain(rows, labels, best_feature)

    for feature in ordered_features[1:]:
        gain = information_gain(rows, labels, feature)
        if gain > best_gain + _EPSILON:
            best_feature = feature
            best_gain = gain

    return best_feature, best_gain


class ID3Classifier:
    """Bộ phân lớp ID3 hỗ trợ đặc trưng phân loại và nhánh đa giá trị.

    Đầu vào phải được rời rạc hóa trước; lớp này không tự điền ô trống hoặc
    chia khoảng điểm. root là None trước fit, sau fit chứa cây Node.
    """

    # Khởi tạo bộ phân lớp ID3 với thứ tự đặc trưng và các siêu tham số dừng chia nhánh (min_gain, max_depth, min_samples_split).
    def __init__(
        self,
        feature_order: Sequence[str] | None = None,
        *,
        min_gain: float = _EPSILON,
        max_depth: int | None = None,
        min_samples_split: int = 2,
    ) -> None:
        """Cấu hình cây, chưa huấn luyện.

        Args:
            feature_order: Thứ tự xét đặc trưng và xử lý hòa gain; None dùng
                schema.FEATURES. Phải không rỗng và không trùng tên.
            min_gain: Gain tối thiểu để tách, mặc định 1e-12. Gain không dương
                luôn dừng dù min_gain bằng 0.
            max_depth: Độ sâu tối đa; None không giới hạn, 0 chỉ tạo nút gốc.
            min_samples_split: Số mẫu tối thiểu để xét tách nút, nguyên >= 2.

        Raises:
            ValueError: Thứ tự đặc trưng hoặc tham số dừng không hợp lệ.
        """
        if feature_order is None:
            self.feature_order = _schema_feature_order()
        else:
            self.feature_order = tuple(feature_order)
        if not self.feature_order:
            raise ValueError("feature_order phải chứa ít nhất một đặc trưng.")
        if len(set(self.feature_order)) != len(self.feature_order):
            raise ValueError("feature_order không được chứa đặc trưng trùng lặp.")
        if min_gain < 0:
            raise ValueError("min_gain phải lớn hơn hoặc bằng 0.")
        if max_depth is not None and max_depth < 0:
            raise ValueError("max_depth phải lớn hơn hoặc bằng 0 hoặc là None.")
        if (
            isinstance(min_samples_split, bool)
            or not isinstance(min_samples_split, int)
            or min_samples_split < 2
        ):
            raise ValueError("min_samples_split phải là số nguyên lớn hơn hoặc bằng 2.")

        self.min_gain = min_gain
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.root: Node | None = None

    # Huấn luyện cây quyết định ID3 từ danh sách bản ghi và nhãn tương ứng.
    def fit(
        self,
        rows: Sequence[Record],
        labels: Sequence[Label],
    ) -> "ID3Classifier":
        """Huấn luyện cây ID3 từ các bản ghi rời rạc và nhãn tương ứng.

        Args:
            rows: Sequence không rỗng, đủ khóa trong feature_order; giá trị
                đặc trưng phải hashable. Cột ngoài feature_order bị bỏ qua.
            labels: Sequence nhãn hashable, cùng số lượng và thứ tự với rows.

        Returns:
            Chính đối tượng classifier để hỗ trợ gọi nối tiếp.

        Raises:
            ValueError: Dữ liệu rỗng hoặc số nhãn khác số dòng.
            KeyError: Thiếu đặc trưng yêu cầu trong một dòng.
        """
        _validate_rows_and_labels(rows, labels)
        if not rows:
            raise ValueError("Không thể huấn luyện ID3 với tập dữ liệu rỗng.")

        for row in rows:
            missing_features = [
                feature for feature in self.feature_order if feature not in row
            ]
            if missing_features:
                missing_text = ", ".join(missing_features)
                raise KeyError(f"Bản ghi thiếu đặc trưng: {missing_text}.")

        self.root = self._build_tree(
            rows=list(rows),
            labels=list(labels),
            available_features=self.feature_order,
            depth=0,
        )
        return self

    # Dự đoán nhãn cho 1 bản ghi bằng cách đi từ gốc xuống lá; dùng nhãn đa số nút cha nếu gặp giá trị lạ.
    def predict_one(self, row: Record) -> Label:
        """Dự đoán nhãn cho một bản ghi.

        Khi gặp giá trị mới hoặc thiếu đặc trưng tại một nhánh, mô hình trả về
        nhãn đa số đã lưu ở nút hiện tại thay vì phát sinh lỗi.

        Args:
            row: Mapping đặc trưng đã tiền xử lý, không phải hồ sơ thô.

        Returns:
            Nhãn đa số tại lá hoặc nút fallback đầu tiên.

        Raises:
            RuntimeError: Chưa fit mô hình.
        """
        if self.root is None:
            raise RuntimeError("Mô hình chưa được huấn luyện. Hãy gọi fit() trước.")

        node = self.root
        while not node.is_leaf:
            assert node.feature is not None
            value = row.get(node.feature, _MISSING)
            next_node = node.children.get(value)
            if next_node is None:
                return node.prediction
            node = next_node
        return node.prediction

    # Dự đoán nhãn lần lượt cho một danh sách nhiều bản ghi đầu vào.
    def predict(self, rows: Iterable[Record]) -> list[Label]:
        """Dự đoán nhãn cho nhiều bản ghi theo thứ tự đầu vào.

        Args:
            rows: Iterable mapping đã tiền xử lý, có thể là generator.

        Returns:
            Danh sách nhãn cùng thứ tự; iterable rỗng trả danh sách rỗng.

        Raises:
            RuntimeError: Chưa fit khi thực hiện dự đoán một bản ghi.
        """
        return [self.predict_one(row) for row in rows]

    # Xuất toàn bộ cấu trúc cây ID3 thành từ điển (dict) lồng nhau độc lập để lưu trữ hoặc hiển thị.
    def to_dict(self) -> dict[str, object]:
        """Xuất cây thành từ điển lồng nhau độc lập để lưu trữ.

        Mỗi nút lưu nhãn đa số, đặc trưng, số lượng từng nhãn, độ sâu và
        các nhánh con. Khóa nhánh giữ nguyên kiểu giá trị của đặc trưng.

        Returns:
            Bản sao cấu trúc cây bằng dict; thay đổi dict không sửa cây.

        Raises:
            RuntimeError: Chưa fit mô hình.
        """
        if self.root is None:
            raise RuntimeError("Mô hình chưa được huấn luyện. Hãy gọi fit() trước.")

        # Hàm đệ quy chuyển từng đối tượng Node và nhánh con của nó thành dict thuần.
        def export_node(node: Node) -> dict[str, object]:
            children = {}
            for value, child in node.children.items():
                children[value] = export_node(child)

            return {
                "prediction": node.prediction,
                "feature": node.feature,
                "class_counts": dict(node.class_counts),
                "depth": node.depth,
                "children": children,
            }

        return export_node(self.root)

    # Khôi phục đối tượng ID3Classifier và toàn bộ cây nút từ từ điển do to_dict() xuất ra.
    @classmethod
    def from_dict(
        cls,
        tree: Mapping[str, object],
        *,
        feature_order: Sequence[str] | None = None,
        min_gain: float = _EPSILON,
        max_depth: int | None = None,
        min_samples_split: int = 2,
    ) -> "ID3Classifier":
        """Dựng lại bộ phân lớp từ từ điển do ``to_dict`` tạo ra.

        Cấu hình huấn luyện không nằm trong cây nên được truyền riêng (chỉ ảnh
        hưởng khi ``fit`` lại, không ảnh hưởng dự đoán).
        """
        required = {"prediction", "feature", "class_counts", "depth", "children"}

        # Hàm đệ quy đọc từng dict nút, kiểm tra hợp lệ và dựng lại đối tượng Node cùng các nhánh con.
        def import_node(data: Mapping[str, object]) -> Node:
            missing = required - set(data)
            if missing:
                raise ValueError(f"Nút thiếu các khóa: {sorted(missing)}.")
            children_data = data["children"]
            if not isinstance(children_data, Mapping):
                raise ValueError("Khóa 'children' phải là từ điển.")
            node = Node(
                prediction=data["prediction"],
                feature=data["feature"],
                class_counts=dict(data["class_counts"]),
                depth=int(data["depth"]),
            )
            for value, child in children_data.items():
                node.children[value] = import_node(child)
            if node.feature is None and node.children:
                raise ValueError("Nút lá không được có nhánh con.")
            if node.feature is not None and not node.children:
                raise ValueError("Nút phân nhánh phải có ít nhất một nhánh con.")
            return node

        model = cls(
            feature_order,
            min_gain=min_gain,
            max_depth=max_depth,
            min_samples_split=min_samples_split,
        )
        model.root = import_node(tree)
        return model

    # Hàm đệ quy dựng từng nút của cây ID3: kiểm tra điều kiện dừng, chọn đặc trưng tốt nhất và chia nhánh con.
    def _build_tree(
        self,
        *,
        rows: list[Record],
        labels: list[Label],
        available_features: tuple[str, ...],
        depth: int,
    ) -> Node:
        """Tạo cây con từ rows/labels, các đặc trưng còn lại và độ sâu hiện tại.

        Mỗi nút lưu thống kê nhãn trước khi xét điều kiện dừng. Chọn gain cao
        nhất, loại đặc trưng đã chọn và đệ quy cho từng giá trị xuất hiện.
        """
        class_counts = dict(Counter(labels))
        node = Node(
            prediction=_majority_label(labels),
            class_counts=class_counts,
            depth=depth,
        )

        # Các trường hợp dừng đều dùng nhãn đa số đã lưu trong node.
        if len(class_counts) == 1 or not available_features:
            return node
        if len(rows) < self.min_samples_split:
            return node
        if self.max_depth is not None and depth >= self.max_depth:
            return node

        feature, gain = _select_best_feature_with_gain(
            rows, labels, available_features
        )
        # Dùng _EPSILON thay vì 0 để sai số số thực (ví dụ +1e-16) không bị coi là
        # có gain, kể cả khi người dùng đặt min_gain=0.
        if gain <= _EPSILON or gain < self.min_gain:
            return node

        node.feature = feature
        remaining_features = tuple(
            candidate for candidate in available_features if candidate != feature
        )
        partitions: dict[FeatureValue, tuple[list[Record], list[Label]]] = {}

        for row, label in zip(rows, labels, strict=True):
            value = row[feature]
            child_rows, child_labels = partitions.setdefault(value, ([], []))
            child_rows.append(row)
            child_labels.append(label)

        for value, (child_rows, child_labels) in partitions.items():
            node.children[value] = self._build_tree(
                rows=child_rows,
                labels=child_labels,
                available_features=remaining_features,
                depth=depth + 1,
            )
        return node


# Tìm nhãn xuất hiện nhiều nhất trong tập nhãn; nếu đồng hạng thì chọn nhãn đứng đầu theo thứ tự chữ cái (N1 < N2 < N3 < N4).
def _majority_label(labels: Sequence[Label]) -> Label:
    """Chọn nhãn nhiều nhất; nếu hòa, chọn nhãn đứng đầu theo thứ tự chữ cái.

    Quy tắc phá hòa này không phụ thuộc thứ tự dòng dữ liệu và nhất quán với
    ``CategoricalNaiveBayes`` (N1 < N2 < N3 < N4).
    """
    if not labels:
        raise ValueError("Không thể chọn nhãn đa số từ tập rỗng.")

    counts = Counter(labels)
    top_count = max(counts.values())
    tied_labels = [label for label, count in counts.items() if count == top_count]
    return min(tied_labels, key=str)


# Kiểm tra số lượng bản ghi và số lượng nhãn phải khớp nhau trước khi tính toán hoặc huấn luyện.
def _validate_rows_and_labels(
    rows: Sequence[Record],
    labels: Sequence[Label],
) -> None:
    if len(rows) != len(labels):
        raise ValueError(
            "Số lượng bản ghi và số lượng nhãn phải bằng nhau "
            f"(nhận được {len(rows)} và {len(labels)})."
        )

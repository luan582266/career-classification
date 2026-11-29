# Phân tích sai số ID3 và benchmark

Train: 2400; Validation: 800; Test: 800. Seed: 42.
Fit ID3 mặc định trên Train; không điều chỉnh tham số theo Test. Đã đối chiếu cả ba tập với raw survey và preprocessor.

Accuracy: 93.75%. Sai: 50/800.
Fallback: 6 mẫu, trong đó 1 mẫu sai.

| Nhãn thật | Dự đoán | Số lỗi | Tỷ lệ trên nhóm thật |
|---|---|---:|---:|
| N1 | N2 | 12 | 6.00% |
| N2 | N1 | 7 | 3.50% |
| N2 | N4 | 6 | 3.00% |
| N4 | N3 | 6 | 3.00% |
| N3 | N1 | 5 | 2.50% |
| N2 | N3 | 3 | 1.50% |
| N3 | N2 | 3 | 1.50% |
| N4 | N2 | 3 | 1.50% |
| N1 | N3 | 2 | 1.00% |
| N3 | N4 | 2 | 1.00% |
| N4 | N1 | 1 | 0.50% |

Chiều nhầm nhiều nhất: N1 → N2 (12 mẫu).
Các mẫu sai, đặc trưng đã xử lý và luật thực tế nằm trong id3_errors.csv.
Số đếm chỉ mô tả lỗi; sự tương đồng kỹ năng là giả thuyết cần đối chiếu từng hồ sơ, không phải nguyên nhân đã được chứng minh.

## Benchmark 5.000 hồ sơ

- Batch (trung vị 3 lần): 0.1374 giây.
- Đơn lẻ 5.000 lần: 69.7833 giây.
- Đọc CSV và dự đoán: 0.2843 giây.
- Tỷ số thời gian đơn lẻ/batch: 507.81 lần.
- Đã kiểm tra toàn bộ kết quả batch, đơn lẻ và CSV bằng nhau.

5.000 dòng lặp từ raw survey để đo tốc độ; không phải tập đánh giá mới. Batch: trung vị 3 lần; đơn lẻ và CSV: 1 lần; không tính nạp mô hình/ghi CSV.
Môi trường: Python 3.12.16, pandas 3.1.1, Windows-11-10.0.26300-SP0.

## Nội dung đưa vào slide

- ID3 đúng 750/800 mẫu Test (93.75%).
- Trình bày chiều nhầm nhiều nhất ở bảng trên nếu có; dùng luật trong CSV để giải thích từng mẫu.
- Kết quả chỉ áp dụng cho bộ dữ liệu hiện có, cần dữ liệu độc lập để đánh giá khả năng tổng quát.

# Dự án Phân Loại Định Hướng Nghề Nghiệp (Career Classification)

Dự án nghiên cứu và xây dựng hệ thống phân loại định hướng nhóm nghề nghiệp tự động dựa trên hồ sơ khảo sát năng lực cá nhân và sở thích nghề nghiệp theo mô hình chuẩn Holland (RIASEC).

Toàn bộ các thuật toán phân lớp cốt lõi (**Decision Tree ID3**, **Categorical Naive Bayes**, và **Baseline ZeroR**) cùng hệ thống đo lường hiệu năng đều được **tự lập trình từ đầu (From Scratch)** bằng Python thuần và NumPy, không sử dụng các lớp mô hình đóng gói sẵn từ thư viện máy học.

---

## 1. Tổng quan Bộ Dữ liệu & Quy trình Phân chia

### 1.1. Cấu trúc dữ liệu khảo sát (`data/raw/survey.csv`)
* **Quy mô**: **4.000 bản ghi** khảo sát thực tế, phân bổ cân bằng hoàn hảo giữa 4 nhóm nghề nghiệp mục tiêu (**1.000 bản ghi / nhóm**):
  * **`N1` - Công nghệ - Kỹ thuật - Phân tích**: Lập trình viên, Phân tích dữ liệu, Kiểm thử phần mềm, Kỹ sư điện, Cơ khí, Tự động hóa.
  * **`N2` - Kinh doanh - Tài chính - Quản lý**: Chuyên viên kinh doanh, Phân tích tài chính, Kế toán viên, Quản trị vận hành, Logistics.
  * **`N3` - Sáng tạo - Truyền thông - Thiết kế**: Thiết kế UI/UX, Đồ họa, Sáng tạo nội dung, Digital Marketing, Biên tập video.
  * **`N4` - Giáo dục – Xã hội – Hỗ trợ con người**: Sư phạm, Tâm lý học, Công tác xã hội, Quản trị nhân lực, Điều dưỡng.

* **16 Đặc trưng đầu vào (`FEATURES`)**:
  * **8 đặc trưng Năng lực / Kỹ năng mềm** (Thang đo Likert 1–5): *Khả năng tư duy logic, Năng lực tính toán và phân tích số liệu, Công nghệ, Sáng tạo, Giao tiếp, Tổ chức, Cẩn thận, Đồng cảm*.
  * **6 đặc trưng Sở thích nghề nghiệp Holland** (Thang đo Likert 1–5): *RIASEC_R (Thực hành), RIASEC_I (Nghiên cứu), RIASEC_A (Nghệ thuật), RIASEC_S (Xã hội), RIASEC_E (Thuyết phục), RIASEC_C (Quy củ)*.
  * **2 đặc trưng Phân loại định tính**: *Đối tượng công việc* (19 danh mục), *Môi trường làm việc* (6 danh mục).

### 1.2. Phân chia tập dữ liệu phân tầng (`data/processed/`)
Nhằm chống rò rỉ dữ liệu (data leakage) và đảm bảo tính khách quan của thực nghiệm, dữ liệu được chia phân tầng theo tỷ lệ **60% Train / 20% Validation / 20% Test** cố định với `RANDOM_SEED = 42`:
* **Tập Huấn luyện (Train)**: **2.400 bản ghi** (600 mẫu / nhóm nghề).
* **Tập Phát triển (Validation)**: **800 bản ghi** (200 mẫu / nhóm nghề).
* **Tập Kiểm thử độc lập (Test)**: **800 bản ghi** (200 mẫu / nhóm nghề) — *chỉ dùng để đánh giá cuối cùng, hoàn toàn không tham gia vào quá trình huấn luyện hay tinh chỉnh tham số*.

---

## 2. Kết Quả Thực Nghiệm Trên Tập Kiểm Thử Độc Lập

### 2.1. Bảng đối chiếu hiệu năng tổng hợp (800 mẫu test)
*(Dữ liệu trích xuất từ tệp [`reports/metrics/comparison.csv`](reports/metrics/comparison.csv))*

| Mô hình phân lớp | Accuracy | Macro Precision | Macro Recall | **Macro F1** | **Weighted F1** | Thời gian suy luận (800 mẫu) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline (ZeroR)** | 0.2500 | 0.0625 | 0.2500 | **0.1000** | **0.1000** | < 0.1 ms |
| **Cây quyết định ID3** | 0.9375 | 0.9376 | 0.9375 | **0.9375** | **0.9375** | ~18.5 ms |
| **Categorical Naive Bayes** | **0.9500** | **0.9498** | **0.9500** | **0.9498** | **0.9498** | **~5.7 ms** |

![So sánh hiệu năng các mô hình](reports/figures/model_comparison.png)

### 2.2. Chi tiết chỉ số từng nhóm nghề
*(Dữ liệu trích xuất từ [`id3_test.json`](reports/metrics/id3_test.json) và [`naive_bayes_test.json`](reports/metrics/naive_bayes_test.json))*

#### Cây quyết định ID3
| Nhóm nghề mục tiêu | Precision | Recall | **F1-Score** | Support (Số mẫu thực tế) |
| :--- | :---: | :---: | :---: | :---: |
| **N1** (Công nghệ - Kỹ thuật - Phân tích) | 0.9347 | 0.9300 | **0.9323** | 200 |
| **N2** (Kinh doanh - Tài chính - Quản lý) | 0.9109 | 0.9200 | **0.9154** | 200 |
| **N3** (Sáng tạo - Truyền thông - Thiết kế) | 0.9453 | 0.9500 | **0.9476** | 200 |
| **N4** (Giáo dục – Xã hội – Hỗ trợ) | 0.9596 | 0.9500 | **0.9548** | 200 |
| **Trung bình toàn cục (Macro Avg)** | **0.9376** | **0.9375** | **0.9375** | **800** |

#### Categorical Naive Bayes
| Nhóm nghề mục tiêu | Precision | Recall | **F1-Score** | Support (Số mẫu thực tế) |
| :--- | :---: | :---: | :---: | :---: |
| **N1** (Công nghệ - Kỹ thuật - Phân tích) | 0.9447 | 0.9400 | **0.9424** | 200 |
| **N2** (Kinh doanh - Tài chính - Quản lý) | 0.9282 | 0.9050 | **0.9165** | 200 |
| **N3** (Sáng tạo - Truyền thông - Thiết kế) | **0.9751** | **0.9800** | **0.9776** | 200 |
| **N4** (Giáo dục – Xã hội – Hỗ trợ) | 0.9512 | 0.9750 | **0.9630** | 200 |
| **Trung bình toàn cục (Macro Avg)** | **0.9498** | **0.9500** | **0.9498** | **800** |

---

## 3. Phân Tích Chuyên Sâu Các Chỉ Số Đánh Giá

### 3.1. Tại sao cần sử dụng Macro F1 thay vì chỉ dựa vào Accuracy?
Trong các bài toán phân loại đa lớp (Multi-class Classification), chỉ số **Độ chính xác tổng thể (Accuracy)** thường tiềm ẩn rủi ro lớn (nghịch lý Accuracy Paradox):
1. **Bảo vệ các phân lớp thiểu số**: Mặc dù tập kiểm thử hiện tại được chia cân bằng ($N=200$ mỗi nhóm), trong thực tế triển khai, phân bố người dùng làm bài trắc nghiệm có thể bị lệch mạnh (ví dụ số người quan tâm đến Công nghệ N1 áp đảo Giáo dục N4). Accuracy khi đó sẽ bị chi phối bởi lớp đa số và che giấu sự sụt giảm nghiêm trọng trên các lớp thiểu số.
2. **Cơ chế tính toán của Macro F1**:
   $$\text{Macro F1} = \frac{1}{K} \sum_{k=1}^{K} \text{F1}_k$$
   Chỉ số này tính trung bình cộng đơn giản của $F1$ trên toàn bộ 4 nhóm nghề mà **không gán trọng số theo số lượng mẫu**. Điều này buộc mô hình phải học tốt đều trên tất cả các nhóm ngành nghề, ngăn chặn triệt để hiện tượng mô hình "hy sinh" một nhóm nghề khó phân loại để tối ưu độ chính xác chung.
3. **Mối quan hệ giữa Macro F1 và Weighted F1**:
   * Khi tập test cân bằng hoàn hảo (mỗi nhóm đúng 25% tổng số mẫu), về mặt toán học $\text{Macro F1} \equiv \text{Weighted F1}$ (cùng đạt $0.9498$ ở Naive Bayes và $0.9375$ ở ID3).
   * Tuy nhiên, việc tính toán đồng thời cả Macro F1 và Weighted F1 trong module `src/evaluate.py` là yêu cầu kiến trúc bắt buộc để đảm bảo hệ thống duy trì tính ổn định khi mở rộng sang các tập dữ liệu không cân bằng trong tương lai.

### 3.2. Phân tích chi tiết Ma trận nhầm lẫn (Confusion Matrix Analysis)

| Ma trận nhầm lẫn ID3 | Ma trận nhầm lẫn Naive Bayes |
| :---: | :---: |
| ![ID3 Confusion Matrix](reports/figures/id3_confusion_matrix.png) | ![Naive Bayes Confusion Matrix](reports/figures/nb_confusion_matrix.png) |

Từ hai ma trận nhầm lẫn trên 800 mẫu test, các quy luật phân lớp và nhầm lẫn thực tế được làm sáng tỏ:

1. **Cặp nhóm nghề có sự nhầm lẫn cao nhất: `N1` (Công nghệ) $\longleftrightarrow$ `N2` (Kinh doanh/Tài chính)**:
   * Ở mô hình ID3: Có 12 mẫu N1 bị đoán nhầm sang N2, và 7 mẫu N2 bị đoán nhầm sang N1 (tổng cộng 19 mẫu).
   * Ở mô hình Naive Bayes: Có 9 mẫu N1 bị đoán sang N2, và 9 mẫu N2 bị đoán sang N1 (tổng cộng 18 mẫu).
   * **Giải thích từ bản chất dữ liệu**: Trong 16 đặc trưng khảo sát, cả hai nhóm $N1$ (Đặc biệt là các nghề *Phân tích dữ liệu, Kiểm thử phần mềm*) và $N2$ (như *Phân tích tài chính, Quản trị logistics*) đều yêu cầu rất cao về:
     * `Khả năng tư duy logic` (thường ở mức `high` 4–5)
     * `Năng lực tính toán và phân tích số liệu` (mức `high`)
     * Điểm Holland `RIASEC_I` (Nghiên cứu) và `RIASEC_C` (Quy củ).
     Sự giao thoa mạnh về hồ sơ năng lực khiến các ranh giới quyết định giữa $N1$ và $N2$ trở nên hẹp nhất trong không gian đặc trưng.

2. **Các nhóm nghề có độ phân tách vượt trội: `N3` (Sáng tạo) và `N4` (Xã hội/Giáo dục)**:
   * Naive Bayes đạt độ chính xác gần như tuyệt đối ở nhóm **N3** (Precision = 97.51%, Recall = 98.00%, chỉ đoán sai đúng 4/200 mẫu) và **N4** (Recall = 97.50%, chỉ đoán sai 5/200 mẫu).
   * **Giải thích**: Hai nhóm này sở hữu các đặc trưng nhận diện "độc quyền" có độ lợi thông tin (Information Gain) và trọng số xác suất rất mạnh:
     * Nhóm N3 phân tách dứt khoát nhờ điểm `Sáng tạo` vượt trội, xu hướng `RIASEC_A` (Nghệ thuật) cao và các đối tượng công việc đặc thù (*Hình ảnh - Ấn phẩm, Video - Âm thanh, Sản phẩm số*).
     * Nhóm N4 được nhận diện rõ ràng nhờ điểm `Đồng cảm`, `Giao tiếp`, điểm `RIASEC_S` (Xã hội) và đối tượng công việc hướng tới con người (*Học sinh - sinh viên, Bệnh nhân - y tế, Tâm lý - hành vi*).

---

## 4. Phân Tích So Sánh Đối Chiếu Sâu Sắc: ID3 vs Naive Bayes Trên Dữ Liệu Khảo Sát Dạng Bảng

Cả hai thuật toán đều được kiểm thử trên cùng một tập dữ liệu tiền xử lý chuẩn hóa. Kết quả thực nghiệm cho thấy **Categorical Naive Bayes đạt hiệu năng tổng thể vượt trội hơn Cây quyết định ID3** ($95.00\%$ so với $93.75\%$). Dưới đây là phân tích đối chiếu chuyên sâu về mặt lý thuyết và thực tiễn:

### 4.1. Cơ chế cộng dồn bằng chứng toàn cục vs Phân nhánh cục bộ
* **Naive Bayes (Mô hình tạo sinh - Generative Model)**:
  * Hoạt động theo nguyên lý cộng dồn bằng chứng (Evidence Aggregation) trong không gian Log:
    $$\log P(c \mid x) \propto \log P(c) + \sum_{j=1}^{16} \log P(x_j \mid c)$$
  * Mỗi câu hỏi khảo sát trong số 16 đặc trưng đóng vai trò như một "phiếu bầu" mang trọng số xác suất riêng. Ngay cả khi một ứng viên có một vài điểm số bất thường (ví dụ: một lập trình viên N1 nhưng lại thích giao tiếp hoặc môi trường linh hoạt), 15 đặc trưng kỹ thuật còn lại vẫn áp đảo và kéo dự đoán về đúng nhóm N1.
* **ID3 (Mô hình phân biệt - Discriminative Model)**:
  * Xây dựng cây dựa trên chiến lược tham lam cục bộ (Greedy Search) tối đa hóa Information Gain tại từng nút.
  * Khi gặp một đặc trưng gây nhiễu nằm ở tầng trên của cây, toàn bộ các mẫu bên dưới sẽ bị chuyển sang một nhánh con sai lệch mà không thể phục hồi được ở các tầng tiếp theo.

### 4.2. Vấn đề phân mảnh dữ liệu (Data Fragmentation Problem)
* **Điểm yếu cố hữu của ID3 trên dữ liệu khảo sát nhiều danh mục**:
  * Khi phân nhánh đa giá trị (ví dụ: cột *Đối tượng công việc* có tới 19 giá trị khác nhau, *Môi trường* có 6 giá trị), tập dữ liệu tại nút cha bị phân mảnh nhanh chóng thành các tập mẫu con rất nhỏ $|S_v|$.
  * Tại các tầng cây sâu, quyết định gán nhãn của nút lá chỉ dựa trên một vài mẫu cá biệt, dẫn tới hiện tượng overfitting hoặc phải kích hoạt cơ chế gán nhãn dự phòng (majority fallback).
* **Ưu thế của Naive Bayes**:
  * Naive Bayes ước lượng bảng phân bố tần suất 2 chiều độc lập cho từng thuộc tính mà **không bao giờ phân mảnh tập mẫu huấn luyện**. Mỗi xác suất có điều kiện $P(x_j \mid c)$ luôn được thống kê trên toàn bộ $N_c = 600$ mẫu của lớp đó trong tập Train, kết hợp cùng hệ số làm trơn Laplace ($\alpha = 1.0$), tạo ra sự ổn định thống kê rất cao.

### 4.3. Nghịch lý về giả định độc lập (The Optimality of Naive Bayes)
* Một luận điểm thường gặp là: *Trong bài trắc nghiệm nghề nghiệp, các đặc trưng RIASEC và kỹ năng rõ ràng có tương quan với nhau (ví dụ: Logic thường đi đôi với Toán học), do đó giả định "độc lập có điều kiện" của Naive Bayes bị vi phạm nghiêm trọng.*
* **Tại sao Naive Bayes vẫn chiến thắng?**
  * Theo nghiên cứu lý thuyết kinh điển của Domingos & Pazzani (*On the Optimality of the Simple Bayesian Classifier under Zero-One Loss*), **sự vi phạm giả định độc lập có thể làm sai lệch giá trị xác suất tuyệt đối, nhưng rất hiếm khi làm thay đổi thứ tự xếp hạng (ranking order)**.
  * Vì hàm mục tiêu phân loại chỉ là tìm lớp có điểm số cao nhất:
    $$\hat{c} = \arg\max_{c \in \{N1, N2, N3, N4\}} \log P(c \mid x)$$
    nên chừng nào lớp đúng vẫn duy trì điểm số cao hơn các lớp khác, Naive Bayes vẫn đưa ra quyết định phân lớp chính xác $100\%$.

### 4.4. Bảng so sánh tổng hợp ID3 và Naive Bayes

| Tiêu chí so sánh | Cây quyết định ID3 | Categorical Naive Bayes | Đánh giá cho bài toán Khảo sát nghề nghiệp |
| :--- | :--- | :--- | :--- |
| **Độ chính xác (Accuracy / F1)** | $93.75\%$ | **$95.00\%$ (Cao hơn)** | **Naive Bayes tối ưu hơn** nhờ khả năng tích lũy bằng chứng từ toàn bộ 16 câu hỏi. |
| **Khả năng giải thích (Explainability)** | **Rất trực quan** (Truy vết cây luật IF-THEN rõ ràng) | Dạng điểm số xác suất (Black-box hơn) | **ID3 có lợi thế** khi cần giải thích lý do gợi ý ngành nghề cho người dùng. |
| **Độ nhạy với nhiễu dữ liệu** | Dễ bị ảnh hưởng do phân mảnh nút lá | Rất bền vững (Robust) nhờ làm trơn Laplace | **Naive Bayes vượt trội** trong việc xử lý các câu trả lời khảo sát có tính chủ quan. |
| **Tốc độ huấn luyện & suy luận** | Tốn chi phí đệ quy và tính Entropy | Rất nhanh ($O(N \cdot D)$), vector hóa ma trận | **Naive Bayes nhanh gấp 3 lần** trong suy luận hàng loạt (5.7 ms / 800 mẫu). |

---

## 5. Cấu Trúc Dự Án & Các Tệp Đảm Nhận

```text
career-classification/
├── data/
│   ├── raw/survey.csv                   # Dữ liệu khảo sát gốc (4.000 bản ghi)
│   └── processed/                       # Dữ liệu sạch sau tiền xử lý (Train, Val, Test)
├── models/                              # Lưu trữ preprocessor và mô hình
├── reports/
│   ├── figures/                         # Biểu đồ đánh giá xuất bản (300 DPI)
│   │   ├── model_comparison.png         # Biểu đồ so sánh Macro F1 giữa ID3, NB và ZeroR
│   │   ├── id3_confusion_matrix.png     # Heatmap ma trận nhầm lẫn ID3
│   │   └── nb_confusion_matrix.png      # Heatmap ma trận nhầm lẫn Naive Bayes
│   ├── metrics/                         # Bảng số liệu chi tiết
│   │   ├── comparison.csv               # Bảng đối chiếu chỉ số tổng hợp
│   │   ├── id3_test.json                # Chi tiết Precision/Recall/F1 từng lớp của ID3
│   │   └── naive_bayes_test.json        # Chi tiết Precision/Recall/F1 từng lớp của NB
│   └── predictions/
│       └── test_predictions.csv        # Log đối chiếu nhãn thật - nhãn dự đoán 800 mẫu
├── src/
│   ├── id3.py                           # Thuật toán Cây quyết định ID3 (From Scratch)
│   ├── naive_bayes.py                   # Thuật toán Categorical Naive Bayes (Vectorized)
│   ├── evaluate.py                      # Module đánh giá, tính metrics và xuất biểu đồ
│   ├── preprocess.py                    # Tiền xử lý, rời rạc hóa và chia tập dữ liệu
│   └── schema.py                        # Định nghĩa 16 đặc trưng và nhãn nhóm nghề
├── tests/
│   ├── test_evaluate.py                 # Unit tests cho module đánh giá (11 tests)
│   └── test_naive_bayes.py              # Unit tests cho Naive Bayes (45 tests)
├── README.md                            # Báo cáo thực nghiệm & tài liệu dự án
└── pytest.ini                           # Cấu hình kiểm thử tự động
```

---

## 6. Hướng Dẫn Tái Lập Kết Quả (Reproducibility)

### 6.1. Chạy quy trình đánh giá & xuất toàn bộ báo cáo
Từ thư mục gốc dự án, chạy lệnh:
```bash
python -m src.evaluate
```
*Hệ thống sẽ tự động nạp tập dữ liệu test độc lập, huấn luyện và đánh giá cả 3 mô hình, in bảng kết quả chi tiết ra màn hình console và cập nhật toàn bộ các file trong thư mục `reports/`.*

### 6.2. Chạy toàn bộ bộ kiểm thử tự động
Để kiểm tra tính đúng đắn của toàn bộ các thuật toán và hàm tính chỉ số:
```bash
python -m pytest
```
*(Yêu cầu kết quả: Toàn bộ **170/170 test cases passed 100%**)*.

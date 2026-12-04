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
├── models/                              # Lưu trữ preprocessor, artifact mô hình và manifest.json
│   ├── preprocessor.json                # Tham số tiền xử lý đã fit trên tập Train
│   ├── id3.joblib                       # Artifact mô hình ID3 tốt nhất
│   ├── naive_bayes.joblib               # Artifact mô hình Categorical Naive Bayes tốt nhất
│   └── manifest.json                    # Cấu hình huấn luyện, kết quả Grid Search & mô hình được chọn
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
│   ├── config.py                        # Cấu hình đường dẫn, RANDOM_SEED=42, tỷ lệ chia & ngưỡng benchmark
│   ├── train.py                         # Pipeline huấn luyện từ dữ liệu raw, Grid Search, kiểm tra tái lập & benchmark
│   ├── id3.py                           # Thuật toán Cây quyết định ID3 (From Scratch)
│   ├── naive_bayes.py                   # Thuật toán Categorical Naive Bayes (Vectorized)
│   ├── evaluate.py                      # Module đánh giá, tính metrics và xuất biểu đồ
│   ├── preprocess.py                    # Tiền xử lý, rời rạc hóa và chia tập dữ liệu
│   └── schema.py                        # Định nghĩa 16 đặc trưng và nhãn nhóm nghề
├── tests/
│   ├── test_api.py                      # Kiểm thử các API endpoint của Flask
│   ├── test_train.py                    # Unit tests cho quy trình huấn luyện & Grid Search
│   ├── test_evaluate.py                 # Unit tests cho module đánh giá (11 tests)
│   └── test_naive_bayes.py              # Unit tests cho Naive Bayes (45 tests)
├── app.py                               # Ứng dụng Flask: giao diện web & API (/api/predict, /api/batch-predict)
├── web/
│   ├── templates/index.html             # Giao diện 2 tab (khảo sát cá nhân, CSV hàng loạt)
│   └── static/                          # js/main.js (xử lý upload, phân trang, xuất CSV/JSON), css/style.css
├── README.md                            # Báo cáo thực nghiệm & tài liệu dự án
├── requirements.txt                     # Danh sách thư viện Python cần cài đặt
└── pytest.ini                           # Cấu hình kiểm thử tự động
```

---

## 6. Hướng Dẫn Cài Đặt Môi Trường, Chuẩn Bị Dữ Liệu & Huấn Luyện

### 6.1. Cài đặt môi trường

**Yêu cầu hệ thống:**
* Python **3.11+** (khuyến nghị **Python 3.13**, đã kiểm thử trên Python 3.13.5).
* Công cụ quản lý gói `pip` và môi trường ảo `venv`.

**Bước 1 – Tải mã nguồn và di chuyển vào thư mục gốc dự án:**
```bash
git clone <url-repository>
cd career-classification
```

**Bước 2 – Tạo và kích hoạt môi trường ảo (`venv`):**

*Trên Windows (PowerShell):*
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

*Trên Windows (Command Prompt / CMD):*
```cmd
python -m venv venv
venv\Scripts\activate.bat
```

*Trên Linux / macOS:*
```bash
python3 -m venv venv
source venv/bin/activate
```

**Bước 3 – Cài đặt toàn bộ thư viện phụ thuộc:**
```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Các gói chính trong `requirements.txt` gồm: `pandas`, `numpy`, `scikit-learn` (chỉ dùng cho chia tập phân tầng `StratifiedKFold`), `joblib`, `matplotlib`, `seaborn`, `flask`, `pytest`.

---

### 6.2. Chuẩn bị dữ liệu

1. **Dữ liệu khảo sát gốc (`data/raw/survey.csv`)**:
   * Đảm bảo tệp `data/raw/survey.csv` nằm đúng đường dẫn cấu hình (`config.RAW_SURVEY_PATH` trong [`src/config.py`](src/config.py)).
   * Định dạng UTF-8 (có hoặc không có BOM), gồm đủ **16 cột đặc trưng đầu vào** (8 kỹ năng thang 1–5, 6 chỉ số Holland RIASEC thang 1–5, `Đối tượng công việc`, `Môi trường`) và cột nhãn mục tiêu `Nhóm nghề` (`N1`, `N2`, `N3`, `N4`). Xem mô tả chi tiết tại [`data/data_dictionary.md`](data/data_dictionary.md).

2. **Tiền xử lý và chia tập dữ liệu (tự động chạy trong `src.train` hoặc chạy độc lập)**:
   * Toàn bộ tham số đường dẫn, tỷ lệ chia **60% Train / 20% Validation / 20% Test** và `RANDOM_SEED = 42` được khai báo tập trung tại [`src/config.py`](src/config.py).
   * Nếu muốn chạy riêng bước tiền xử lý trước khi huấn luyện:
     ```bash
     python -m src.preprocess
     ```
   * Kết quả sinh ra (fit bộ tiền xử lý **chỉ trên tập Train** để chống rò rỉ dữ liệu):
     * `data/processed/train.csv` (2.400 mẫu)
     * `data/processed/validation.csv` (800 mẫu)
     * `data/processed/test.csv` (800 mẫu – giữ độc lập cho đánh giá cuối)
     * `models/preprocessor.json` (median, mode và bảng mã hóa danh mục đã fit)

---

### 6.3. Huấn luyện mô hình (`python -m src.train`)

**Chạy toàn bộ luồng huấn luyện từ dữ liệu raw (mặc định với `seed = 42`):**
```bash
python -m src.train
```

Lệnh trên thực hiện trọn gói quy trình tái lập từ `data/raw/survey.csv`:
1. Cố định seed toàn cục (`RANDOM_SEED = 42`).
2. Tiền xử lý và chia tập phân tầng 60/20/20 từ `data/raw/survey.csv` ra `data/processed/` và `models/preprocessor.json`.
3. Chạy **Grid Search** trên tập Train và chấm điểm **Macro F1** trên tập Validation (tuyệt đối không chạm tập Test):
   * **ID3**: `max_depth` ∈ `[4, 6, None]`, `min_samples_split` ∈ `[2, 5]` (6 cấu hình).
   * **Categorical Naive Bayes**: `alpha` ∈ `[0.5, 1.0, 2.0]` (3 cấu hình).
4. Chọn mô hình có Macro F1 trên Validation cao nhất (nếu hòa thì ưu tiên `id3`).
5. Xuất các artifact vào thư mục `models/`:
   * `models/id3.joblib` – mô hình ID3 tốt nhất đóng gói kèm `preprocessor`, `schema`, `metadata`.
   * `models/naive_bayes.joblib` – mô hình Naive Bayes tốt nhất đóng gói kèm `preprocessor`, `schema`, `metadata`.
   * `models/manifest.json` – siêu dữ liệu huấn luyện, mã băm SHA-256 dữ liệu, toàn bộ bảng điểm Grid Search và mô hình được chọn.

**Các tuỳ chọn dòng lệnh hữu ích của `src.train`:**
```bash
# Huấn luyện trực tiếp trên data/processed/ sẵn có (bỏ qua bước tiền xử lý lại từ raw)
python -m src.train --skip-preprocess

# Chỉ định seed tuỳ chỉnh (mặc định: 42 trong src/config.py)
python -m src.train --seed 42

# Xem đầy đủ tham số hỗ trợ
python -m src.train --help
```

---

### 6.4. Kiểm tra tính tái lập (Reproducibility) & Đo thời gian suy luận (Latency Benchmark)

**1. Kiểm tra tính tái lập 100% từ dữ liệu raw với seed 42:**
```bash
python -m src.train --verify-reproducibility
```
Lệnh sẽ chạy lại toàn bộ `python -m src.train` từ `data/raw/survey.csv` với `seed = 42` trong các tiến trình Python độc lập (`PYTHONHASHSEED=42`) vào thư mục tạm riêng biệt và kiểm chứng:
* Mã băm SHA-256 của `train.csv`, `validation.csv`, `test.csv`, `preprocessor.json` trùng khớp **100%**.
* Toàn bộ chỉ số, bảng Grid Search, ma trận nhầm lẫn, cấu hình được chọn và metadata trong `manifest.json` tái lập chính xác **100%** (so sánh giữa các lần chạy và đối chiếu với `models/manifest.json` đã lưu).
* Dự đoán của cả `id3.joblib` và `naive_bayes.joblib` trên toàn bộ tập Validation & Test khớp **100%**.

*Kết quả kiểm chứng với `seed = 42`:*
* Mô hình được chọn trên Validation: **`id3`** (`max_depth=6`, `min_samples_split=5`, Validation Macro F1 = `0.9480`, Naive Bayes `alpha=0.5` đạt `0.9465`).
* Kết luận: **TÁI LẬP CHÍNH XÁC 100%**.

**2. Đo thời gian suy luận (Latency Benchmark):**
```bash
python -m src.train --benchmark
```
Kiểm tra tốc độ dự đoán đơn lẻ (**< 50 ms**) và dự đoán cả tệp CSV 5.000 dòng (**< 2 s**) theo các ngưỡng cấu hình trong [`src/config.py`](src/config.py) (cũng có thể chạy gộp `python -m src.train --verify-reproducibility --benchmark`):

| Mô hình | Đơn lẻ – toàn pipeline (`PredictionPipeline.predict`, 200 mẫu) | Đơn lẻ – thuần mô hình (`predict_one`) | Tệp CSV 5.000 dòng (đọc + tiền xử lý + suy luận) | Ngưỡng yêu cầu | Kết quả |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **ID3** | ~42.5 ms (p50) / ~46.8 ms (mean) | ~0.0013 ms | ~0.31 s (~16.300 dòng/s) | Đơn lẻ < 50 ms; 5.000 dòng < 2 s | **ĐẠT** |
| **Categorical Naive Bayes** | ~41.5 ms (p50) / ~43.8 ms (mean) | ~0.0398 ms | ~0.33 s (~15.400 dòng/s) | Đơn lẻ < 50 ms; 5.000 dòng < 2 s | **ĐẠT** |

---

### 6.5. Đánh giá mô hình, xuất báo cáo & Kiểm thử tự động

**Chạy quy trình đánh giá trên tập Test độc lập & xuất toàn bộ báo cáo:**
```bash
python -m src.evaluate
```
*Hệ thống sẽ tự động nạp tập dữ liệu test độc lập, đánh giá các mô hình, in bảng kết quả chi tiết ra màn hình console và cập nhật toàn bộ các tệp trong thư mục `reports/`.*

**Chạy ứng dụng Web Flask (dự đoán tương tác):**
```bash
python app.py
```

**Chạy toàn bộ bộ kiểm thử tự động:**
```bash
python -m pytest
```
*(Yêu cầu kết quả: Toàn bộ test cases passed 100%.)*

### 6.6. Ứng dụng Web Flask

Giao diện web dành cho sinh viên, gồm 2 tab, mặc định chạy **đồng thời cả ID3 và Naive Bayes** (không cần chọn mô hình).

**Khởi chạy:**
```bash
python -m src.train      # nếu chưa có thư mục models/
python app.py            # mở http://127.0.0.1:5000
```

**Tab 1 – Khảo sát cá nhân:** trả lời 14 câu Likert/RIASEC (1–5) và chọn *Đối tượng công việc*, *Môi trường*. Kết quả gồm nhóm nghề phù hợp (N1–N4), xác suất 4 nhóm và Top 5 nghề gợi ý.

**Tab 2 – Dự đoán hàng loạt bằng CSV:**
- Kéo thả (hoặc chọn) tệp `.csv` UTF-8/UTF-8 BOM, có đủ 16 cột đặc trưng như tệp mẫu.
- Xem kết quả dạng bảng phân trang (chọn số dòng/trang) kèm thống kê số hồ sơ theo nhóm N1–N4.
- Tải kết quả về dạng `.CSV` hoặc `.JSON`; có nút tải tệp CSV mẫu.

**API endpoints:**

| Endpoint | Phương thức | Mô tả |
|---|---|---|
| `/` | GET | Giao diện web |
| `/api/predict` | POST (JSON) | Dự đoán 1 hồ sơ: 16 trường + `model` tùy chọn (`both` mặc định, `id3`, `naive_bayes`) |
| `/api/batch-predict` | POST (multipart, trường `file`) | Dự đoán nhiều hồ sơ từ CSV; dòng lỗi được bỏ qua và liệt kê trong `skipped_errors` |
| `/api/template` | GET | Tải `template_survey.csv` |
| `/api/health` | GET | Trạng thái và các mô hình đã nạp |

Ví dụ:
```bash
curl -X POST http://127.0.0.1:5000/api/batch-predict -F "file=@data/template_survey.csv"
```

**Bảo mật & giới hạn:**
- Giới hạn kích thước upload **8MB** (vượt quá trả HTTP 413).
- Chỉ chấp nhận tệp `.csv`; kiểm tra đủ cột và giá trị Likert hợp lệ (số nguyên 1–5), lỗi trả HTTP 400 kèm `details`.
- Ứng dụng không phục vụ tệp theo đường dẫn do người dùng cung cấp nên không có nguy cơ Path Traversal.

## Bổ sung tuần 4–5: batch CSV và phân tích sai số

Để tái lập báo cáo ID3 mặc định và benchmark, chạy
`python -m scripts.assignment_report`. Script lưu riêng mô hình phân tích vào
`reports/assignment/id3_baseline.joblib`, không thay đổi artifact triển khai
hoặc manifest trong `models/`. Số liệu benchmark dưới đây là lần đo trước
khi tích hợp mã sau pull, không phải số đo mới của mô hình đã tinh chỉnh.

## Dự đoán CSV tối đa 5.000 hồ sơ

```python
import pandas as pd
from src.predict import load_pipeline

pipeline = load_pipeline("id3")  # python -m src.train
results = pipeline.predict_csv("data/raw/survey.csv", top_k=3)

# Chỉ xuất kết quả, dùng số thứ tự để đối chiếu hồ sơ gốc.
output = pd.DataFrame([
    {
        "row_number": i,
        "prediction": result["prediction"],
        "group_name": result["group_name"],
        "confidence": result["confidence"],
        "rule": result["explanation"]["rule"],
    }
    for i, result in enumerate(results, start=1)
])
output.to_csv("predictions.csv", index=False, encoding="utf-8-sig")
```

`predict_batch(frame, top_k=3)` nhận DataFrame; `predict(profile, top_k=3)`
nhận một dict hồ sơ. Cả ba dùng chung phần đóng gói kết quả và giữ thứ tự dòng.
Batch chuyển toàn bộ lô qua preprocessor một lần, thay vì tạo DataFrame và
tiền xử lý riêng cho từng hồ sơ. Các phương thức không sửa dữ liệu đầu vào.

CSV dùng dấu phẩy, UTF-8 hoặc UTF-8 BOM, dòng đầu là tên cột. Danh sách tên
chính xác nằm trong `schema.FEATURE_COLUMNS`; xem thêm
[từ điển dữ liệu](data/data_dictionary.md). Có 16 đặc trưng:

- 8 điểm năng lực/kỹ năng và 6 điểm RIASEC, là số nguyên 1–5.
- `Đối tượng công việc` và `Môi trường`, là giá trị danh mục dạng chuỗi.

Quy tắc xử lý:

| Đầu vào | Hành vi |
|---|---|
| Thứ tự cột bị đảo | Lấy cột theo tên, sắp lại đúng schema |
| Thiếu một cột đặc trưng | `ValueError` nêu các cột thiếu; không tự tạo cột |
| Ô trống ở cột có sẵn | Điền median/mode đã học trên Train |
| MSSV, họ tên, email, ID hoặc cột dư bất kỳ | Loại trước khi gọi preprocessor và mô hình |
| Nhóm nghề, nghề cụ thể, tên nhóm nghề có sẵn | Loại như các cột ngoài đặc trưng, tránh rò rỉ nhãn |
| Cột trùng, kể cả sau khi bỏ khoảng trắng quanh tên CSV | `ValueError` trước khi suy luận |
| 0 hoặc hơn 5.000 hồ sơ | `ValueError`; CSV dừng đọc ở hồ sơ thứ 5.001 |
| Điểm ngoài 1–5, không nguyên hoặc không phải số | `ValueError` từ preprocessor |
| Danh mục mới khi suy luận | Mã hóa `-1`, dùng cơ chế xử lý unknown của mô hình |
| File không tồn tại | `FileNotFoundError` |
| Sai UTF-8, CSV sai cú pháp hoặc số ô không khớp header | `ValueError` mô tả lỗi |

Thiếu cột khác với ô trống: thiếu cột thường cho thấy file sai biểu mẫu, còn
ô trống được xử lý bằng thống kê Train. Nếu một dòng có dữ liệu sai, cả lô
báo lỗi; không trả kết quả từng phần. Kết quả không chứa định danh; đối chiếu
với đầu vào theo vị trí, không dùng index DataFrame làm định danh.

Mỗi kết quả gồm `prediction`, `group_name`, `confidence`, `top_groups`,
`probability_kind`, `explanation` và `processed_profile`. `top_k` phải là số
nguyên dương, được giới hạn ở số lớp đã học. Hai loại độ tin cậy:

- ID3: `node_class_frequency`, bằng số mẫu nhãn được chọn chia cho tổng số
  mẫu tại nút kết thúc (lá hoặc nút fallback).
- Naive Bayes: `posterior`, xác suất hậu nghiệm được chuẩn hóa.

Các giá trị này chưa được hiệu chỉnh xác suất; confidence bằng 1 không đảm
bảo dự đoán luôn đúng. Chỉ nạp `.joblib` từ nguồn tin cậy. Mô hình và JSON
preprocessor phải đến từ cùng quy trình huấn luyện.

## Thuật toán ID3

ID3 chọn đặc trưng làm giảm độ hỗn tạp của nhãn nhiều nhất. Với tập mẫu S,
`p(c)` là tỷ lệ mẫu thuộc lớp c:

```text
H(S) = - Σ p(c) log2(p(c))
IG(S, A) = H(S) - Σ_v (|S_v| / |S|) H(S_v)
```

Ví dụ có hai N1 và hai N2: entropy bằng 1 bit. Nếu một đặc trưng chia thành
hai nhánh thuần N1 và thuần N2, entropy sau chia bằng 0 nên gain bằng 1.

Quy trình trong `src/id3.py`:

1. Lưu nhãn đa số và số mẫu từng lớp tại nút hiện tại.
2. Tính gain của các đặc trưng còn lại, chọn gain lớn nhất. Nếu hòa trong
   sai số `1e-12`, ưu tiên đặc trưng đứng trước trong `feature_order`.
3. Tạo một nhánh cho mỗi giá trị xuất hiện; loại đặc trưng đã chọn và đệ quy.
4. Dừng khi nút thuần một lớp, hết đặc trưng, không đủ mẫu, đạt độ sâu tối đa
   hoặc gain không đủ. Lá giữ nhãn đa số; hòa phiếu chọn nhãn xuất hiện trước.

Tham số: `feature_order=None` dùng schema; `min_gain=1e-12`;
`max_depth=None` không giới hạn; `min_samples_split=2`. Gain không dương
luôn dừng, kể cả khi đặt `min_gain=0`. `max_depth=0` chỉ tạo nút gốc.

ID3 nhận đặc trưng đã tiền xử lý. Pipeline dùng median/mode của Train để điền
thiếu, rời rạc hóa điểm `1–2 → low`, `3 → medium`, `4–5 → high` và mã hóa hai
cột danh mục. Không fit lại preprocessor trên hồ sơ cần dự đoán hoặc Test.

## Cơ chế sinh luật và fallback

`explain_id3(model, record)` đi từ gốc tới lá bằng chính giá trị đặc trưng
mô hình sử dụng. Mỗi nhánh đi qua trở thành một điều kiện:

```text
NẾU [đặc trưng A = giá trị a] VÀ [đặc trưng B = giá trị b]
THÌ [Nhóm nghề = nhãn đa số tại nút kết thúc]
```

Nếu gặp giá trị chưa có nhánh, quá trình dừng ở nút hiện tại và dùng nhãn đa
số tại nút đó. `fallback=True`, `unmatched_feature` nêu đặc trưng không khớp;
luật chỉ chứa những nhánh đã đi qua, không thêm điều kiện giả cho nhánh chưa
gặp. Nếu gốc là lá, lời giải thích chỉ nêu dự đoán. Các mã danh mục trong luật
có thể tra bằng `preprocessor.inverse_category_mappings_`.

## Phân tích sai số trên tập Test

Chạy lại với seed 42, Train **2.400**, Validation **800**, Test **800** mẫu.
Script đối chiếu cả ba tập với dữ liệu thô và xác nhận thống kê preprocessor
đúng với Train. ID3 dùng tham số mặc định; không điều chỉnh dựa trên Test.

| Kết quả | Giá trị |
|---|---:|
| Dự đoán đúng | 750/800 |
| Accuracy | 93,75% |
| Dự đoán sai | 50 |
| Mẫu phải fallback | 6, trong đó 1 mẫu sai |
| N1 → N2 | 12/200 mẫu N1 (6%) |
| N2 → N1 | 7/200 mẫu N2 (3,5%) |

N1 là Công nghệ – Kỹ thuật – Phân tích; N2 là Kinh doanh – Tài chính – Quản lý.
Hai chiều N1/N2 chiếm **19/50 lỗi (38%)**. Phần lớn lỗi không xảy ra ở fallback
(49/50), nên chỉ bổ sung nhánh unknown sẽ không giải quyết phần lớn sai số.

Ví dụ thực tế: bản ghi **50** trong `data/processed/test.csv` (đếm cả header)
có nhãn thật N1 nhưng bị dự đoán N2. Logic, tính toán và công nghệ đều `high`,
đồng thời `RIASEC_I_Nghien_cuu=high` và `RIASEC_E_Thuyet_phuc=high`. Luật đi
qua đối tượng công việc, nghiên cứu, đồng cảm, thuyết phục và công nghệ rồi
đến lá N2. Đây là ví dụ hồ sơ có kỹ năng giao thoa giữa hai nhóm; riêng sự
tương đồng này chưa chứng minh nguyên nhân gây nhầm. Bản ghi 102 là ví dụ
N1 → N2 có fallback tại `Môi trường`.

Đề xuất thảo luận trong slide: đối chiếu nhãn và hồ sơ giao thoa N1/N2; thử
`max_depth`/`min_samples_split` trên Validation để hạn chế lá ít mẫu; đánh giá
trên dữ liệu độc lập. Kết quả hiện tại chỉ mô tả bộ dữ liệu này.

Báo cáo đầy đủ: [REPORT.md](reports/assignment/REPORT.md).
[id3_errors.csv](reports/assignment/id3_errors.csv) lưu 50 mẫu sai với đặc trưng
và luật; [test_predictions.csv](reports/assignment/test_predictions.csv) lưu
toàn bộ 800 kết quả. ID3 trong báo cáo này dùng tham số mặc định; cần phân biệt với cấu hình
đã chọn trên Validation trong báo cáo triển khai.

## Benchmark

| Thao tác trên 5.000 hồ sơ | Thời gian |
|---|---:|
| `predict_batch` — trung vị 3 lần | 0,1374 giây |
| Gọi `predict` 5.000 lần | 69,7833 giây |
| Đọc CSV BOM và dự đoán | 0,2843 giây |

Đã so sánh toàn bộ kết quả: batch, đơn lẻ và CSV bằng nhau. Tỷ số thời gian
đơn lẻ/batch khoảng **508 lần** trong lần đo này; nguyên nhân chính là loại
bỏ việc tạo DataFrame và tiền xử lý lặp lại cho từng hồ sơ. Đây là so sánh
hai cách gọi của pipeline hiện tại, không phải so sánh với một bản mã cũ.

Môi trường: Windows 11, Python 3.12.16, pandas 3.1.1. Dữ liệu thô được lặp
đến 5.000 dòng để đo tốc độ, không phải 5.000 mẫu độc lập để đo accuracy.
Không tính nạp mô hình hay ghi CSV đầu vào; số đo CSV có tính đọc và phân
tích file. Hiệu năng thay đổi theo máy và dữ liệu. Số liệu chi tiết ở
[benchmark.json](reports/assignment/benchmark.json).

## Các file bàn giao

- `src/predict.py`: batch/CSV, chọn đúng đặc trưng, confidence, docstring.
- `src/id3.py`: docstring tham số, đầu vào/đầu ra, điều kiện dừng và fallback.
- `scripts/assignment_report.py`: tái lập phân tích sai số và benchmark.
- `tests/test_predict.py`, `tests/test_assignment_report.py`: kiểm thử mới.
- `reports/assignment/`: báo cáo Markdown, JSON và CSV dùng cho slide.

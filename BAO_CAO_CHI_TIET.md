# Báo cáo chi tiết: Hệ thống Cảnh báo sớm Học sinh có nguy cơ rớt môn

## Phần 1: Thuật toán sử dụng là gì?

### 1.1. Loại hình học máy, tên gọi và bản chất bài toán
- **Loại hình học máy:** **Học có giám sát (Supervised Learning)**.
  - **Giải thích:** Trong bộ dữ liệu huấn luyện (`519` học sinh), mỗi mẫu đầu vào $X$ (hồ sơ học sinh, thói quen, điểm `G1`) đều có sẵn **nhãn / đáp án thực tế đi kèm** là điểm cuối kỳ $y = \text{G3}$ (`0–20`). Mô hình học quy luật $X \to y$ bằng cách liên tục đối chiếu điểm dự đoán $\hat{y}$ với điểm thật `G3` để giảm sai số. Sau khi học xong, mô hình dùng quy luật đó dự đoán `G3` cho các học sinh mới chưa biết điểm cuối kỳ.
  - **Phân biệt nhanh với Học không giám sát (Unsupervised Learning):** Học không giám sát không có cột nhãn đáp án `G3` (ví dụ chỉ gom nhóm học sinh có thói quen giống nhau bằng K-Means). Vì bài toán này có nhãn `G3` rõ ràng và cần dự đoán đúng giá trị `G3`, đây là **Học có giám sát**.
- **Nhánh bài toán:** **Hồi quy (Regression)** — vì biến mục tiêu `G3` là giá trị số liên tục (`0–20`), không phải nhãn phân loại rời rạc.
- **Thuật toán:** **Hồi quy tuyến tính (Multiple Linear Regression / Ordinary Least Squares — OLS)**.

### 1.2. Nguyên lý toán học của Linear Regression
Thuật toán giả định rằng biến mục tiêu $y$ (điểm cuối kỳ `G3`) có thể được xấp xỉ bằng tổ hợp tuyến tính của các đặc trưng đầu vào $x_1, x_2, \dots, x_k$:

$$\hat{y} = w_0 + w_1 x_1 + w_2 x_2 + \dots + w_k x_k$$

Trong đó:
- $\hat{y}$: điểm cuối kỳ `G3` được mô hình dự đoán.
- $w_0$ (`intercept_`): hệ số chặn (giá trị nền khi các đặc trưng đã chuẩn hóa bằng `0`).
- $w_1, \dots, w_k$ (`coef_`): trọng số của từng đặc trưng — **dấu `+`** nghĩa là yếu tố đó làm tăng điểm dự đoán, **dấu `-`** làm giảm điểm dự đoán.

Trong quá trình huấn luyện (`fit`), thuật toán tìm bộ trọng số $(w_0, w_1, \dots, w_k)$ sao cho **tổng bình phương sai số (MSE — Mean Squared Error)** trên tập huấn luyện là nhỏ nhất:

$$\min_{w} \frac{1}{N} \sum_{i=1}^{N} (y_i - \hat{y}_i)^2$$

### 1.3. Vì sao chọn Linear Regression?
- **Đơn giản, minh bạch:** Có thể đọc trực tiếp trọng số $w_i$ để biết yếu tố nào kéo tăng hay kéo giảm điểm của học sinh.
- **Không cần tinh chỉnh phức tạp:** Không có nhiều siêu tham số (hyperparameters), huấn luyện gần như tức thì trên tập dữ liệu vừa và nhỏ.
- **Phù hợp với dữ liệu giáo dục:** Điểm các kỳ trước (`G1`) và số lần trượt (`failures`) có quan hệ tuyến tính khá rõ với điểm cuối kỳ (`G3`).

---

## Phần 2: Thuật toán được áp dụng như thế nào trên tập dữ liệu?

### Bước 1: Chuẩn bị bài toán từ bộ dữ liệu gốc (`student-por.csv`)
Bộ dữ liệu gốc có **649 học sinh** và **33 cột**:
- **Loại bỏ cột `G2` (điểm giữa kỳ 2):** Nếu dùng `G2` thì sát cuối năm mới dự đoán được, không còn giá trị cảnh báo sớm. Do đó mô hình chỉ giữ dữ liệu có được **ngay sau Kỳ 1**.
- **Tách biến mục tiêu $y = \text{G3}$** (thang `0–20`).
- **Giữ lại 31 cột đầu vào thô (`X`):**
  - **17 cột phân loại (chữ):** `school`, `sex`, `address`, `famsize`, `Pstatus`, `Mjob`, `Fjob`, `reason`, `guardian`, `schoolsup`, `famsup`, `paid`, `activities`, `nursery`, `higher`, `internet`, `romantic`.
  - **14 cột số:** `age`, `Medu`, `Fedu`, `traveltime`, `studytime`, `failures`, `famrel`, `freetime`, `goout`, `Dalc`, `Walc`, `health`, `absences`, `G1`.

### Bước 2: Chia dữ liệu Train / Test (`80% / 20%`)
- **Tập huấn luyện (Train):** `519` học sinh — dùng để mô hình học các trọng số $w_0, w_1, \dots, w_{40}$ và các tham số tiền xử lý.
- **Tập kiểm tra (Test):** `130` học sinh — đóng vai trò một lớp học mới chưa biết điểm `G3`, dùng để đánh giá độ chính xác và khả năng cảnh báo sớm.

### Bước 3: Biến đổi dữ liệu thành 40 đặc trưng số (`ColumnTransformer`)
Vì `LinearRegression` chỉ tính toán được trên số thực nên toàn bộ `31` cột đầu vào đi qua bước tiền xử lý:
1. **17 cột chữ → `OneHotEncoder(drop="first")` → `26` cột nhị phân (`0` hoặc `1`):**
   - Ví dụ cột `higher` (`"yes"` / `"no"`) trở thành `1` cột `cat__higher_yes`; cột `Fjob` (5 nghề) trở thành `4` cột nhị phân (bỏ 1 nhóm làm chuẩn để tránh trùng lặp tuyến tính).
2. **14 cột số → `StandardScaler()` → `14` cột chuẩn hóa:**
   - Đưa mọi biến số (`G1` từ `0–20`, `absences` từ `0–93`, `failures` từ `0–3`...) về cùng thang đo $z = \frac{x - \mu}{\sigma}$ để dễ so sánh độ lớn trọng số giữa các cột.
3. **Tổng cộng:** `26 + 14 = 40` đặc trưng số được đưa vào `LinearRegression`.

#### Bảng đối chiếu dữ liệu TRƯỚC và SAU xử lý

**1. So sánh kích thước & cấu trúc toàn tập dữ liệu:**

| Giai đoạn | Số dòng | Số cột | Kiểu dữ liệu & trạng thái |
|---|---:|---:|---|
| **Trước xử lý** (`student-por.csv` gốc) | `649` | `33` | Hỗn hợp chữ (`"GP"`, `"teacher"`, `"yes"`) + số (`age`, `G1`, `G2`, `G3`), chứa cả `G2` |
| **Sau `load_data`** (bỏ `G2`, tách `G3`) | `649` | `31` (`X`) + `1` (`y`) | `17` cột chữ + `14` cột số làm đầu vào `X`; `G3` tách riêng thành nhãn `y` |
| **Sau `ColumnTransformer`** (`X_train`) | `519` | `40` | **100% số thực**: `26` cột `OneHotEncoder` (`0.0`/`1.0`) + `14` cột `StandardScaler` |

**2. Dữ liệu thực tế TRƯỚC khi xử lý (3 học sinh đầu tiên `0, 1, 2` trong `student-por.csv`, trích các cột tiêu biểu):**

| Index | `school` | `sex` | `age` | `Mjob` | `Fjob` | `studytime` | `failures` | `higher` | `absences` | `G1` | `G2` *(bị bỏ)* | `G3` *(nhãn `y`)* |
|---:|:---:|:---:|---:|:---:|:---:|---:|---:|:---:|---:|---:|---:|---:|
| `0` | `"GP"` | `"F"` | `18` | `"at_home"` | `"teacher"` | `2` | `0` | `"yes"` | `4` | `0` | `11` | `11` |
| `1` | `"GP"` | `"F"` | `17` | `"at_home"` | `"other"` | `2` | `0` | `"yes"` | `2` | `9` | `11` | `11` |
| `2` | `"GP"` | `"F"` | `15` | `"at_home"` | `"other"` | `2` | `0` | `"yes"` | `6` | `12` | `13` | `12` |

**3. Dữ liệu thực tế SAU khi xử lý (cùng 3 học sinh `0, 1, 2` sau `load_data` + `ColumnTransformer`, trích các cột tương ứng trong `40` đặc trưng):**

| Index | `cat__school_MS` | `cat__sex_M` | `cat__Mjob_health` | `cat__Fjob_teacher` | `cat__higher_yes` | `num__age` | `num__studytime` | `num__failures` | `num__absences` | `num__G1` |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `0` | `0.0` | `0.0` | `0.0` | `1.0` | `1.0` | `0.9879` | `0.1211` | `-0.3821` | `0.0659` | `-4.2078` |
| `1` | `0.0` | `0.0` | `0.0` | `0.0` | `1.0` | `0.1792` | `0.1211` | `-0.3821` | `-0.3618` | `-0.8411` |
| `2` | `0.0` | `0.0` | `0.0` | `0.0` | `1.0` | `-1.4383` | `0.1211` | `-0.3821` | `0.4937` | `0.2811` |

> *Giải thích nhanh:* Ở dòng `0`, `school = "GP"` nên `cat__school_MS = 0.0`; `Fjob = "teacher"` nên `cat__Fjob_teacher = 1.0`; `higher = "yes"` nên `cat__higher_yes = 1.0`; `G1 = 0` thấp hơn rất nhiều so với trung bình lớp nên sau `StandardScaler` có giá trị âm sâu `-4.2078`. Toàn bộ `40` cột sau xử lý gồm `26` cột `cat__*` và `14` cột `num__*`.

### Bước 4: Phương trình thực tế mô hình học được trên dữ liệu
Sau khi gọi `pipeline.fit(X_train, y_train)` trên `519` học sinh, mô hình thu được:
- **Hệ số chặn:** $w_0 = 12.5819$
- **Một số trọng số nổi bật trong 40 đặc trưng:**

| Đặc trưng sau tiền xử lý | Trọng số ($w_i$) | Ý nghĩa trên dữ liệu |
|---|---:|---|
| `num__G1` | `+2.4069` | Điểm Kỳ 1 càng cao, điểm cuối kỳ dự đoán càng cao (tác động mạnh nhất) |
| `cat__Fjob_services` | `-0.8737` | Nhóm nghề nghiệp phụ huynh (so với nhóm nền `at_home`) |
| `cat__Fjob_health` | `-0.6982` | Nhóm nghề nghiệp phụ huynh |
| `cat__reason_other` | `-0.6851` | Lý do chọn trường thuộc nhóm `"other"` |
| `cat__Mjob_health` | `+0.5908` | Mẹ làm ngành y tế có tương quan dương |
| `num__failures` | `-0.3466` | Từng trượt môn trước đó làm giảm điểm cuối kỳ dự đoán |
| `cat__school_MS` | `-0.3347` | Học sinh trường `MS` có mức dự đoán thấp hơn nhẹ so với trường `GP` |

### Bước 5: Từ điểm dự đoán sang Hệ thống Cảnh báo sớm
1. Với mỗi học sinh trong `130` mẫu kiểm tra, mô hình tính ra điểm `G3_DuDoan`.
2. Áp dụng ngưỡng phân loại hành động:
   - **`G3_DuDoan < 10.0`** → **Nguy cơ cao** (dự kiến rớt môn).
   - **`10.0 <= G3_DuDoan < 11.0`** → **Cần theo dõi** (sát ngưỡng đậu `10.0`, dễ tụt nếu nghỉ học hoặc lơ là).
   - **`G3_DuDoan >= 11.0`** → **An toàn**.
3. **Ví dụ minh họa trên 1 học sinh thật (`HS_557` trong tập Test):**
   - Thông tin đầu vào: `G1 = 7`, `failures = 3`, `absences = 2`, `studytime = 2`, `higher = "yes"`, ...
   - Mô hình đưa vector `40` chiều vào phương trình hồi quy → tính được `G3_DuDoan = 5.59`.
   - Do `5.59 < 10.0`, hệ thống xếp vào **`Nguy cơ cao`** và tự động sinh đề xuất: *"Phụ đạo kiến thức nền kỳ 1; Theo sát bài tập & kiểm tra định kỳ"*.

---

## Phần 3: Giải thích chi tiết từng dòng code trong `main.py`

### Khối 1: Docstring và khai báo thư viện (Dòng 1–16)
- **Dòng 1–5:** Chuỗi mô tả tổng quan mục đích của tệp (`Hệ thống Cảnh báo sớm...`, thuật toán `Linear Regression`, dữ liệu `student-por.csv`).
- **Dòng 7:** `from pathlib import Path` — dùng `Path` để xử lý đường dẫn tệp đa nền tảng (Windows/Linux/macOS) an toàn, tránh lỗi dấu `/` hay `\`.
- **Dòng 8–9:** `import numpy as np` và `import pandas as pd` — hai thư viện xử lý mảng số và bảng dữ liệu (`DataFrame`).
- **Dòng 10:** `import matplotlib.pyplot as plt` — thư viện vẽ và lưu biểu đồ hình ảnh.
- **Dòng 11:** `ColumnTransformer` — cho phép áp dụng phép biến đổi khác nhau cho từng nhóm cột (cột chữ vs cột số).
- **Dòng 12:** `LinearRegression` — mô hình hồi quy tuyến tính của `scikit-learn`.
- **Dòng 13:** `mean_absolute_error`, `mean_squared_error`, `r2_score` — 3 thước đo chuẩn để đánh giá bài toán hồi quy.
- **Dòng 14:** `train_test_split` — chia ngẫu nhiên dữ liệu thành tập huấn luyện (`Train`) và tập kiểm tra (`Test`).
- **Dòng 15:** `Pipeline` — đóng gói bước tiền xử lý và bước mô hình thành một quy trình thống nhất, tránh rò rỉ dữ liệu (`data leakage`).
- **Dòng 16:** `OneHotEncoder`, `StandardScaler` — `OneHotEncoder` chuyển cột chữ thành cột số nhị phân `0/1`; `StandardScaler` chuẩn hóa các cột số về trung bình `0`, độ lệch chuẩn `1`.

### Khối 2: Hằng số cấu hình đường dẫn và ngưỡng điểm (Dòng 19–24)
- **Dòng 19:** `BASE_DIR = Path(__file__).resolve().parent` — lấy thư mục gốc chứa file `main.py`.
- **Dòng 20:** `DATA_PATH = BASE_DIR / "data" / "student-por.csv"` — trỏ đến tệp dữ liệu môn tiếng Bồ Đào Nha (`649` học sinh).
- **Dòng 21:** `OUTPUT_DIR = BASE_DIR / "outputs"` — thư mục lưu file CSV cảnh báo và biểu đồ.
- **Dòng 23:** `PASS_GRADE = 10.0` — ngưỡng điểm tối thiểu để qua môn trên thang `20` (`G3 < 10.0` là rớt).
- **Dòng 24:** `WATCH_GRADE = 11.0` — ngưỡng cảnh báo sớm (bao gồm cả nhóm sát ngưỡng đậu để tránh bỏ sót học sinh có nguy cơ tụt điểm).

### Khối 3: Hàm `load_data` (Dòng 27–32)
- **Dòng 27:** Định nghĩa hàm nhận đường dẫn `csv_path` và trả về cặp `(X, y)`.
- **Dòng 28:** Docstring giải thích mục đích bỏ `G2`.
- **Dòng 29:** `df = pd.read_csv(csv_path, sep=";")` — đọc file CSV của UCI (các cột trong bộ dữ liệu này phân cách bằng dấu chấm phẩy `;` thay vì dấu phẩy `,`).
- **Dòng 30:** `X = df.drop(columns=["G3", "G2"])` — tạo bảng đặc trưng đầu vào `X` bằng cách bỏ nhãn mục tiêu `G3` và bỏ `G2` để giữ đúng tính chất cảnh báo sớm sau Kỳ 1.
- **Dòng 31:** `y = df["G3"]` — tách cột mục tiêu cần dự đoán `G3`.
- **Dòng 32:** Trả về `X, y`.

### Khối 4: Hàm `build_pipeline` (Dòng 35–52)
- **Dòng 35–36:** Khai báo hàm dựng quy trình xử lý + mô hình dựa trên cấu trúc cột của `X`.
- **Dòng 37:** `categorical_cols = ...` — lọc tự động các cột dạng chuỗi/phân loại (`17` cột).
- **Dòng 38:** `numeric_cols = ...` — lọc tự động các cột dạng số (`14` cột).
- **Dòng 40–45:** Khởi tạo `ColumnTransformer`:
  - **Dòng 42:** Biến đổi `"cat"` dùng `OneHotEncoder(drop="first", handle_unknown="ignore")`. `drop="first"` bỏ 1 cột giả để tránh đa cộng tuyến hoàn hảo trong hồi quy tuyến tính; `handle_unknown="ignore"` giúp không bị lỗi nếu dữ liệu mới xuất hiện giá trị lạ.
  - **Dòng 43:** Biến đổi `"num"` dùng `StandardScaler()` để đưa các biến số về cùng thang đo.
- **Dòng 47–52:** Trả về `Pipeline` gồm 2 bước nối tiếp: `"preprocessor"` → `"regressor"` (`LinearRegression()`).

### Khối 5: Hàm `classify_risk` (Dòng 55–61)
- **Dòng 55–56:** Nhận điểm dự đoán `pred_grade` và trả về nhãn mức độ rủi ro.
- **Dòng 57–58:** Nếu `pred_grade < 10.0` → `"Nguy cơ cao"`.
- **Dòng 59–60:** Nếu `10.0 <= pred_grade < 11.0` → `"Cần theo dõi"`.
- **Dòng 61:** Ngược lại (`>= 11.0`) → `"An toàn"`.

### Khối 6: Hàm `diagnose_student` (Dòng 64–96)
- **Dòng 64–65:** Nhận 1 dòng thông tin học sinh (`row`) để sinh lý do rủi ro và gợi ý hành động cụ thể.
- **Dòng 66–67:** Khởi tạo 2 danh sách rỗng `reasons` và `actions`.
- **Dòng 69–74:** Kiểm tra điểm Kỳ 1 (`G1`): dưới `10` thì ghi nhận điểm thấp và đề xuất phụ đạo; từ `10` đến `11` thì ghi nhận sát ngưỡng và đề xuất ôn củng cố.
- **Dòng 76–78:** Kiểm tra `failures > 0`: nếu từng trượt môn trước đó, thêm cảnh báo và đề xuất theo sát bài tập/kiểm tra.
- **Dòng 80–82:** Kiểm tra `absences >= 6`: nghỉ từ 6 buổi trở lên thì đề xuất nhắc nhở chuyên cần / liên hệ phụ huynh.
- **Dòng 84–86:** Kiểm tra `studytime <= 1`: thời gian tự học dưới 2 giờ/tuần thì đề xuất lập lịch tự học.
- **Dòng 88–90:** Kiểm tra `higher == "no"`: chưa có kế hoạch học tiếp lên cao thì gợi ý tư vấn mục tiêu học tập.
- **Dòng 92–94:** Trường hợp không vướng riêng lẻ các ngưỡng trên nhưng điểm dự đoán vẫn thấp do tổ hợp nhiều yếu tố nhỏ → ghi chú kiểm tra tiến độ giữa kỳ 2.
- **Dòng 96:** Nối các lý do và đề xuất bằng dấu `"; "` và trả về.

### Khối 7: Hàm `build_early_warning_report` (Dòng 99–111)
- **Dòng 99–100:** Tổng hợp đầu vào `X_test`, nhãn thật `y_test` và điểm dự đoán `y_pred` thành bảng báo cáo dễ đọc.
- **Dòng 101:** Lấy 5 cột thông tin cốt lõi (`G1`, `failures`, `absences`, `studytime`, `higher`) từ `X_test`.
- **Dòng 102:** Chèn cột `Ma_HS` ở vị trí đầu tiên (`HS_xxx` theo index gốc của học sinh).
- **Dòng 103:** Thêm cột `G3_DuDoan`, làm tròn 2 chữ số thập phân bằng `np.round(y_pred, 2)`.
- **Dòng 104:** Thêm cột `G3_ThucTe` để đối chiếu kiểm chứng độ chính xác trên tập Test.
- **Dòng 105:** Gán nhãn `MucDoRuiRo` bằng hàm `classify_risk`.
- **Dòng 107–109:** Duyệt từng học sinh trong `X_test` qua `diagnose_student` để điền 2 cột `NguyenNhanChinh` và `DeXuatHoTro`.
- **Dòng 111:** Sắp xếp tăng dần theo `G3_DuDoan` (`ascending=True`) để học sinh nguy cơ cao nhất nằm trên cùng, rồi reset index.

### Khối 8: Hàm `save_plots` (Dòng 114–154)
- **Dòng 116:** `output_dir.mkdir(parents=True, exist_ok=True)` — tự động tạo thư mục `outputs` nếu chưa có.
- **Dòng 117:** Định nghĩa đường dẫn ảnh đầu ra `outputs/early_warning_results.png`.
- **Dòng 119:** Tạo khung hình có 2 biểu đồ cạnh nhau (`1` hàng, `2` cột, kích thước `13x5` inch).
- **Dòng 122–124:** Lấy dữ liệu thật/dự đoán và tô màu điểm theo 3 nhóm rủi ro (đỏ `#dc2626`, vàng `#f59e0b`, xanh dương `#2563eb`).
- **Dòng 126:** Vẽ biểu đồ phân tán (`scatter`) giữa `G3_ThucTe` và `G3_DuDoan`.
- **Dòng 127–131:** Vẽ đường dọc ngưỡng rớt thực tế (`G3 = 10`), đường ngang ngưỡng cảnh báo sớm (`11.0`) và đường chéo lý tưởng `y = x`.
- **Dòng 132–136:** Đặt tiêu đề, nhãn trục, chú thích (`legend`) và lưới nền cho Biểu đồ 1.
- **Dòng 139–142:** Đếm số học sinh theo đúng thứ tự `["Nguy cơ cao", "Cần theo dõi", "An toàn"]` và vẽ biểu đồ cột (`bar`).
- **Dòng 143–145:** In trực tiếp số lượng học sinh (`XX HS`) lên đỉnh mỗi cột.
- **Dòng 146–149:** Đặt tiêu đề, nhãn trục Y, mở rộng giới hạn trục Y thêm `14` đơn vị để nhãn số không bị chạm viền.
- **Dòng 151–154:** Căn chỉnh bố cục (`tight_layout`), lưu ảnh độ phân giải `150 dpi`, đóng `fig` giải phóng RAM và trả về đường dẫn ảnh.

### Khối 9: Hàm `main` và điểm chạy chương trình (Dòng 157–206)
- **Dòng 158:** Gọi `load_data(DATA_PATH)` đọc dữ liệu.
- **Dòng 159–161:** Chia `80%` Train (`519` HS) và `20%` Test (`130` HS) với `random_state=42` để kết quả lặp lại giống nhau mỗi lần chạy.
- **Dòng 163–165:** Dựng `pipeline`, huấn luyện trên tập Train (`fit`), rồi dự đoán trên tập Test (`predict`).
- **Dòng 168–170:** Tính `MAE` (sai số tuyệt đối trung bình), `RMSE` (căn bậc hai sai số bình phương trung bình) và `R²` (tỷ lệ phương sai giải thích được).
- **Dòng 173–177:** Đánh giá bài toán thực tế: trong tổng số học sinh thực sự rớt (`y_test < 10`), có bao nhiêu em lọt vào diện cảnh báo (`y_pred < 11.0`), từ đó tính tỷ lệ phát hiện đúng **Recall**.
- **Dòng 179–185:** In các chỉ số đánh giá ra màn hình console.
- **Dòng 188–189:** Gọi `build_early_warning_report`, sau đó lọc ra bảng `at_risk` gồm những em không thuộc nhóm `"An toàn"`.
- **Dòng 191–193:** Tạo thư mục `outputs` và xuất `at_risk` ra tệp `danh_sach_canh_bao_som.csv` với mã hóa `utf-8-sig` (để mở trực tiếp bằng Excel không bị lỗi font tiếng Việt).
- **Dòng 195–198:** In tổng số học sinh cần chú ý và bảng Top 10 học sinh có điểm dự đoán thấp nhất.
- **Dòng 200–202:** Gọi `save_plots` và in đường dẫn hai tệp kết quả đã tạo.
- **Dòng 205–206:** Chuẩn Python (`if __name__ == "__main__": main()`) giúp chỉ chạy `main()` khi thực thi trực tiếp tệp này.

---

## Phần 4: Kết quả thực nghiệm thu được
Chạy `python main.py` trên tập dữ liệu `student-por.csv` (`519` Train / `130` Test):

- **MAE:** `1.2463` điểm (trên thang `0–20`)
- **RMSE:** `1.7864` điểm
- **R²:** `0.6727`
- **Hiệu quả bắt trúng học sinh rớt (ngưỡng cảnh báo `< 11.0`):** Phát hiện **14/15** học sinh thực sự rớt (**Recall = 93.3%**)
- **Phân bổ trên tập kiểm tra (130 HS):**
  - **Nguy cơ cao:** `28 HS`
  - **Cần theo dõi:** `10 HS`
  - **An toàn:** `92 HS`
  - Tổng cộng **38/130 HS** được xuất ra `outputs/danh_sach_canh_bao_som.csv` kèm lý do và đề xuất can thiệp.

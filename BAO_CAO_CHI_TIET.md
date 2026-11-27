# Báo cáo chi tiết: Hệ thống Cảnh báo sớm Học sinh có nguy cơ rớt môn

## Phần 1: Bài toán, Mục tiêu và Thuật toán

### 1.1. Bối cảnh và vấn đề cần giải quyết
Bộ dữ liệu **UCI Student Performance** chứa thông tin của học sinh trung học (gia đình, thói quen tự học, số buổi vắng, số môn từng trượt và điểm các kỳ `G1`, `G2`, `G3` trên thang `0–20`).

- Nếu giữ cả `G1` và `G2` để dự đoán `G3`, mô hình rất chính xác nhưng **ít giá trị thực tế**, vì khi đã có `G2` (điểm giữa kỳ 2) thì năm học gần kết thúc.
- Vì vậy, dự án này **bỏ cột `G2`** và xây dựng bài toán **Cảnh báo sớm sau Kỳ 1**: ngay khi có điểm `G1` cùng hồ sơ học sinh, hệ thống dự đoán điểm cuối kỳ `G3`, khoanh vùng những em có nguy cơ rớt (`G3 < 10.0`), chỉ ra nguyên nhân và đề xuất biện pháp hỗ trợ.

### 1.2. Lý do chọn thuật toán Hồi quy tuyến tính (`LinearRegression`)
- **Đề tài:** **Hồi quy (Regression)** vì biến mục tiêu `G3` là điểm số liên tục từ `0` đến `20`.
- **Thuật toán:** **`LinearRegression`** (Ordinary Least Squares) là thuật toán đơn giản, nhanh, không cần tinh chỉnh siêu tham số phức tạp, dễ giải thích tác động của từng đặc trưng lên điểm số:
  $$\hat{y} = w_0 + w_1 x_1 + w_2 x_2 + \dots + w_n x_n$$

---

## Phần 2: Giải thích chi tiết từng dòng code trong `main.py`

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
- **Dòng 37:** `categorical_cols = ...` — lọc tự động các cột dạng chuỗi/phân loại (`school`, `sex`, `Mjob`, `higher`, v.v.).
- **Dòng 38:** `numeric_cols = ...` — lọc tự động các cột dạng số (`age`, `studytime`, `failures`, `absences`, `G1`, v.v.).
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

## Phần 3: Kết quả thực nghiệm thu được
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

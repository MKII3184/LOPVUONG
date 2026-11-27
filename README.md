# Hệ thống Cảnh báo sớm Học sinh có nguy cơ rớt môn (Student Performance)

## 1. Thuật toán sử dụng và cách áp dụng trên dữ liệu
- **Loại hình học máy:** **Học có giám sát (Supervised Learning)** — vì dữ liệu huấn luyện có sẵn nhãn đầu ra là điểm cuối kỳ `G3` (`0–20`) đi kèm với từng học sinh để mô hình đối chiếu và học ánh xạ $X \to \text{G3}$ (khác với học không giám sát chỉ phân tích cấu trúc dữ liệu không có nhãn).
- **Đề tài:** **Hồi quy (Regression)** — dự đoán giá trị điểm số liên tục `G3` (`0–20`).
- **Thuật toán:** **Hồi quy tuyến tính (`LinearRegression`)**, tối ưu bộ trọng số $(w_0, w_1, \dots, w_k)$ bằng phương pháp bình phương tối thiểu (OLS) để cực tiểu hóa sai số bình phương trung bình (MSE).
- **Cách áp dụng lên dữ liệu `student-por.csv` (`649` học sinh, `33` cột):**
  1. **Loại bỏ `G2`**, giữ `31` cột đầu vào (`17` cột chữ + `14` cột số) để dự đoán sớm ngay sau Kỳ 1 (`G1`).
  2. **Chia Train/Test (`80/20`):** `519` học sinh huấn luyện, `130` học sinh kiểm tra.
  3. **Tiền xử lý (`ColumnTransformer`):** `OneHotEncoder(drop="first")` biến `17` cột chữ thành `26` cột nhị phân `0/1`; `StandardScaler()` chuẩn hóa `14` cột số → tổng cộng **`40` đặc trưng số** đưa vào `LinearRegression`.
  4. **Huấn luyện & dự đoán:** Mô hình học phương trình với $w_0 = 12.5819$ (yếu tố mạnh nhất là `G1` với hệ số `+2.4069`, `failures` với `-0.3466`), rồi dự đoán `G3_DuDoan` cho `130` học sinh tập kiểm tra.
  5. **Phân loại cảnh báo sớm & đề xuất hỗ trợ:**
     - `G3_DuDoan < 10.0` → **Nguy cơ cao**
     - `10.0 <= G3_DuDoan < 11.0` → **Cần theo dõi**
     - `G3_DuDoan >= 11.0` → **An toàn**
     - Xuất file `outputs/danh_sach_canh_bao_som.csv` kèm nguyên nhân và biện pháp hỗ trợ cho từng em.

> Xem phần giải thích toán học, cách áp dụng chi tiết và phân tích từng dòng code (`Dòng 1–206`) tại [BAO_CAO_CHI_TIET.md](./BAO_CAO_CHI_TIET.md).

### Bảng dữ liệu TRƯỚC và SAU khi xử lý (trích 3 mẫu đầu tiên `0, 1, 2`)
- **Tổng quan kích thước:** `student-por.csv` gốc (`649 × 33`) → tách `G3`, bỏ `G2` (`649 × 31`) → sau `ColumnTransformer` trên `X_train` (`519 × 40` toàn bộ là số thực: `26` cột `OneHotEncoder` + `14` cột `StandardScaler`).

**Trước xử lý (dữ liệu thô từ CSV):**
| Index | `school` | `sex` | `age` | `Fjob` | `failures` | `higher` | `absences` | `G1` | `G2` *(bỏ)* | `G3` *(nhãn)* |
|---:|:---:|:---:|---:|:---:|---:|:---:|---:|---:|---:|---:|
| `0` | `"GP"` | `"F"` | `18` | `"teacher"` | `0` | `"yes"` | `4` | `0` | `11` | `11` |
| `1` | `"GP"` | `"F"` | `17` | `"other"` | `0` | `"yes"` | `2` | `9` | `11` | `11` |
| `2` | `"GP"` | `"F"` | `15` | `"other"` | `0` | `"yes"` | `6` | `12` | `13` | `12` |

**Sau xử lý (đã mã hóa nhị phân & chuẩn hóa `StandardScaler` để đưa vào `LinearRegression`):**
| Index | `cat__school_MS` | `cat__sex_M` | `cat__Fjob_teacher` | `cat__higher_yes` | `num__age` | `num__failures` | `num__absences` | `num__G1` |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `0` | `0.0` | `0.0` | `1.0` | `1.0` | `0.9879` | `-0.3821` | `0.0659` | `-4.2078` |
| `1` | `0.0` | `0.0` | `0.0` | `1.0` | `0.1792` | `-0.3821` | `-0.3618` | `-0.8411` |
| `2` | `0.0` | `0.0` | `0.0` | `1.0` | `-1.4383` | `-0.3821` | `0.4937` | `0.2811` |

## 2. Cấu trúc thư mục
```text
student-performance-ml/
├── data/
│   ├── student-por.csv             # Dữ liệu môn tiếng Bồ Đào Nha (649 HS)
│   ├── student-mat.csv             # Dữ liệu môn Toán (395 HS)
│   ├── student-merge.R             # Script gốc từ UCI
│   └── student.txt                 # Mô tả 33 thuộc tính dữ liệu
├── outputs/
│   ├── danh_sach_canh_bao_som.csv  # Danh sách học sinh cần hỗ trợ + đề xuất
│   └── early_warning_results.png   # Biểu đồ cảnh báo sớm & phân bổ rủi ro
├── BAO_CAO_CHI_TIET.md             # Giải thích thuật toán, cách dùng & từng dòng code
├── main.py                         # Mã nguồn chính
├── requirements.txt                # Thư viện cần thiết
└── README.md
```

## 3. Cách chạy
```bash
pip install -r requirements.txt
python main.py
```

## 4. Kết quả thực nghiệm trên tập kiểm tra (130 học sinh)
- **MAE:** `1.2463` | **RMSE:** `1.7864` | **R²:** `0.6727`
- **Tỷ lệ phát hiện đúng học sinh rớt (Recall ở ngưỡng cảnh báo `< 11.0`):** `14/15` học sinh (**93.3%**)
- **Danh sách cần chú ý xuất ra:** `38/130` học sinh (`28` Nguy cơ cao + `10` Cần theo dõi).

![Kết quả cảnh báo sớm](./outputs/early_warning_results.png)

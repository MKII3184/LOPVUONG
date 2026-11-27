# Hệ thống Cảnh báo sớm Học sinh có nguy cơ rớt môn (Student Performance)

## 1. Bài toán thực tế giải quyết
Thay vì đợi có điểm giữa kỳ 2 (`G2`) mới dự đoán điểm cuối kỳ (`G3`), hệ thống **loại bỏ cột `G2`** và sử dụng thuật toán **Hồi quy tuyến tính (`LinearRegression`)** ngay sau Kỳ 1 (`G1`) để:
1. **Dự đoán sớm điểm cuối kỳ `G3`** trên thang `0–20`.
2. **Phát hiện sớm danh sách học sinh có nguy cơ rớt (`G3 < 10`)** theo 3 mức:
   - **Nguy cơ cao** (`G3_DuDoan < 10.0`)
   - **Cần theo dõi** (`10.0 <= G3_DuDoan < 11.0`)
   - **An toàn** (`G3_DuDoan >= 11.0`)
3. **Xuất báo cáo hành động** (`outputs/danh_sach_canh_bao_som.csv`) kèm nguyên nhân rủi ro và đề xuất hỗ trợ cho giáo viên.

> Xem giải thích chi tiết từng dòng code tại [BAO_CAO_CHI_TIET.md](./BAO_CAO_CHI_TIET.md).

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
├── BAO_CAO_CHI_TIET.md             # Giải thích bài toán & từng dòng code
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

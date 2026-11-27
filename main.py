"""
Hệ thống Cảnh báo sớm học sinh có nguy cơ rớt môn (sau Kỳ 1 - không dùng G2).
Thuật toán: Hồi quy tuyến tính (Linear Regression).
Dataset: UCI Student Performance (student-por.csv)
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "student-por.csv"
OUTPUT_DIR = BASE_DIR / "outputs"

PASS_GRADE = 10.0
WATCH_GRADE = 11.0


def load_data(csv_path: Path) -> tuple[pd.DataFrame, pd.Series]:
    """Đọc dữ liệu và bỏ G2 để mô phỏng bài toán cảnh báo sớm ngay sau Kỳ 1 (chỉ biết G1)."""
    df = pd.read_csv(csv_path, sep=";")
    X = df.drop(columns=["G3", "G2"])
    y = df["G3"]
    return X, y


def build_pipeline(X: pd.DataFrame) -> Pipeline:
    """Tạo Pipeline tiền xử lý và mô hình Linear Regression."""
    categorical_cols = X.select_dtypes(include=["object", "string", "category"]).columns.tolist()
    numeric_cols = X.select_dtypes(exclude=["object", "string", "category"]).columns.tolist()

    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(drop="first", handle_unknown="ignore"), categorical_cols),
            ("num", StandardScaler(), numeric_cols),
        ]
    )

    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("regressor", LinearRegression()),
        ]
    )


def classify_risk(pred_grade: float) -> str:
    """Phân loại mức độ rủi ro dựa trên điểm dự đoán (ngưỡng đậu là 10/20)."""
    if pred_grade < PASS_GRADE:
        return "Nguy cơ cao"
    if pred_grade < WATCH_GRADE:
        return "Cần theo dõi"
    return "An toàn"


def diagnose_student(row: pd.Series) -> tuple[str, str]:
    """Xác định nguyên nhân rủi ro chính và đề xuất hỗ trợ thực tế cho từng học sinh."""
    reasons: list[str] = []
    actions: list[str] = []

    if row["G1"] < 10:
        reasons.append(f"Điểm kỳ 1 thấp ({row['G1']}/20)")
        actions.append("Phụ đạo kiến thức nền kỳ 1")
    elif row["G1"] <= 11:
        reasons.append(f"Điểm kỳ 1 sát ngưỡng ({row['G1']}/20)")
        actions.append("Ôn tập củng cố trước kỳ 2")

    if row["failures"] > 0:
        reasons.append(f"Từng trượt {int(row['failures'])} môn")
        actions.append("Theo sát bài tập & kiểm tra định kỳ")

    if row["absences"] >= 6:
        reasons.append(f"Nghỉ nhiều ({int(row['absences'])} buổi)")
        actions.append("Nhắc nhở chuyên cần / trao đổi phụ huynh")

    if row["studytime"] <= 1:
        reasons.append("Ít thời gian tự học (<2h/tuần)")
        actions.append("Lập lịch tự học tối thiểu 2-5h/tuần")

    if row["higher"] == "no":
        reasons.append("Chưa có định hướng học tiếp")
        actions.append("Tư vấn mục tiêu học tập")

    if not reasons:
        reasons.append("Tổng hợp nhiều yếu tố nền nhẹ")
        actions.append("Kiểm tra tiến độ giữa kỳ 2")

    return "; ".join(reasons), "; ".join(actions)


def build_early_warning_report(X_test: pd.DataFrame, y_test: pd.Series, y_pred: np.ndarray) -> pd.DataFrame:
    """Tạo bảng tổng hợp kết quả dự đoán và khuyến nghị hành động."""
    report = X_test[["G1", "failures", "absences", "studytime", "higher"]].copy()
    report.insert(0, "Ma_HS", [f"HS_{idx:03d}" for idx in X_test.index])
    report["G3_DuDoan"] = np.round(y_pred, 2)
    report["G3_ThucTe"] = y_test.values
    report["MucDoRuiRo"] = [classify_risk(p) for p in y_pred]

    diagnosed = [diagnose_student(row) for _, row in X_test.iterrows()]
    report["NguyenNhanChinh"] = [item[0] for item in diagnosed]
    report["DeXuatHoTro"] = [item[1] for item in diagnosed]

    return report.sort_values("G3_DuDoan", ascending=True).reset_index(drop=True)


def save_plots(report: pd.DataFrame, output_dir: Path) -> Path:
    """Lưu biểu đồ vùng cảnh báo sớm và phân bổ nhóm rủi ro."""
    output_dir.mkdir(parents=True, exist_ok=True)
    plot_path = output_dir / "early_warning_results.png"

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # Biểu đồ 1: Scatter kèm vùng cảnh báo rớt (< 10)
    y_true = report["G3_ThucTe"]
    y_pred = report["G3_DuDoan"]
    colors = np.where(y_pred < PASS_GRADE, "#dc2626", np.where(y_pred < WATCH_GRADE, "#f59e0b", "#2563eb"))

    axes[0].scatter(y_true, y_pred, c=colors, alpha=0.75, edgecolors="white", s=55)
    axes[0].axvline(PASS_GRADE, color="#dc2626", linestyle=":", linewidth=1.5, label="Ngưỡng rớt thực tế (G3 = 10)")
    axes[0].axhline(WATCH_GRADE, color="#f59e0b", linestyle="--", linewidth=1.5, label="Ngưỡng cảnh báo sớm (11.0)")
    min_val = min(y_true.min(), y_pred.min())
    max_val = max(y_true.max(), y_pred.max())
    axes[0].plot([min_val, max_val], [min_val, max_val], "k--", alpha=0.45, linewidth=1.2, label="y = x")
    axes[0].set_title("Cảnh báo sớm sau Kỳ 1 (không dùng G2)")
    axes[0].set_xlabel("Điểm cuối kỳ thực tế (G3)")
    axes[0].set_ylabel("Điểm cuối kỳ dự đoán (G3)")
    axes[0].legend(fontsize=8.5)
    axes[0].grid(True, linestyle="--", alpha=0.35)

    # Biểu đồ 2: Số lượng học sinh theo nhóm rủi ro
    order = ["Nguy cơ cao", "Cần theo dõi", "An toàn"]
    counts = report["MucDoRuiRo"].value_counts().reindex(order, fill_value=0)
    bar_colors = ["#dc2626", "#f59e0b", "#16a34a"]
    bars = axes[1].bar(counts.index, counts.values, color=bar_colors, width=0.55)
    for bar in bars:
        height = bar.get_height()
        axes[1].text(bar.get_x() + bar.get_width() / 2, height + 1.2, f"{int(height)} HS", ha="center", fontweight="bold")
    axes[1].set_title("Phân loại rủi ro trên tập kiểm tra (130 HS)")
    axes[1].set_ylabel("Số lượng học sinh")
    axes[1].set_ylim(0, max(counts.values) + 14)
    axes[1].grid(axis="y", linestyle="--", alpha=0.35)

    plt.tight_layout()
    plt.savefig(plot_path, dpi=150)
    plt.close(fig)
    return plot_path


def main() -> None:
    X, y = load_data(DATA_PATH)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    pipeline = build_pipeline(X_train)
    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)

    # 1. Chỉ số hồi quy
    mae = mean_absolute_error(y_test, y_pred)
    rmse = float(np.sqrt(mean_squared_error(y_test, y_pred)))
    r2 = r2_score(y_test, y_pred)

    # 2. Hiệu quả cảnh báo sớm học sinh rớt (G3 < 10)
    actual_fail = y_test < PASS_GRADE
    flagged = y_pred < WATCH_GRADE
    caught = int((actual_fail & flagged).sum())
    total_fail = int(actual_fail.sum())
    recall = caught / total_fail if total_fail else 0.0

    print("=== HỆ THỐNG CẢNH BÁO SỚM RỚT MÔN (SAU KỲ 1 - KHÔNG DÙNG G2) ===")
    print(f"Dữ liệu: {DATA_PATH.name} | Train: {len(X_train)} HS | Test: {len(X_test)} HS")
    print(f"MAE: {mae:.4f} | RMSE: {rmse:.4f} | R²: {r2:.4f}")
    print(
        f"Hiệu quả bắt trúng học sinh rớt (ngưỡng cảnh báo < {WATCH_GRADE}): "
        f"Phát hiện {caught}/{total_fail} HS thực sự rớt (Recall = {recall:.1%})"
    )

    # 3. Tạo báo cáo & xuất danh sách học sinh cần hỗ trợ
    report = build_early_warning_report(X_test, y_test, y_pred)
    at_risk = report[report["MucDoRuiRo"] != "An toàn"].copy()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = OUTPUT_DIR / "danh_sach_canh_bao_som.csv"
    at_risk.to_csv(csv_path, index=False, encoding="utf-8-sig")

    print(f"\nTổng số học sinh cần chú ý (Nguy cơ cao + Cần theo dõi): {len(at_risk)}/{len(report)} HS")
    print("\n--- TOP 10 HỌC SINH CẦN HỖ TRỢ GẤP NHẤT ---")
    cols_to_show = ["Ma_HS", "G1", "failures", "absences", "G3_DuDoan", "G3_ThucTe", "MucDoRuiRo", "DeXuatHoTro"]
    print(at_risk[cols_to_show].head(10).to_string(index=False))

    plot_path = save_plots(report, OUTPUT_DIR)
    print(f"\nĐã xuất danh sách cảnh báo sớm: {csv_path}")
    print(f"Đã lưu biểu đồ: {plot_path}")


if __name__ == "__main__":
    main()

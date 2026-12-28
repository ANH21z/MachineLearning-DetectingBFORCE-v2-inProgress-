from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import average_precision_score, confusion_matrix, f1_score, precision_score, recall_score
import streamlit as st

from features_v2 import FEATURE_COLS_A, load_web_auth_file

BASE_DIR = Path(__file__).resolve().parent
ARTIFACTS_V2_DIR = BASE_DIR / "artifacts" / "v2"
MODEL_V2_PATH = ARTIFACTS_V2_DIR / "best_login_model_v2.joblib"
SAMPLE_V2_PATH = ARTIFACTS_V2_DIR / "sample_test_v2.csv"

st.set_page_config(page_title="Web Login Brute-Force Detector V2", page_icon="🛡️", layout="wide")
st.title("🛡️ Phát hiện Brute-Force Đăng nhập Web — V2 (Đa cửa sổ & Phản ứng 3 mức)")


@st.cache_resource
def load_bundle_v2(file_mtime: float):
    return joblib.load(MODEL_V2_PATH)


bundle = load_bundle_v2(MODEL_V2_PATH.stat().st_mtime) if MODEL_V2_PATH.exists() else None
if bundle is None:
    st.error(
        r"Chưa tìm thấy mô hình V2 (`artifacts/v2/best_login_model_v2.joblib`). "
        r"Hãy chạy `.\.venv\Scripts\python.exe train_v2.py` rồi tải lại trang."
    )
    st.stop()

model = bundle["model"]
model_name = bundle["model_name"]
feature_cols = list(bundle.get("features", FEATURE_COLS_A))
best_metrics = bundle["metrics"]
saved_vers = bundle.get("lib_versions", {})

if saved_vers.get("scikit-learn") and saved_vers["scikit-learn"] != sklearn.__version__:
    st.warning(
        f"Lưu ý phiên bản thư viện: model được train bằng `scikit-learn {saved_vers['scikit-learn']}`, "
        f"môi trường hiện tại là `{sklearn.__version__}`."
    )

if bundle.get("using_synthetic_only"):
    st.info(
        "Mô hình hiện đang dùng bộ mô phỏng fallback do thư mục `data/` chưa có file Web Auth có nhãn thật "
        "(như `rba-dataset.csv` hoặc `extra_labeled_logs.csv`). Thả dữ liệu thật vào `data/` và chạy lại `train_v2.py` để đánh giá thực tế."
    )

with st.sidebar:
    st.header("Cấu hình mô hình V2")
    st.info(
        f"**Model (Nhánh A):** {model_name}\n\n"
        f"**Phiên bản:** v{bundle.get('model_version', '2.0')} | **Chia tập:** `{bundle.get('split_strategy', '-')}`\n\n"
        f"**PR-AUC:** {best_metrics.get('PR-AUC', '-')} | **ROC-AUC:** {best_metrics.get('ROC-AUC', '-')}\n\n"
        f"**F1:** {best_metrics.get('F1-Score', '-')} | **FPR (Chặn nhầm):** {best_metrics.get('FPR', '-')}"
    )

    default_step = float(bundle.get("step_up_threshold", 0.45))
    default_block = float(bundle.get("block_threshold", 0.80))

    block_th = st.slider(
        "Ngưỡng Chặn tạm (HTTP 429)",
        min_value=0.30,
        max_value=0.98,
        value=min(0.98, max(0.30, default_block)),
        step=0.02,
    )
    step_th = st.slider(
        "Ngưỡng Nghi ngờ / Step-Up (CAPTCHA)",
        min_value=0.10,
        max_value=round(max(0.12, block_th - 0.05), 2),
        value=min(default_step, round(max(0.12, block_th - 0.05), 2)),
        step=0.02,
    )
    st.markdown("---")
    st.caption(
        "Hỗ trợ kéo thả file Web Auth:\n"
        "- `.csv` (RBA Dataset, `extra_labeled_logs.csv`, `live_auth_logs_v2.csv`, hoặc CSV đặc trưng V2)\n"
        "- `.log` / `.jsonl` (Web Access Log / API Auth Log)"
    )

tab_scan, tab_manual, tab_eval = st.tabs(
    ["🔍 Quét Web Log / CSV", "🧪 Giả lập hành vi Web V2", "📊 Đánh giá trung thực & So sánh V2"]
)

# ================= TAB 1: QUÉT FILE WEB LOG / CSV =================
with tab_scan:
    c1, c2 = st.columns([3, 1])
    with c1:
        uploaded = st.file_uploader(
            "Kéo thả file Web Auth (.csv, .log, .txt, .json, .jsonl)",
            type=["csv", "log", "txt", "json", "jsonl"],
        )
    with c2:
        st.write("")
        st.write("")
        if st.button("Dùng tập Test mẫu V2"):
            if SAMPLE_V2_PATH.exists():
                df_s, note_s, _ = load_web_auth_file(SAMPLE_V2_PATH, SAMPLE_V2_PATH.name, include_context=False)
                st.session_state["v2_scan_df"] = df_s
                st.session_state["v2_scan_note"] = note_s
                st.session_state["v2_scan_src"] = SAMPLE_V2_PATH.name
                st.toast("Đã nạp tập test mẫu V2 (giữ nguyên khi kéo thanh trượt ngưỡng).")
            else:
                st.warning("Chưa thấy `artifacts/v2/sample_test_v2.csv`.")

    if uploaded is not None:
        if st.session_state.get("v2_scan_src") != f"upload::{uploaded.name}::{uploaded.size}":
            df_u, note_u, _ = load_web_auth_file(uploaded, uploaded.name, include_context=False)
            st.session_state["v2_scan_df"] = df_u
            st.session_state["v2_scan_note"] = note_u
            st.session_state["v2_scan_src"] = f"upload::{uploaded.name}::{uploaded.size}"

    feat_df = st.session_state.get("v2_scan_df", pd.DataFrame())
    parse_note = st.session_state.get("v2_scan_note", "")

    if parse_note:
        st.caption(f"Trạng thái đọc file: **{parse_note}**")

    if not feat_df.empty and set(feature_cols).issubset(feat_df.columns):
        probs = model.predict_proba(feat_df[feature_cols])[:, 1]
        res_df = feat_df.copy()
        res_df["Xác suất (%)"] = np.round(probs * 100, 2)
        res_df["Phản ứng V2"] = np.where(
            probs >= block_th,
            "🚨 CHẶN (HTTP 429)",
            np.where(probs >= step_th, "⚠️ STEP-UP (CAPTCHA)", "✅ Cho qua"),
        )

        n_total = len(res_df)
        n_block = int((probs >= block_th).sum())
        n_step = int(((probs >= step_th) & (probs < block_th)).sum())
        n_ok = n_total - n_block - n_step

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Tổng lượt đăng nhập", f"{n_total:,}")
        m2.metric("Chặn (HTTP 429)", f"{n_block:,}")
        m3.metric("Nghi ngờ (CAPTCHA)", f"{n_step:,}")
        m4.metric("Cho qua bình thường", f"{n_ok:,}")

        # Đánh giá chuẩn xác nếu file có sẵn cột nhãn thật
        if "label" in res_df.columns and res_df["label"].nunique() == 2:
            y_true = res_df["label"].astype(int).to_numpy()
            y_pred_blk = (probs >= block_th).astype(int)
            tn, fp, fn, tp = confusion_matrix(y_true, y_pred_blk, labels=[0, 1]).ravel()
            fpr = fp / max(fp + tn, 1)
            ap = average_precision_score(y_true, probs)
            st.caption(
                f"Đối chiếu với cột `label` tại ngưỡng Chặn ({block_th:.2f}): "
                f"**PR-AUC = {ap:.4f}** | **Precision = {precision_score(y_true, y_pred_blk, zero_division=0):.4f}** | "
                f"**Recall = {recall_score(y_true, y_pred_blk, zero_division=0):.4f}** | "
                f"**F1 = {f1_score(y_true, y_pred_blk, zero_division=0):.4f}** | **FPR (Chặn nhầm) = {fpr:.4f}**"
            )

        flagged = res_df[probs >= step_th].sort_values("Xác suất (%)", ascending=False)
        if not flagged.empty:
            st.subheader(f"Danh sách bị gắn cờ (Step-Up & Block: {len(flagged):,} lượt — hiển thị tối đa 250 dòng đầu)")
            show_cols = [
                "Phản ứng V2",
                "Xác suất (%)",
                "entity_id",
                "ip_fails_1m",
                "ip_fail_ratio_1m",
                "ip_fails_15m",
                "user_fails_15m",
                "user_unique_ips_15m",
                "ip_mean_iat_1m",
                "ip_cv_iat_1m",
            ]
            show_cols = [c for c in show_cols if c in flagged.columns]
            st.dataframe(flagged[show_cols].head(250))

            csv_bytes = flagged.to_csv(index=False).encode("utf-8-sig")
            st.download_button(
                f"⬇️ Tải toàn bộ {len(flagged):,} lượt bị gắn cờ (.csv)",
                data=csv_bytes,
                file_name="bruteforce_v2_alerts.csv",
                mime="text/csv",
            )
        else:
            st.success("Không phát hiện lượt đăng nhập nào vượt ngưỡng Step-Up hoặc Block.")
    else:
        st.info("Kéo thả file Web Auth ở trên hoặc bấm **Dùng tập Test mẫu V2**.")

# ================= TAB 2: GIẢ LẬP HÀNH VI WEB V2 =================
with tab_manual:
    st.subheader("Giả lập 14 đặc trưng đa cửa sổ (1 phút & 15 phút — IP & Username)")

    presets = {
        "normal": (1, 0, 1, 60.0, 1.0, 0, 1, 0, 1, 0, 1),
        "typo": (3, 2, 1, 9.0, 0.45, 0, 3, 2, 1, 2, 1),
        "nat": (12, 1, 10, 3.5, 0.85, 0, 28, 3, 20, 1, 1),
        "low_slow": (1, 1, 1, 60.0, 1.0, 11, 11, 11, 1, 11, 1),
        "spraying": (10, 10, 10, 2.0, 0.12, 10, 12, 12, 12, 1, 1),
        "distributed": (2, 2, 1, 6.0, 0.30, 2, 2, 2, 1, 16, 9),
    }
    keys = [
        "v2_att1", "v2_fail1", "v2_u1", "v2_iat1", "v2_cv1", "v2_consec",
        "v2_att15", "v2_fail15", "v2_u15", "v2_ufail15", "v2_uips15",
    ]
    for k, val in zip(keys, presets["typo"]):
        if k not in st.session_state:
            st.session_state[k] = val

    def apply_preset(name: str) -> None:
        for k, val in zip(keys, presets[name]):
            st.session_state[k] = val

    b1, b2, b3, b4, b5, b6 = st.columns(6)
    b1.button("👤 User thường", on_click=apply_preset, args=("normal",))
    b2.button("✍️ Gõ nhầm rồi đúng", on_click=apply_preset, args=("typo",))
    b3.button("🏢 Văn phòng NAT", on_click=apply_preset, args=("nat",))
    b4.button("🐢 Low-and-Slow (>1m)", on_click=apply_preset, args=("low_slow",))
    b5.button("🌧️ Password Spraying", on_click=apply_preset, args=("spraying",))
    b6.button("🌐 Xoay nhiều IP", on_click=apply_preset, args=("distributed",))

    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown("**Cửa sổ 1 phút (IP)**")
        att1 = st.number_input("Tổng lượt 1m", min_value=1, step=1, key="v2_att1")
        fail1 = st.number_input("Số lần sai 1m", min_value=0, step=1, key="v2_fail1")
        u1 = st.number_input("Số user khác nhau 1m", min_value=1, step=1, key="v2_u1")
        iat1 = st.number_input("Mean IAT 1m (giây, 0.05–60)", min_value=0.05, max_value=60.0, step=0.5, key="v2_iat1")
    with col2:
        st.markdown("**Nhịp độ & Cửa sổ 15 phút (IP)**")
        cv1 = st.number_input("Độ đều nhịp CV IAT (0=bot đều, ~1=người)", min_value=0.0, max_value=5.0, step=0.05, key="v2_cv1")
        consec = st.number_input("Số lần sai liên tiếp", min_value=0, step=1, key="v2_consec")
        att15 = st.number_input("Tổng lượt 15m (IP)", min_value=1, step=1, key="v2_att15")
        fail15 = st.number_input("Số lần sai 15m (IP)", min_value=0, step=1, key="v2_fail15")
    with col3:
        st.markdown("**Phân tán User (15 phút)**")
        u15 = st.number_input("Số user khác nhau 15m (IP)", min_value=1, step=1, key="v2_u15")
        ufail15 = st.number_input("Tổng sai 15m vào cùng User", min_value=0, step=1, key="v2_ufail15")
        uips15 = st.number_input("Số IP khác nhau đánh vào User (15m)", min_value=1, step=1, key="v2_uips15")

    fail1_c = min(fail1, att1)
    att15_c = max(att15, att1)
    fail15_c = min(max(fail15, fail1_c), att15_c)

    row_map = {
        "ip_attempts_1m": float(att1),
        "ip_fails_1m": float(fail1_c),
        "ip_fail_ratio_1m": float(fail1_c / att1),
        "ip_unique_users_1m": float(u1),
        "ip_unique_user_ratio_1m": float(min(u1, att1) / att1),
        "ip_mean_iat_1m": float(np.clip(iat1, 0.05, 60.0)),
        "ip_cv_iat_1m": float(np.clip(cv1, 0.0, 5.0)),
        "ip_consecutive_fails": float(consec),
        "ip_attempts_15m": float(att15_c),
        "ip_fails_15m": float(fail15_c),
        "ip_fail_ratio_15m": float(fail15_c / att15_c),
        "ip_unique_users_15m": float(max(u15, u1)),
        "user_fails_15m": float(max(ufail15, fail1_c)),
        "user_unique_ips_15m": float(uips15),
    }
    sample_df = pd.DataFrame([[row_map[c] for c in feature_cols]], columns=feature_cols)
    prob = float(model.predict_proba(sample_df)[0, 1])

    if prob >= block_th:
        st.error(f"🚨 CHẶN TẠM (HTTP 429) — Xác suất ML: **{prob * 100:.2f}%** (>= ngưỡng chặn {block_th*100:.0f}%)")
    elif prob >= step_th:
        st.warning(f"⚠️ STEP-UP (YÊU CẦU CAPTCHA/MFA) — Xác suất ML: **{prob * 100:.2f}%** (nằm trong vùng {step_th*100:.0f}%–{block_th*100:.0f}%)")
    else:
        st.success(f"✅ CHO QUA BÌNH THƯỜNG — Xác suất tấn công: **{prob * 100:.2f}%** (< ngưỡng nghi ngờ {step_th*100:.0f}%)")

# ================= TAB 3: ĐÁNH GIÁ TRUNG THỰC & SO SÁNH V2 =================
with tab_eval:
    st.subheader("1. Nguồn dữ liệu Web Auth đã dùng")
    src_path = ARTIFACTS_V2_DIR / "merged_sources_v2.csv"
    if src_path.exists():
        st.dataframe(pd.read_csv(src_path))

    st.subheader("2. So sánh ML V2 (Nhánh A) vs Luật cứng V1 trên tập Test thật")
    comp_path = ARTIFACTS_V2_DIR / "comparison_v2.csv"
    if comp_path.exists():
        st.dataframe(pd.read_csv(comp_path))

    branch_path = ARTIFACTS_V2_DIR / "branch_comparison.csv"
    if branch_path.exists():
        st.subheader("3. So sánh Nhánh A (Chỉ hành vi — Live) vs Nhánh B (Hành vi + Ngữ cảnh Web RBA)")
        st.dataframe(pd.read_csv(branch_path))

    tt = bundle.get("three_tier_eval")
    if tt:
        st.subheader("4. Hiệu quả chính sách 3 mức trên tập Test")
        t1, t2, t3, t4 = st.columns(4)
        t1.metric("Tấn công bị Chặn thẳng (429)", f"{tt['attack_block_rate']*100:.1f}%")
        t2.metric("Tổng bắt được (CAPTCHA + 429)", f"{tt['attack_caught_step_or_block_rate']*100:.1f}%")
        t3.metric("Chặn nhầm user thật (FPR)", f"{tt['normal_false_block_rate']*100:.2f}%")
        t4.metric("User thật phải nhập CAPTCHA", f"{tt['normal_challenge_rate']*100:.2f}%")

    c_img1, c_img2 = st.columns(2)
    with c_img1:
        p_pr = ARTIFACTS_V2_DIR / "pr_curves_v2.png"
        if p_pr.exists():
            st.image(str(p_pr), caption="Đường cong Precision-Recall (ML V2 vs Rule V1)")
    with c_img2:
        p_roc = ARTIFACTS_V2_DIR / "roc_curves_v2.png"
        if p_roc.exists():
            st.image(str(p_roc), caption="Đường cong ROC-AUC (ML V2 vs Rule V1)")

    c_img3, c_img4 = st.columns(2)
    with c_img3:
        p_fi = ARTIFACTS_V2_DIR / "feature_importance_v2.png"
        if p_fi.exists():
            st.image(str(p_fi), caption="Độ quan trọng 14 đặc trưng Nhánh A")
    with c_img4:
        p_cm = ARTIFACTS_V2_DIR / "confusion_matrices_v2.png"
        if p_cm.exists():
            st.image(str(p_cm), caption="Confusion Matrix trên tập Test thật")
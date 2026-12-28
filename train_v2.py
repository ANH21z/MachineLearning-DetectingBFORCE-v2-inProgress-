import argparse
from datetime import datetime, timedelta
import platform
from pathlib import Path
import time
import warnings

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from features_v2 import (
    DEFAULT_LONG_WINDOW_SEC,
    DEFAULT_SHORT_WINDOW_SEC,
    FEATURE_COLS_A,
    FEATURE_COLS_B,
    MODEL_VERSION,
    compute_features_from_events,
    load_web_auth_file,
    rule_v1_predict,
)

try:
    import xgboost as xgb
    from xgboost import XGBClassifier

    HAS_XGBOOST = True
    XGB_VERSION = xgb.__version__
except ImportError:
    HAS_XGBOOST = False
    XGB_VERSION = "not_installed"

warnings.filterwarnings("ignore")

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
ARTIFACTS_V2_DIR = BASE_DIR / "artifacts" / "v2"
ARTIFACTS_V2_DIR.mkdir(parents=True, exist_ok=True)


def simulate_web_auth_events(n_sessions: int = 1600, seed: int = 42) -> pd.DataFrame:
    """
    Mô phỏng luồng sự kiện đăng nhập Web thực tế (chỉ dùng làm fallback khi data/ chưa có
    dữ liệu nhãn thật, hoặc khi bật --augment-train để bổ sung vào tập TRAIN — KHÔNG BAO GIỜ
    trộn vào tập test của dữ liệu thật).
    """
    rng = np.random.default_rng(seed)
    base_time = datetime(2026, 1, 1, 8, 0, 0)
    rows = []

    browsers = [
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) Chrome/131.0",
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 14_5) Safari/605.1",
        "Mozilla/5.0 (X11; Linux x86_64) Firefox/132.0",
    ]
    bot_uas = ["python-requests/2.32", "curl/8.7.1", "Go-http-client/1.1", browsers[0]]
    all_users = [f"user_{i:04d}" for i in range(1, 251)] + ["admin", "root_web", "manager"]

    for s in range(n_sessions):
        t = base_time + timedelta(seconds=float(rng.uniform(0, 86400 * 5)))
        mode = rng.choice(
            ["normal_ok", "typo_ok", "nat_office", "fast_bf", "low_slow_bf", "spraying", "distributed"],
            p=[0.30, 0.22, 0.16, 0.10, 0.08, 0.07, 0.07],
        )

        if mode == "normal_ok":
            ip = f"10.{s % 250}.{(s // 250) % 250}.10"
            u = str(rng.choice(all_users))
            ua = str(rng.choice(browsers))
            rows.append((t, ip, u, 1, ua, "VN", "AS45899", 0))

        elif mode == "typo_ok":
            ip = f"10.{s % 250}.{(s // 250) % 250}.20"
            u = str(rng.choice(all_users))
            ua = str(rng.choice(browsers))
            n_fail = int(rng.integers(1, 5))
            for _ in range(n_fail):
                rows.append((t, ip, u, 0, ua, "VN", "AS45899", 0))
                t += timedelta(seconds=float(rng.uniform(2.5, 22.0)))
            if rng.random() < 0.85:
                rows.append((t, ip, u, 1, ua, "VN", "AS45899", 0))

        elif mode == "nat_office":
            ip = f"172.16.{s % 200}.1"
            n_ev = int(rng.integers(6, 22))
            chosen = rng.choice(all_users[:80], size=n_ev, replace=True)
            for u in chosen:
                ua = str(rng.choice(browsers))
                st = 0 if rng.random() < 0.12 else 1
                rows.append((t, ip, str(u), st, ua, "VN", "AS18403", 0))
                t += timedelta(seconds=float(rng.uniform(0.4, 8.0)))

        elif mode == "fast_bf":
            ip = f"203.0.113.{(s % 240) + 1}"
            u = str(rng.choice(["admin", "root_web", "manager", all_users[s % 50]]))
            ua = str(rng.choice(bot_uas))
            n_ev = int(rng.integers(8, 30))
            step = float(rng.uniform(0.15, 1.5))
            for _ in range(n_ev):
                st = 1 if rng.random() < 0.02 else 0
                rows.append((t, ip, u, st, ua, "RU", "AS99999", 1))
                t += timedelta(seconds=max(0.05, step + float(rng.normal(0, step * 0.08))))

        elif mode == "low_slow_bf":
            # Cố tình giãn > 15s-90s/lần để né ngưỡng 6 lần/1 phút của V1 nhưng bị cửa sổ 15m của V2 bắt
            ip = f"198.51.100.{(s % 240) + 1}"
            u = str(rng.choice(["admin", "manager", all_users[s % 50]]))
            ua = str(rng.choice(bot_uas))
            n_ev = int(rng.integers(8, 16))
            step = float(rng.uniform(18.0, 75.0))
            for _ in range(n_ev):
                rows.append((t, ip, u, 0, ua, "CN", "AS4134", 1))
                t += timedelta(seconds=max(5.0, step + float(rng.normal(0, 1.2))))

        elif mode == "spraying":
            ip = f"192.0.2.{(s % 240) + 1}"
            ua = str(rng.choice(bot_uas))
            n_ev = int(rng.integers(8, 22))
            targets = rng.choice(all_users, size=n_ev, replace=False)
            step = float(rng.uniform(0.8, 12.0))
            for u in targets:
                rows.append((t, ip, str(u), 0, ua, "NL", "AS24940", 1))
                t += timedelta(seconds=max(0.1, step + float(rng.normal(0, 0.25))))

        else:  # distributed / proxy rotation vào cùng 1 tài khoản
            u = str(rng.choice(["admin", "manager", all_users[s % 40]]))
            n_ips = int(rng.integers(6, 14))
            for k in range(n_ips):
                ip = f"185.{(s + k) % 240}.{(k * 17) % 250}.{(s % 250) + 1}"
                ua = str(rng.choice(bot_uas))
                for _ in range(int(rng.integers(1, 3))):
                    rows.append((t, ip, u, 0, ua, "US", "AS14061", 1))
                    t += timedelta(seconds=float(rng.uniform(1.0, 15.0)))

    return pd.DataFrame(
        rows,
        columns=["timestamp", "ip_address", "username", "status", "user_agent", "country", "asn", "label"],
    )


def split_train_val_test(df: pd.DataFrame, prefer_temporal: bool = True):
    """
    Chia 70% Train / 15% Val / 15% Test ưu tiên theo thời gian (temporal split)
    để phản ánh đúng thực tế triển khai; tự động lùi về GroupShuffleSplit theo IP
    nếu phân bố nhãn theo thời gian không đủ 2 lớp.
    """
    if prefer_temporal and "timestamp" in df.columns and df["timestamp"].notna().all():
        ordered = df.sort_values("timestamp", kind="mergesort").reset_index(drop=True)
        n = len(ordered)
        i1 = int(n * 0.70)
        i2 = int(n * 0.85)
        tr, va, te = ordered.iloc[:i1], ordered.iloc[i1:i2], ordered.iloc[i2:]
        min_pos = min(int(tr["label"].sum()), int(va["label"].sum()), int(te["label"].sum()))
        min_neg = min(int((tr["label"] == 0).sum()), int((va["label"] == 0).sum()), int((te["label"] == 0).sum()))
        if min_pos >= 15 and min_neg >= 15:
            return tr.copy(), va.copy(), te.copy(), "temporal_70_15_15"

    # Fallback: chia theo nhóm IP (GroupShuffleSplit) để không rò rỉ cùng IP giữa train & test
    gss1 = GroupShuffleSplit(n_splits=1, test_size=0.30, random_state=42)
    tr_idx, tmp_idx = next(gss1.split(df, df["label"], groups=df["group_key"]))
    tr_df = df.iloc[tr_idx].copy()
    tmp_df = df.iloc[tmp_idx].copy()

    gss2 = GroupShuffleSplit(n_splits=1, test_size=0.50, random_state=42)
    va_rel, te_rel = next(gss2.split(tmp_df, tmp_df["label"], groups=tmp_df["group_key"]))
    va_df = tmp_df.iloc[va_rel].copy()
    te_df = tmp_df.iloc[te_rel].copy()
    return tr_df, va_df, te_df, "group_ip_70_15_15"


def tune_three_tier_thresholds(y_val: np.ndarray, probs: np.ndarray) -> tuple[float, float]:
    """
    Tối ưu 2 ngưỡng trên tập Validation:
    - block_threshold  : Giữ FPR <= 1% (tránh chặn nhầm người thật) và tối đa hóa F1/Recall.
    - step_up_threshold: Giữ FPR <= 5% (đưa vào vùng xác minh CAPTCHA/MFA), nhỏ hơn block_threshold.
    """
    candidates = np.round(np.linspace(0.10, 0.95, 86), 2)
    best_block = 0.80
    best_block_score = -1.0

    for max_fpr in (0.01, 0.02, 0.05):
        found = False
        for th in candidates:
            if th < 0.50:
                continue
            pred = (probs >= th).astype(int)
            tn, fp, fn, tp = confusion_matrix(y_val, pred, labels=[0, 1]).ravel()
            fpr = fp / max(fp + tn, 1)
            if fpr <= max_fpr:
                f1 = f1_score(y_val, pred, zero_division=0)
                if f1 > best_block_score:
                    best_block_score = f1
                    best_block = float(th)
                    found = True
        if found:
            break

    best_block = float(np.clip(best_block, 0.55, 0.95))

    best_step = max(0.25, round(best_block - 0.25, 2))
    best_step_score = -1.0
    for th in candidates:
        if th < 0.20 or th > best_block - 0.08:
            continue
        pred = (probs >= th).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_val, pred, labels=[0, 1]).ravel()
        fpr = fp / max(fp + tn, 1)
        if fpr <= 0.05:
            rec = recall_score(y_val, pred, zero_division=0)
            if rec > best_step_score:
                best_step_score = rec
                best_step = float(th)

    best_step = float(np.clip(best_step, 0.20, round(best_block - 0.05, 2)))
    return best_step, best_block


def evaluate_three_tier(y_true: np.ndarray, probs: np.ndarray, step_th: float, block_th: float) -> dict:
    atk = y_true == 1
    norm = y_true == 0
    return {
        "attack_block_rate": round(float((probs[atk] >= block_th).mean()) if atk.any() else 0.0, 4),
        "attack_caught_step_or_block_rate": round(float((probs[atk] >= step_th).mean()) if atk.any() else 0.0, 4),
        "normal_false_block_rate": round(float((probs[norm] >= block_th).mean()) if norm.any() else 0.0, 4),
        "normal_challenge_rate": round(float(((probs[norm] >= step_th) & (probs[norm] < block_th)).mean()) if norm.any() else 0.0, 4),
    }


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_score: np.ndarray) -> dict:
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    fpr = fp / max(fp + tn, 1)
    return {
        "PR-AUC": round(float(average_precision_score(y_true, y_score)), 4),
        "ROC-AUC": round(float(roc_auc_score(y_true, y_score)), 4),
        "F1-Score": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "Precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "Recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "FPR": round(float(fpr), 4),
        "Accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
    }


def build_models(pos_weight: float) -> dict:
    boosting_name = "XGBoost" if HAS_XGBOOST else "HistGradientBoosting"
    boosting_model = (
        XGBClassifier(
            n_estimators=220,
            max_depth=6,
            learning_rate=0.07,
            subsample=0.85,
            colsample_bytree=0.85,
            scale_pos_weight=pos_weight,
            eval_metric="logloss",
            random_state=42,
            n_jobs=-1,
        )
        if HAS_XGBOOST
        else HistGradientBoostingClassifier(max_depth=8, learning_rate=0.07, random_state=42)
    )
    return {
        "Logistic Regression": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42)),
            ]
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=220,
            max_depth=14,
            min_samples_leaf=3,
            class_weight="balanced_subsample",
            random_state=42,
            n_jobs=-1,
        ),
        boosting_name: boosting_model,
    }


def train_and_evaluate_branch(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feature_cols: list[str],
    branch_label: str,
    include_rule_benchmark: bool = True,
):
    X_train = train_df[feature_cols]
    y_train = train_df["label"].to_numpy(dtype=int)
    w_train = train_df["sample_weight"].to_numpy(dtype=float)

    X_val = val_df[feature_cols]
    y_val = val_df["label"].to_numpy(dtype=int)

    X_test = test_df[feature_cols]
    y_test = test_df["label"].to_numpy(dtype=int)

    pos_weight = float(np.clip((y_train == 0).sum() / max((y_train == 1).sum(), 1), 0.5, 4.0))
    models = build_models(pos_weight)

    rows = []
    cm_dict = {}
    roc_dict = {}
    pr_dict = {}
    fitted = {}
    thresholds = {}
    three_tier_map = {}

    rule_point = None
    if include_rule_benchmark:
        y_pred_rule = rule_v1_predict(test_df)
        rm = compute_metrics(y_test, y_pred_rule, y_pred_rule.astype(float))
        rows.append(
            {
                "Branch": branch_label,
                "Model": "Rule-Based (V1: fail_1m>=6 & ratio>=0.8)",
                **rm,
                "Step-Up Th": "-",
                "Block Th": "-",
                "Train Time (s)": 0.0,
            }
        )
        cm_dict["Rule-Based (V1)"] = confusion_matrix(y_test, y_pred_rule, labels=[0, 1])
        rule_point = {
            "fpr": rm["FPR"],
            "tpr": rm["Recall"],
            "precision": rm["Precision"],
            "recall": rm["Recall"],
        }

    for name, model in models.items():
        t0 = time.perf_counter()
        if isinstance(model, Pipeline):
            model.fit(X_train, y_train, clf__sample_weight=w_train)
        else:
            model.fit(X_train, y_train, sample_weight=w_train)
        elapsed = time.perf_counter() - t0

        val_probs = model.predict_proba(X_val)[:, 1]
        step_th, block_th = tune_three_tier_thresholds(y_val, val_probs)

        test_probs = model.predict_proba(X_test)[:, 1]
        y_pred_block = (test_probs >= block_th).astype(int)
        m = compute_metrics(y_test, y_pred_block, test_probs)
        tt = evaluate_three_tier(y_test, test_probs, step_th, block_th)

        rows.append(
            {
                "Branch": branch_label,
                "Model": name,
                **m,
                "Step-Up Th": step_th,
                "Block Th": block_th,
                "Train Time (s)": round(elapsed, 2),
            }
        )
        cm_dict[name] = confusion_matrix(y_test, y_pred_block, labels=[0, 1])
        fpr, tpr, _ = roc_curve(y_test, test_probs)
        roc_dict[name] = (fpr, tpr, m["ROC-AUC"])
        prec, rec, _ = precision_recall_curve(y_test, test_probs)
        pr_dict[name] = (rec, prec, m["PR-AUC"])
        fitted[name] = model
        thresholds[name] = (step_th, block_th)
        three_tier_map[name] = tt

    comp_df = pd.DataFrame(rows).sort_values(["PR-AUC", "F1-Score"], ascending=False).reset_index(drop=True)
    ml_only = comp_df[~comp_df["Model"].str.startswith("Rule-Based")]
    best_row = ml_only.iloc[0]
    best_name = str(best_row["Model"])

    return {
        "comparison": comp_df,
        "best_name": best_name,
        "best_model": fitted[best_name],
        "best_row": best_row.to_dict(),
        "step_up_threshold": thresholds[best_name][0],
        "block_threshold": thresholds[best_name][1],
        "three_tier_eval": three_tier_map[best_name],
        "cm_dict": cm_dict,
        "roc_dict": roc_dict,
        "pr_dict": pr_dict,
        "rule_point": rule_point,
        "fitted": fitted,
    }


def plot_curves(roc_dict: dict, pr_dict: dict, rule_point: dict | None, out_dir: Path) -> None:
    # ROC Curve
    plt.figure(figsize=(8.5, 6))
    for name, (fpr, tpr, auc_val) in roc_dict.items():
        plt.plot(fpr, tpr, linewidth=2, label=f"{name} (ROC-AUC = {auc_val:.4f})")
    if rule_point:
        plt.scatter(
            [rule_point["fpr"]],
            [rule_point["tpr"]],
            s=140,
            marker="*",
            color="#dc2626",
            zorder=5,
            label=f"Rule-Based V1 (FPR={rule_point['fpr']:.3f}, TPR={rule_point['tpr']:.3f})",
        )
    plt.plot([0, 1], [0, 1], "k--", alpha=0.45)
    plt.title("V2 ROC-AUC: Machine Learning vs Rule-Based (Tập Test thật)", fontsize=13, fontweight="bold")
    plt.xlabel("False Positive Rate (Chặn nhầm người thật)")
    plt.ylabel("True Positive Rate (Recall)")
    plt.legend(loc="lower right")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_dir / "roc_curves_v2.png", dpi=150)
    plt.close()

    # PR Curve
    plt.figure(figsize=(8.5, 6))
    for name, (rec, prec, ap_val) in pr_dict.items():
        plt.plot(rec, prec, linewidth=2, label=f"{name} (PR-AUC = {ap_val:.4f})")
    if rule_point:
        plt.scatter(
            [rule_point["recall"]],
            [rule_point["precision"]],
            s=140,
            marker="*",
            color="#dc2626",
            zorder=5,
            label=f"Rule-Based V1 (P={rule_point['precision']:.3f}, R={rule_point['recall']:.3f})",
        )
    plt.title("V2 Precision-Recall Curve (Chuẩn đánh giá dữ liệu mất cân bằng)", fontsize=13, fontweight="bold")
    plt.xlabel("Recall (Độ phủ phát hiện tấn công)")
    plt.ylabel("Precision (Độ chính xác khi báo động)")
    plt.legend(loc="lower left")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_dir / "pr_curves_v2.png", dpi=150)
    plt.close()


def plot_confusion_matrices(cm_dict: dict, out_path: Path) -> None:
    n = len(cm_dict)
    cols = 2
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(11, 4.5 * rows))
    axes = np.ravel(axes)
    for idx, (name, cm) in enumerate(cm_dict.items()):
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            cbar=False,
            ax=axes[idx],
            xticklabels=["Bình thường", "Chặn (Block)"],
            yticklabels=["Bình thường", "Tấn công"],
        )
        axes[idx].set_title(name, fontsize=11, fontweight="bold")
        axes[idx].set_xlabel("Dự đoán tại Block Threshold")
        axes[idx].set_ylabel("Thực tế")
    for idx in range(n, len(axes)):
        axes[idx].axis("off")
    plt.suptitle("V2 Confusion Matrix trên tập Test thật", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def plot_feature_importance(model, feature_names: list[str], model_name: str, out_path: Path) -> None:
    if not hasattr(model, "feature_importances_"):
        return
    imp_df = (
        pd.DataFrame({"Feature": feature_names, "Importance": model.feature_importances_})
        .sort_values("Importance", ascending=True)
    )
    plt.figure(figsize=(9, 6))
    plt.barh(imp_df["Feature"], imp_df["Importance"], color="#2563eb")
    plt.title(f"Mức độ quan trọng của {len(feature_names)} đặc trưng V2 ({model_name})", fontsize=13, fontweight="bold")
    plt.xlabel("Importance")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Huấn luyện ML-detectBF V2 chuyên sâu cho Web Login")
    parser.add_argument(
        "--augment-train",
        action="store_true",
        help="Bổ sung thêm luồng mô phỏng Low-and-Slow/Spraying/Distributed vào RIÊNG tập TRAIN (tập Val/Test giữ 100%% dữ liệu thật).",
    )
    parser.add_argument("--max-rows", type=int, default=250_000, help="Giới hạn số dòng đọc cho file CSV lớn (mặc định 250,000).")
    args = parser.parse_args()

    print(f"=== V2 BƯỚC 1: QUÉT DỮ LIỆU WEB AUTH CÓ NHÃN THẬT TRONG {DATA_DIR} ===")
    DATA_DIR.mkdir(exist_ok=True)
    supported = {".csv", ".log", ".txt", ".json", ".jsonl"}
    candidates = sorted([p for p in DATA_DIR.rglob("*") if p.is_file() and p.suffix.lower() in supported])

    gt_frames = []
    source_summary = []

    for fpath in candidates:
        if fpath.name.startswith(("sample_", "unified_", "bruteforce_alerts", "merged_", "comparison_")):
            continue
        try:
            feat_df, msg, meta = load_web_auth_file(fpath, fpath.name, include_context=True, max_rows=args.max_rows)
        except Exception as exc:
            print(f" [LỖI] {fpath.name}: {exc}")
            continue

        print(f" - {fpath.name:40s} -> {msg}")
        if not feat_df.empty and meta["label_tier"] == "ground_truth" and "label" in feat_df.columns:
            feat_df = feat_df.copy()
            feat_df["label_tier"] = "ground_truth"
            feat_df["sample_weight"] = 1.0
            gt_frames.append(feat_df)
            source_summary.append(
                {
                    "File nguồn": fpath.name,
                    "Loại nguồn": meta["source_kind"],
                    "Loại nhãn": "Nhãn thật (ground_truth)",
                    "Có ngữ cảnh Web (Nhánh B)": "Có" if meta["has_context"] else "Không",
                    "Số lượt đăng nhập": len(feat_df),
                    "Bình thường (0)": int((feat_df["label"] == 0).sum()),
                    "Tấn công (1)": int((feat_df["label"] == 1).sum()),
                }
            )

    using_synthetic_only = False
    if not gt_frames:
        using_synthetic_only = True
        print("\n[CẢNH BÁO] Không tìm thấy file Web Auth có nhãn thật trong data/ (ví dụ rba-dataset.csv / extra_labeled_logs.csv).")
        print("           Đang chạy bộ mô phỏng sự kiện Web Auth V2 để khởi tạo mô hình demo.")
        print("           Khi có dữ liệu thật có nhãn, chỉ cần thả vào data/ rồi chạy lại train_v2.py.")
        sim_events = simulate_web_auth_events(n_sessions=1800, seed=42)
        real_df = compute_features_from_events(sim_events, source_name="web_sim_v2", include_context=True)
        real_df["label_tier"] = "synthetic_fallback"
        real_df["sample_weight"] = 1.0
        source_summary.append(
            {
                "File nguồn": "web_sim_v2 (mô phỏng fallback)",
                "Loại nguồn": "synthetic_stream",
                "Loại nhãn": "Mô phỏng (fallback)",
                "Có ngữ cảnh Web (Nhánh B)": "Có",
                "Số lượt đăng nhập": len(real_df),
                "Bình thường (0)": int((real_df["label"] == 0).sum()),
                "Tấn công (1)": int((real_df["label"] == 1).sum()),
            }
        )
    else:
        real_df = pd.concat(gt_frames, ignore_index=True)

    real_df = (
        real_df.replace([np.inf, -np.inf], np.nan)
        .dropna(subset=FEATURE_COLS_A + ["label"])
        .reset_index(drop=True)
    )
    real_df["label"] = real_df["label"].astype(int)

    # Chia Train / Val / Test CHỈ trên dữ liệu gốc (không trộn dữ liệu giả lập vào Val/Test)
    train_df, val_df, test_df, split_strategy = split_train_val_test(real_df, prefer_temporal=True)

    # Tùy chọn bổ sung mẫu tấn công khó vào RIÊNG tập TRAIN
    if args.augment_train and not using_synthetic_only:
        print("\n[Augment Train] Bổ sung luồng mô phỏng Low-and-Slow / Spraying / Distributed vào RIÊNG tập TRAIN (weight=0.5)...")
        aug_events = simulate_web_auth_events(n_sessions=900, seed=99)
        aug_df = compute_features_from_events(aug_events, source_name="web_sim_train_only", include_context=True)
        aug_df["label_tier"] = "synthetic_train_only"
        aug_df["sample_weight"] = 0.5
        train_df = pd.concat([train_df, aug_df], ignore_index=True)
        source_summary.append(
            {
                "File nguồn": "web_sim_train_only (--augment-train)",
                "Loại nguồn": "synthetic_stream",
                "Loại nhãn": "Chỉ bổ sung vào Train",
                "Có ngữ cảnh Web (Nhánh B)": "Có",
                "Số lượt đăng nhập": len(aug_df),
                "Bình thường (0)": int((aug_df["label"] == 0).sum()),
                "Tấn công (1)": int((aug_df["label"] == 1).sum()),
            }
        )

    summary_df = pd.DataFrame(source_summary)
    summary_df.to_csv(ARTIFACTS_V2_DIR / "merged_sources_v2.csv", index=False)

    print(f"\n=== V2 BƯỚC 2: CHIA TẬP ({split_strategy}) ===")
    print(f" - Train : {len(train_df):,} mẫu (Tấn công: {train_df['label'].mean() * 100:.2f}%)")
    print(f" - Val   : {len(val_df):,} mẫu (Tấn công: {val_df['label'].mean() * 100:.2f}%)")
    print(f" - Test  : {len(test_df):,} mẫu (Tấn công: {test_df['label'].mean() * 100:.2f}%) [100% tách biệt, không pha dữ liệu giả lập]")

    # Lưu mẫu test để test trên Streamlit V2
    sample_cols = [c for c in ["entity_id", "source_file"] + FEATURE_COLS_B + ["label"] if c in test_df.columns]
    test_df[sample_cols].sample(n=min(600, len(test_df)), random_state=42).to_csv(
        ARTIFACTS_V2_DIR / "sample_test_v2.csv", index=False
    )

    print("\n=== V2 BƯỚC 3: HUẤN LUYỆN NHÁNH A (HÀNH VI ĐA CỬA SỔ — 14 ĐẶC TRƯNG) VS LUẬT CỨNG V1 ===")
    res_a = train_and_evaluate_branch(
        train_df, val_df, test_df, FEATURE_COLS_A, branch_label="Branch A (Behavioral 14)", include_rule_benchmark=True
    )
    print(res_a["comparison"].to_string(index=False))
    res_a["comparison"].to_csv(ARTIFACTS_V2_DIR / "comparison_v2.csv", index=False)

    plot_curves(res_a["roc_dict"], res_a["pr_dict"], res_a["rule_point"], ARTIFACTS_V2_DIR)
    plot_confusion_matrices(res_a["cm_dict"], ARTIFACTS_V2_DIR / "confusion_matrices_v2.png")

    fi_model = res_a["fitted"].get("Random Forest") or res_a["best_model"]
    fi_name = "Random Forest" if "Random Forest" in res_a["fitted"] else res_a["best_name"]
    plot_feature_importance(fi_model, FEATURE_COLS_A, fi_name, ARTIFACTS_V2_DIR / "feature_importance_v2.png")

    # Kiểm tra & chạy Nhánh B (Context-Aware RBA) nếu có đủ 6 cột ngữ cảnh Web
    branch_rows = [
        {
            "Nhánh": "Branch A (Chỉ hành vi đa cửa sổ — dùng cho Live Server)",
            "Số đặc trưng": len(FEATURE_COLS_A),
            "Model tốt nhất": res_a["best_name"],
            "PR-AUC": res_a["best_row"]["PR-AUC"],
            "ROC-AUC": res_a["best_row"]["ROC-AUC"],
            "F1-Score": res_a["best_row"]["F1-Score"],
            "FPR": res_a["best_row"]["FPR"],
            "Step-Up Th": res_a["step_up_threshold"],
            "Block Th": res_a["block_threshold"],
        }
    ]

    can_run_b = (
        set(FEATURE_COLS_B).issubset(train_df.columns)
        and set(FEATURE_COLS_B).issubset(val_df.columns)
        and set(FEATURE_COLS_B).issubset(test_df.columns)
        and train_df[FEATURE_COLS_B].notna().all().all()
        and test_df[FEATURE_COLS_B].notna().all().all()
    )

    lib_versions = {
        "python": platform.python_version(),
        "scikit-learn": sklearn.__version__,
        "xgboost": XGB_VERSION,
        "pandas": pd.__version__,
        "numpy": np.__version__,
        "joblib": joblib.__version__,
    }

    if can_run_b:
        print("\n=== V2 BƯỚC 4: HUẤN LUYỆN NHÁNH B (HÀNH VI + NGỮ CẢNH WEB RBA — 20 ĐẶC TRƯNG) ===")
        res_b = train_and_evaluate_branch(
            train_df, val_df, test_df, FEATURE_COLS_B, branch_label="Branch B (Context RBA 20)", include_rule_benchmark=False
        )
        print(res_b["comparison"].to_string(index=False))
        branch_rows.append(
            {
                "Nhánh": "Branch B (Hành vi + Ngữ cảnh Web RBA — phân tích chuyên sâu)",
                "Số đặc trưng": len(FEATURE_COLS_B),
                "Model tốt nhất": res_b["best_name"],
                "PR-AUC": res_b["best_row"]["PR-AUC"],
                "ROC-AUC": res_b["best_row"]["ROC-AUC"],
                "F1-Score": res_b["best_row"]["F1-Score"],
                "FPR": res_b["best_row"]["FPR"],
                "Step-Up Th": res_b["step_up_threshold"],
                "Block Th": res_b["block_threshold"],
            }
        )
        bundle_b = {
            "model": res_b["best_model"],
            "model_name": res_b["best_name"],
            "model_version": MODEL_VERSION,
            "branch": "B_context_rba",
            "features": FEATURE_COLS_B,
            "window_short_sec": DEFAULT_SHORT_WINDOW_SEC,
            "window_long_sec": DEFAULT_LONG_WINDOW_SEC,
            "step_up_threshold": res_b["step_up_threshold"],
            "block_threshold": res_b["block_threshold"],
            "split_strategy": split_strategy,
            "metrics": res_b["best_row"],
            "three_tier_eval": res_b["three_tier_eval"],
            "sources": source_summary,
            "total_train_samples": int(len(train_df)),
            "total_test_samples": int(len(test_df)),
            "using_synthetic_only": using_synthetic_only,
            "lib_versions": lib_versions,
        }
        joblib.dump(bundle_b, ARTIFACTS_V2_DIR / "context_rba_model_v2.joblib", compress=3)

    branch_comp_df = pd.DataFrame(branch_rows)
    branch_comp_df.to_csv(ARTIFACTS_V2_DIR / "branch_comparison.csv", index=False)

    # Lưu bundle chính (Nhánh A) cho Live Server V2 và Streamlit V2
    rule_row = res_a["comparison"][res_a["comparison"]["Model"].str.startswith("Rule-Based")].iloc[0].to_dict()
    bundle_a = {
        "model": res_a["best_model"],
        "model_name": res_a["best_name"],
        "model_version": MODEL_VERSION,
        "branch": "A_behavioral",
        "features": FEATURE_COLS_A,
        "window_short_sec": DEFAULT_SHORT_WINDOW_SEC,
        "window_long_sec": DEFAULT_LONG_WINDOW_SEC,
        "step_up_threshold": res_a["step_up_threshold"],
        "block_threshold": res_a["block_threshold"],
        "split_strategy": split_strategy,
        "metrics": res_a["best_row"],
        "rule_metrics": rule_row,
        "three_tier_eval": res_a["three_tier_eval"],
        "sources": source_summary,
        "total_train_samples": int(len(train_df)),
        "total_test_samples": int(len(test_df)),
        "using_synthetic_only": using_synthetic_only,
        "lib_versions": lib_versions,
    }
    out_bundle_path = ARTIFACTS_V2_DIR / "best_login_model_v2.joblib"
    joblib.dump(bundle_a, out_bundle_path, compress=3)

    tt = res_a["three_tier_eval"]
    print("\n=== HOÀN TẤT HUẤN LUYỆN V2 ===")
    print(f" - Model Nhánh A tốt nhất : {res_a['best_name']} (PR-AUC={res_a['best_row']['PR-AUC']}, FPR={res_a['best_row']['FPR']})")
    print(f" - Ngưỡng 3 mức tự tối ưu : Step-Up (CAPTCHA) >= {res_a['step_up_threshold']:.2f} | Block (429) >= {res_a['block_threshold']:.2f}")
    print(
        f" - Hiệu quả 3 mức trên Test: Chặn thẳng {tt['attack_block_rate']*100:.1f}% tấn công | "
        f"Bắt tổng (Step-Up+Block) {tt['attack_caught_step_or_block_rate']*100:.1f}% | "
        f"Chặn nhầm user thật {tt['normal_false_block_rate']*100:.2f}%"
    )
    print(f" - Đã lưu tại             : {out_bundle_path}")


if __name__ == "__main__":
    main()
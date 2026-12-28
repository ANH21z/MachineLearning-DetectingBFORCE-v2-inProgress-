from collections import defaultdict, deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
import ipaddress
import json
import math
from pathlib import Path
import re

import numpy as np
import pandas as pd

MODEL_VERSION = "2.0"
DEFAULT_SHORT_WINDOW_SEC = 60.0
DEFAULT_LONG_WINDOW_SEC = 900.0  # 15 phút (bắt Low-and-Slow & Distributed)
MAX_ROWS_PER_LARGE_CSV = 250_000
MAX_LINES_PER_LARGE_LOG = 300_000
DEFAULT_LOG_YEAR = 2026

# Nhánh A: 14 đặc trưng hành vi đa cửa sổ (dùng chung cho train, live server & Streamlit)
FEATURE_COLS_A = [
    "ip_attempts_1m",
    "ip_fails_1m",
    "ip_fail_ratio_1m",
    "ip_unique_users_1m",
    "ip_unique_user_ratio_1m",
    "ip_mean_iat_1m",
    "ip_cv_iat_1m",
    "ip_consecutive_fails",
    "ip_attempts_15m",
    "ip_fails_15m",
    "ip_fail_ratio_15m",
    "ip_unique_users_15m",
    "user_fails_15m",
    "user_unique_ips_15m",
]

# Nhánh B: Thêm 6 đặc trưng ngữ cảnh Web (kích hoạt với dữ liệu giàu ngữ cảnh như RBA)
FEATURE_COLS_B_EXTRA = [
    "ua_is_bot_like",
    "user_seen_ip_before",
    "user_seen_ua_before",
    "user_seen_country_before",
    "asn_fail_ratio_15m",
    "ip_unique_ua_15m",
]

FEATURE_COLS_B = FEATURE_COLS_A + FEATURE_COLS_B_EXTRA

# Luật cứng V1 dùng làm mốc so sánh (benchmark)
RULE_V1_MIN_FAILS_1M = 6
RULE_V1_MIN_FAIL_RATIO_1M = 0.80

# Regex chuyên cho Web Auth / API / JSON logs
IPV4_PATTERN = r"(?<![.\d])(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|1?\d?\d)(?![.\d])"
RE_IPV4 = re.compile(IPV4_PATTERN)
RE_TS_DATE_FLEX = re.compile(r"\b(\d{4})[-/.](\d{2})[-/.](\d{2})[T ](\d{2}:\d{2}:\d{2})")
RE_TS_CLF = re.compile(r"\[?(\d{2}/(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)/\d{4}:\d{2}:\d{2}:\d{2})")
RE_WEB_AUTH_ENDPOINT = re.compile(
    r"(?:/wp-login|/xmlrpc|/login|/signin|/sign-in|/auth|/oauth|/token|/sso"
    r"|/admin/login|/api/(?:v\d+/)?(?:login|auth|token|signin)|/j_security_check|/owa/auth)",
    re.IGNORECASE,
)
RE_HTTP_CODE = re.compile(r'(?:HTTP/\d(?:\.\d)?"?\s+(\d{3})\b|\bstatus(?:_code)?\s*[:=]\s*(\d{3})\b)', re.IGNORECASE)
RE_BOT_UA = re.compile(
    r"(?:python|urllib|requests|curl|wget|hydra|medusa|sqlmap|bot|spider|scrapy"
    r"|go-http|httpclient|nikto|burp|ffuf|aiohttp|httpx|postman)",
    re.IGNORECASE,
)
RE_NON_WEB_INFRA_NAME = re.compile(
    r"(?:spark|zookeeper|proxifier|thunderbird|hadoop|hdfs|bgl|hpc|mac_|windows_2k|android|healthapp)",
    re.IGNORECASE,
)


def valid_ip(candidate: str) -> str | None:
    cand = str(candidate).strip("[]'\"(),; ")
    try:
        ip_obj = ipaddress.ip_address(cand)
    except ValueError:
        return None
    if ip_obj.is_unspecified or ip_obj.is_multicast:
        return None
    return str(ip_obj)


def is_bot_like_ua(ua: str) -> int:
    s = str(ua or "").strip()
    if not s or s.lower() in ("unknown", "nan", "none", "-"):
        return 0
    return int(bool(RE_BOT_UA.search(s)))


def to_binary_label(series: pd.Series) -> pd.Series:
    if pd.api.types.is_bool_dtype(series):
        return series.astype(int)
    if pd.api.types.is_numeric_dtype(series):
        return (pd.to_numeric(series, errors="coerce").fillna(0) > 0).astype(int)
    return (
        series.astype(str)
        .str.strip()
        .str.lower()
        .isin(["1", "1.0", "true", "yes", "attack", "malicious", "bruteforce", "brute_force", "anomaly"])
        .astype(int)
    )


def to_login_status(series: pd.Series) -> pd.Series:
    """Chuyển trạng thái đăng nhập về 1.0 (thành công), 0.0 (thất bại), NaN (bỏ qua)."""
    if pd.api.types.is_bool_dtype(series):
        return series.astype(float)
    if pd.api.types.is_numeric_dtype(series):
        num = pd.to_numeric(series, errors="coerce")
        non_null = num.dropna()
        if non_null.empty:
            return pd.Series(np.nan, index=series.index, dtype=float)
        if (non_null >= 100).any() and (non_null <= 599).all():
            return num.map(
                lambda v: 0.0 if v in (401, 403, 429) else (1.0 if v in (200, 201, 204, 302) else np.nan)
            )
        return pd.Series(np.where(num.isna(), np.nan, (num > 0).astype(float)), index=series.index, dtype=float)

    def _map_one(v) -> float:
        s = str(v).strip().lower()
        if s in ("", "nan", "none", "null"):
            return np.nan
        if s in ("1", "1.0", "true", "yes", "ok", "success", "succeeded", "successful", "200", "201", "204", "302"):
            return 1.0
        if s in ("0", "0.0", "false", "no", "fail", "failed", "failure", "denied", "invalid", "401", "403", "429"):
            return 0.0
        if any(k in s for k in ("fail", "denied", "invalid", "unauth", "forbid", "wrong", "reject", "blocked")):
            return 0.0
        if any(k in s for k in ("success", "succeed", "accept", "authenticat", "logged_in", "login_ok")):
            return 1.0
        return np.nan

    return pd.Series([_map_one(v) for v in series], index=series.index, dtype=float)


@dataclass
class _IPState:
    q1: deque = field(default_factory=deque)       # (ts, user, status)
    q1_diffs: deque = field(default_factory=deque) # inter-arrival diffs inside q1
    sum_d: float = 0.0
    sum_sq_d: float = 0.0
    fails_1m: int = 0
    users_1m: dict = field(default_factory=dict)
    consec_fails: int = 0

    q15: deque = field(default_factory=deque)      # (ts, user, status)
    fails_15m: int = 0
    users_15m: dict = field(default_factory=dict)
    last_seen: float = 0.0


@dataclass
class _UserState:
    q15: deque = field(default_factory=deque)      # (ts, ip, status)
    fails_15m: int = 0
    ips_15m: dict = field(default_factory=dict)
    last_seen: float = 0.0


class BehavioralFeatureTracker:
    """
    Bộ theo dõi cửa sổ trượt O(1) theo cả IP (1m & 15m) lẫn Username (15m).
    Dùng chung trực tiếp cho train_v2.py, local_login_server_v2.py và app_v2.py.
    """

    def __init__(
        self,
        window_short: float = DEFAULT_SHORT_WINDOW_SEC,
        window_long: float = DEFAULT_LONG_WINDOW_SEC,
    ):
        self.window_short = float(window_short)
        self.window_long = float(window_long)
        self._ip_states: dict[str, _IPState] = defaultdict(_IPState)
        self._user_states: dict[str, _UserState] = defaultdict(_UserState)

    def clear(self) -> None:
        self._ip_states.clear()
        self._user_states.clear()

    def prune(self, now: float) -> None:
        """Dọn các IP/user đã không còn hoạt động vượt quá cửa sổ dài để tiết kiệm RAM."""
        cutoff = now - self.window_long
        stale_ips = [k for k, st in self._ip_states.items() if st.last_seen < cutoff]
        for k in stale_ips:
            del self._ip_states[k]
        stale_users = [k for k, st in self._user_states.items() if st.last_seen < cutoff]
        for k in stale_users:
            del self._user_states[k]

    def reset_ip_streak(self, ip: str) -> None:
        if ip in self._ip_states:
            self._ip_states[ip].consec_fails = 0

    def update(self, ts: float, ip: str, username: str, status: int) -> dict[str, float]:
        """Cập nhật 1 lượt đăng nhập (status: 1=đúng, 0=sai) và trả về 14 đặc trưng Nhánh A."""
        ip = str(ip).strip() or "unknown"
        user = str(username).strip() or "unknown"
        status = 1 if int(status) == 1 else 0
        is_fail = 1 - status

        # --- 1. Cập nhật trạng thái theo IP ---
        st = self._ip_states[ip]
        st.last_seen = max(st.last_seen, ts)

        # Hết hạn cửa sổ ngắn (1m)
        cutoff_1m = ts - self.window_short
        while st.q1 and st.q1[0][0] < cutoff_1m:
            _, old_u, old_s = st.q1.popleft()
            if old_s == 0:
                st.fails_1m -= 1
            cnt = st.users_1m.get(old_u, 1) - 1
            if cnt <= 0:
                st.users_1m.pop(old_u, None)
            else:
                st.users_1m[old_u] = cnt
            if st.q1_diffs:
                old_d = st.q1_diffs.popleft()
                st.sum_d -= old_d
                st.sum_sq_d -= old_d * old_d
                if not st.q1_diffs:
                    st.sum_d = 0.0
                    st.sum_sq_d = 0.0

        # Thêm sự kiện mới vào cửa sổ 1m
        if st.q1:
            diff = max(0.0, ts - st.q1[-1][0])
            st.q1_diffs.append(diff)
            st.sum_d += diff
            st.sum_sq_d += diff * diff
        st.q1.append((ts, user, status))
        st.fails_1m += is_fail
        st.users_1m[user] = st.users_1m.get(user, 0) + 1
        st.consec_fails = 0 if status == 1 else (st.consec_fails + 1)

        # Hết hạn cửa sổ dài (15m) cho IP
        cutoff_15m = ts - self.window_long
        while st.q15 and st.q15[0][0] < cutoff_15m:
            _, old_u, old_s = st.q15.popleft()
            if old_s == 0:
                st.fails_15m -= 1
            cnt = st.users_15m.get(old_u, 1) - 1
            if cnt <= 0:
                st.users_15m.pop(old_u, None)
            else:
                st.users_15m[old_u] = cnt

        st.q15.append((ts, user, status))
        st.fails_15m += is_fail
        st.users_15m[user] = st.users_15m.get(user, 0) + 1

        # Tính toán nhịp thời gian 1m
        n_d = len(st.q1_diffs)
        if n_d == 0:
            mean_iat = self.window_short
            cv_iat = 1.0  # Chưa đủ 3 lượt -> mặc định trung tính giống người dùng thật
        else:
            mean_raw = max(0.0, st.sum_d / n_d)
            mean_iat = max(0.05, min(self.window_short, mean_raw))
            if n_d >= 2:
                var = max(0.0, (st.sum_sq_d / n_d) - (mean_raw * mean_raw))
                cv_iat = max(0.0, min(5.0, math.sqrt(var) / max(mean_raw, 0.05)))
            else:
                cv_iat = 1.0

        ip_att_1m = len(st.q1)
        ip_att_15m = len(st.q15)
        ip_uniq_1m = len(st.users_1m)
        ip_uniq_15m = len(st.users_15m)

        # --- 2. Cập nhật trạng thái theo Username (15m) ---
        ust = self._user_states[user]
        ust.last_seen = max(ust.last_seen, ts)
        while ust.q15 and ust.q15[0][0] < cutoff_15m:
            _, old_ip, old_s = ust.q15.popleft()
            if old_s == 0:
                ust.fails_15m -= 1
            cnt = ust.ips_15m.get(old_ip, 1) - 1
            if cnt <= 0:
                ust.ips_15m.pop(old_ip, None)
            else:
                ust.ips_15m[old_ip] = cnt

        ust.q15.append((ts, ip, status))
        ust.fails_15m += is_fail
        ust.ips_15m[ip] = ust.ips_15m.get(ip, 0) + 1

        return {
            "ip_attempts_1m": float(ip_att_1m),
            "ip_fails_1m": float(st.fails_1m),
            "ip_fail_ratio_1m": float(st.fails_1m / max(ip_att_1m, 1)),
            "ip_unique_users_1m": float(ip_uniq_1m),
            "ip_unique_user_ratio_1m": float(ip_uniq_1m / max(ip_att_1m, 1)),
            "ip_mean_iat_1m": float(mean_iat),
            "ip_cv_iat_1m": float(cv_iat),
            "ip_consecutive_fails": float(st.consec_fails),
            "ip_attempts_15m": float(ip_att_15m),
            "ip_fails_15m": float(st.fails_15m),
            "ip_fail_ratio_15m": float(st.fails_15m / max(ip_att_15m, 1)),
            "ip_unique_users_15m": float(ip_uniq_15m),
            "user_fails_15m": float(ust.fails_15m),
            "user_unique_ips_15m": float(len(ust.ips_15m)),
        }


class ContextFeatureTracker:
    """Bộ theo dõi đặc trưng ngữ cảnh Web (Nhánh B) hoàn toàn nhân quả (không rò rỉ tương lai)."""

    def __init__(self, window_long: float = DEFAULT_LONG_WINDOW_SEC):
        self.window_long = float(window_long)
        self._seen_user_ip: set[tuple[str, str]] = set()
        self._seen_user_ua: set[tuple[str, str]] = set()
        self._seen_user_country: set[tuple[str, str]] = set()
        self._asn_q15: dict[str, deque] = defaultdict(deque)
        self._asn_fails: dict[str, int] = defaultdict(int)
        self._ip_ua_q15: dict[str, deque] = defaultdict(deque)
        self._ip_ua_counts: dict[str, dict[str, int]] = defaultdict(dict)

    def update(self, ts: float, ip: str, user: str, status: int, ua: str, country: str, asn: str) -> dict[str, float]:
        ip = str(ip or "unknown").strip()
        user = str(user or "unknown").strip()
        ua_s = str(ua or "unknown").strip()[:120]
        cty_s = str(country or "unknown").strip()
        asn_s = str(asn or "unknown").strip()
        status = 1 if int(status) == 1 else 0
        is_fail = 1 - status

        seen_ip = int((user, ip) in self._seen_user_ip)
        seen_ua = int((user, ua_s) in self._seen_user_ua)
        seen_cty = int((user, cty_s) in self._seen_user_country)

        # Chỉ cập nhật lịch sử quen thuộc sau khi kiểm tra (và ưu tiên sau khi đăng nhập thành công hoặc đã xuất hiện)
        if status == 1:
            self._seen_user_ip.add((user, ip))
            self._seen_user_ua.add((user, ua_s))
            self._seen_user_country.add((user, cty_s))

        cutoff = ts - self.window_long

        aq = self._asn_q15[asn_s]
        while aq and aq[0][0] < cutoff:
            _, old_s = aq.popleft()
            if old_s == 0:
                self._asn_fails[asn_s] -= 1
        aq.append((ts, status))
        self._asn_fails[asn_s] += is_fail
        asn_fail_ratio = self._asn_fails[asn_s] / max(len(aq), 1)

        uq = self._ip_ua_q15[ip]
        ucnt = self._ip_ua_counts[ip]
        while uq and uq[0][0] < cutoff:
            _, old_ua = uq.popleft()
            c = ucnt.get(old_ua, 1) - 1
            if c <= 0:
                ucnt.pop(old_ua, None)
            else:
                ucnt[old_ua] = c
        uq.append((ts, ua_s))
        ucnt[ua_s] = ucnt.get(ua_s, 0) + 1

        return {
            "ua_is_bot_like": float(is_bot_like_ua(ua_s)),
            "user_seen_ip_before": float(seen_ip),
            "user_seen_ua_before": float(seen_ua),
            "user_seen_country_before": float(seen_cty),
            "asn_fail_ratio_15m": float(asn_fail_ratio),
            "ip_unique_ua_15m": float(len(ucnt)),
        }


def compute_features_from_events(
    events_df: pd.DataFrame,
    source_name: str,
    window_short: float = DEFAULT_SHORT_WINDOW_SEC,
    window_long: float = DEFAULT_LONG_WINDOW_SEC,
    include_context: bool = False,
) -> pd.DataFrame:
    """Chuyển bảng sự kiện đăng nhập Web thô sang bảng đặc trưng V2 theo từng lượt thử (nhân quả)."""
    if events_df.empty:
        return pd.DataFrame()

    df = events_df.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce", utc=False)
    df = df.dropna(subset=["timestamp", "ip_address"]).copy()
    if df.empty:
        return pd.DataFrame()

    df["status"] = to_login_status(df["status"])
    df = df.dropna(subset=["status"]).copy()
    if df.empty:
        return pd.DataFrame()

    df["status"] = df["status"].astype(int)
    df["ip_address"] = df["ip_address"].astype(str).str.strip()
    df["username"] = df["username"].fillna("unknown").astype(str).str.strip()

    # Sắp xếp ổn định theo thời gian để đảm bảo tính nhân quả
    df = df.sort_values("timestamp", kind="mergesort").reset_index(drop=True)

    # Chuyển timestamp sang epoch giây an toàn cho cả pandas 2.x và 3.x
    ts_epoch = (df["timestamp"] - pd.Timestamp("1970-01-01")) / pd.Timedelta("1s")
    ts_vals = ts_epoch.to_numpy(dtype=np.float64)
    ip_vals = df["ip_address"].to_numpy()
    user_vals = df["username"].to_numpy()
    status_vals = df["status"].to_numpy()

    has_ctx = include_context and any(c in df.columns for c in ("user_agent", "country", "asn"))
    ua_vals = df["user_agent"].fillna("unknown").astype(str).to_numpy() if "user_agent" in df.columns else None
    cty_vals = df["country"].fillna("unknown").astype(str).to_numpy() if "country" in df.columns else None
    asn_vals = df["asn"].fillna("unknown").astype(str).to_numpy() if "asn" in df.columns else None

    b_tracker = BehavioralFeatureTracker(window_short=window_short, window_long=window_long)
    c_tracker = ContextFeatureTracker(window_long=window_long) if has_ctx else None

    feat_rows = []
    for i in range(len(df)):
        t = float(ts_vals[i])
        if i > 0 and i % 50_000 == 0:
            b_tracker.prune(t)
        rec = b_tracker.update(t, ip_vals[i], user_vals[i], int(status_vals[i]))
        if c_tracker is not None:
            ctx = c_tracker.update(
                t,
                ip_vals[i],
                user_vals[i],
                int(status_vals[i]),
                ua_vals[i] if ua_vals is not None else "unknown",
                cty_vals[i] if cty_vals is not None else "unknown",
                asn_vals[i] if asn_vals is not None else "unknown",
            )
            rec.update(ctx)
        feat_rows.append(rec)

    feat_df = pd.DataFrame(feat_rows)
    out = pd.DataFrame(
        {
            "timestamp": df["timestamp"],
            "entity_id": df["ip_address"] + " | " + df["username"] + " @ " + df["timestamp"].dt.strftime("%Y-%m-%d %H:%M:%S"),
            "ip_address": df["ip_address"],
            "username": df["username"],
            "group_key": f"{source_name}::" + df["ip_address"],
            "source_file": source_name,
        }
    )
    out = pd.concat([out, feat_df], axis=1)

    if "label" in df.columns:
        out["label"] = to_binary_label(df["label"])

    return out


def rule_v1_predict(df: pd.DataFrame) -> np.ndarray:
    """Luật cứng V1 (cửa sổ 1 phút) dùng làm mốc so sánh với ML V2."""
    return (
        (df["ip_fails_1m"].to_numpy() >= RULE_V1_MIN_FAILS_1M)
        & (df["ip_fail_ratio_1m"].to_numpy() >= RULE_V1_MIN_FAIL_RATIO_1M)
    ).astype(int)


def _parse_web_log_lines(lines_iter) -> pd.DataFrame:
    """Chỉ trích xuất các dòng log xác thực Web/API (bỏ qua log hạ tầng như Spark/Zookeeper/SSH)."""
    rows = []
    for idx, raw in enumerate(lines_iter):
        if idx >= MAX_LINES_PER_LARGE_LOG:
            break
        line = raw.strip()
        if not line or len(line) > 8192:
            continue

        # Nhánh JSON-lines web auth
        if line.startswith("{") and line.endswith("}"):
            try:
                obj = json.loads(line)
                if isinstance(obj, dict):
                    low = {str(k).lower(): v for k, v in obj.items()}
                    ip = next((valid_ip(str(low[k])) for k in ("ip", "ip_address", "client_ip", "remote_addr", "src_ip") if k in low and low[k]), None)
                    if not ip:
                        continue
                    has_web_hint = any(k in low for k in ("login_success", "http_status", "status_code", "endpoint", "path", "url"))
                    if not has_web_hint:
                        continue
                    st = None
                    if "login_success" in low:
                        st = 1 if bool(low["login_success"]) else 0
                    elif "status_code" in low or "http_status" in low:
                        code = int(low.get("status_code") or low.get("http_status") or 0)
                        if code in (401, 403, 429):
                            st = 0
                        elif code in (200, 201, 204, 302):
                            st = 1
                    if st is None:
                        continue
                    ts_val = low.get("timestamp") or low.get("@timestamp") or low.get("time")
                    ts = pd.to_datetime(ts_val, errors="coerce") if ts_val else pd.NaT
                    if pd.isna(ts):
                        ts = datetime(DEFAULT_LOG_YEAR, 1, 1) + pd.Timedelta(seconds=len(rows))
                    user = str(low.get("username") or low.get("user") or "unknown")[:64]
                    ua = str(low.get("user_agent") or low.get("ua") or "unknown")[:120]
                    rows.append((ts, ip, user, st, ua))
                    continue
            except (json.JSONDecodeError, ValueError, TypeError):
                pass

        # Nhánh HTTP Access Log (Nginx/Apache) tập trung vào endpoint đăng nhập
        if not RE_WEB_AUTH_ENDPOINT.search(line):
            continue
        m_code = RE_HTTP_CODE.search(line)
        if not m_code:
            continue
        code = int(m_code.group(1) or m_code.group(2))
        if code in (401, 403, 429):
            st = 0
        elif code in (200, 201, 204, 302):
            st = 1
        else:
            continue

        m_ip = RE_IPV4.search(line)
        ip = valid_ip(m_ip.group(0)) if m_ip else None
        if not ip:
            continue

        ts = None
        m_clf = RE_TS_CLF.search(line)
        if m_clf:
            try:
                ts = datetime.strptime(m_clf.group(1), "%d/%b/%Y:%H:%M:%S")
            except ValueError:
                ts = None
        if ts is None:
            m_iso = RE_TS_DATE_FLEX.search(line)
            if m_iso:
                try:
                    ts = datetime.strptime(
                        f"{m_iso.group(1)}-{m_iso.group(2)}-{m_iso.group(3)} {m_iso.group(4)}",
                        "%Y-%m-%d %H:%M:%S",
                    )
                except ValueError:
                    ts = None
        if ts is None:
            ts = datetime(DEFAULT_LOG_YEAR, 1, 1) + pd.Timedelta(seconds=len(rows))

        rows.append((ts, ip, "web_user", st, "unknown"))

    return pd.DataFrame(rows, columns=["timestamp", "ip_address", "username", "status", "user_agent"])


def load_web_auth_file(
    file_source,
    filename: str,
    include_context: bool = True,
    max_rows: int = MAX_ROWS_PER_LARGE_CSV,
) -> tuple[pd.DataFrame, str, dict]:
    """
    Đọc file dữ liệu Web Auth (.csv / .log / .txt / .json / .jsonl) sang bảng đặc trưng V2.
    Trả về: (DataFrame đặc trưng, chuỗi mô tả, metadata).
    """
    lower_name = filename.lower()
    meta = {"label_tier": "unlabeled", "has_context": False, "source_kind": "unknown"}

    if RE_NON_WEB_INFRA_NAME.search(lower_name):
        return pd.DataFrame(), "Bỏ qua (log hạ tầng không phải Web Login)", meta

    # --- Nhánh 1: Web Access Log / JSONL ---
    if lower_name.endswith((".log", ".txt", ".json", ".jsonl")):
        if isinstance(file_source, Path):
            with open(file_source, "r", encoding="utf-8", errors="ignore") as f:
                events = _parse_web_log_lines(f)
        else:
            raw_bytes = file_source.getvalue() if hasattr(file_source, "getvalue") else file_source.read()
            events = _parse_web_log_lines(raw_bytes.decode("utf-8", errors="ignore").splitlines())

        if len(events) < 5:
            return pd.DataFrame(), "Bỏ qua (không đủ sự kiện Web Auth)", meta

        feat_df = compute_features_from_events(events, source_name=filename, include_context=include_context)
        meta = {
            "label_tier": "unlabeled",
            "has_context": set(FEATURE_COLS_B_EXTRA).issubset(feat_df.columns),
            "source_kind": "web_log",
        }
        return feat_df, f"Web Auth Log ({len(feat_df):,} sự kiện)", meta

    if not lower_name.endswith(".csv"):
        return pd.DataFrame(), "Bỏ qua (định dạng không hỗ trợ)", meta

    if isinstance(file_source, Path):
        if file_source.stat().st_size == 0:
            return pd.DataFrame(), "Bỏ qua (CSV rỗng)", meta
        preview = pd.read_csv(file_source, nrows=5, low_memory=False)
    else:
        file_source.seek(0)
        preview = pd.read_csv(file_source, nrows=5, low_memory=False)
        file_source.seek(0)

    clean_cols = [c.strip() for c in preview.columns]
    col_map = {c.lower(): c for c in clean_cols}

    # Bỏ qua dữ liệu gói tin mạng thuần túy (CICIDS)
    if {"flow duration", "total fwd packets"}.issubset(col_map.keys()):
        return pd.DataFrame(), "Bỏ qua (luồng gói tin CICIDS, không phải Web Login)", meta

    read_kwargs = {"low_memory": False}
    if isinstance(file_source, Path) and file_source.stat().st_size > 35 * 1024 * 1024:
        read_kwargs["nrows"] = max_rows

    df = pd.read_csv(file_source, **read_kwargs)
    df.columns = df.columns.str.strip()
    df = df.loc[:, ~df.columns.duplicated()].copy()

    # 2A. File đã tính sẵn 14 đặc trưng Nhánh A (ví dụ sample_test_v2.csv)
    if set(FEATURE_COLS_A).issubset(df.columns):
        out = df.copy()
        for c in FEATURE_COLS_A:
            out[c] = pd.to_numeric(out[c], errors="coerce")
        has_b = set(FEATURE_COLS_B_EXTRA).issubset(out.columns)
        if has_b:
            for c in FEATURE_COLS_B_EXTRA:
                out[c] = pd.to_numeric(out[c], errors="coerce")
        if "entity_id" not in out.columns:
            out["entity_id"] = [f"{filename}#{i}" for i in range(len(out))]
        if "group_key" not in out.columns:
            out["group_key"] = f"{filename}::row_" + pd.Series(range(len(out))).astype(str)
        if "source_file" not in out.columns:
            out["source_file"] = filename

        label_col = next((col_map[k] for k in ("label", "is_attack", "true_label", "attack_detected") if k in col_map), None)
        if label_col:
            out["label"] = to_binary_label(out[label_col])
            meta["label_tier"] = "ground_truth"
        out = out.dropna(subset=FEATURE_COLS_A).reset_index(drop=True)
        meta["has_context"] = has_b
        meta["source_kind"] = "precomputed_v2"
        return out, f"CSV đặc trưng V2 ({len(out):,} mẫu)", meta

    # 2B. Bộ RBA Dataset (Kaggle Risk-Based Authentication)
    if {"login timestamp", "ip address", "login successful"}.issubset(col_map.keys()):
        events = pd.DataFrame(
            {
                "timestamp": df[col_map["login timestamp"]],
                "ip_address": df[col_map["ip address"]],
                "username": df[col_map["user id"]] if "user id" in col_map else "unknown",
                "status": df[col_map["login successful"]],
            }
        )
        if "user agent string" in col_map:
            events["user_agent"] = df[col_map["user agent string"]]
        if "country" in col_map:
            events["country"] = df[col_map["country"]]
        if "asn" in col_map:
            events["asn"] = df[col_map["asn"]]

        lbl_parts = []
        if "is attack ip" in col_map:
            lbl_parts.append(to_binary_label(df[col_map["is attack ip"]]))
        if "is account takeover" in col_map:
            lbl_parts.append(to_binary_label(df[col_map["is account takeover"]]))
        if lbl_parts:
            events["label"] = np.maximum.reduce([s.to_numpy() for s in lbl_parts])
            meta["label_tier"] = "ground_truth"

        feat_df = compute_features_from_events(events, source_name=filename, include_context=include_context)
        meta["has_context"] = set(FEATURE_COLS_B_EXTRA).issubset(feat_df.columns)
        meta["source_kind"] = "rba_csv"
        return feat_df, f"CSV RBA Web Login ({len(feat_df):,} lượt, ngữ cảnh={'Có' if meta['has_context'] else 'Không'})", meta

    # 2C. CSV sự kiện đăng nhập Web (extra_labeled_logs.csv, live_auth_logs_v2.csv, log tự tạo)
    ts_col = next((col_map[k] for k in ("timestamp", "time", "datetime", "date", "event_time") if k in col_map), None)
    ip_col = next((col_map[k] for k in ("ip_address", "ip", "source_ip", "src_ip", "client_ip", "remote_addr") if k in col_map), None)
    user_col = next((col_map[k] for k in ("username", "user", "account", "user_id", "email") if k in col_map), None)
    status_col = next((col_map[k] for k in ("status", "login_success", "login_successful", "success", "http_status", "status_code") if k in col_map), None)

    if ts_col and ip_col and status_col:
        # Bỏ qua dòng bị chặn bởi banlist ở server live để tránh làm bẩn chuỗi hành vi
        if "decision" in col_map:
            df = df[df[col_map["decision"]] != "BLOCKED_BY_BANLIST"].copy()

        events = pd.DataFrame(
            {
                "timestamp": df[ts_col],
                "ip_address": df[ip_col],
                "username": df[user_col] if user_col else "unknown",
                "status": df[status_col],
            }
        )
        ua_col = next((col_map[k] for k in ("user_agent", "ua", "user agent string") if k in col_map), None)
        cty_col = next((col_map[k] for k in ("country", "geo_country") if k in col_map), None)
        asn_col = next((col_map[k] for k in ("asn", "isp") if k in col_map), None)
        if ua_col:
            events["user_agent"] = df[ua_col]
        if cty_col:
            events["country"] = df[cty_col]
        if asn_col:
            events["asn"] = df[asn_col]

        label_col = next((col_map[k] for k in ("true_label", "is_attack", "label", "is_bruteforce", "attack") if k in col_map), None)
        if label_col:
            events["label"] = to_binary_label(df[label_col])
            meta["label_tier"] = "ground_truth"

        feat_df = compute_features_from_events(events, source_name=filename, include_context=include_context)
        meta["has_context"] = set(FEATURE_COLS_B_EXTRA).issubset(feat_df.columns)
        meta["source_kind"] = "web_events_csv"
        return feat_df, f"CSV sự kiện Web Auth ({len(feat_df):,} lượt)", meta

    return pd.DataFrame(), f"Bỏ qua (không khớp schema Web Auth: {clean_cols[:5]}...)", meta
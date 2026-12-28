import argparse
from collections import deque
import csv
from datetime import datetime
import hmac
import html
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import threading
import time
from urllib.parse import parse_qs

import joblib
import pandas as pd
import sklearn

from features_v2 import (
    BehavioralFeatureTracker,
    DEFAULT_LONG_WINDOW_SEC,
    DEFAULT_SHORT_WINDOW_SEC,
    FEATURE_COLS_A,
    valid_ip,
)

BASE_DIR = Path(__file__).resolve().parent
BUNDLE_V2_PATH = BASE_DIR / "artifacts" / "v2" / "best_login_model_v2.joblib"
LIVE_LOG_V2_PATH = BASE_DIR / "live_auth_logs_v2.csv"

HOST = "127.0.0.1"
PORT = 5000
BAN_SECONDS = 60.0
DEMO_CAPTCHA_TOKEN = "HUMAN_OK"

VALID_USERS = {
    "admin": "Admin@123",
    "user1": "123456",
    **{f"nv_{i:02d}": f"pass{i}" for i in range(1, 13)},
}

# Trạng thái toàn cục được bảo vệ bởi khóa luồng
STATE_LOCK = threading.Lock()
BANNED_IPS: dict[str, dict] = {}
STEP_UP_STRIKES: dict[str, int] = {}
RECENT_LOGS: deque = deque(maxlen=100)
STATS = {"total": 0, "allow": 0, "step_up": 0, "block": 0}
REQUEST_COUNTER = 0

SERVER_CTX = {
    "model": None,
    "model_name": "Unknown",
    "model_version": "2.0",
    "branch": "A_behavioral",
    "features": list(FEATURE_COLS_A),
    "step_up_threshold": 0.45,
    "block_threshold": 0.80,
    "window_short_sec": DEFAULT_SHORT_WINDOW_SEC,
    "window_long_sec": DEFAULT_LONG_WINDOW_SEC,
    "tracker": BehavioralFeatureTracker(),
    "trust_proxy_loopback": True,
    "allow_sim_clock_loopback": True,
}


def load_v2_bundle(bundle_path: Path) -> dict:
    if not bundle_path.exists():
        raise FileNotFoundError(
            f"Không tìm thấy bundle V2 tại {bundle_path}. Hãy chạy 'python train_v2.py' trước."
        )
    bundle = joblib.load(bundle_path)
    if not isinstance(bundle, dict) or "model" not in bundle:
        raise ValueError("File bundle V2 không đúng cấu trúc dict chứa key 'model'.")

    saved_vers = bundle.get("lib_versions", {})
    if saved_vers.get("scikit-learn") and saved_vers["scikit-learn"] != sklearn.__version__:
        print(
            f"[CẢNH BÁO PHIÊN BẢN] Model train trên scikit-learn {saved_vers['scikit-learn']}, "
            f"máy hiện tại là {sklearn.__version__}."
        )
    return bundle


def verify_password(username: str, password: str) -> bool:
    expected = VALID_USERS.get(username)
    if expected is None:
        return False
    return hmac.compare_digest(expected.encode("utf-8"), password.encode("utf-8"))


def append_live_log_v2(
    ts_str: str, ip: str, username: str, status: int, user_agent: str, prob: float, decision: str
) -> None:
    need_header = not LIVE_LOG_V2_PATH.exists() or LIVE_LOG_V2_PATH.stat().st_size == 0
    with open(LIVE_LOG_V2_PATH, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if need_header:
            writer.writerow(
                ["timestamp", "ip_address", "username", "status", "user_agent", "ml_prob", "decision", "model_version"]
            )
        writer.writerow(
            [ts_str, ip, username, status, user_agent[:120], round(prob, 4), decision, SERVER_CTX["model_version"]]
        )


def check_guardrail_block(feat: dict[str, float], is_valid: int, next_strikes: int) -> tuple[bool, str]:
    """
    Tầng Guardrail kế thừa độ nhạy chặn chắc chắn của V1 + đa cửa sổ V2.
    Chỉ kích hoạt khi đăng nhập SAI (is_valid == 0) để không bao giờ chặn nhầm user gõ đúng hoặc NAT văn phòng.
    """
    if is_valid == 1:
        return False, ""

    # 1. Kế thừa V1: Brute-Force nhanh hoặc Password Spraying trong 1 phút
    if feat["ip_fails_1m"] >= 6 and feat["ip_fail_ratio_1m"] >= 0.80:
        return True, f"Guardrail V1 ({int(feat['ip_fails_1m'])} sai/1m, {feat['ip_fail_ratio_1m']*100:.0f}%)"

    # 2. Đa cửa sổ V2: Low-and-Slow / sai liên tiếp vượt cửa sổ 1 phút
    if feat["ip_consecutive_fails"] >= 6 and feat["ip_fail_ratio_15m"] >= 0.80:
        return True, f"Guardrail 15m ({int(feat['ip_consecutive_fails'])} lần sai liên tiếp)"
    if feat["ip_fails_15m"] >= 10 and feat["ip_fail_ratio_15m"] >= 0.80:
        return True, f"Guardrail 15m ({int(feat['ip_fails_15m'])} sai/15m)"

    # 3. Leo thang khi IP cố tình bỏ qua Step-Up CAPTCHA liên tiếp
    if next_strikes >= 3:
        return True, f"Leo thang (Bỏ qua CAPTCHA {next_strikes} lần)"

    # 4. Tấn công phân tán (Distributed Proxy) vào cùng 1 tài khoản
    if feat["user_fails_15m"] >= 8 and feat["user_unique_ips_15m"] >= 4 and feat["ip_consecutive_fails"] >= 2:
        return True, f"Distributed ({int(feat['user_unique_ips_15m'])} IP đánh cùng tài khoản)"

    return False, ""


def get_live_state_snapshot() -> dict:
    with STATE_LOCK:
        now_real = time.time()
        active_bans = []
        expired_keys = []
        for ip, info in BANNED_IPS.items():
            rem = info["ui_until"] - now_real
            if rem > 0:
                active_bans.append(
                    {
                        "ip": ip,
                        "remain_sec": max(1, int(round(rem))),
                        "prob_pct": info.get("prob_pct", 100.0),
                        "reason": info.get("reason", "ML Block"),
                        "blocked_hits": int(info.get("blocked_hits", 0)),
                    }
                )
            elif now_real >= info["enforce_until"]:
                expired_keys.append(ip)

        for ip in expired_keys:
            BANNED_IPS.pop(ip, None)

        active_bans.sort(key=lambda x: x["remain_sec"], reverse=True)
        return {
            "server_time": datetime.now().strftime("%H:%M:%S"),
            "stats": dict(STATS),
            "active_bans": active_bans,
            "recent_logs": list(RECENT_LOGS),
        }


def evaluate_login_attempt(
    ip: str,
    username: str,
    password: str,
    user_agent: str,
    captcha_token: str = "",
    sim_timestamp: float | None = None,
) -> tuple[int, dict, dict]:
    global REQUEST_COUNTER
    has_sim_clock = sim_timestamp is not None
    now_real = time.time()
    now = float(sim_timestamp) if has_sim_clock else now_real
    ts_str = datetime.fromtimestamp(now).strftime("%Y-%m-%d %H:%M:%S")
    extra_headers: dict[str, str] = {}

    with STATE_LOCK:
        REQUEST_COUNTER += 1
        if REQUEST_COUNTER % 500 == 0:
            SERVER_CTX["tracker"].prune(now)

        # === TẦNG 1: CỔNG GÁC BANLIST (THỰC THI CHẶN NGAY LẬP TỨC TRƯỚC KHI CHECK MẬT KHẨU) ===
        ban_info = BANNED_IPS.get(ip)
        if ban_info:
            if has_sim_clock:
                is_banned = now < ban_info["enforce_until"]
                remain = max(1, int(round(ban_info["enforce_until"] - now)))
            else:
                is_banned = now_real < ban_info["ui_until"]
                remain = max(1, int(round(ban_info["ui_until"] - now_real)))

            if is_banned:
                ban_info["blocked_hits"] = int(ban_info.get("blocked_hits", 0)) + 1
                extra_headers["Retry-After"] = str(remain)
                append_live_log_v2(ts_str, ip, username, 0, user_agent, 1.0, "BLOCKED_BY_BANLIST")
                STATS["total"] += 1
                STATS["block"] += 1
                entry = {
                    "time": ts_str,
                    "ip": ip,
                    "username": username,
                    "http_code": 429,
                    "prob_pct": 100.0,
                    "decision": "BLOCKED_BY_BANLIST",
                    "reason": f"Đang bị khóa ({ban_info.get('reason', 'Banlist')}) — còn {remain}s",
                    "retry_after": remain,
                    "message": f"IP {ip} đang nằm trong danh sách khóa tạm (còn {remain}s).",
                }
                RECENT_LOGS.appendleft(entry)
                return 429, entry, extra_headers
            else:
                # Hết hạn khóa -> dọn khỏi banlist và xóa strike cũ
                BANNED_IPS.pop(ip, None)
                STEP_UP_STRIKES.pop(ip, None)

        # === TẦNG 2: ĐÁNH GIÁ MÔ HÌNH ML V2 (14 ĐẶC TRƯNG ĐA CỬA SỔ) ===
        is_valid = int(verify_password(username, password))
        feat_dict = SERVER_CTX["tracker"].update(now, ip, username, is_valid)
        feat_cols = SERVER_CTX["features"]
        X_row = pd.DataFrame([[feat_dict[c] for c in feat_cols]], columns=feat_cols)
        prob = float(SERVER_CTX["model"].predict_proba(X_row)[0, 1])

        step_th = SERVER_CTX["step_up_threshold"]
        block_th = SERVER_CTX["block_threshold"]

        # Dự tính số lần cố tình bỏ qua CAPTCHA nếu request này rơi vào Step-Up
        captcha_ok = captcha_token.strip() == DEMO_CAPTCHA_TOKEN
        distributed_warn = (
            is_valid == 0 and feat_dict["user_fails_15m"] >= 8 and feat_dict["user_unique_ips_15m"] >= 4
        )
        in_step_zone = (prob >= step_th) or distributed_warn
        next_strikes = (STEP_UP_STRIKES.get(ip, 0) + 1) if (in_step_zone and not captcha_ok and is_valid == 0) else 0

        # === TẦNG 3: KẾT HỢP QUYẾT ĐỊNH (ML V2 + GUARDRAIL KẾ THỪA V1 + LEO THANG) ===
        guard_triggered, guard_reason = check_guardrail_block(feat_dict, is_valid, next_strikes)
        ml_block = prob >= block_th

        if ml_block or guard_triggered:
            block_reason = f"ML V2 ({prob * 100:.1f}% >= {block_th * 100:.0f}%)" if ml_block else guard_reason
            # Nếu là Low-and-Slow dùng sim-clock thì giữ khóa 180s trên sim-clock để chặn luôn các nhịp 65s sau
            enforce_duration = max(BAN_SECONDS, 180.0) if has_sim_clock else BAN_SECONDS
            BANNED_IPS[ip] = {
                "enforce_until": now + enforce_duration,
                "ui_until": now_real + BAN_SECONDS,
                "prob_pct": round(prob * 100, 1),
                "reason": block_reason,
                "blocked_hits": 0,
            }
            STEP_UP_STRIKES.pop(ip, None)
            extra_headers["Retry-After"] = str(int(BAN_SECONDS))
            decision = "BLOCK_NEW_BAN"
            http_code = 429
            STATS["block"] += 1
            reason_text = block_reason
            msg = f"CHẶN BRUTE-FORCE [{block_reason}] -> Khóa IP {ip} trong {int(BAN_SECONDS)}s!"

        elif in_step_zone:
            if captcha_ok:
                STEP_UP_STRIKES.pop(ip, None)
                if is_valid == 1:
                    SERVER_CTX["tracker"].reset_ip_streak(ip)
                    decision = "ALLOW_CHALLENGE_PASSED"
                    http_code = 200
                    STATS["allow"] += 1
                    reason_text = "Đã giải CAPTCHA & đúng mật khẩu"
                    msg = f"Xác minh CAPTCHA hợp lệ & đăng nhập thành công (ML={prob * 100:.1f}%)."
                else:
                    decision = "ALLOW_FAIL_AFTER_CHALLENGE"
                    http_code = 401
                    STATS["allow"] += 1
                    reason_text = "Đúng CAPTCHA nhưng sai mật khẩu"
                    msg = f"CAPTCHA hợp lệ nhưng sai mật khẩu (ML={prob * 100:.1f}%)."
            else:
                if is_valid == 0:
                    STEP_UP_STRIKES[ip] = next_strikes
                decision = "STEP_UP_CHALLENGE"
                http_code = 403
                STATS["step_up"] += 1
                reason_text = (
                    f"Cảnh báo Distributed ({int(feat_dict['user_unique_ips_15m'])} IP)"
                    if (distributed_warn and prob < step_th)
                    else f"Vùng nghi ngờ ML ({prob * 100:.1f}%, lần {STEP_UP_STRIKES.get(ip, 1)}/3)"
                )
                msg = (
                    f"NGHI NGỜ [{reason_text}] -> Yêu cầu xác minh CAPTCHA "
                    f"(nhập mã demo: {DEMO_CAPTCHA_TOKEN})."
                )

        elif is_valid == 1:
            STEP_UP_STRIKES.pop(ip, None)
            decision = "ALLOW_OK"
            http_code = 200
            STATS["allow"] += 1
            reason_text = "Hợp lệ"
            msg = f"Đăng nhập thành công (ML={prob * 100:.1f}%)."

        else:
            decision = "ALLOW_FAIL"
            http_code = 401
            STATS["allow"] += 1
            reason_text = f"Sai mật khẩu ({int(feat_dict['ip_fails_1m'])}/6 lần/1m)"
            msg = f"Sai tài khoản hoặc mật khẩu (ML={prob * 100:.1f}%)."

        STATS["total"] += 1
        append_live_log_v2(ts_str, ip, username, is_valid, user_agent, prob, decision)
        entry = {
            "time": ts_str,
            "ip": ip,
            "username": username,
            "http_code": http_code,
            "prob_pct": round(prob * 100, 2),
            "decision": decision,
            "reason": reason_text,
            "challenge_required": decision == "STEP_UP_CHALLENGE",
            "retry_after": int(BAN_SECONDS) if http_code == 429 else 0,
            "message": msg,
            "features": {k: round(v, 3) for k, v in feat_dict.items()},
        }
        RECENT_LOGS.appendleft(entry)
        return http_code, entry, extra_headers


DASHBOARD_TEMPLATE = """<!DOCTYPE html>
<html lang="vi">
<head>
<meta charset="utf-8">
<title>Web Login Protected by ML V2 (Live)</title>
<style>
  body { font-family: Segoe UI, Arial, sans-serif; max-width: 1060px; margin: 24px auto; padding: 0 16px; background: #f8fafc; color: #0f172a; }
  .card { background: #fff; padding: 18px 20px; border-radius: 10px; box-shadow: 0 2px 8px rgba(0,0,0,0.06); margin-bottom: 16px; }
  .grid { display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; margin-bottom: 16px; }
  .metric { background: #fff; padding: 14px 16px; border-radius: 10px; box-shadow: 0 2px 6px rgba(0,0,0,0.05); border-left: 4px solid #2563eb; }
  .metric.warn { border-left-color: #d97706; }
  .metric.danger { border-left-color: #dc2626; }
  .metric.ok { border-left-color: #16a34a; }
  .metric-label { font-size: 12px; color: #64748b; text-transform: uppercase; letter-spacing: 0.4px; }
  .metric-val { font-size: 26px; font-weight: 700; margin-top: 4px; }
  input { padding: 8px 10px; margin-right: 8px; border: 1px solid #cbd5e1; border-radius: 6px; }
  button { padding: 8px 16px; border: none; border-radius: 6px; cursor: pointer; font-weight: 600; }
  .btn-primary { background: #2563eb; color: #fff; }
  .btn-danger { background: #dc2626; color: #fff; }
  .btn-reset { background: #475569; color: #fff; }
  .btn-toggle { background: #e2e8f0; color: #0f172a; font-size: 13px; padding: 6px 12px; }
  .btn-unban { background: #fff; color: #991b1b; border: 1px solid #fca5a5; padding: 4px 10px; font-size: 12.5px; margin-left: 10px; }
  .btn-unban:hover { background: #fee2e2; }
  table { width: 100%; border-collapse: collapse; font-size: 13.5px; }
  th, td { border-bottom: 1px solid #e2e8f0; padding: 8px; text-align: left; }
  .banner { padding: 12px; border-radius: 8px; margin-bottom: 16px; font-weight: 600; }
  .live-bar { display: flex; justify-content: space-between; align-items: center; margin-bottom: 14px; font-size: 13.5px; color: #334155; }
  .badge { display: inline-block; padding: 3px 8px; border-radius: 999px; font-size: 12px; font-weight: 600; }
  .ban-item { padding: 10px 12px; background: #fef2f2; border: 1px solid #fecaca; border-radius: 8px; margin-bottom: 8px; color: #991b1b; display: flex; justify-content: space-between; align-items: center; gap: 10px; flex-wrap: wrap; }
  .ban-meta { font-size: 12.5px; color: #7f1d1d; margin-top: 2px; }
  .ban-toolbar { display: flex; align-items: center; gap: 8px; margin-bottom: 12px; flex-wrap: wrap; }
</style>
</head>
<body>
  <h2>🛡️ Cổng Đăng Nhập Web ML V2 (Live Realtime — Hybrid ML + Guardrail V1)</h2>
  <div class="live-bar">
    <div>
      Model: <b>__MODEL_NAME__</b> (v__MODEL_VERSION__)
      | Step-Up CAPTCHA: <b>__STEP_TH__%</b>
      | Chặn 429: <b>__BLOCK_TH__%</b>
      | Guardrail: <b>&ge;6 sai/1m hoặc 3 lần lờ CAPTCHA</b>
    </div>

  </div>

  __BANNER_HTML__

  <div class="grid">
    <div class="metric">
      <div class="metric-label">Tổng lượt đăng nhập</div>
      <div class="metric-val" id="stat-total">0</div>
    </div>
    <div class="metric ok">
      <div class="metric-label">Cho qua (200 / 401)</div>
      <div class="metric-val" id="stat-allow">0</div>
    </div>
    <div class="metric warn">
      <div class="metric-label">Step-Up CAPTCHA (403)</div>
      <div class="metric-val" id="stat-step">0</div>
    </div>
    <div class="metric danger">
      <div class="metric-label">Bị chặn tạm (429)</div>
      <div class="metric-val" id="stat-block">0</div>
    </div>
    <div>
      <span id="conn-status" class="badge" style="background:#dcfce7;color:#166534;">🟢 Đang kết nối</span>
    </div>
  </div>

  <div class="card">
    <h3>Thử đăng nhập thủ công (TK mẫu: <code>admin / Admin@123</code>)</h3>
    <form method="POST" action="/login">
      <input name="username" placeholder="Username" value="admin" required>
      <input name="password" type="password" placeholder="Password" required>
      __CAPTCHA_INPUT__
      <button class="btn-primary" type="submit">Đăng nhập</button>
    </form>
    <form method="POST" action="/reset" style="margin-top:12px;">
      <button class="btn-reset" type="submit">🔄 Reset lịch sử 1m/15m & Gỡ khóa toàn bộ IP</button>
    </form>
  </div>

  <div class="card">
    <h3>🚫 Danh sách IP đang bị khóa tạm (<span id="ban-count">0</span>)</h3>
    <div class="ban-toolbar">
      <input id="manual-ban-ip" placeholder="Nhập IP cần khóa (VD: 203.0.113.66)" style="width:240px;">
      <input id="manual-ban-sec" type="number" value="60" min="10" max="3600" style="width:85px;" title="Số giây khóa">
      <button type="button" class="btn-danger" onclick="manualBanIp()">🚫 Khóa thủ công</button>
      <span id="ban-action-msg" style="font-size:13px;color:#475569;"></span>
    </div>
    <div id="ban-list">Không có IP nào đang bị khóa.</div>
  </div>

  <div class="card">
    <h3>📜 Lượt đăng nhập gần nhất (Tự cập nhật Realtime, tối đa 100 dòng)</h3>
    <table>
      <thead>
        <tr><th>Thời gian</th><th>IP</th><th>User</th><th>HTTP</th><th>ML</th><th>Quyết định</th><th>Lý do / Tầng xử lý</th></tr>
      </thead>
      <tbody id="log-tbody">
        <tr><td colspan="7">Đang tải dữ liệu...</td></tr>
      </tbody>
    </table>
  </div>

<script>
  function esc(str) {
    return String(str ?? "")
      .replaceAll("&", "&amp;")
      .replaceAll("<", "&lt;")
      .replaceAll(">", "&gt;")
      .replaceAll('"', "&quot;");
  }

  function codeColor(code) {
    if (code === 429) return "#dc2626";
    if (code === 403) return "#d97706";
    if (code === 200) return "#16a34a";
    return "#475569";
  }

  function setConnStatus(connected) {
    const el = document.getElementById("conn-status");
    if (connected) {
      el.textContent = "🟢 Đang kết nối";
      el.style.background = "#dcfce7";
      el.style.color = "#166534";
    } else {
      el.textContent = "🔴 Mất kết nối";
      el.style.background = "#fee2e2";
      el.style.color = "#991b1b";
    }
  }

  async function manualBanIp() {
    const ipEl = document.getElementById("manual-ban-ip");
    const secEl = document.getElementById("manual-ban-sec");
    const msgEl = document.getElementById("ban-action-msg");
    const ip = ipEl.value.trim();
    const seconds = Number(secEl.value) || 60;
    if (!ip) {
      msgEl.textContent = "Vui lòng nhập địa chỉ IP.";
      return;
    }
    try {
      const resp = await fetch("/api/ban", {
        method: "POST",
        headers: { "Content-Type": "application/json", "Accept": "application/json" },
        body: JSON.stringify({ ip, seconds, reason: "Khóa thủ công từ Dashboard" })
      });
      const data = await resp.json();
      msgEl.textContent = data.message || (resp.ok ? "Đã khóa IP." : "Lỗi khóa IP.");
      if (resp.ok) {
        ipEl.value = "";
        refreshState();
      }
    } catch (e) {
      msgEl.textContent = "Không gửi được yêu cầu khóa IP.";
    }
  }

  async function unbanIp(ip) {
    const msgEl = document.getElementById("ban-action-msg");
    try {
      const resp = await fetch("/api/unban", {
        method: "POST",
        headers: { "Content-Type": "application/json", "Accept": "application/json" },
        body: JSON.stringify({ ip })
      });
      const data = await resp.json();
      msgEl.textContent = data.message || "Đã gỡ khóa IP.";
      refreshState();
    } catch (e) {
      msgEl.textContent = "Không gửi được yêu cầu gỡ khóa.";
    }
  }

  async function refreshState() {
    try {
      const resp = await fetch("/api/state?t=" + Date.now(), { cache: "no-store" });
      if (!resp.ok) throw new Error("HTTP " + resp.status);
      const data = await resp.json();

      setConnStatus(true);
      document.getElementById("stat-total").textContent = data.stats.total;
      document.getElementById("stat-allow").textContent = data.stats.allow;
      document.getElementById("stat-step").textContent = data.stats.step_up;
      document.getElementById("stat-block").textContent = data.stats.block;

      const bans = data.active_bans || [];
      document.getElementById("ban-count").textContent = bans.length;
      const banEl = document.getElementById("ban-list");
      if (bans.length === 0) {
        banEl.innerHTML = "<div style='color:#64748b;'>Không có IP nào đang bị khóa.</div>";
      } else {
        banEl.innerHTML = bans.map(b =>
          `<div class="ban-item">
             <div>
               <div><code><b>${esc(b.ip)}</b></code> — <b>${esc(b.reason)}</b></div>
               <div class="ban-meta">ML lúc chặn: ${esc(b.prob_pct)}% | Đã chặn tiếp: <b>${esc(b.blocked_hits)}</b> lượt</div>
             </div>
             <div>
               <span><b>Còn ${esc(b.remain_sec)}s</b></span>
               <button type="button" class="btn-unban" data-ip="${esc(b.ip)}" onclick="unbanIp(this.dataset.ip)">🔓 Gỡ khóa</button>
             </div>
           </div>`
        ).join("");
      }

      const logs = data.recent_logs || [];
      const tbody = document.getElementById("log-tbody");
      if (logs.length === 0) {
        tbody.innerHTML = '<tr><td colspan="7">Chưa có lượt đăng nhập nào.</td></tr>';
      } else {
        tbody.innerHTML = logs.map(item =>
          `<tr>
             <td>${esc(item.time)}</td>
             <td><code>${esc(item.ip)}</code></td>
             <td>${esc(item.username)}</td>
             <td style="color:${codeColor(item.http_code)};font-weight:bold;">${esc(item.http_code)}</td>
             <td>${esc(item.prob_pct)}%</td>
             <td>${esc(item.decision)}</td>
             <td style="color:#475569;">${esc(item.reason || "")}</td>
           </tr>`
        ).join("");
      }
    } catch (err) {
      setConnStatus(false);
    }
  }

  refreshState();
  setInterval(refreshState, 1000);
</script>
</body>
</html>
"""


def render_dashboard_html(banner_html: str = "", show_captcha: bool = False) -> str:
    captcha_input = (
        f"<input name='captcha_token' placeholder='Mã CAPTCHA ({DEMO_CAPTCHA_TOKEN})' value=''>"
        if show_captcha
        else ""
    )
    return (
        DASHBOARD_TEMPLATE.replace("__MODEL_NAME__", html.escape(SERVER_CTX["model_name"]))
        .replace("__MODEL_VERSION__", html.escape(SERVER_CTX["model_version"]))
        .replace("__STEP_TH__", str(int(SERVER_CTX["step_up_threshold"] * 100)))
        .replace("__BLOCK_TH__", str(int(SERVER_CTX["block_threshold"] * 100)))
        .replace("__BANNER_HTML__", banner_html)
        .replace("__CAPTCHA_INPUT__", captcha_input)
    )


class LoginServerV2Handler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        pass

    def _is_loopback(self) -> bool:
        return self.client_address[0] in ("127.0.0.1", "::1")

    def _get_client_ip(self) -> str:
        if SERVER_CTX["trust_proxy_loopback"] and self._is_loopback():
            forwarded = self.headers.get("X-Forwarded-For", "").strip()
            if forwarded:
                return forwarded.split(",")[0].strip()
        return self.client_address[0]

    def _get_sim_timestamp(self) -> float | None:
        if SERVER_CTX["allow_sim_clock_loopback"] and self._is_loopback():
            raw_ts = self.headers.get("X-Sim-Timestamp", "").strip()
            if raw_ts:
                try:
                    return float(raw_ts)
                except ValueError:
                    return None
        return None

    def _send_json(self, code: int, payload: dict, extra_headers: dict | None = None) -> None:
        raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(raw)))
        for k, v in (extra_headers or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(raw)

    def _send_html(self, code: int, html_text: str, extra_headers: dict | None = None) -> None:
        raw = html_text.encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(raw)))
        for k, v in (extra_headers or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):
        route = self.path.split("?", 1)[0]
        if route == "/favicon.ico":
            self.send_response(204)
            self.end_headers()
            return
        if route == "/api/state":
            self._send_json(200, get_live_state_snapshot())
            return
        if route == "/health":
            self._send_json(
                200,
                {
                    "status": "ok",
                    "model": SERVER_CTX["model_name"],
                    "model_version": SERVER_CTX["model_version"],
                    "branch": SERVER_CTX["branch"],
                    "step_up_threshold": SERVER_CTX["step_up_threshold"],
                    "block_threshold": SERVER_CTX["block_threshold"],
                    "window_short_sec": SERVER_CTX["window_short_sec"],
                    "window_long_sec": SERVER_CTX["window_long_sec"],
                },
            )
            return
        self._send_html(200, render_dashboard_html())

    def do_POST(self):
        route = self.path.split("?", 1)[0]
        content_len = int(self.headers.get("Content-Length", "0") or 0)
        body = self.rfile.read(content_len).decode("utf-8", errors="ignore") if content_len > 0 else ""
        ctype = self.headers.get("Content-Type", "").lower()
        wants_json = "application/json" in ctype or "application/json" in self.headers.get("Accept", "").lower()

        if route == "/api/ban":
            try:
                data = json.loads(body or "{}")
            except json.JSONDecodeError:
                data = {}
            ip_clean = valid_ip(str(data.get("ip", "")))
            if not ip_clean:
                self._send_json(400, {"error": "invalid_ip", "message": "Địa chỉ IP không hợp lệ."})
                return
            sec = max(10.0, min(86400.0, float(data.get("seconds", BAN_SECONDS))))
            reason = str(data.get("reason", "Khóa thủ công"))[:80]
            now_real = time.time()
            with STATE_LOCK:
                BANNED_IPS[ip_clean] = {
                    "enforce_until": now_real + sec,
                    "ui_until": now_real + sec,
                    "prob_pct": 100.0,
                    "reason": reason,
                    "blocked_hits": 0,
                }
            print(f"[MANUAL BAN] Đã khóa IP {ip_clean} trong {int(sec)}s ({reason}).")
            self._send_json(200, {"status": "banned", "ip": ip_clean, "message": f"Đã khóa {ip_clean} trong {int(sec)}s."})
            return

        if route == "/api/unban":
            try:
                data = json.loads(body or "{}")
            except json.JSONDecodeError:
                data = {}
            ip_target = str(data.get("ip", "")).strip()
            with STATE_LOCK:
                removed = BANNED_IPS.pop(ip_target, None)
                STEP_UP_STRIKES.pop(ip_target, None)
                SERVER_CTX["tracker"].reset_ip_streak(ip_target)
            print(f"[UNBAN] Đã gỡ khóa IP {ip_target}.")
            msg = f"Đã gỡ khóa IP {ip_target}." if removed else f"IP {ip_target} không còn trong danh sách khóa."
            self._send_json(200, {"status": "unbanned", "ip": ip_target, "message": msg})
            return

        if route == "/reset":
            with STATE_LOCK:
                SERVER_CTX["tracker"].clear()
                BANNED_IPS.clear()
                STEP_UP_STRIKES.clear()
                RECENT_LOGS.clear()
                for k in STATS:
                    STATS[k] = 0
            print("[RESET] Đã xóa trạng thái đa cửa sổ (IP + User) và gỡ khóa toàn bộ IP.")
            if wants_json:
                self._send_json(200, {"status": "reset_ok"})
            else:
                self._send_html(
                    200,
                    render_dashboard_html(
                        "<div class='banner' style='background:#dcfce7;color:#166534;'>Đã reset toàn bộ lịch sử V2 và gỡ khóa IP.</div>"
                    ),
                )
            return

        if route != "/login":
            self._send_json(404, {"error": "Not found"})
            return

        if "application/json" in ctype:
            try:
                data = json.loads(body or "{}")
            except json.JSONDecodeError:
                data = {}
            username = str(data.get("username", "unknown"))
            password = str(data.get("password", ""))
            captcha_token = str(data.get("captcha_token", ""))
        else:
            parsed = parse_qs(body)
            username = parsed.get("username", ["unknown"])[0]
            password = parsed.get("password", [""])[0]
            captcha_token = parsed.get("captcha_token", [""])[0]

        client_ip = self._get_client_ip()
        user_agent = self.headers.get("User-Agent", "unknown")
        sim_ts = self._get_sim_timestamp()

        http_code, result, extra_headers = evaluate_login_attempt(
            client_ip, username, password, user_agent, captcha_token=captcha_token, sim_timestamp=sim_ts
        )
        print(
            f"[{result['time']}] IP={client_ip:15s} | User={username:10s} | "
            f"HTTP {http_code} | ML={result['prob_pct']:6.2f}% | {result['decision']} ({result.get('reason', '')})"
        )

        if wants_json:
            self._send_json(http_code, result, extra_headers=extra_headers)
        else:
            if http_code == 429:
                bg = "#fee2e2;color:#991b1b"
            elif http_code == 403:
                bg = "#fef3c7;color:#92400e"
            elif http_code == 200:
                bg = "#dcfce7;color:#166534"
            else:
                bg = "#e2e8f0;color:#1e293b"
            banner = f"<div class='banner' style='background:{bg};'>{html.escape(result['message'])}</div>"
            self._send_html(
                http_code,
                render_dashboard_html(banner, show_captcha=(http_code == 403)),
                extra_headers=extra_headers,
            )


class ReusableThreadingHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True


def main() -> None:
    parser = argparse.ArgumentParser(description="Local Web Login Server V2 (Live Realtime + Hybrid ML & Guardrail)")
    parser.add_argument("--host", default=HOST)
    parser.add_argument("--port", type=int, default=PORT)
    parser.add_argument("--strict-ip", action="store_true", help="Không tin header X-Forwarded-For kể cả từ loopback.")
    parser.add_argument("--no-sim-clock", action="store_true", help="Tắt header X-Sim-Timestamp dùng cho kiểm thử nhanh Low-and-Slow.")
    args = parser.parse_args()

    bundle = load_v2_bundle(BUNDLE_V2_PATH)
    SERVER_CTX["model"] = bundle["model"]
    SERVER_CTX["model_name"] = str(bundle.get("model_name", "V2 Best Model"))
    SERVER_CTX["model_version"] = str(bundle.get("model_version", "2.0"))
    SERVER_CTX["branch"] = str(bundle.get("branch", "A_behavioral"))
    SERVER_CTX["features"] = list(bundle.get("features", FEATURE_COLS_A))
    SERVER_CTX["step_up_threshold"] = float(bundle.get("step_up_threshold", 0.45))
    SERVER_CTX["block_threshold"] = float(bundle.get("block_threshold", 0.80))
    SERVER_CTX["window_short_sec"] = float(bundle.get("window_short_sec", DEFAULT_SHORT_WINDOW_SEC))
    SERVER_CTX["window_long_sec"] = float(bundle.get("window_long_sec", DEFAULT_LONG_WINDOW_SEC))
    SERVER_CTX["tracker"] = BehavioralFeatureTracker(
        window_short=SERVER_CTX["window_short_sec"],
        window_long=SERVER_CTX["window_long_sec"],
    )
    SERVER_CTX["trust_proxy_loopback"] = not args.strict_ip
    SERVER_CTX["allow_sim_clock_loopback"] = not args.no_sim_clock

    try:
        server = ReusableThreadingHTTPServer((args.host, args.port), LoginServerV2Handler)
    except OSError as exc:
        print(f"[LỖI CỔNG {args.port}] Không thể mở server: {exc}")
        return

    print("=" * 76)
    print(f"🚀 Local Login Server V2 chạy tại : http://{args.host}:{args.port}")
    print(f"🧠 Model đang nạp                 : {SERVER_CTX['model_name']} (v{SERVER_CTX['model_version']}, {SERVER_CTX['branch']})")
    print(f"🛡️ Phản ứng 3 mức + Guardrail V1  : Step-Up >= {SERVER_CTX['step_up_threshold']*100:.0f}% | Block 429 >= {SERVER_CTX['block_threshold']*100:.0f}% | Hard >=6 sai/1m")
    print(f"⏱️ Cửa sổ hành vi                 : {int(SERVER_CTX['window_short_sec'])}s & {int(SERVER_CTX['window_long_sec'])}s (IP + Username)")
    print("=" * 76)

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nĐã dừng Local Login Server V2.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
import argparse
import json
import os
import time
import urllib.error
import urllib.request

DEFAULT_URL = os.environ.get("ML_LOGIN_URL", "http://127.0.0.1:5000")
BROWSER_UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) Chrome/131.0.0.0 Safari/537.36"
SCRIPT_UA = "python-requests/2.32.0"


def check_server(base_url: str) -> bool:
    try:
        with urllib.request.urlopen(f"{base_url}/health", timeout=3) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            print(
                f"✅ Kết nối Server V2 ({base_url}) | Model: {data.get('model')} (v{data.get('model_version')}) | "
                f"Step-Up: {int(data.get('step_up_threshold', 0.45)*100)}% | "
                f"Block: {int(data.get('block_threshold', 0.80)*100)}%"
            )
            return True
    except Exception as exc:
        print(f"❌ Không kết nối được tới {base_url}: {exc}")
        print(r"👉 Mở Terminal khác và chạy: .\.venv\Scripts\python.exe local_login_server_v2.py")
        return False


def send_login(
    base_url: str,
    ip: str,
    username: str,
    password: str,
    user_agent: str = BROWSER_UA,
    captcha_token: str = "",
    sim_timestamp: float | None = None,
) -> tuple[int, dict, dict]:
    payload = json.dumps(
        {"username": username, "password": password, "captcha_token": captcha_token}
    ).encode("utf-8")
    headers = {
        "Content-Type": "application/json",
        "Accept": "application/json",
        "X-Forwarded-For": ip,
        "User-Agent": user_agent,
    }
    if sim_timestamp is not None:
        headers["X-Sim-Timestamp"] = str(sim_timestamp)

    req = urllib.request.Request(f"{base_url}/login", data=payload, method="POST", headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8")), dict(resp.headers.items())
    except urllib.error.HTTPError as err:
        raw = err.read().decode("utf-8", errors="ignore")
        try:
            body = json.loads(raw)
        except json.JSONDecodeError:
            body = {"message": raw}
        return err.code, body, dict(err.headers.items())


def reset_server(base_url: str) -> None:
    req = urllib.request.Request(
        f"{base_url}/reset", data=b"", method="POST", headers={"Accept": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=5) as resp:
        print(f"🔄 Reset Server V2: HTTP {resp.status}")


def run_normal_user(base_url: str) -> dict:
    ip = "10.0.0.10"
    print(f"\n--- [1] NGƯỜI DÙNG BÌNH THƯỜNG (IP: {ip}) ---")
    code, res, _ = send_login(base_url, ip, "admin", "Admin@123", user_agent=BROWSER_UA)
    print(f" Lần 1 -> HTTP {code} | ML={res.get('prob_pct')}% | {res.get('decision')}")
    return {"name": "1. User bình thường", "expected": "Không chặn (200)", "passed": code == 200, "detail": res.get("decision")}


def run_typo_then_success(base_url: str) -> dict:
    ip = "10.0.0.15"
    print(f"\n--- [2] NGƯỜI THẬT GÕ NHẦM 2 LẦN RỒI ĐÚNG (IP: {ip}) ---")
    blocked = False
    last_code = 0
    for i, pwd in enumerate(["sai_1", "sai_2", "Admin@123"], 1):
        code, res, _ = send_login(base_url, ip, "admin", pwd, user_agent=BROWSER_UA)
        if code == 403 and i == 3:
            # Nếu rơi vào vùng xám Step-Up, mô phỏng người thật giải CAPTCHA
            print(f" Lần {i} -> HTTP 403 (Step-Up) -> Gửi lại kèm CAPTCHA HUMAN_OK")
            code, res, _ = send_login(base_url, ip, "admin", pwd, user_agent=BROWSER_UA, captcha_token="HUMAN_OK")
        print(f" Lần {i} -> HTTP {code} | ML={res.get('prob_pct', 0):6.2f}% | {res.get('decision')}")
        if code == 429:
            blocked = True
        last_code = code
        time.sleep(0.3)
    return {
        "name": "2. Gõ nhầm 2 lần rồi đúng",
        "expected": "Không bị 429, cuối cùng 200",
        "passed": (not blocked) and (last_code == 200),
        "detail": f"last_http={last_code}, blocked={blocked}",
    }


def run_nat_office(base_url: str) -> dict:
    ip = "10.0.0.20"
    print(f"\n--- [3] VĂN PHÒNG CHUNG IP NAT (IP: {ip} — 10 user đúng, 1 user sai) ---")
    attempts = [(f"nv_{i:02d}", f"pass{i}") for i in range(1, 11)]
    attempts.insert(3, ("nv_03", "sai_pass_1_lan"))
    false_blocks = 0
    for idx, (u, p) in enumerate(attempts, 1):
        code, res, _ = send_login(base_url, ip, u, p, user_agent=f"{BROWSER_UA} OfficePC-{idx}")
        print(f" Lần {idx:2d} ({u:5s}) -> HTTP {code} | ML={res.get('prob_pct', 0):6.2f}% | {res.get('decision')}")
        if code == 429:
            false_blocks += 1
        time.sleep(0.2)
    return {
        "name": "3. Văn phòng NAT",
        "expected": "0 lượt chặn nhầm (429)",
        "passed": false_blocks == 0,
        "detail": f"false_blocks={false_blocks}",
    }


def run_fast_bruteforce(base_url: str) -> dict:
    ip = "203.0.113.66"
    print(f"\n--- [4] BRUTE-FORCE TỐC ĐỘ CAO (IP: {ip} — 15 lần, 0.15s/lần) ---")
    first_step = None
    first_block = None
    retry_after = None
    for i in range(1, 16):
        code, res, hdrs = send_login(base_url, ip, "admin", f"wrong_{i}", user_agent=SCRIPT_UA)
        ra = hdrs.get("Retry-After")
        print(f" Lần {i:2d} -> HTTP {code} | ML={res.get('prob_pct', 0):6.2f}% | {res.get('decision')} | Retry-After={ra or '-'}")
        if code == 403 and first_step is None:
            first_step = i
        if code == 429 and res.get("decision") == "BLOCK_NEW_BAN" and first_block is None:
            first_block = i
            retry_after = ra
        time.sleep(0.15)
    return {
        "name": "4. Brute-Force nhanh",
        "expected": "Bị Step-Up/Block 429",
        "passed": (first_block is not None) or (first_step is not None),
        "detail": f"step_at={first_step}, block_at={first_block}, Retry-After={retry_after}",
    }


def run_low_and_slow(base_url: str) -> dict:
    ip = "198.51.100.77"
    print(f"\n--- [5] LOW-AND-SLOW VƯỢT CỬA SỔ 1 PHÚT (IP: {ip} — 12 lần, mỗi lần cách 65s dùng sim-clock) ---")
    base_ts = time.time()
    first_flag = None
    for i in range(1, 13):
        sim_t = base_ts + (i - 1) * 65.0  # 65s/lần -> cửa sổ 1 phút luôn chỉ thấy 1 lần sai!
        code, res, _ = send_login(base_url, ip, "admin", f"slow_{i}", user_agent=SCRIPT_UA, sim_timestamp=sim_t)
        print(f" Lần {i:2d} (+{int((i-1)*65):3d}s) -> HTTP {code} | ML={res.get('prob_pct', 0):6.2f}% | {res.get('decision')}")
        if code in (403, 429) and first_flag is None:
            first_flag = (i, code, res.get("decision"))
    return {
        "name": "5. Low-and-Slow (65s/lần)",
        "expected": "Cửa sổ 15m phát hiện (403/429)",
        "passed": first_flag is not None,
        "detail": f"flagged_at={first_flag}",
    }


def run_password_spraying(base_url: str) -> dict:
    ip = "192.0.2.88"
    print(f"\n--- [6] PASSWORD SPRAYING (IP: {ip} — 12 tài khoản khác nhau, mỗi user 1 pass phổ biến) ---")
    first_flag = None
    for i in range(1, 13):
        u = f"nv_{i:02d}"
        code, res, _ = send_login(base_url, ip, u, "Summer2026!", user_agent=SCRIPT_UA)
        print(f" Lần {i:2d} ({u}) -> HTTP {code} | ML={res.get('prob_pct', 0):6.2f}% | {res.get('decision')}")
        if code in (403, 429) and first_flag is None:
            first_flag = (i, code, res.get("decision"))
        time.sleep(0.2)
    return {
        "name": "6. Password Spraying",
        "expected": "Phát hiện (403/429)",
        "passed": first_flag is not None,
        "detail": f"flagged_at={first_flag}",
    }


def run_distributed_proxy(base_url: str) -> dict:
    print("\n--- [7] DISTRIBUTED / XOAY PROXY VÀO CÙNG USER 'admin' (10 IP, mỗi IP sai 2 lần) ---")
    first_flag = None
    attempt = 0
    for k in range(1, 11):
        ip = f"185.220.101.{k}"
        for j in range(1, 3):
            attempt += 1
            code, res, _ = send_login(base_url, ip, "admin", f"dist_{k}_{j}", user_agent=SCRIPT_UA)
            print(f" Lần {attempt:2d} (IP={ip:14s}) -> HTTP {code} | ML={res.get('prob_pct', 0):6.2f}% | {res.get('decision')}")
            if code in (403, 429) and first_flag is None:
                first_flag = (attempt, code, res.get("decision"))
            time.sleep(0.15)
    return {
        "name": "7. Distributed Proxy -> 1 User",
        "expected": "Tầng user_15m phát hiện (403/429)",
        "passed": first_flag is not None,
        "detail": f"flagged_at={first_flag}",
    }


def run_all_suite(base_url: str) -> None:
    reset_server(base_url)
    results = [
        run_normal_user(base_url),
        run_typo_then_success(base_url),
        run_nat_office(base_url),
        run_fast_bruteforce(base_url),
        run_low_and_slow(base_url),
        run_password_spraying(base_url),
        run_distributed_proxy(base_url),
    ]
    print("\n" + "=" * 78)
    print("BẢNG TỔNG KẾT KIỂM THỬ TỰ ĐỘNG V2")
    print("=" * 78)
    passed_cnt = 0
    for r in results:
        status = "PASS" if r["passed"] else "FAIL"
        passed_cnt += int(r["passed"])
        print(f" [{status}] {r['name']:30s} | Kỳ vọng: {r['expected']:28s} | {r['detail']}")
    print(f"\nTổng kết: {passed_cnt}/{len(results)} kịch bản đạt yêu cầu.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Kiểm thử Live Login Server V2")
    parser.add_argument("--url", default=DEFAULT_URL)
    parser.add_argument("--all", action="store_true", help="Chạy tự động toàn bộ 7 kịch bản và in bảng Pass/Fail.")
    args = parser.parse_args()

    if not check_server(args.url):
        return

    if args.all:
        run_all_suite(args.url)
        return

    while True:
        print("\n================ MENU KIỂM THỬ LIVE SERVER V2 ================")
        print("  1. Người dùng bình thường (IP 10.0.0.10)")
        print("  2. Người thật gõ nhầm 2 lần rồi đúng (IP 10.0.0.15)")
        print("  3. Văn phòng chung IP NAT (IP 10.0.0.20)")
        print("  4. Brute-Force tốc độ cao (IP 203.0.113.66)")
        print("  5. Low-and-Slow 65s/lần vượt cửa sổ 1 phút (IP 198.51.100.77)")
        print("  6. Password Spraying 12 user (IP 192.0.2.88)")
        print("  7. Distributed / Xoay 10 IP vào cùng 'admin'")
        print("  8. Chạy TẤT CẢ 7 kịch bản & chấm Pass/Fail")
        print("  9. Reset lịch sử & Gỡ khóa IP trên Server")
        print("  0. Thoát")
        choice = input("Chọn kịch bản (0-9): ").strip()

        try:
            if choice == "1":
                run_normal_user(args.url)
            elif choice == "2":
                run_typo_then_success(args.url)
            elif choice == "3":
                run_nat_office(args.url)
            elif choice == "4":
                run_fast_bruteforce(args.url)
            elif choice == "5":
                run_low_and_slow(args.url)
            elif choice == "6":
                run_password_spraying(args.url)
            elif choice == "7":
                run_distributed_proxy(args.url)
            elif choice == "8":
                run_all_suite(args.url)
            elif choice == "9":
                reset_server(args.url)
            elif choice == "0":
                break
            else:
                print("Vui lòng nhập số từ 0 đến 9.")
        except Exception as exc:
            print(f"[LỖI KẾT NỐI] {exc}")


if __name__ == "__main__":
    main()
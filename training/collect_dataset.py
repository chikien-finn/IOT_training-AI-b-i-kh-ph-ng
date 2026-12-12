import argparse
import csv
import os
import re
import sys
import time
import serial

LABELS = {
    0: "Tot",
    1: "Trung_binh",
    2: "Bui_Khoi",
    3: "Ro_Gas",
}

LINE_RE = re.compile(
    r"Nhiet do:\s*([0-9.\-]+)\s*C\s*\|\s*Do am:\s*([0-9.\-]+)\s*%.*?"
    r"Dien ap:\s*([0-9.\-]+)\s*V\s*\|\s*Nong do:\s*([0-9.\-]+)\s*ug/m3.*?"
    r"\[GAS\]\s*([0-9.\-]+)\s*V"
)


def main():
    parser = argparse.ArgumentParser(description="Thu dataset DHT22 + Bui min + Gas tu ESP32 qua Serial")
    parser.add_argument("--port", default="COM5", help="Cong COM cua ESP32 (mac dinh: COM5)")
    parser.add_argument("--baud", type=int, default=115200, help="Baudrate (mac dinh: 115200)")
    parser.add_argument("--label", type=int, required=True, choices=[0, 1, 2, 3],
                        help="Nhan: 0=Tot, 1=Trung_binh, 2=Bui_Khoi, 3=Ro_Gas")
    parser.add_argument("--samples", type=int, default=40, help="So mau can thu (mac dinh: 40)")
    parser.add_argument("--out", default="dataset/air_quality_v2.csv", help="File CSV dau ra")
    args = parser.parse_args()

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    file_exists = os.path.exists(args.out) and os.path.getsize(args.out) > 0

    label_name = LABELS[args.label]
    print(f"=== BAT DAU THU DATASET: label={args.label} ({label_name}) | target={args.samples} mau ===")
    print(f"Port: {args.port} @ {args.baud} | Output: {args.out}")

    try:
        ser = serial.Serial(args.port, args.baud, timeout=1.0)
    except Exception as e:
        print(f"[LOI] Khong mo duoc {args.port}: {e}")
        print("-> Hay dong Serial Monitor (VS Code / PlatformIO) dang chiem cong COM roi chay lai.")
        sys.exit(1)

    ser.rts = False
    ser.dtr = False
    collected = 0

    try:
        with open(args.out, "a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            if not file_exists:
                writer.writerow(["timestamp", "temp_c", "hum_pct", "dust_v", "dust_ugm3", "gas_v", "label", "label_name"])
                f.flush()

            while collected < args.samples:
                raw = ser.readline().decode("utf-8", errors="replace").strip()
                if not raw:
                    continue

                m = LINE_RE.search(raw)
                if not m:
                    print(f"[SKIP] {raw}")
                    continue

                temp_c, hum_pct, dust_v, dust_ug, gas_v = map(float, m.groups())
                ts = time.strftime("%Y-%m-%d %H:%M:%S")
                writer.writerow([ts, temp_c, hum_pct, dust_v, dust_ug, gas_v, args.label, label_name])
                f.flush()
                collected += 1
                print(
                    f"[{collected}/{args.samples}] T={temp_c:.1f}C H={hum_pct:.1f}% "
                    f"Dust={dust_v:.2f}V/{dust_ug:.1f}ug Gas={gas_v:.2f}V -> {args.label} ({label_name})"
                )
    except KeyboardInterrupt:
        print(f"\n[DUNG SOM] Da luu {collected} mau vao {args.out}.")
    finally:
        ser.close()

    print(f"=== HOAN TAT: +{collected} mau ({label_name}) vao {args.out} ===")


if __name__ == "__main__":
    main()

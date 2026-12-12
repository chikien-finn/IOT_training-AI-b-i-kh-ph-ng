# PROJECT NOTES - Giám sát Chất lượng Không khí & Rò khí Gas bằng EdgeAI (ESP32)

## 1. Phần cứng & Sơ đồ chân
- **Board:** ESP32 DevKit 38-pin (`esp32dev`, PlatformIO Arduino framework)
- **DHT22 (Nhiệt độ & Độ ẩm):**
  - `VCC` -> `3V3` (hoặc `5V`), `GND` -> `GND`, `OUT` -> `GPIO 32`
- **Sharp GP2Y1010AU0F (Bụi mịn):**
  - Chân 1 (`V-LED`) -> qua trở `150 Ω` lên `5V` + tụ `220 µF` xuống `GND`
  - Chân 2 (`LED-GND`) & Chân 4 (`S-GND`) -> `GND`
  - Chân 3 (`LED`) -> `GPIO 25` (active LOW)
  - Chân 5 (`Vo`) -> `GPIO 34` (ADC1)
  - Chân 6 (`VCC`) -> `5V`
- **Flying-Fish MQ-2 (Khí Gas / Khói):**
  - `VCC` -> `5V` (`VIN`), `GND` -> `GND`, `AO` -> `GPIO 35` (ADC1), `DO` -> bỏ trống
- **3 Đèn LED trạng thái (qua trở 220–330 Ω):**
  - LED Xanh (`Tot`): `GPIO 26`
  - LED Vàng (`Trung_binh`): `GPIO 33`
  - LED Đỏ (`Bui_Khoi` / `Ro_Gas`): `GPIO 27`

## 2. Kiến trúc & Các file chính
- `platformio.ini`: Cấu hình `esp32dev`, thư viện `DHT sensor library` + `Adafruit Unified Sensor`.
- `dataset/air_quality_v2.csv`: Dataset 370 mẫu, 5 đặc trưng (`temp_c`, `hum_pct`, `dust_v`, `dust_ugm3`, `gas_v`), 4 nhãn (`0: Tot`, `1: Trung_binh`, `2: Bui_Khoi`, `3: Ro_Gas`).
- `training/collect_dataset.py`: Script thu dữ liệu cảm biến trực tiếp từ ESP32 qua cổng COM thành CSV.
- `training/train_and_export.py`: Train mạng MLP `5 -> 16 (ReLU) -> 16 (ReLU) -> 4 (Softmax)` bằng `scikit-learn` (`StandardScaler` + `MLPClassifier`) và xuất trọng số ra C++.
- `include/mlp_model.h`: Hàm suy luận C++ thuần `predictAirQuality(...)` chạy trực tiếp trên ESP32 (~180 µs/lần, không cần Tensor Arena).
- `src/main.cpp`: Đọc 3 cảm biến mỗi 2 giây, lọc nhiễu DHT22, suy luận EdgeAI, điều khiển 3 LED và in log gọn ra Serial (`115200`).
- `include/wifi_config.h`: Thông tin WiFi (hiện `main.cpp` đang chạy offline EdgeAI, chưa bật lại WiFi/Web).

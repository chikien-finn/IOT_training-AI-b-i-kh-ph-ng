# Cẩm nang hiểu trọn Đồ án Nhúng AI vào IoT (EdgeAI / TinyML) từ con số 0

Tài liệu này dạy lại từ gốc dựa trên **đúng 100% mạch và code hiện tại của mày** trong thư mục `iot/doan`, để mày đọc xong tự hiểu bản chất, tự sửa được code và tự tin trả lời thầy khi vấn đáp.

---

## 1. Thế nào là "Nhúng AI vào IoT" (EdgeAI / TinyML) và làm sao nhúng được vào mạch?

### 1.1. Thế nào là Nhúng AI vào IoT?
- **IoT truyền thống (chưa có AI tại mạch):** Con chip ESP32 chỉ biết đọc cảm biến rồi gửi số thô qua WiFi lên máy chủ (Cloud), hoặc chỉ so sánh ngưỡng cứng đơn giản (`if gas > 2.0`). Nếu muốn chạy AI, phải gửi dữ liệu lên server chờ máy chủ tính xong trả kết quả về -> **tốn băng thông, trễ mạng, mất WiFi là "mù" luôn**.
- **Nhúng AI vào IoT (gọi chuẩn kỹ thuật là EdgeAI hoặc TinyML — AI tại biên):** Là đem **bộ não AI đặt thẳng vào bên trong con chip vi điều khiển (ESP32)** ngay tại nơi đặt cảm biến.
  - Chip ESP32 vừa đọc 3 cảm biến (`DHT22`, `Bụi`, `Gas`), vừa **tự chạy mô hình AI ngay trên mạch trong `~180 µs` (0.18 mili-giây)** để kết luận không khí đang ở mức nào và bật đèn cảnh báo tức thì, **kể cả khi đứt mạng WiFi**.

### 1.2. Chip ESP32 yếu vậy (RAM chỉ 320 KB, không cài được Python), làm sao "nhét" AI vào nó?
Bí quyết nằm ở việc **tách AI làm 2 giai đoạn ở 2 nơi khác nhau**:

1. **Giai đoạn 1 — Dạy học (Training - nặng, chạy trên Laptop bằng Python):**
   - Dùng máy tính đọc bảng dữ liệu mẫu ([air_quality_v2.csv](file:///d:/02_HocTap/nam4_ky1_code/iot/doan/dataset/air_quality_v2.csv)) và chạy thuật toán học máy ([train_and_export.py](file:///d:/02_HocTap/nam4_ky1_code/iot/doan/training/train_and_export.py)).
   - Sau khi học xong, bản chất "trí khôn" của mạng nơ-ron không phải code Python phức tạp gì cả, mà chỉ còn là **vài bảng con số thực đã chốt cố định** (gọi là **Trọng số `W`**, **Độ lệch `B`**, và hệ số chuẩn hóa **`MEAN / STD`**).
2. **Giai đoạn 2 — Đóng gói & Nhúng xuống mạch (Export & Inference - siêu nhẹ, chạy trên ESP32 bằng C++):**
   - Script Python tự động xuất toàn bộ các bảng con số đó kèm công thức nhân cộng ma trận ra thành 1 file thư viện C++ duy nhất: [mlp_model.h](file:///d:/02_HocTap/nam4_ky1_code/iot/doan/include/mlp_model.h) (nặng chỉ **~8 KB**).
   - Trong code mạch [main.cpp](file:///d:/02_HocTap/nam4_ky1_code/iot/doan/src/main.cpp), ta chỉ cần khai báo `#include "mlp_model.h"` rồi gọi hàm `predictAirQuality(temp, hum, dustVolt, dustUg, gasVolt, probs)` mỗi 2 giây. Khi biên dịch (`pio run`), mô hình AI hòa làm một với firmware nạp thẳng vào bộ nhớ Flash của ESP32!

```mermaid
flowchart LR
    subgraph PC["1. Trên Máy tính (Python - Học nặng)"]
        CSV["Dataset (air_quality_v2.csv)"] --> TRAIN["Train mạng MLP (train_and_export.py)"]
        TRAIN -->|"Xuất trọng số C++ (~8KB)"| HDR["File não AI (include/mlp_model.h)"]
    end
    subgraph ESP["2. Trên Mạch ESP32 (C++ - Suy luận siêu nhẹ 180us)"]
        SENS["3 Cảm biến (DHT22, Bụi, Gas)"] --> MAIN["main.cpp (#include mlp_model.h)"]
        HDR ==>|"Nạp qua pio run -t upload"| MAIN
        MAIN --> LED["3 Đèn LED (Xanh / Vàng / Đỏ) + Serial / WiFi"]
    end
```

---

## 2. Bài toán thực tế dự án này giải quyết là gì?

**Đề bài:** Giám sát chất lượng không khí trong phòng / nhà bếp và phân loại tự động thành **4 trạng thái**:
- `0 - Tot` (Đèn Xanh): Không khí bình thường, an toàn.
- `1 - Trung_binh` (Đèn Vàng): Cảnh báo sớm — phòng quá nóng/ẩm bí, có bụi nhẹ, hoặc bắt đầu thoảng mùi gas nhẹ.
- `2 - Bui_Khoi` (Đèn Đỏ): Nồng độ bụi mịn hoặc khói cao nguy hiểm.
- `3 - Ro_Gas` (Đèn Đỏ): Rò rỉ khí gas đậm đặc nguy cơ cháy nổ.

> [!IMPORTANT]
> **Câu hỏi thầy rất hay vặn khi bảo vệ: "Tại sao không viết `if (gas > 2.0) bật đèn đỏ` cho nhanh mà phải dùng AI?"**
> Trả lời chuẩn kỹ thuật:
> 1. **Tương tác đa biến (Multi-sensor fusion):** Các cảm biến giá rẻ bị ảnh hưởng chéo lẫn nhau (ví dụ khi có khói hoặc độ ẩm tăng cao, điện áp cảm biến MQ-2 và cảm biến bụi cùng thay đổi; nhiệt độ ngày nóng `30°C` khác ngày lạnh `25°C`). Viết `if/else` cứng với 5 biến chồng chéo rất dễ báo giả hoặc sót vùng chuyển tiếp.
> 2. **Ranh giới mềm & xác suất:** Mô hình mạng nơ-ron (MLP) học được **vùng biên phi tuyến** từ dữ liệu đo thực tế trên chính phần cứng đó và trả ra **độ tự tin `%`** (ví dụ `Ro_Gas 98.9%`), dễ mở rộng khi thêm cảm biến mới chỉ bằng cách thu thêm dữ liệu và train lại thay vì viết lại hàng chục nhánh `if/else`.

---

## 3. Dataset là gì? Train AI cho IoT hoạt động như thế nào?

### 3.1. Dataset (Tập dữ liệu) là gì?
AI giống như một đứa trẻ: muốn nó phân biệt được `Tot`, `Trung_binh`, `Bui_Khoi`, `Ro_Gas`, mày phải đưa cho nó một **bảng ví dụ mẫu đã ghi sẵn đáp án**. Bảng đó chính là file Excel/CSV [air_quality_v2.csv](file:///d:/02_HocTap/nam4_ky1_code/iot/doan/dataset/air_quality_v2.csv) (hiện có **370 dòng**).

Mỗi dòng là **1 lần đo thực tế**, gồm:
- **5 cột đầu vào (Features - dữ kiện):** `temp_c` (nhiệt độ), `hum_pct` (độ ẩm), `dust_v` (điện áp bụi), `dust_ugm3` (nồng độ bụi), `gas_v` (điện áp gas).
- **Cột đáp án (Label - nhãn):** `0` (`Tot`), `1` (`Trung_binh`), `2` (`Bui_Khoi`), `3` (`Ro_Gas`).

### 3.2. Làm sao train ra con AI nhét vừa vào ESP32?
Quá trình nằm trọn trong file Python [train_and_export.py](file:///d:/02_HocTap/nam4_ky1_code/iot/doan/training/train_and_export.py) chạy trên máy tính:

1. **Chuẩn hóa dữ liệu (`StandardScaler`):**
   - Nhiệt độ khoảng `25–35`, nồng độ bụi lên tới `428`, trong khi điện áp gas chỉ `0.3–3.1`. Nếu đưa thẳng vào mạng nơ-ron, cột `428` sẽ đè bẹp cột `0.3`.
   - Công thức chuẩn hóa đưa mọi cột về cùng mặt bằng quanh số 0:
     $$x_{\text{mới}} = \frac{x - \text{Trung bình (MEAN)}}{\text{Độ lệch chuẩn (STD)}}$$
2. **Huấn luyện mạng nơ-ron MLP (`5 -> 16 -> 16 -> 4`):**
   - Mạng gồm **5 đầu vào** -> đi qua **tầng ẩn 1 (16 nơ-ron)** -> đi qua **tầng ẩn 2 (16 nơ-ron)** -> ra **4 đầu ra** tương ứng điểm số của 4 nhãn.
   - Máy tính thử đoán trên bảng 370 dòng, đoán sai đâu thì tự chỉnh lại các hệ số nhân (**Trọng số `W`** và **Độ lệch `B`**) hàng trăm vòng cho tới khi đoán đúng **~97–99%**.
3. **Xuất bộ não ra C++ ([mlp_model.h](file:///d:/02_HocTap/nam4_ky1_code/iot/doan/include/mlp_model.h)):**
   - Khi học xong, thực chất "trí khôn" của AI chỉ là các bảng số `MODEL_MEAN`, `MODEL_STD`, `MLP_W1`, `MLP_B1`, `MLP_W2`, `MLP_B2`, `MLP_W3`, `MLP_B3`.
   - Script Python ghi toàn bộ các bảng số đó kèm hàm nhân ma trận `predictAirQuality(...)` ra file C++ để ESP32 chỉ việc lấy số nhân cộng là ra kết quả!

---

## 4. Dạy đọc hiểu ngôn ngữ C++ Arduino qua chính code của mày

Chương trình ESP32 viết bằng **C/C++ (khung Arduino)** trong file [main.cpp](file:///d:/02_HocTap/nam4_ky1_code/iot/doan/src/main.cpp). Mày chỉ cần nắm **5 viên gạch căn bản** dưới đây là đọc hiểu từng dòng:

### 4.1. Thư viện (`#include`) và Hằng số chân cắm (`#define`)
Xem [main.cpp](file:///d:/02_HocTap/nam4_ky1_code/iot/doan/src/main.cpp#L1-L17):
- `#include <Arduino.h>`: Nạp bộ lệnh điều khiển chân chip cơ bản (`pinMode`, `digitalWrite`, `analogRead`, `delay`...).
- `#include <DHT.h>`: Nạp thư viện đọc cảm biến DHT22 có sẵn của Adafruit.
- `#include "mlp_model.h"`: Nạp file mô hình AI do mình tự tạo trong thư mục `include/`.
- `#define GAS_AO_PIN 35`: Đặt biệt danh cho số `35` là `GAS_AO_PIN`. Sau này đổi chân chỉ cần sửa đúng dòng này, khỏi tìm sửa khắp code.

### 4.2. Biến và Kiểu dữ liệu (Data Types)
Biến là cái hộp cất số trong RAM. Khai báo phải nói rõ hộp chứa loại số gì:
- `int`: Số nguyên (`0, 1, 2, -5`) — ví dụ `int pred` lưu nhãn AI đoán (`0..3`), `int gasRaw` lưu số ADC (`0..4095`).
- `float`: Số thực có dấu chấm động (`25.4f`, `0.43f`) — dùng cho nhiệt độ, độ ẩm, điện áp.
- `bool`: Đúng/Sai (`true` hoặc `false`) — ví dụ `bool dhtInvalid` kiểm tra xem DHT22 có đọc ra số rác không.
- `unsigned long`: Số nguyên dương lớn không âm — dùng đo thời gian `micros()` (micro-giây).
- `static` (bên trong hàm `loop`, dòng [77-79](file:///d:/02_HocTap/nam4_ky1_code/iot/doan/src/main.cpp#L77-L79)): Biến thông thường trong hàm sẽ bị xóa sạch mỗi khi hết vòng lặp; thêm chữ `static` (`static float lastTemp`) giúp nó **nhớ giá trị cũ sang vòng lặp tiếp theo** (dùng để giữ nhiệt độ cũ khi DHT22 lỡ rớt 1 nhịp).

### 4.3. Hai hàm bắt buộc của mọi mạch Arduino: `setup()` và `loop()`
- `void setup()` ([dòng 58-74](file:///d:/02_HocTap/nam4_ky1_code/iot/doan/src/main.cpp#L58-L74)): **Chỉ chạy ĐÚNG 1 LẦN** lúc mới cắm điện hoặc bấm nút Reset. Dùng để:
  - `Serial.begin(115200);`: Mở đường truyền chữ lên máy tính ở tốc độ `115200` bit/giây.
  - `pinMode(LED_GREEN_PIN, OUTPUT);`: Báo cho ESP32 biết chân `26` là chân **xuất điện ra** để bật đèn (ngược với chân cảm biến là đọc điện vào).
  - `analogReadResolution(12);`: Chỉnh bộ đo điện áp (ADC) độ phân giải 12-bit (chia mức điện `0V -> 3.3V` thành `4096` nấc từ `0` đến `4095`).
- `void loop()` ([dòng 76-129](file:///d:/02_HocTap/nam4_ky1_code/iot/doan/src/main.cpp#L76-L129)): Sau khi `setup()` chạy xong, chip sẽ **chạy đi chạy lại hàm `loop()` vô tận** cho tới khi rút điện (đọc cảm biến -> lọc nhiễu -> chạy AI -> bật đèn -> in màn hình -> `delay(2000)` nghỉ 2 giây -> lặp lại).

### 4.4. Tín hiệu Digital (`HIGH/LOW`) vs Analog (`0..3.3V`)
- **Digital (Bật/Tắt dứt khoát):** `digitalWrite(LED_GREEN_PIN, HIGH)` cấp `3.3V` ra chân 26 làm đèn sáng; `LOW` (`0V`) làm đèn tắt. Xem hàm [setStatusLeds](file:///d:/02_HocTap/nam4_ky1_code/iot/doan/src/main.cpp#L52-L56):
  ```cpp
  digitalWrite(LED_GREEN_PIN, pred == 0 ? HIGH : LOW);
  ```
  Dấu `? :` đọc là: *"Nếu `pred == 0` đúng thì xuất `HIGH` (sáng), sai thì xuất `LOW` (tắt)"*.
- **Analog (Đo điện áp liên tục):** Cảm biến bụi và gas trả ra điện áp tăng dần theo độ bẩn (`0.2V -> 3.1V`). Lệnh `analogReadMilliVolts(GAS_AO_PIN)` đo trực tiếp ra đơn vị mili-Volt (`mV`), chia `1000.0f` là ra Volt (`V`).

### 4.5. Hàm con và Tham chiếu `&` (Tại sao có dấu `&` trong tham số hàm?)
Xem dòng [20](file:///d:/02_HocTap/nam4_ky1_code/iot/doan/src/main.cpp#L20):
```cpp
static void readDustSensor(float &voltageOut, float &dustUgM3)
```
- Bình thường một hàm trong C++ chỉ `return` trả về được **1 giá trị**.
- Nhưng đọc cảm biến bụi ta cần lấy ra cùng lúc **2 con số** (`voltageOut` là số Volt và `dustUgM3` là nồng độ bụi $\mu\text{g/m}^3$). Dấu `&` (truyền tham chiếu) cho phép hàm `readDustSensor` **ghi thẳng kết quả vào 2 biến `dustVolt`, `dustUg` ở ngoài `loop()`**.
- Bên trong `readDustSensor` ([dòng 24-30](file:///d:/02_HocTap/nam4_ky1_code/iot/doan/src/main.cpp#L24-L30)): Cảm biến bụi Sharp có 1 đèn hồng ngoại bên trong. Theo chuẩn nhà sản xuất (datasheet), phải bật đèn (`LOW`), chờ đúng `280 µs` cho tia sáng chiếu vào hạt bụi phản xạ lại mắt thu rồi đọc điện áp ngay, chờ thêm `40 µs`, tắt đèn (`HIGH`) và nghỉ `9680 µs`. Đo 5 lần lấy trung bình để số không nhảy loạn.

### 4.6. Bên trong hàm AI `predictAirQuality` làm gì?
Xem [mlp_model.h](file:///d:/02_HocTap/nam4_ky1_code/iot/doan/include/mlp_model.h#L65-L107):
1. **Dòng 66–70:** Chuẩn hóa 5 số đo cảm biến bằng `(x[i] - MODEL_MEAN[i]) / MODEL_STD[i]`.
2. **Dòng 72–84:** Nhân cộng qua 2 tầng nơ-ron ẩn (`h1[16]` và `h2[16]`). Câu `sum > 0.0f ? sum : 0.0f` chính là hàm kích hoạt **ReLU** (số âm thì cắt về `0`, số dương giữ nguyên).
3. **Dòng 86–106:** Tính 4 điểm đầu ra (`logits[4]`), dùng hàm mũ `expf(...)` (**Softmax**) để quy đổi thành 4 phần trăm xác suất cộng lại đúng bằng `100%`, rồi tìm vị trí có xác suất lớn nhất (`best_idx` từ `0` đến `3`) trả về cho `main.cpp` bật đèn!

---

## 5. Cách code Nhúng / IoT sao cho hiệu quả (4 nguyên tắc thực chiến)

Khi tự viết hoặc đọc code nhúng, luôn giữ 4 nguyên tắc này (đều đã áp dụng trong `main.cpp` của mày):
1. **Lọc nhiễu phần cứng (Oversampling & Glitch Filter):** Cảm biến thật luôn có nhiễu điện. Với ADC (bụi, gas) luôn đọc **5 mẫu lấy trung bình** ([dòng 39-50](file:///d:/02_HocTap/nam4_ky1_code/iot/doan/src/main.cpp#L39-L50)); với cảm biến số dễ rớt nhịp như DHT22 phải kiểm tra `isnan(...)` và lọc bước nhảy vô lý như `-12.7°C` ([dòng 84-101](file:///d:/02_HocTap/nam4_ky1_code/iot/doan/src/main.cpp#L84-L101)).
2. **Hiểu giới hạn chân phần cứng trước khi cắm dây:**
   - GPIO ESP32 chỉ chịu tối đa **`3.3V`** (cảm biến `5V` phải chú ý chia áp).
   - Chân `GPIO 34, 35, 36, 39` chỉ đọc vào (**Input-only**), cắm đèn LED vào sẽ không bao giờ sáng.
   - Khi bật **WiFi**, toàn bộ cụm **ADC2 bị khóa cứng**, nên cảm biến Analog (bụi, gas) bắt buộc phải cắm vào **ADC1 (`GPIO 32..39`)**.
3. **Tách biệt rõ từng khối (Modular):** Mỗi thiết bị viết thành 1 hàm riêng (`readDustSensor`, `readGasSensor`, `setStatusLeds`), mô hình AI để riêng ở `mlp_model.h`. Hàm `loop()` chỉ gọi tên các hàm này nên đọc từ trên xuống hiểu ngay luồng chạy.
4. **Tiết kiệm RAM & Flash trên vi điều khiển:** Mảng trọng số AI khai báo `static const float` để trình biên dịch cất vào bộ nhớ **Flash** (`1.3 MB`) thay vì ngốn bộ nhớ **RAM** quý giá (firmware của mày hiện chỉ tốn **6.6% RAM** và **21.5% Flash**).

---

## 6. Kiểm tra 5 Bước của dự án: Đã làm gì & Đạt yêu cầu chưa?

Quy trình chuẩn của một đồ án **EdgeAI trên thiết bị nhúng** gồm đúng **5 bước**:

| Bước | Tên bước & Yêu cầu chuẩn | Đã làm trong dự án của mày | Đánh giá |
| :--- | :--- | :--- | :--- |
| **Bước 1** | **Thu thập & Chuẩn bị Dataset:** Đọc dữ liệu thực từ cảm biến trên mạch ở nhiều trạng thái, làm sạch và gán nhãn thành CSV. | Dùng [collect_dataset.py](file:///d:/02_HocTap/nam4_ky1_code/iot/doan/training/collect_dataset.py) thu trực tiếp từ ESP32 qua Serial + bổ sung vùng chuyển tiếp, lọc mẫu nhiễu -> tạo [air_quality_v2.csv](file:///d:/02_HocTap/nam4_ky1_code/iot/doan/dataset/air_quality_v2.csv) (`370` mẫu, 5 đặc trưng, 4 nhãn). | **ĐẠT** |
| **Bước 2** | **Huấn luyện & Đánh giá Model AI:** Chia tập train/test, chuẩn hóa đặc trưng, train mô hình và kiểm chứng độ chính xác. | Dùng [train_and_export.py](file:///d:/02_HocTap/nam4_ky1_code/iot/doan/training/train_and_export.py) chuẩn hóa `StandardScaler` + train mạng MLP `5 -> 16 -> 16 -> 4`. Đánh giá 5-Fold CV đạt **97.03%**, Holdout 80/20 đạt **97.30%**. | **ĐẠT** |
| **Bước 3** | **Tối ưu / Lượng tử hóa & Xuất Model nhúng:** Chuyển model từ Python sang định dạng gọn nhẹ chạy được trên vi điều khiển (`C header`). | Xuất toàn bộ tham số chuẩn hóa và ma trận trọng số sang [mlp_model.h](file:///d:/02_HocTap/nam4_ky1_code/iot/doan/include/mlp_model.h) (`8.3 KB`, C++ thuần không tốn Tensor Arena). *(Xem lưu ý nhỏ bên dưới về INT8).* | **ĐẠT** *(Lưu ý nếu thầy bắt buộc TFLite INT8)* |
| **Bước 4** | **Tích hợp Firmware & Nạp mạch:** Nhúng hàm suy luận vào vòng lặp đọc cảm biến trên ESP32, xử lý ngoại cảnh/đèn báo và nạp firmware. | Tích hợp vào [main.cpp](file:///d:/02_HocTap/nam4_ky1_code/iot/doan/src/main.cpp): đọc 3 cảm biến, lọc nhiễu DHT22, gọi `predictAirQuality`, bật 3 LED Xanh/Vàng/Đỏ, tốn `6.6% RAM`. | **ĐẠT** |
| **Bước 5** | **Kiểm thử thực tế trên phần cứng:** Thử nghiệm các kịch bản môi trường thật, đo tốc độ suy luận (latency) và độ ổn định. | Đã test thực tế đủ các pha chuyển tiếp Xanh <-> Vàng <-> Đỏ với bụi, hơi ẩm và khí gas; thời gian suy luận thực tế chỉ **`172–187 µs`**. | **ĐẠT** |

> [!WARNING]
> **2 điểm tao nói thẳng để mày kiểm tra lại đề cương của thầy (tránh mất điểm oan):**
> 1. **Chữ "IoT" (Kết nối mạng):** Lúc đầu code có `connectWiFi()`, nhưng lúc thêm cảm biến Gas đã bỏ phần WiFi đi cho gọn nên hiện mạch đang chạy **Offline tại chỗ** (đèn LED + Serial USB). Nếu thầy yêu cầu phải có **giao diện Web xem qua WiFi trên điện thoại/laptop** (hoặc gửi MQTT/Blynk/Firebase) mới tính là trọn vẹn **IoT**, mình cần bật lại WiFi và dựng thêm 1 trang Web Dashboard nhỏ ngay trên IP của ESP32 (mất khoảng 5 phút code, vì chân Gas `35` và Bụi `34` đều đã cắm ở `ADC1` nên bật WiFi lên **không bị xung đột**).
> 2. **Bước 3 (C++ thuần `float32` vs TFLite `INT8`):** Với mô hình bảng 5 con số siêu nhỏ (`8 KB`), xuất thẳng C++ `float32` như hiện tại thực chất **nhanh hơn và tốn ít RAM hơn** cả việc gánh thư viện TensorFlow Lite Micro. Tuy nhiên, nếu tờ đề của thầy ghi cứng chữ *"Bắt buộc dùng Google Colab xuất file `.tflite` lượng tử hóa INT8"* (như bài Camera hôm trước), thì báo tao để tao xuất thêm bản Colab `.ipynb` cho đúng thủ tục giấy tờ.

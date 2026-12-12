#include <Arduino.h>
#include <DHT.h>
#include "mlp_model.h"

// Chan cam bien theo so do da cam tren breadboard
#define DHT_PIN      32
#define DHT_TYPE     DHT22

#define DUST_LED_PIN 25
#define DUST_VO_PIN  34

#define GAS_AO_PIN     35

#define LED_GREEN_PIN  26
#define LED_YELLOW_PIN 33
#define LED_RED_PIN    27

DHT dht(DHT_PIN, DHT_TYPE);

static void readDustSensor(float &voltageOut, float &dustUgM3) {
    const int samples = 5;
    uint32_t sumMv = 0;

    for (int i = 0; i < samples; i++) {
        digitalWrite(DUST_LED_PIN, LOW);   // Bat LED hong ngoai (active LOW)
        delayMicroseconds(280);
        sumMv += analogReadMilliVolts(DUST_VO_PIN);
        delayMicroseconds(40);
        digitalWrite(DUST_LED_PIN, HIGH);  // Tat LED
        delayMicroseconds(9680);
    }

    voltageOut = (sumMv / (float)samples) / 1000.0f;
    // Cong thuc Sharp GP2Y1010AU0F: mg/m3 = 0.17 * V - 0.1
    float densityMg = 0.17f * voltageOut - 0.1f;
    dustUgM3 = (densityMg > 0.0f) ? (densityMg * 1000.0f) : 0.0f;
}

static void readGasSensor(float &gasVolt, int &gasRaw) {
    const int samples = 5;
    uint32_t sumMv = 0;
    uint32_t sumRaw = 0;
    for (int i = 0; i < samples; i++) {
        sumMv += analogReadMilliVolts(GAS_AO_PIN);
        sumRaw += analogRead(GAS_AO_PIN);
        delay(5);
    }
    gasVolt = (sumMv / (float)samples) / 1000.0f;
    gasRaw = (int)(sumRaw / samples);
}

static void setStatusLeds(int pred) {
    digitalWrite(LED_GREEN_PIN,  pred == 0 ? HIGH : LOW);
    digitalWrite(LED_YELLOW_PIN, pred == 1 ? HIGH : LOW);
    digitalWrite(LED_RED_PIN,    (pred == 2 || pred == 3) ? HIGH : LOW);
}

void setup() {
    Serial.begin(115200);
    delay(500);
    Serial.println("\n=== KHOI DONG DHT22 + BUI MIN + KHI GAS + EDGE AI ===");

    pinMode(DUST_LED_PIN, OUTPUT);
    digitalWrite(DUST_LED_PIN, HIGH);

    pinMode(LED_GREEN_PIN, OUTPUT);
    pinMode(LED_YELLOW_PIN, OUTPUT);
    pinMode(LED_RED_PIN, OUTPUT);
    setStatusLeds(-1);

    analogReadResolution(12);

    dht.begin();
}

void loop() {
    static float lastTemp = NAN;
    static float lastHum  = NAN;
    static int dhtFailCount = 0;

    float temp = dht.readTemperature();
    float hum  = dht.readHumidity();

    bool dhtInvalid = isnan(temp) || isnan(hum) ||
                      temp < 0.0f || temp > 60.0f || hum < 5.0f || hum > 100.0f ||
                      (!isnan(lastTemp) && (fabsf(temp - lastTemp) > 10.0f || fabsf(hum - lastHum) > 25.0f));

    if (dhtInvalid) {
        dhtFailCount++;
        if (!isnan(lastTemp) && !isnan(lastHum) && dhtFailCount <= 3) {
            temp = lastTemp;
            hum  = lastHum;
        } else {
            temp = NAN;
            hum  = NAN;
        }
    } else {
        lastTemp = temp;
        lastHum  = hum;
        dhtFailCount = 0;
    }

    float dustVolt = 0.0f;
    float dustUg   = 0.0f;
    readDustSensor(dustVolt, dustUg);

    float gasVolt = 0.0f;
    int gasRaw = 0;
    readGasSensor(gasVolt, gasRaw);

    if (isnan(temp) || isnan(hum)) {
        setStatusLeds(-1);
        Serial.printf("[DHT22 Loi x%d] | Bui:%.1fug (%.2fV) | Gas:%.2fV\n",
                      dhtFailCount, dustUg, dustVolt, gasVolt);
    } else {
        float probs[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        unsigned long t0 = micros();
        int pred = predictAirQuality(temp, hum, dustVolt, dustUg, gasVolt, probs);
        unsigned long inferUs = micros() - t0;
        setStatusLeds(pred);

        Serial.printf("T:%.1fC H:%.1f%% | Bui:%.1fug (%.2fV) | Gas:%.2fV | AI: %s (%.1f%%) [%luus]\n",
                      temp, hum, dustUg, dustVolt, gasVolt,
                      AIR_QUALITY_LABELS[pred],
                      probs[pred] * 100.0f,
                      inferUs);
    }
    delay(2000);
}

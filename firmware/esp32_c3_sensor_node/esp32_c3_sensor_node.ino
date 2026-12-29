#include <Arduino.h>
#include <DHTesp.h>
#include <math.h>

// ESP32-C3 Super Mini GPIO numbers match the numbers printed on the board.
// DHT22 OUT must reach this pin through a bidirectional level shifter when
// the 3-pin sensor module is powered from 5 V.
constexpr uint8_t DHT22_DATA_GPIO = 4;
constexpr uint8_t SOIL_MOISTURE_ADC_GPIO = 1;
constexpr uint8_t LIGHT_SENSOR_AO_GPIO = 2;
constexpr uint32_t SAMPLE_PERIOD_MS = 2500;

DHTesp dht22;
uint32_t last_sample_ms = 0;

void printJsonNumberOrNull(float value, uint8_t decimals) {
  if (isnan(value) || isinf(value)) {
    Serial.print("null");
  } else {
    Serial.print(value, decimals);
  }
}

void setup() {
  Serial.begin(115200);
  delay(250);

  analogReadResolution(12);  // raw ADC values are reported from 0 to 4095
  dht22.setup(DHT22_DATA_GPIO, DHTesp::DHT22);

  Serial.println("{\"status\":\"sensor_node_ready\",\"board\":\"ESP32-C3 Super Mini\"}");
}

void loop() {
  const uint32_t now_ms = millis();
  if (now_ms - last_sample_ms < SAMPLE_PERIOD_MS) {
    delay(10);
    return;
  }
  last_sample_ms = now_ms;

  const TempAndHumidity air = dht22.getTempAndHumidity();
  const int soil_raw = analogRead(SOIL_MOISTURE_ADC_GPIO);
  const int light_raw = analogRead(LIGHT_SENSOR_AO_GPIO);

  Serial.print("{\"uptime_ms\":");
  Serial.print(now_ms);
  Serial.print(",\"temperature_c\":");
  printJsonNumberOrNull(air.temperature, 1);
  Serial.print(",\"relative_humidity_percent\":");
  printJsonNumberOrNull(air.humidity, 1);
  Serial.print(",\"soil_moisture_adc\":");
  Serial.print(soil_raw);
  Serial.print(",\"light_sensor_adc\":");
  Serial.print(light_raw);
  Serial.println("}");
}

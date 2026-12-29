# ESP32-C3 sensor node

This sketch reads a DHT22 and two analog sensor outputs, then prints one JSON record every 2.5 seconds over USB serial. It does not invent calibrated soil-moisture percentages or lux values; calibrate those against your exact sensors and conditions first.

## Board and pin mapping

Use the ESP32-C3 Super Mini orientation from the board photo, with USB at the top. Pin labels below are GPIO numbers printed on the board.

| Sensor lead | ESP32-C3 Super Mini |
|---|---|
| DHT22 `+` | `5V` |
| DHT22 `−` | `G` |
| DHT22 `OUT` | GPIO `4` through a bidirectional logic-level shifter |
| Soil sensor `VCC` | `3.3` |
| Soil sensor `GND` | `G` |
| Soil sensor `AO` / `AOUT` | GPIO `1` |
| Analog light module `VCC` | `3.3` |
| Analog light module `GND` | `G` |
| Analog light module `AO` | GPIO `2` |

All grounds must be connected together. The DHT22 module specification you shared starts at 3.5 V, so this sketch powers it from 5 V. ESP32-C3 GPIOs are not 5 V tolerant; use a bidirectional level shifter between DHT22 `OUT` and GPIO 4. Do not connect a 5 V output directly to the ESP32. The soil and light analog outputs must stay at or below 3.3 V; power those modules from 3.3 V if their documentation permits it.

This sketch assumes the light module has an analog output pin labelled `AO` or `AOUT`. If your module is a BH1750/I2C model with `SDA` and `SCL`, it needs a different sensor driver and pin mapping.

## Arduino IDE setup

1. Install Espressif's **ESP32** board package and select an **ESP32C3 Dev Module** compatible with the Super Mini.
2. In Library Manager, install **DHTesp**.
3. Open `esp32_c3_sensor_node.ino`, select the board and COM port, and upload.
4. Open Serial Monitor at **115200 baud**. Each line is a JSON record. A failed DHT22 reading appears as `null`; the ADC fields are raw 12-bit readings from 0 to 4095.

Record the soil sensor's actual readings in dry and wet soil before converting its raw ADC value to a percentage. The light sensor's ADC reading also requires calibration against its model or a reference meter.

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import streamlit as st

try:
    import serial
    from serial.tools import list_ports
except ImportError:
    serial = None
    list_ports = None


def sensor_reading_card(column, label: str, value: str, icon: str) -> None:
    column.markdown(
        f'<div class="reading-card"><div class="reading-copy"><span>{label}</span><strong>{value}</strong></div>'
        f'<div class="reading-icon" aria-hidden="true">{icon}</div></div>',
        unsafe_allow_html=True,
    )


@st.fragment(run_every="3s")
def live_serial_monitor() -> None:
    if serial is None or list_ports is None:
        st.warning("Live device readings need pyserial. Install the project requirements, then restart the app.")
        return

    ports = sorted(list(list_ports.comports()), key=lambda item: item.device)
    if not ports:
        st.info("Connect the ESP32-C3 to this computer. Close Arduino Serial Monitor first if it is open.")
        return

    selected = ports[0]
    connection = st.session_state.get("esp32_live_connection")
    connected_port = st.session_state.get("esp32_live_connected_port")
    if connection is not None and connection.is_open and connected_port != selected.device:
        connection.close()
        st.session_state.pop("esp32_live_connection", None)
        st.session_state.pop("esp32_live_connected_port", None)
        connection = None

    active = connection is not None and connection.is_open
    if active:
        if st.button("DISCONNECT", key="esp32_live_disconnect", icon=":material/usb_off:"):
            connection.close()
            st.session_state.pop("esp32_live_connection", None)
            st.session_state.pop("esp32_live_connected_port", None)
            return
    elif st.button("CONNECT", key="esp32_live_connect", type="primary", icon=":material/usb:"):
        try:
            connection = serial.Serial(selected.device, baudrate=115200, timeout=0.05)
            st.session_state["esp32_live_connection"] = connection
            st.session_state["esp32_live_connected_port"] = selected.device
            st.session_state["esp32_live_rows"] = []
            active = True
        except (serial.SerialException, OSError) as exc:
            st.error(f"Could not open {selected.device}. Close any serial monitor and retry. ({exc})")

    if not active:
        return

    rows = st.session_state.setdefault("esp32_live_rows", [])
    required = {"uptime_ms", "temperature_c", "relative_humidity_percent", "soil_moisture_adc"}
    try:
        for _ in range(40):
            if not connection.in_waiting:
                break
            raw_text = connection.readline().decode("utf-8-sig", errors="replace").strip()
            if not raw_text:
                continue
            st.session_state["esp32_live_last_raw"] = raw_text[:300]
            try:
                record = json.loads(raw_text)
            except json.JSONDecodeError:
                continue
            if isinstance(record, dict) and required.issubset(record) and ("light_sensor_adc" in record or "light_lux" in record):
                rows.append(record)
        del rows[:-120]
    except (serial.SerialException, OSError) as exc:
        connection.close()
        st.session_state.pop("esp32_live_connection", None)
        st.session_state.pop("esp32_live_connected_port", None)
        st.error(f"Sensor connection lost: {exc}")
        return

    if not rows:
        last_raw = st.session_state.get("esp32_live_last_raw")
        if last_raw:
            st.warning("Serial data is arriving, but it has not matched the expected sensor JSON fields. Last line received:")
            st.code(last_raw, language="text")
            st.caption("Send one JSON object per line at 115200 baud with uptime_ms, temperature_c, relative_humidity_percent, soil_moisture_adc, and light_lux.")
        else:
            st.caption("Connected, but no serial bytes have arrived yet. Upload the JSON sketch, then disconnect and reconnect this port.")
        return

    live = pd.DataFrame(rows)
    latest = live.iloc[-1]
    soil_raw = float(latest["soil_moisture_adc"])
    dry_ref, wet_ref = 3200, 1600
    soil_percent = float(np.clip((dry_ref - soil_raw) * 100.0 / (dry_ref - wet_ref), 0.0, 100.0))

    st.markdown('<div class="sensor-group-label">AIR CONDITIONS</div>', unsafe_allow_html=True)
    air_cols = st.columns(2, gap="medium")
    temperature_value = f"{latest['temperature_c']:.1f} °C" if pd.notna(latest["temperature_c"]) else "—"
    humidity_value = f"{latest['relative_humidity_percent']:.1f}%" if pd.notna(latest["relative_humidity_percent"]) else "—"
    sensor_reading_card(air_cols[0], "Temperature", temperature_value, '<svg viewBox="0 0 64 64"><path d="M25 37V14a8 8 0 0 1 16 0v23a14 14 0 1 1-16 0Z"/><path d="M33 20v27m0 0a5 5 0 1 0 0 10 5 5 0 0 0 0-10Zm8-29h7m-7 9h5"/></svg>')
    sensor_reading_card(air_cols[1], "Humidity", humidity_value, '<svg viewBox="0 0 64 64"><path d="M32 7S14 29 14 41a18 18 0 0 0 36 0C50 29 32 7 32 7Z"/><path d="M24 43a8 8 0 0 0 8 8"/></svg>')
    st.markdown('<div class="sensor-group-label sensor-group-lower">SOIL & LIGHT</div>', unsafe_allow_html=True)
    field_cols = st.columns(2, gap="medium")
    sensor_reading_card(field_cols[0], "Soil moisture", f"{soil_percent:.1f}%", '<svg viewBox="0 0 64 64"><path d="M32 49V23m0 12c-1-10-8-15-19-15 0 11 6 17 19 17Zm0-8c2-11 9-16 20-15-1 11-7 17-20 17Z"/><path d="M10 51h44M15 57h34"/></svg>')
    light_is_lux = "light_lux" in latest.index and pd.notna(latest.get("light_lux"))
    light_adc = int(latest["light_sensor_adc"]) if not light_is_lux and "light_sensor_adc" in latest.index and pd.notna(latest.get("light_sensor_adc")) else None
    if light_is_lux:
        light_value = f"{float(latest['light_lux']):.1f} lux"
    else:
        light_value = "—" if light_adc is None else "SATURATED" if light_adc >= 4090 else str(light_adc)
        if light_adc is not None and light_adc >= 4090:
            st.warning("The light input is at the ADC maximum (4095). Connect the module's AO (analog output), not DO, to ESP32 GPIO 2 and share GND. Keep GPIO 2 within the ESP32-C3 ADC measurement range (about 0–2.5 V with high attenuation). If AO can exceed that, add a voltage divider; never feed 5 V directly into GPIO 2.")
    sensor_reading_card(field_cols[1], "Light" if light_is_lux else "Light ADC", light_value, '<svg viewBox="0 0 64 64"><circle cx="32" cy="32" r="11"/><path d="M32 5v9m0 36v9M5 32h9m36 0h9M13 13l7 7m24 24 7 7m0-38-7 7m-24 24-7 7"/></svg>')
    st.caption(f"Live sensor connection · {len(live)} recent readings received")


st.markdown("""<style>
.sensor-hero{display:grid;grid-template-columns:minmax(0,1fr) 245px;align-items:center;gap:1rem;overflow:hidden;padding:clamp(1.5rem,3vw,2.4rem);margin:.25rem 0 1.45rem;border:1px solid #d5e8dc;border-radius:26px;background:radial-gradient(ellipse at 88% 15%,rgba(105,173,128,.28),transparent 34%),linear-gradient(122deg,#eef8f5,#e6f3e8 65%,#d9eddf);box-shadow:0 16px 40px rgba(28,76,54,.1)}
.sensor-kicker{font-size:.7rem;letter-spacing:.16em;font-weight:780;color:#37805b;text-transform:uppercase;margin-bottom:.65rem}
.sensor-hero h1{font-size:clamp(1.9rem,3.4vw,2.8rem);line-height:1.08;letter-spacing:-.04em;color:#123d2e;margin:0;font-weight:800}
.sensor-hero p{color:#526b5e;font-size:1rem;line-height:1.6;max-width:650px;margin:.8rem 0 0}
.sensor-art{width:100%;height:150px;display:block}
div[data-testid="stVerticalBlockBorderWrapper"]{border-radius:20px;border-color:#dbe8df;background:linear-gradient(145deg,#fff,#f8fbf8);box-shadow:0 10px 28px rgba(32,67,49,.06)}
.reading-card{height:108px;box-sizing:border-box;display:flex;align-items:center;justify-content:space-between;gap:1rem;padding:1rem 1.1rem;border:1px solid #dce9e0;border-radius:17px;background:linear-gradient(145deg,#fff 0%,#f6faf7 100%);box-shadow:0 7px 20px rgba(32,67,49,.055);transition:transform .18s ease,box-shadow .18s ease}
.reading-card:hover{transform:translateY(-2px);box-shadow:0 12px 25px rgba(32,67,49,.1)}
.reading-copy{display:flex;flex-direction:column;gap:.5rem;min-width:0}
.reading-copy span{color:#527061;font-size:.86rem;font-weight:650}
.reading-copy strong{color:#153f2f;font-size:clamp(1.55rem,2.2vw,2rem);line-height:1.05;letter-spacing:-.035em;white-space:nowrap}
.reading-icon{width:58px;height:58px;flex:0 0 58px;display:grid;place-items:center;border-radius:17px;background:linear-gradient(145deg,#e8f4eb,#d8ebdd);color:#347b53}
.reading-icon svg{width:39px;height:39px;fill:none;stroke:currentColor;stroke-width:3;stroke-linecap:round;stroke-linejoin:round}
.sensor-group-label{margin:.35rem 0 .65rem;color:#527765;font-size:.68rem;font-weight:800;letter-spacing:.15em}
.sensor-group-lower{margin-top:1.35rem}
@media(max-width:720px){.sensor-hero{grid-template-columns:1fr;padding:1.35rem}.sensor-art{height:105px;max-width:300px;margin:0 auto}}
</style>
<section class="sensor-hero"><div><div class="sensor-kicker">FIELD INTELLIGENCE · LIVE MONITORING</div><h1>FIELD SENSORS</h1><p>Track temperature, humidity, soil moisture and light from your ESP32-C3 sensor node.</p></div><svg class="sensor-art" viewBox="0 0 300 180" role="img" aria-label="Sensor monitoring crop rows"><defs><linearGradient id="sensorPlot" x2="0" y2="1"><stop stop-color="#9fcd86"/><stop offset="1" stop-color="#367c55"/></linearGradient></defs><rect x="10" y="10" width="280" height="160" rx="24" fill="#d9ece0"/><path d="M28 112 Q150 80 272 112 V155 H28Z" fill="url(#sensorPlot)"/><path d="M42 123 Q150 95 258 123 M39 139 Q150 110 261 139 M39 154 Q150 125 261 154" fill="none" stroke="#e7d991" stroke-width="5"/><path d="M150 39v36m-22-28h44m-38 0-14-9m14 9 14-9m22 9 14-9m-14 9-14-9" fill="none" stroke="#20523c" stroke-width="4" stroke-linecap="round"/><circle cx="128" cy="47" r="5" fill="#347a52"/><circle cx="172" cy="47" r="5" fill="#347a52"/><path d="M150 76 139 99h22Z" fill="#73b96b" opacity=".7"/><circle cx="150" cy="77" r="7" fill="#fff" stroke="#347a52" stroke-width="3"/></svg></section>""", unsafe_allow_html=True)

with st.container(border=True):
    st.subheader("Live sensor readings")
    live_serial_monitor()

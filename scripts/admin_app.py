import base64
from datetime import datetime
import requests
import streamlit as st

st.set_page_config(page_title="Surf Temp Admin Logger", page_icon="🌡️", layout="centered")
st.title("🌡️ Manual Reading Logger")

# --- Simple PIN Gate ---
ADMIN_PIN = st.secrets.get("ADMIN_PIN", "1234")
pin = st.text_input("Enter PIN", type="password")
if pin != ADMIN_PIN:
    st.info("Enter your admin PIN to log a reading.")
    st.stop()

# --- Form (same layout as the old sidebar) ---
with st.form("log_reading", clear_on_submit=True):
    spot = st.selectbox("Spot", ["Elandsbaai", "Yzerfontein", "Melkbosstrand"])
    temp = st.number_input("Water Temp (°C)", min_value=5.0, max_value=30.0, value=18.0, step=0.1, format="%.1f")
    col1, col2 = st.columns(2)
    with col1:
        date_val = st.date_input("Date", value=datetime.now().date())
    with col2:
        time_val = st.text_input("Time (HH:MM)", value=datetime.now().strftime("%H:%M"))
    source = st.selectbox("Source", ["thermometer", "lifeguard", "buoy", "other"])
    notes = st.text_input("Notes (optional)")
    submitted = st.form_submit_button("Save Reading to GitHub", use_container_width=True)

if submitted:
    token = st.secrets["GITHUB_TOKEN"]
    repo = "PotbellySurf/potbelly-surf-nowcaster"
    path = "data/manual/manual_readings.csv"
    url = f"https://api.github.com/repos/{repo}/contents/{path}"
    headers = {
        "Authorization": f"Bearer {token}",
        "Accept": "application/vnd.github+json",
    }

    # 1. Fetch current file content & SHA
    r = requests.get(url, headers=headers, timeout=15)
    if r.status_code != 200:
        st.error(f"Could not load CSV from GitHub: {r.status_code} {r.text}")
        st.stop()

    data = r.json()
    sha = data["sha"]
    content = base64.b64decode(data["content"]).decode("utf-8")

    # 2. Format date as M/D/YY to match existing CSV rows
    date_str = f"{date_val.month}/{date_val.day}/{str(date_val.year)[-2:]}"
    clean_notes = notes.replace(",", " ").strip()
    new_row = f"{date_str},{time_val.strip()},{spot},{temp:.1f},{source},{clean_notes}"

    updated_content = content.rstrip("\n") + "\n" + new_row + "\n"
    encoded = base64.b64encode(updated_content.encode("utf-8")).decode("utf-8")

    # 3. Commit back to GitHub
    payload = {
        "message": f"Log {spot} {temp:.1f}°C ({date_str} {time_val.strip()})",
        "content": encoded,
        "sha": sha,
        "branch": "main",
    }
    put_r = requests.put(url, headers=headers, json=payload, timeout=15)
    if put_r.status_code in (200, 201):
        st.success(f"Saved permanently: `{new_row}`")
        st.caption("Your public dashboard will update in ~15–30 seconds.")
    else:
        st.error(f"Commit failed: {put_r.status_code} {put_r.text}")

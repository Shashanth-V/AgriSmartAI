"""A 'Use my current location' button: asks the browser (phone GPS or Wi-Fi) where the device is.

Browsers only share location on https:// pages or on this computer (localhost), and only
after the user allows it. Every failure comes back as a plain message for the page to show.
"""
from __future__ import annotations

import streamlit as st

HTML = """<div class="geo"><button type="button"></button><span class="status"></span></div>"""

CSS = """
.geo { display: flex; align-items: center; gap: 0.75rem; flex-wrap: wrap; font-family: inherit; }
.geo button {
  font: inherit; padding: 0.6rem 1.1rem; min-height: 2.75rem; border-radius: 0.75rem; font-weight: 600; cursor: pointer;
  border: 1px solid var(--st-primary-color); background: var(--st-primary-color); color: white;
}
.geo button:hover { filter: brightness(1.08); }
.geo button:focus-visible { outline: 3px solid var(--st-text-color); outline-offset: 2px; }
.geo button:disabled { opacity: 0.6; cursor: wait; }
.geo .status { color: var(--st-text-color); opacity: 0.8; font-size: 0.9rem; }
"""

JS = """
export default function(component) {
  const { data, setTriggerValue, parentElement } = component;
  const button = parentElement.querySelector("button");
  const status = parentElement.querySelector(".status");
  button.textContent = data.label;
  button.onclick = () => {
    if (!window.isSecureContext) { setTriggerValue("error", "insecure"); return; }
    if (!navigator.geolocation) { setTriggerValue("error", "unsupported"); return; }
    button.disabled = true;
    status.textContent = data.finding;
    navigator.geolocation.getCurrentPosition(
      (pos) => {
        button.disabled = false;
        status.textContent = "";
        setTriggerValue("location", {
          lat: pos.coords.latitude, lon: pos.coords.longitude, accuracy: pos.coords.accuracy
        });
      },
      (err) => {
        button.disabled = false;
        status.textContent = "";
        setTriggerValue("error", err.code === 1 ? "denied" : err.code === 2 ? "unavailable" : "timeout");
      },
      { enableHighAccuracy: true, timeout: 20000, maximumAge: 300000 }
    );
  };
}
"""

ERRORS = {
    "insecure": ("Your browser only shares location on a secure (https) page or on the computer running the app. "
                 "Upload a phone photo of the field, or search for your village instead."),
    "unsupported": "This browser can't share its location. Upload a photo of the field or search for your village.",
    "denied": ("Location permission was refused. Allow location for this page in your browser settings, "
               "or search for your village instead."),
    "unavailable": "Your device couldn't find its location. Turn on GPS or location services and try again.",
    "timeout": "Finding your location took too long. Try again outdoors, or search for your village instead.",
}

_component = st.components.v2.component("agrismart_geolocation", html=HTML, css=CSS, js=JS)


def location_button(key: str = "device_location") -> tuple[dict | None, str | None]:
    """(location dict with lat, lon, accuracy, error message). Each is set only on the run after it happens."""
    result = _component(key=key, data={"label": "📍 Use my current location", "finding": "Finding your location..."},
                        on_location_change=lambda: None, on_error_change=lambda: None)
    location = getattr(result, "location", None)
    error = getattr(result, "error", None)
    message = ERRORS.get(error, ERRORS["unavailable"]) if error else None
    return (location if isinstance(location, dict) else None), message

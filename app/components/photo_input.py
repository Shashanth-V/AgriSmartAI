"""One photo input for every page: upload a file or take a photo with the device camera."""
from __future__ import annotations

import streamlit as st

from agrismart.disease.images import UPLOAD_EXTENSIONS

UPLOAD, CAMERA = "📁 Upload a photo", "📷 Take a photo now"


def photo_input(key: str, upload_label: str, camera_label: str, help_text: str = "") -> tuple[str, bytes] | None:
    """(file name, bytes) of the chosen photo, or None."""
    mode = st.segmented_control("How do you want to add the photo?", [UPLOAD, CAMERA], default=UPLOAD, required=True,
                                key=f"{key}_mode", label_visibility="collapsed")
    if mode != CAMERA:
        upload = st.file_uploader(upload_label, type=UPLOAD_EXTENSIONS, accept_multiple_files=False,
                                  key=f"{key}_upload", help=help_text or None)
    else:
        upload = st.camera_input(camera_label, key=f"{key}_camera", help=help_text or None)
    if not upload:
        return None
    return upload.name or "camera.jpg", upload.getvalue()

"""Plant health tab: photo -> is it a plant? -> which plant? -> which disease? -> what to do."""
from __future__ import annotations

import streamlit as st

from agrismart.disease import ImageRejected, load_upload
from agrismart.disease.knowledge import info as disease_info
from agrismart.disease.leaf_check import Verdict
from agrismart.utils.text import pretty_label
from components import ui
from components.photo_input import photo_input
from components.resources import disease_advice, disease_detector


def _supported(detector) -> None:
    st.subheader("Check a leaf for disease")
    by_plant = detector.diseases_by_plant()
    n_diseases = sum(1 for c in detector.classes if not c.lower().endswith("healthy"))
    st.caption(f"Checks leaves of {len(by_plant)} plants for {n_diseases} diseases, then tells you what to do.")
    with st.expander("Which plants and diseases can it check?"):
        for plant, conditions in sorted(by_plant.items()):
            st.markdown(f"- **{plant}**: {', '.join(sorted(conditions))}")


def _steps(result, has_plant_check: bool) -> bool:
    """Show the checks in order. Returns True if a diagnosis with advice should follow."""
    if result.verdict is Verdict.NOT_PLANT:
        st.error(f"❌ {result.message}")
        return False
    if has_plant_check:
        st.markdown(f"✅ **Step 1: it's a plant** ({result.plant_probability:.0%} sure)")
    if result.verdict is Verdict.NOT_SUPPORTED:
        st.warning(f"⚠️ {result.message}")
        return False
    st.markdown(f"✅ **Step 2: plant: {result.plant}** ({result.plant_confidence:.0%} sure)")
    if result.verdict is Verdict.UNSURE:
        st.warning(result.message)
    title = "Best guess" if result.verdict is Verdict.UNSURE else "Step 3: condition"
    st.metric(title, result.condition, f"{result.confidence:.0%} confidence", delta_color="off",
              delta_arrow="off")
    if result.alternatives:
        st.write("Other possibilities:")
        for label, prob in result.alternatives:
            st.write(f"- {pretty_label(label)}: {prob:.0%}")
    if result.verdict is Verdict.UNSURE:
        st.caption("No treatment advice is shown for uncertain results. Upload a clearer photo to get advice.")
        return False
    return True


def _about(result) -> None:
    facts = disease_info(result.label)
    if result.is_healthy or facts is None:
        st.success("The leaf looks healthy. Keep checking your plants every week.")
        return
    if facts.urgent:
        st.error("⚠️ This one spreads fast or can't be cured. Act today: remove affected plants and protect the rest.")
    st.markdown(f"**What it is:** {facts.cause}.  \n**Check for:** {facts.look_for}.")


def render() -> None:
    detector, error = disease_detector()
    if error:
        st.error(error)
        return
    _supported(detector)
    if not detector.has_leaf_check:
        st.warning("The leaf check file (models/leaf_reference.npy) is missing or doesn't match the model, so photos "
                   "that aren't leaves can't be filtered out. Run `python scripts/build_leaf_reference.py`.")

    input_col, tips_col = st.columns([3, 2])
    with input_col.container(border=True):
        photo = photo_input("leaf_photo", "Upload a leaf photo", "Take a photo of the leaf")
    with tips_col.container(border=True):
        st.markdown("**For the best result**\n- Photograph one leaf, close up\n- Use good daylight, without blur\n"
                    "- Let the leaf fill most of the picture")
    if not photo:
        return
    try:
        img = load_upload(*photo)
    except ImageRejected as e:
        st.error(str(e))
        return

    with st.spinner("Checking the photo..."):
        result = detector.diagnose(img)
    left, right = st.columns(2)
    with left:
        st.image(img, width="stretch")
    with right.container(border=True):
        if not _steps(result, detector.has_plant_check):
            return
        _about(result)
    st.subheader("AI advisor")
    with st.spinner("Getting advice..."):
        advice = disease_advice(result.label, round(result.confidence, 2))
    ui.advice_card(advice)

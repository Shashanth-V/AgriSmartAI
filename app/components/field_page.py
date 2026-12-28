"""'What to grow' tab: no soil test needed. Location -> weather and soil -> crops to plant -> watering this week."""
from __future__ import annotations

import hashlib
from datetime import date

import pandas as pd
import streamlit as st

from agrismart.config import FIELD_TOP_CROPS
from agrismart.field import planner
from agrismart.field.http import ServiceError
from agrismart.field.location import Location, gps_from_photo, parse_coordinates, search_places
from agrismart.field.soil import SOIL_TYPES, TEXTURE_WORDS, soil_from_type
from agrismart.field.suitability import CropScore, describe_score, months_label
from agrismart.field.water import ACRE_M2, LAST_SOAKED, STAGES, weekly_plan
from agrismart.field.weather import describe
from components import ui
from components.geolocation import location_button
from components.photo_input import photo_input
from components.resources import field_advice

LOCATION_KEY = "field_location"
PHOTO_KEY = "field_photo_digest"
SOURCE_WORDS = {"photo": "from your photo", "device": "from your device", "search": "from your search",
                "typed": "from the coordinates you typed"}
SOIL_MAP, SOIL_UNKNOWN = "Use the soil map (recommended)", "I don't know"


def _set_location(location: Location) -> None:
    """Remember the place, and redraw so the location inputs fold away."""
    if st.session_state.get(LOCATION_KEY) != location:
        st.session_state[LOCATION_KEY] = location
        st.rerun()


@st.cache_data(ttl=3600, show_spinner=False)
def _search(query: str):
    return search_places(query)


def _location_inputs() -> None:
    left, right = st.columns(2, gap="large")
    with left:
        st.markdown("**Photo of your field**")
        photo = photo_input("field_photo", "Upload a photo taken in the field",
                            "Take a photo of the field",
                            "Phone photos taken with location turned on carry the place where they were taken.")
        if photo:
            digest = hashlib.sha1(photo[1]).hexdigest()
            if st.session_state.get(PHOTO_KEY) != digest:   # only act on a new photo
                st.session_state[PHOTO_KEY] = digest
                gps = gps_from_photo(photo[1])
                st.session_state[PHOTO_KEY + "_no_gps"] = gps is None
                if gps:
                    _set_location(Location(*gps, source="photo"))
            if st.session_state.get(PHOTO_KEY + "_no_gps"):
                st.info("This photo has no location saved in it (camera photos taken in the browser never do, and "
                        "some phones remove it when sharing). Use your current location or search for your village.")
    with right:
        st.markdown("**Or use where you are now**")
        device, error = location_button()
        if device:
            _set_location(Location(round(device["lat"], 6), round(device["lon"], 6), "device"))
        if error:
            st.warning(error)
        st.markdown("**Or search for your village or town**")
        query = st.text_input("Village, town or district", key="field_search", placeholder="e.g. Mandya",
                              label_visibility="collapsed")
        if query.strip():
            try:
                places = _search(query.strip())
            except ServiceError as e:
                st.warning(str(e))
                places = []
            if places:
                choice = st.selectbox("Pick the right place", places, format_func=lambda p: p.name, key="field_place")
                if st.button("Use this place", key="field_use_place"):
                    _set_location(choice.to_location())
            elif query.strip():
                st.caption("No place found with that name. Try the nearest town or district, or type coordinates.")
        with st.expander("Type the coordinates instead"):
            text = st.text_input("Latitude, longitude", key="field_coords", placeholder="12.52, 76.90")
            if st.button("Use these coordinates", key="field_use_coords"):
                coords = parse_coordinates(text)
                if coords:
                    _set_location(Location(*coords, source="typed"))
                else:
                    st.warning("Those don't look like coordinates. Type them like 12.52, 76.90")


def _step_one() -> None:
    st.subheader("Step 1: Where is your field?")
    if st.session_state.get(LOCATION_KEY) is None:
        st.caption("No soil test needed. The app looks up your field's weather and soil from its location, "
                   "then suggests what to grow and how much to water.")
        box = st.container(border=True)
    else:
        box = st.expander("Change the location")
    with box:
        _location_inputs()


def _weather_and_soil(data: planner.FieldData):
    st.subheader("Step 2: Weather and soil")
    now = data.forecast.current
    text, icon = describe(now.weather_code)
    cols = st.columns(4)
    cols[0].metric("Now", f"{icon} {now.temperature:.0f}°C", text, delta_color="off", delta_arrow="off", border=True)
    cols[1].metric("Humidity", f"{now.humidity:.0f}%", border=True, height="stretch")
    week_rain = sum(d.rain for d in data.forecast.days)
    cols[2].metric("Rain in next 7 days", f"{week_rain:.0f} mm", border=True, height="stretch")
    cols[3].metric("Wind", f"{now.wind_speed:.0f} km/h", border=True, height="stretch")
    ui.forecast_strip(data.forecast.days)

    st.markdown("**Soil**")
    options = ([SOIL_MAP] if data.soil else [SOIL_UNKNOWN]) + [t.name for t in SOIL_TYPES]
    if data.soil_message:
        st.info(data.soil_message)
    choice = st.selectbox("Soil", options, key="field_soil_choice",
                          help="If you know your soil type, choosing it can be more accurate than the 250 m soil map.",
                          label_visibility="collapsed")
    if choice == SOIL_MAP:
        soil = data.soil
    elif choice == SOIL_UNKNOWN:
        soil = None
    else:
        soil_type = next(t for t in SOIL_TYPES if t.name == choice)
        soil = soil_from_type(soil_type)
        st.caption(f"{soil_type.name}: {soil_type.hint}.")
    if soil:
        cols = st.columns(3)
        cols[0].metric("pH", f"{soil.ph:.1f}" if soil.ph is not None else "?", soil.ph_label, delta_color="off",
                       delta_arrow="off", border=True)
        texture = soil.texture or soil.texture_group or "?"
        cols[1].metric("Texture", texture.capitalize(), TEXTURE_WORDS.get(soil.texture_group, ""), delta_color="off",
                       delta_arrow="off", border=True)
        if soil.organic_carbon is not None:
            cols[2].metric("Organic carbon", f"{soil.organic_carbon:.2f}%", f"{soil.fertility_label} fertility",
                           delta_color="off", delta_arrow="off", border=True)
        where = f", from a point {soil.distance_km:g} km away (the exact spot isn't mapped)" if soil.distance_km else ""
        st.caption(f"Source: {soil.source}{where}. Nitrogen, phosphorus and potassium need a soil test "
                   "(free with India's Soil Health Card); if you have one, use the 'I have a soil test' tab too.")
    else:
        st.caption("Without soil details, crops are judged on weather only.")
    return soil


def _crop_card(col, r: CropScore, irrigated: bool, today: date) -> None:
    with col.container(border=True, height="stretch"):
        st.markdown(f"#### {r.label}")
        st.progress(min(max(r.score, 0.0), 1.0), text=f"**{describe_score(r.score)}** match ({r.score:.0%})")
        st.caption(f"{r.crop.group} · plant now, harvest season {months_label(today, r.season_days)} "
                   f"(~{r.season_days} days)" if not r.crop.perennial else r.crop.group)
        for line in r.good:
            st.markdown(f"✅ {line}")
        for line in r.problems:
            st.markdown(f"⚠️ {line}")
        if irrigated and r.irrigation >= 10:
            st.caption(f"💧 Watering over the season: about {r.irrigation:.0f} mm "
                       f"({r.irrigation * ACRE_M2 / 1000:,.0f} thousand litres per acre)")
        start, best = r.best_start
        if start:
            st.caption(f"📅 Even better if planted in {start:%B} ({best:.0%})")


def _recommendations(data: planner.FieldData, soil,
                     today: date) -> tuple[list[CropScore], bool, planner.Recommendations]:
    st.subheader("Step 3: What to grow")
    irrigated = st.toggle("I can water my field (well, borewell, canal or tank)", key="field_irrigated")
    with st.spinner("Checking 65 crops against the last 5 years of weather here..."):
        recs = planner.recommend(data, soil, today)
    ranked = recs.for_mode(irrigated)
    seasonal = [r for r in ranked if not r.crop.perennial]
    picks = [r for r in seasonal if r.score >= 0.4][:FIELD_TOP_CROPS]
    if picks:
        st.markdown(f"**Crops to plant now{' with watering' if irrigated else ' on rain alone'}**")
        for i in range(0, len(picks), 3):
            cols = st.columns(3)
            for col, r in zip(cols, picks[i:i + 3], strict=False):
                _crop_card(col, r, irrigated, today)
    else:
        st.warning("Few crops will grow on rain alone if planted now: the next months are usually too dry here. "
                   "See the best time to plant below, or turn on 'I can water my field'.")
    if not irrigated:
        extra = recs.extra_with_water(4)
        if extra:
            st.info("If you can water your field, these also do well now: "
                    + ", ".join(f"{r.label} ({r.score:.0%})" for r in extra) + ".")
    if recs.rain_season and recs.rain_season[0] != today.replace(day=1):
        month, best = recs.rain_season
        st.info(f"📅 **Best time to plant on rain alone: {month:%B}.** Good crops then: "
                + ", ".join(f"{c.label} ({s:.0%})" for c, s in best) + ".")

    trees = [r for r in ranked if r.crop.perennial and r.score >= 0.4]
    with st.expander(f"🌳 Fruit and plantation trees that suit this place ({len(trees)})"):
        if trees:
            st.dataframe(pd.DataFrame([{"Tree": r.label, "Suitability": f"{r.score:.0%}",
                                        "Rating": describe_score(r.score),
                                        "Notes": "; ".join(r.problems) or "; ".join(r.good)} for r in trees]),
                         hide_index=True, width="stretch")
        else:
            st.caption("None of the trees in the list suit this climate well.")
    with st.expander("All 65 crops and when to plant them"):
        table = []
        for r in ranked:
            start, best = r.best_start
            table.append({"Crop": r.label, "Group": r.crop.group, "Plant now": f"{r.score:.0%}",
                          "Best month": f"{start:%B} ({best:.0%})" if start else "now",
                          "Main problem now": r.problems[0] if r.problems else ""})
        st.dataframe(pd.DataFrame(table), hide_index=True, width="stretch")
    st.caption("Scores use the FAO EcoCrop method: each crop's temperature, rain and soil needs, checked against "
               "what the weather did here over the same months in each of the last 5 years. They don't account for "
               "pests, markets or local varieties, so check your plan with your local agriculture office.")
    return picks, irrigated, recs


def _watering(data: planner.FieldData, soil, suggested, all_crops) -> None:
    st.subheader("Step 4: Watering this week")
    labels = [c.label for c in all_crops]
    default = labels.index(suggested.label) if suggested else 0
    left, right = st.columns(2)
    # The key follows the suggestion, so the default updates when the suggestions change.
    crop_label = left.selectbox("Crop in your field (or the one you plan to grow)", labels, index=default,
                                key=f"field_water_crop_{suggested.key if suggested else ''}")
    stage = right.selectbox("Growth stage", list(STAGES), index=1, key="field_water_stage")
    soaked = st.selectbox("When was the field last soaked by good rain or watering?", list(LAST_SOAKED),
                          key="field_last_soaked")
    crop = next(c for c in all_crops if c.label == crop_label)
    plan = weekly_plan(data.forecast, crop, stage, soil.texture_group if soil else None, LAST_SOAKED[soaked])
    if plan.water_mm > 0:
        st.success(f"**Water about {plan.litres_per_acre:,.0f} litres per acre this week** ({plan.water_mm:.0f} mm, "
                   f"{plan.water_mm:.0f} litres per square metre), in {plan.waterings} watering"
                   f"{'s' if plan.waterings != 1 else ''}.")
    else:
        st.success("**No watering needed this week** if the forecast holds.")
    st.caption(f"{crop.name} at this stage uses about {plan.crop_use:.0f} mm this week; "
               f"{plan.rain:.0f} mm of rain is forecast, of which about {plan.effective_rain:.0f} mm "
               "reaches the roots.")
    st.dataframe(pd.DataFrame([{
        "Day": f"{d.day:%a %d %b}", "Rain": f"{d.rain:.1f} mm ({d.rain_chance:.0f}%)",
        "Crop uses": f"{d.crop_use:.1f} mm", "What to do": d.note,
        "Litres per acre": f"{d.litres_per_acre:,.0f}" if d.water_mm else "",
    } for d in plan.days]), hide_index=True, width="stretch")
    for tip in plan.tips:
        st.markdown(f"- {tip}")


def render() -> None:
    _step_one()
    location: Location | None = st.session_state.get(LOCATION_KEY)
    if location is None:
        st.info("Add a photo of your field, use your current location, or search for your village to start.")
        return

    today = date.today()
    with st.spinner("Looking up the weather and soil for your field (the soil map can take up to a minute)..."):
        try:
            data = planner.gather(location, today)
        except ServiceError as e:
            st.error(f"{e} The crop suggestions need the weather data, so they can't be shown right now.")
            return
    place = data.place or "Your field"
    st.markdown(f"📍 **{place}** · {location.coords} · {SOURCE_WORDS.get(location.source, '')}")
    st.map(pd.DataFrame({"lat": [location.lat], "lon": [location.lon]}), zoom=10, height=200, color="#2F7D3B", size=350)

    soil = _weather_and_soil(data)
    picks, irrigated, recs = _recommendations(data, soil, today)
    with_water = recs.extra_with_water(4) if not irrigated else []
    suggested = (picks or with_water or [None])[0]
    _watering(data, soil, suggested.crop if suggested else None, planner.crops())

    st.subheader("AI advisor")
    with st.spinner("Getting advice..."):
        advice = field_advice(planner.summary_for_advisor(data, soil, picks[:4], irrigated, today,
                                                          with_water, recs.rain_season))
    ui.advice_card(advice)

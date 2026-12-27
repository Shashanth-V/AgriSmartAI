"""Plain-language facts about each disease the model knows, used for offline advice.

Treatments name widely approved active ingredients only. Product rules differ by country and
crop, so the advice always says to follow the label and check with a local extension officer.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class DiseaseInfo:
    cause: str
    look_for: str
    organic: str
    chemical: str
    prevention: str
    urgent: bool = False


_EARLY_BLIGHT = DiseaseInfo(
    "a fungus (Alternaria)",
    "brown spots with rings like a target, on older, lower leaves first; leaves then yellow and drop",
    "remove spotted lower leaves; mulch so soil doesn't splash onto leaves; neem or copper sprays slow it",
    "mancozeb, chlorothalonil or azoxystrobin, sprayed every 7-10 days while the weather stays humid",
    "rotate with non-related crops for 2-3 years, water at the base, feed the crop well (weak plants suffer most)",
)
_LATE_BLIGHT = DiseaseInfo(
    "a water mould (Phytophthora infestans)",
    "dark, wet-looking patches that spread fast, often with white mould under the leaf in damp weather",
    "remove and destroy infected plants at once (don't compost them); copper sprays protect healthy plants",
    "metalaxyl + mancozeb or cymoxanil + mancozeb as soon as it appears; mancozeb alone to protect before it does",
    "plant certified disease-free seed or seedlings, space plants for air flow, avoid evening watering, "
    "destroy leftover plants and volunteer potatoes",
    urgent=True,
)
_BACTERIAL_SPOT = DiseaseInfo(
    "bacteria (Xanthomonas)",
    "many small, dark, wet-looking spots, sometimes with a yellow edge; spots on fruit are rough and raised",
    "remove infected leaves; copper sprays slow the spread; don't work among wet plants",
    "copper hydroxide or copper oxychloride, often mixed with mancozeb",
    "use disease-free seed (hot-water treated) and healthy seedlings, avoid overhead watering, rotate crops",
)

DISEASES: dict[str, DiseaseInfo] = {
    "Apple___Apple_scab": DiseaseInfo(
        "a fungus (Venturia inaequalis)",
        "olive-green to black, velvety spots on leaves and rough dark scabs on fruit",
        "rake up and destroy fallen leaves; prune for air flow; sulphur sprays in spring",
        "captan, mancozeb or myclobutanil from bud break to petal fall, repeated after rain",
        "plant scab-resistant varieties, clear fallen leaves every autumn"),
    "Apple___Black_rot": DiseaseInfo(
        "a fungus (Botryosphaeria obtusa)",
        "small purple spots that grow into brown 'frog-eye' rings; rotting fruit; sunken bark cankers",
        "cut out dead branches and cankers; remove shrivelled fruit left on the tree",
        "captan or mancozeb during the growing season",
        "prune out dead wood every winter and keep the orchard clean"),
    "Apple___Cedar_apple_rust": DiseaseInfo(
        "a rust fungus that lives part of its life on juniper (cedar) trees",
        "bright yellow-orange spots on the upper leaf, with small cups underneath",
        "remove nearby junipers if possible; sulphur sprays protect new leaves",
        "myclobutanil or mancozeb from pink bud to a few weeks after petal fall",
        "plant rust-resistant apple varieties; keep apples away from juniper"),
    "Cherry_(including_sour)___Powdery_mildew": DiseaseInfo(
        "a fungus (Podosphaera)",
        "white, powdery patches on young leaves and shoots; leaves curl",
        "prune for air flow; sulphur or potassium bicarbonate sprays; neem oil",
        "myclobutanil or other approved mildew fungicides",
        "avoid too much nitrogen fertilizer and crowded branches"),
    "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot": DiseaseInfo(
        "a fungus (Cercospora zeae-maydis)",
        "long, narrow grey-brown patches with straight sides, running between the leaf veins",
        "rotate away from maize for a year; bury or remove crop leftovers",
        "azoxystrobin or pyraclostrobin (+ a triazole) around tasselling if lower leaves are badly hit",
        "grow tolerant hybrids, rotate crops, avoid planting maize after maize"),
    "Corn_(maize)___Common_rust_": DiseaseInfo(
        "a rust fungus (Puccinia sorghi)",
        "small, raised, reddish-brown powdery bumps on both sides of the leaf",
        "usually mild; remove badly hit lower leaves",
        "mancozeb, propiconazole or azoxystrobin if it appears early and spreads fast",
        "grow rust-resistant hybrids and plant at the recommended time"),
    "Corn_(maize)___Northern_Leaf_Blight": DiseaseInfo(
        "a fungus (Exserohilum turcicum)",
        "long, cigar-shaped grey-green to tan patches, 3-15 cm long",
        "rotate crops; bury crop leftovers after harvest",
        "propiconazole, azoxystrobin or mancozeb when the first patches appear before silking",
        "grow resistant hybrids, rotate with pulses or other crops"),
    "Grape___Black_rot": DiseaseInfo(
        "a fungus (Guignardia bidwellii)",
        "brown round leaf spots with a dark edge; berries turn black, hard and shrivelled",
        "remove shrivelled berries and infected leaves; open the canopy for air flow",
        "mancozeb or myclobutanil from early shoot growth until berries colour",
        "clean up mummified berries every winter; prune for good air flow"),
    "Grape___Esca_(Black_Measles)": DiseaseInfo(
        "a group of wood-rotting fungi inside the vine trunk",
        "'tiger-stripe' leaves (yellow or red between the veins, then dry); dark spots on berries",
        "there is no cure: cut out dead wood, remove badly affected vines",
        "no spray cures it; protect large pruning cuts with an approved wound sealant",
        "prune in dry weather, disinfect pruning tools, plant healthy nursery vines"),
    "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)": DiseaseInfo(
        "a fungus (Pseudocercospora vitis)",
        "dark red-brown, irregular spots on older leaves, which then dry and fall",
        "remove infected leaves; improve air flow by pruning",
        "mancozeb or copper oxychloride sprays",
        "keep the canopy open and remove fallen leaves"),
    "Orange___Haunglongbing_(Citrus_greening)": DiseaseInfo(
        "bacteria spread by a tiny insect, the Asian citrus psyllid",
        "blotchy yellow patches that aren't the same on both halves of the leaf; small, lopsided, bitter fruit",
        "no cure: remove and destroy infected trees so they don't spread it; control psyllids with neem oil",
        "imidacloprid or thiamethoxam to control psyllids, as the label allows",
        "buy disease-free plants from certified nurseries, check new shoots for psyllids, act together with neighbours",
        urgent=True),
    "Peach___Bacterial_spot": DiseaseInfo(
        "bacteria (Xanthomonas arboricola)",
        "small angular spots that fall out, leaving 'shot holes'; spots and cracks on fruit",
        "copper sprays at leaf fall and before buds open (copper can burn peach leaves in summer)",
        "copper products at the timings on the label; oxytetracycline where approved",
        "plant resistant varieties, avoid sandy wind-exposed sites, feed trees well"),
    "Pepper,_bell___Bacterial_spot": _BACTERIAL_SPOT,
    "Potato___Early_blight": _EARLY_BLIGHT,
    "Potato___Late_blight": _LATE_BLIGHT,
    "Squash___Powdery_mildew": DiseaseInfo(
        "a fungus (Podosphaera xanthii)",
        "white, flour-like powder on leaves, starting with older leaves",
        "remove the worst leaves; potassium bicarbonate, neem oil or a milk spray (1 part milk, 9 parts water)",
        "sulphur (not in very hot weather on squash), or other approved mildew fungicides",
        "grow tolerant varieties, space plants widely, water the soil, not the leaves"),
    "Strawberry___Leaf_scorch": DiseaseInfo(
        "a fungus (Diplocarpon earlianum)",
        "many small purple spots that join up, so the leaf looks burnt at the edges",
        "remove old and spotted leaves after harvest; renew old beds",
        "captan or other approved fungicides during flowering",
        "use healthy plants, avoid overhead watering, renew beds every 2-3 years"),
    "Tomato___Bacterial_spot": _BACTERIAL_SPOT,
    "Tomato___Early_blight": _EARLY_BLIGHT,
    "Tomato___Late_blight": _LATE_BLIGHT,
    "Tomato___Leaf_Mold": DiseaseInfo(
        "a fungus (Passalora fulva), common in humid weather and greenhouses",
        "pale yellow patches on top of the leaf and olive-green, velvety mould underneath",
        "improve air flow, remove lower leaves, lower the humidity; copper sprays",
        "chlorothalonil or mancozeb",
        "space and stake plants, ventilate greenhouses, grow resistant varieties"),
    "Tomato___Septoria_leaf_spot": DiseaseInfo(
        "a fungus (Septoria lycopersici)",
        "many small round spots with a dark edge and a grey centre with tiny black dots, on lower leaves first",
        "remove spotted lower leaves; mulch; copper sprays",
        "chlorothalonil or mancozeb every 7-10 days in wet weather",
        "rotate crops for 2-3 years, water at the base, clear crop leftovers"),
    "Tomato___Spider_mites Two-spotted_spider_mite": DiseaseInfo(
        "tiny spider mites (not a disease) that suck the leaves, worst in hot, dry weather",
        "fine yellow speckles on leaves, fine webbing underneath; leaves go bronze and dry",
        "spray water under the leaves; neem oil or insecticidal soap every 5-7 days",
        "an approved miticide such as abamectin or spiromesifen; change products to avoid resistance",
        "keep plants watered (stressed plants suffer more), control dust and weeds around the field"),
    "Tomato___Target_Spot": DiseaseInfo(
        "a fungus (Corynespora cassiicola)",
        "brown spots with light rings, like early blight, on leaves, stems and fruit",
        "remove lower leaves and improve air flow",
        "chlorothalonil, mancozeb or azoxystrobin",
        "rotate crops, avoid overhead watering, clear crop leftovers"),
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus": DiseaseInfo(
        "a virus spread by whiteflies",
        "leaves curl upwards, turn yellow at the edges and stay small; plants are stunted and flower drop is heavy",
        "no cure: pull out and destroy infected plants early; yellow sticky traps and neem oil for whiteflies",
        "imidacloprid, thiamethoxam or other approved whitefly sprays, as the label allows",
        "raise seedlings under insect-proof net, grow resistant varieties, remove weeds that host whiteflies",
        urgent=True),
    "Tomato___Tomato_mosaic_virus": DiseaseInfo(
        "a virus that spreads by touch, tools and infected seed",
        "light and dark green mottled patches; leaves may be twisted or fern-like",
        "no cure: remove infected plants; wash hands and tools with soap after handling them",
        "no spray cures a virus",
        "use certified seed, grow resistant varieties, don't use tobacco near plants (it can carry the virus)",
        urgent=True),
}


def info(label: str) -> DiseaseInfo | None:
    return DISEASES.get(label)

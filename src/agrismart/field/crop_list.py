"""The crops the field planner can suggest, with the facts EcoCrop doesn't hold.

Climate and soil needs (temperature, rainfall, pH, texture, crop cycle) come from the FAO
EcoCrop database; scripts/build_crop_table.py merges them with this list into
data/crop_requirements.csv.

kc = (initial, mid-season, late) crop coefficients: how much water the crop uses compared
with a reference grass field. Values follow FAO Irrigation and Drainage Paper 56, Table 12.
Crops that table doesn't cover use the value of a similar crop (marked "approx").
A missing EcoCrop killing temperature is treated as 0°C (frost) by the planner.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class CropMeta:
    key: str
    name: str
    local_name: str               # common Hindi name
    scientific_name: str          # as spelled in the EcoCrop database
    group: str
    kc: tuple[float, float, float]
    perennial: bool = False
    gmin: int | None = None       # override EcoCrop's crop cycle when it is missing or not usable
    gmax: int | None = None
    needs_chill: bool = False     # needs cold winters to flower (EcoCrop doesn't model this)
    paddy: bool = False           # grown in standing water: extra water for puddling and seepage
    ktmp: float | None = None     # override EcoCrop's killing temperature (°C)


CEREALS, PULSES, OILSEEDS, CASH = "Cereals & millets", "Pulses", "Oilseeds", "Fibre & cash crops"
VEG, SPICES, FRUIT = "Vegetables", "Spices", "Fruits & plantation crops"

CROPS: list[CropMeta] = [
    # Cereals and millets
    CropMeta("rice", "Rice", "Dhan", "Oryza sativa", CEREALS, (1.05, 1.20, 0.75), paddy=True),
    # EcoCrop's 0°C killing temperature for wheat and barley is for flowering; young plants survive frost.
    CropMeta("wheat", "Wheat", "Gehun", "Triticum aestivum", CEREALS, (0.40, 1.15, 0.30), ktmp=-5),
    CropMeta("maize", "Maize", "Makka", "Zea mays", CEREALS, (0.30, 1.20, 0.50), gmax=150),  # EcoCrop: 65-365
    CropMeta("sorghum", "Sorghum", "Jowar", "Sorghum bicolor", CEREALS, (0.30, 1.00, 0.55)),
    CropMeta("pearl_millet", "Pearl millet", "Bajra", "Pennisetum glaucum", CEREALS, (0.30, 1.00, 0.30)),
    CropMeta("finger_millet", "Finger millet", "Ragi / Mandua", "Eleusine coracana ssp. coracana", CEREALS,
             (0.30, 1.00, 0.30)),
    CropMeta("foxtail_millet", "Foxtail millet", "Kangni", "Setaria italica", CEREALS, (0.30, 1.00, 0.30)),
    CropMeta("barley", "Barley", "Jau", "Hordeum vulgare", CEREALS, (0.30, 1.15, 0.25), ktmp=-5),
    # Pulses
    CropMeta("chickpea", "Chickpea", "Chana", "Cicer arietinum", PULSES, (0.40, 1.00, 0.35)),
    CropMeta("pigeon_pea", "Pigeon pea", "Tur / Arhar", "Cajanus cajan", PULSES, (0.40, 1.05, 0.40)),  # approx
    CropMeta("lentil", "Lentil", "Masoor", "Lens culinaris", PULSES, (0.40, 1.10, 0.30)),
    CropMeta("green_gram", "Green gram", "Moong", "Vigna radiata", PULSES, (0.40, 1.05, 0.35)),  # approx
    CropMeta("black_gram", "Black gram", "Urad", "Vigna mungo", PULSES, (0.40, 1.05, 0.35)),  # approx
    CropMeta("cowpea", "Cowpea", "Lobia", "Vigna unguiculata", PULSES, (0.40, 1.05, 0.60)),
    CropMeta("horse_gram", "Horse gram", "Kulthi", "Macrotyloma uniflorum", PULSES, (0.40, 1.00, 0.35)),  # approx
    CropMeta("moth_bean", "Moth bean", "Moth / Matki", "Vigna aconitifolia", PULSES, (0.40, 1.00, 0.35)),  # approx
    CropMeta("kidney_bean", "Kidney bean", "Rajma", "Phaseolus vulgaris", PULSES, (0.40, 1.15, 0.35)),
    CropMeta("pea", "Pea", "Matar", "Pisum sativum", PULSES, (0.50, 1.15, 1.10)),
    CropMeta("soybean", "Soybean", "Soyabean", "Glycine max", PULSES, (0.40, 1.15, 0.50)),
    # Oilseeds
    CropMeta("groundnut", "Groundnut", "Moongphali", "Arachis hypogaea", OILSEEDS, (0.40, 1.15, 0.60)),
    CropMeta("mustard", "Mustard", "Sarson / Rai", "Brassica juncea", OILSEEDS, (0.35, 1.05, 0.35)),  # approx
    CropMeta("sesame", "Sesame", "Til", "Sesamum indicum", OILSEEDS, (0.35, 1.10, 0.25)),
    CropMeta("sunflower", "Sunflower", "Surajmukhi", "Helianthus annuus", OILSEEDS, (0.35, 1.05, 0.35)),
    CropMeta("castor", "Castor", "Arandi", "Ricinus communis", OILSEEDS, (0.35, 1.15, 0.55)),
    CropMeta("linseed", "Linseed", "Alsi", "Linum usitatissimum", OILSEEDS, (0.35, 1.10, 0.25)),
    CropMeta("safflower", "Safflower", "Kusum", "Carthamus tinctorius", OILSEEDS, (0.35, 1.10, 0.25)),
    CropMeta("niger", "Niger seed", "Ramtil", "Guizotia abyssinica", OILSEEDS, (0.35, 1.05, 0.35)),  # approx
    # Fibre and cash crops
    CropMeta("cotton", "Cotton", "Kapas", "Gossypium hirsutum", CASH, (0.35, 1.18, 0.60)),
    CropMeta("sugarcane", "Sugarcane", "Ganna", "Saccharum officinarum", CASH, (0.40, 1.25, 0.75)),
    CropMeta("jute", "Jute", "Pat / Jute", "Corchorus capsularis", CASH, (0.40, 1.10, 0.60)),  # approx
    CropMeta("guar", "Cluster bean", "Guar", "Cyamopsis tetragonoloba", CASH, (0.40, 1.05, 0.50)),  # approx
    # Vegetables
    CropMeta("potato", "Potato", "Aloo", "Solanum tuberosum", VEG, (0.50, 1.15, 0.75)),
    CropMeta("tomato", "Tomato", "Tamatar", "Lycopersicon esculentum", VEG, (0.60, 1.15, 0.80)),
    CropMeta("onion", "Onion", "Pyaz", "Allium cepa", VEG, (0.70, 1.05, 0.75)),
    CropMeta("brinjal", "Brinjal", "Baingan", "Solanum melongena", VEG, (0.60, 1.05, 0.90)),
    CropMeta("okra", "Okra", "Bhindi", "Abelmoschus esculentus", VEG, (0.50, 1.05, 0.80)),  # approx
    CropMeta("chilli", "Chilli", "Mirch", "Capsicum annuum", VEG, (0.60, 1.05, 0.90)),
    CropMeta("cabbage", "Cabbage", "Patta gobhi", "Brassica oleracea var. capitata", VEG, (0.70, 1.05, 0.95)),
    CropMeta("cauliflower", "Cauliflower", "Phool gobhi", "Brassica oleracea var. botrytis", VEG, (0.70, 1.05, 0.95)),
    CropMeta("cucumber", "Cucumber", "Kheera", "Cucumis sativus", VEG, (0.60, 1.00, 0.75)),
    CropMeta("watermelon", "Watermelon", "Tarbooz", "Citrullus lanatus", VEG, (0.40, 1.00, 0.75), gmin=80, gmax=110),
    CropMeta("bottle_gourd", "Bottle gourd", "Lauki", "Lagenaria siceraria", VEG, (0.50, 1.00, 0.80)),  # approx
    CropMeta("garlic", "Garlic", "Lehsun", "Allium sativum", VEG, (0.70, 1.00, 0.70)),
    CropMeta("carrot", "Carrot", "Gajar", "Daucus carota", VEG, (0.70, 1.05, 0.95)),
    CropMeta("radish", "Radish", "Mooli", "Raphanus sativus", VEG, (0.70, 0.90, 0.85)),
    CropMeta("sweet_potato", "Sweet potato", "Shakarkand", "Ipomoea batatas", VEG, (0.50, 1.15, 0.65)),
    CropMeta("cassava", "Cassava (tapioca)", "Simla aloo / Kappa", "Manihot esculenta", VEG, (0.30, 0.80, 0.30)),
    # Spices
    CropMeta("turmeric", "Turmeric", "Haldi", "Curcuma longa", SPICES, (0.50, 1.05, 0.75)),  # approx
    CropMeta("ginger", "Ginger", "Adrak", "Zingiber officinale", SPICES, (0.50, 1.05, 0.75)),  # approx
    CropMeta("coriander", "Coriander", "Dhaniya", "Coriandrum sativum", SPICES, (0.70, 1.00, 0.90)),  # approx
    CropMeta("black_pepper", "Black pepper", "Kali mirch", "Piper nigrum", SPICES, (0.90, 0.90, 0.90),
             perennial=True),  # approx
    # Fruits and plantation crops (perennials: scored over a full year)
    CropMeta("banana", "Banana", "Kela", "Musa acuminata", FRUIT, (0.50, 1.10, 1.00), perennial=True),
    CropMeta("mango", "Mango", "Aam", "Mangifera indica", FRUIT, (0.80, 0.85, 0.80), perennial=True),  # approx
    CropMeta("coconut", "Coconut", "Nariyal", "Cocos nucifera", FRUIT, (0.95, 0.95, 0.95), perennial=True),
    CropMeta("papaya", "Papaya", "Papita", "Carica papaya", FRUIT, (0.60, 1.00, 0.90), perennial=True),  # approx
    CropMeta("guava", "Guava", "Amrood", "Psidium guajava", FRUIT, (0.70, 0.85, 0.80), perennial=True),  # approx
    CropMeta("pomegranate", "Pomegranate", "Anar", "Punica granatum", FRUIT, (0.60, 0.80, 0.70),
             perennial=True),  # approx
    CropMeta("grapes", "Grapes", "Angoor", "Vitis vinifera", FRUIT, (0.30, 0.85, 0.45), perennial=True),
    CropMeta("orange", "Orange", "Santra", "Citrus sinensis", FRUIT, (0.70, 0.65, 0.70), perennial=True),
    CropMeta("lime", "Lime", "Nimbu", "Citrus aurantifolia", FRUIT, (0.70, 0.65, 0.70), perennial=True),
    CropMeta("apple", "Apple", "Seb", "Malus domestica", FRUIT, (0.60, 0.95, 0.75), perennial=True, needs_chill=True),
    CropMeta("cashew", "Cashew", "Kaju", "Anacardium occidentale", FRUIT, (0.80, 0.85, 0.80), perennial=True),  # approx
    CropMeta("arecanut", "Arecanut", "Supari", "Areca catechu", FRUIT, (0.90, 0.95, 0.95), perennial=True),  # approx
    CropMeta("coffee", "Coffee", "Coffee", "Coffea arabica", FRUIT, (0.90, 0.95, 0.95), perennial=True),
    CropMeta("tea", "Tea", "Chai", "Camellia sinensis", FRUIT, (0.95, 1.00, 1.00), perennial=True),
]

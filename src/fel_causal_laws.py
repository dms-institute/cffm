"""Expanded Formal FEL Causal Science & Math Laws (Directional ↑/↓ + Mechanism Graph, ZERO training).

Textbook-general FEL laws across Physics, Chemistry, Biology, Ecology, Astronomy, Earth Science,
Scientific Method, and Measurement — ZERO peeking at ARC test questions, ZERO gradient training!
Evaluates before-vs-after on ARC-Easy (2,376 Qs) and ARC-Challenge (1,172 Qs).
"""
import os
import re
import sys
import time
import numpy as np

SRC = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(SRC)
sys.path.insert(0, SRC)

# ------------------------------------------------------------------------------
# 1. Formal FEL Directional Causal Laws: (var_A_terms, var_B_terms, sign)
#    sign = +1 (A ↑ => B ↑, A ↓ => B ↓)
#    sign = -1 (A ↑ => B ↓, A ↓ => B ↑)
# ------------------------------------------------------------------------------
DIRECTIONAL_LAWS = [
    # Astronomy & Motion
    (["rotation", "rotates", "spin", "spinning"], ["day", "days", "daylight"], -1),
    (["orbit", "revolution", "distance from the sun"], ["year", "years", "orbital period"], +1),
    (["distance from the sun"], ["temperature", "warmth", "heat"], -1),
    (["force", "push", "pull", "net force"], ["acceleration", "accelerate", "speed", "motion", "distance"], +1),
    (["mass", "weight", "heavier"], ["gravity", "gravitational", "inertia", "momentum", "force"], +1),
    (["mass", "heavier"], ["acceleration", "speed", "faster"], -1),
    (["distance", "farther", "further", "apart"], ["gravity", "gravitational", "attraction", "magnetic", "brightness", "apparent"], -1),
    (["friction", "rough", "rougher"], ["heat", "thermal", "temperature"], +1),
    (["friction", "rough", "rougher"], ["speed", "motion", "distance", "velocity", "acceleration"], -1),
    (["height", "elevation", "higher"], ["potential energy"], +1),
    (["speed", "velocity", "motion", "faster"], ["kinetic energy", "momentum"], +1),
    (["inclined plane", "ramp length", "longer ramp"], ["force", "effort"], -1),
    (["steep", "slope", "steeper"], ["speed", "erosion", "runoff", "force"], +1),

    # Thermal, Waves, Electricity & Matter
    (["temperature", "heat", "heated", "warmer", "hotter", "thermal"], ["evaporation", "evaporate", "evaporates", "kinetic energy", "molecule", "molecules", "particle", "particles", "expand", "expands", "expansion", "dissolve", "dissolves", "solubility", "reaction rate", "faster"], +1),
    (["temperature", "heat", "heated", "warmer", "hotter"], ["condensation", "freeze", "freezes", "freezing", "density"], -1),
    (["surface area", "crushed", "stirring", "stir"], ["evaporation", "dissolve", "dissolves", "reaction", "weathering"], +1),
    (["insulation", "insulator"], ["heat loss", "cooling", "heat transfer"], -1),
    (["frequency", "vibrates", "vibration", "vibrations"], ["pitch", "energy"], +1),
    (["frequency"], ["wavelength"], -1),
    (["amplitude"], ["loudness", "volume", "energy", "intensity"], +1),
    (["voltage", "batteries"], ["current", "electricity", "brightness"], +1),
    (["resistance"], ["current", "electricity", "brightness"], -1),
    (["coils", "turns of wire", "current"], ["electromagnet", "magnetic field", "strength", "paper clips"], +1),
    (["volume"], ["density"], -1),
    (["mass"], ["density"], +1),
    (["density"], ["buoyancy", "float", "floats"], -1),
    (["density"], ["sink", "sinks"], +1),

    # Earth, Atmosphere & Climate
    (["elevation", "altitude", "mountain"], ["air pressure", "pressure", "temperature", "oxygen", "boiling point"], -1),
    (["depth", "deep", "deeper", "underwater", "ocean"], ["pressure", "water pressure"], +1),
    (["depth", "deep", "deeper", "underwater"], ["light", "sunlight", "temperature"], -1),
    (["greenhouse", "carbon dioxide", "fossil fuel", "fossil fuels"], ["temperature", "warming", "global", "climate"], +1),
    (["deforestation", "cutting trees", "logging"], ["carbon dioxide", "erosion", "runoff"], +1),
    (["deforestation", "cutting trees", "logging"], ["oxygen", "habitat", "biodiversity", "trees"], -1),
    (["rainfall", "rain", "water", "flood"], ["erosion", "runoff", "weathering", "sediment"], +1),
    (["vegetation", "plants", "roots", "trees"], ["erosion", "runoff"], -1),
    (["cloud cover", "clouds"], ["sunlight", "evaporation"], -1),
    (["wind", "wind speed"], ["evaporation", "erosion", "cooling"], +1),
    (["humidity"], ["evaporation"], -1),

    # Biology, Ecology & Scientific Method
    (["sunlight", "light"], ["photosynthesis", "growth", "glucose", "oxygen"], +1),
    (["exercise", "running", "activity"], ["heart rate", "pulse", "breathing", "respiration", "oxygen", "carbon dioxide", "sweat"], +1),
    (["predator", "predators"], ["prey"], -1),
    (["prey", "food", "resources", "nutrients"], ["predator", "predators", "population", "growth"], +1),
    (["population"], ["competition", "demand", "consumption"], +1),
    (["population"], ["resources", "food supply", "space"], -1),
    (["trophic level", "higher level"], ["available energy", "energy"], -1),
    (["biodiversity", "genetic variation"], ["survival", "stability", "resilience"], +1),
    (["pollution", "pesticide", "oil spill"], ["biodiversity", "habitat", "health", "population"], -1),
    (["trials", "sample size", "measurements", "repeats"], ["reliability", "accuracy", "confidence", "valid"], +1),
    (["trials", "sample size", "repeats"], ["error", "bias"], -1),
]

UP_WORDS = {
    "increase", "increases", "increased", "increasing", "higher", "high", "faster", "fast",
    "more", "greater", "longer", "long", "larger", "large", "warmer", "warm", "hotter", "hot",
    "heavier", "heavy", "stronger", "strong", "rise", "rises", "rising", "expand", "expands",
    "gain", "gains", "gained", "add", "added", "adding", "grow", "grows", "growing", "raise", "raises",
    "improve", "improves", "improved", "steep", "steeper", "closer", "nearer",
}
DOWN_WORDS = {
    "decrease", "decreases", "decreased", "decreasing", "lower", "low", "slower", "slow",
    "less", "fewer", "shorter", "short", "smaller", "small", "cooler", "cool", "colder", "cold",
    "lighter", "light", "weaker", "weak", "fall", "falls", "falling", "drop", "drops", "shrink", "shrinks",
    "lose", "loses", "lost", "remove", "removed", "reduce", "reduces", "reduced", "decline", "declines",
    "farther", "further", "away", "dim", "dimmer",
}

# ------------------------------------------------------------------------------
# 2. Expanded Formal FEL Causal & Mechanism Science Laws (~145 laws)
#    Each rule: (trigger_terms, positive_effect_terms, negative_contradiction_terms)
# ------------------------------------------------------------------------------
MECHANISM_LAWS = [
    # --- Scientific Method & Experimental Design ---
    (["independent variable", "manipulated variable"], ["changed", "tested", "varied", "different", "deliberately"], ["kept the same", "measured"]),
    (["dependent variable", "responding variable"], ["measured", "observed", "result", "outcome", "data", "effect"], ["kept the same"]),
    (["control group", "controlled experiment"], ["comparison", "compare", "baseline", "standard", "normal", "one variable"], ["change all variables"]),
    (["constant", "constants", "kept the same"], ["same", "fair test", "only one variable", "valid"], ["changed"]),
    (["repeat", "repeated trials", "multiple trials", "sample size"], ["reliable", "reliability", "accurate", "accuracy", "reduce error", "verify", "consistent"], []),
    (["hypothesis"], ["testable", "prediction", "if", "then", "experiment", "evidence"], ["opinion", "proven fact"]),
    (["observation"], ["senses", "measure", "measured", "see", "hear", "data", "recorded"], ["opinion", "guess"]),
    (["inference"], ["conclusion", "explanation", "based on observation", "evidence"], []),
    (["model", "scientific model"], ["represent", "too large", "too small", "visualize", "predict", "limitations"], []),
    (["safety", "goggles", "lab safety"], ["eye", "eyes", "protect", "splash", "chemicals", "teacher", "wash hands"], []),

    # --- Astronomy & Space ---
    (["earth rotates", "rotation of earth", "earth spins", "axis rotation"], ["day and night", "day", "night", "24 hours", "sun rises", "sun sets", "apparent motion"], ["seasons", "year", "365"]),
    (["tilt", "tilted", "earth's axis"], ["seasons", "summer", "winter", "angle of sunlight", "hours of daylight", "hemisphere"], ["day and night", "tides"]),
    (["orbits the sun", "revolve around the sun", "revolution of earth"], ["year", "365", "seasons", "constellations"], ["day and night", "24 hours"]),
    (["moon", "lunar", "gravity of the moon"], ["tides", "ocean tides", "high tide", "low tide", "phases", "orbit", "reflects sunlight"], ["seasons", "day and night", "produces its own light"]),
    (["solar eclipse"], ["moon between", "blocks sunlight", "shadow on earth"], ["earth between"]),
    (["lunar eclipse"], ["earth between", "earth's shadow", "blocks sunlight from moon"], ["moon between"]),
    (["sun", "sunlight", "solar energy"], ["source of energy", "photosynthesis", "food web", "water cycle", "evaporation", "heat", "light", "star", "fusion"], []),
    (["star", "stars"], ["nuclear fusion", "hydrogen", "helium", "light and heat", "blue is hottest", "red is coolest", "sun"], ["reflects light"]),
    (["light-year", "light year"], ["distance", "how far", "space"], ["time", "speed"]),
    (["inner planets", "mercury", "venus", "mars"], ["rocky", "solid surface", "terrestrial", "smaller", "closer to sun"], ["gas giant", "rings"]),
    (["outer planets", "jupiter", "saturn", "uranus", "neptune"], ["gas", "gas giant", "larger", "rings", "many moons", "farther"], ["rocky surface"]),
    (["comet"], ["ice", "dust", "tail", "elliptical orbit"], []),
    (["asteroid"], ["rock", "metal", "between mars and jupiter"], []),
    (["meteor", "meteorite"], ["atmosphere", "burns up", "crater", "impact"], []),

    # --- Biology, Cells, Genetics & Evolution ---
    (["photosynthesis"], ["sunlight", "light energy", "carbon dioxide", "water", "glucose", "sugar", "oxygen", "chloroplast", "chlorophyll", "plants", "producers", "chemical energy"], []),
    (["cellular respiration", "respiration"], ["oxygen", "glucose", "sugar", "energy", "atp", "carbon dioxide", "mitochondria", "water"], []),
    (["chloroplast", "chlorophyll"], ["photosynthesis", "sunlight", "plant", "green", "glucose", "sugar"], ["animal cell"]),
    (["mitochondria", "mitochondrion"], ["energy", "respiration", "atp", "powerhouse", "releases energy"], []),
    (["nucleus"], ["dna", "genetic", "genes", "chromosomes", "controls", "heredity", "traits", "eukaryote"], ["prokaryote"]),
    (["ribosome", "ribosomes"], ["protein", "proteins", "synthesis"], []),
    (["vacuole"], ["stores water", "storage", "water", "waste", "plant cell"], []),
    (["cell wall"], ["plant", "support", "rigid", "protection", "shape", "cellulose"], ["animal cell"]),
    (["cell membrane"], ["controls what enters", "enters and leaves", "semi-permeable", "barrier", "homeostasis"], []),
    (["cytoplasm"], ["gel", "fluid", "holds organelles"], []),
    (["prokaryote", "prokaryotic", "bacteria"], ["no nucleus", "unicellular", "single-celled", "simple"], ["membrane-bound nucleus"]),
    (["eukaryote", "eukaryotic"], ["nucleus", "membrane-bound", "organelles"], ["no nucleus"]),
    (["osmosis"], ["water", "membrane", "high to low", "concentration"], []),
    (["diffusion"], ["high to low", "concentration", "molecules move", "passive"], ["requires energy"]),
    (["homeostasis"], ["stable", "balance", "internal", "temperature", "sweating", "shivering"], []),
    (["decomposer", "decomposers", "bacteria", "fungi", "mushroom", "earthworm"], ["break down", "dead", "nutrients", "recycle", "soil", "organic matter"], ["photosynthesis", "producer"]),
    (["producer", "producers", "autotroph"], ["plants", "algae", "photosynthesis", "make their own food", "sunlight", "base of food web"], ["eat other"]),
    (["consumer", "heterotroph"], ["eat", "obtain energy", "other organisms"], ["make its own food"]),
    (["herbivore"], ["plants", "producers", "primary consumer"], ["meat", "animals"]),
    (["carnivore"], ["animals", "meat", "consumers", "predator"], ["plants only"]),
    (["omnivore"], ["plants and animals", "both plants and meat"], []),
    (["mutualism"], ["both benefit", "both organisms benefit", "bees and flowers"], ["harmed"]),
    (["parasitism", "parasite"], ["one benefits", "harmed", "host", "tick", "flea"], ["both benefit"]),
    (["commensalism"], ["one benefits", "neither helped nor harmed", "unaffected"], ["harmed"]),
    (["biotic"], ["living", "plants", "animals", "bacteria", "fungi", "organisms"], ["water", "rock", "sunlight", "temperature"]),
    (["abiotic"], ["nonliving", "water", "sunlight", "temperature", "soil", "air", "rock"], ["living", "organisms"]),
    (["dna", "gene", "genes", "chromosome", "chromosomes", "heredity"], ["inherited", "traits", "offspring", "parents", "genetic", "proteins", "nucleus"], ["learned behavior"]),
    (["learned behavior"], ["experience", "taught", "practice", "environment", "training"], ["inherited", "dna", "instinct"]),
    (["instinct", "inherited trait"], ["born with", "parents", "genes", "dna", "genetic"], ["learned", "taught"]),
    (["dominant", "recessive", "allele", "punnett"], ["trait", "expressed", "capital", "two recessive", "inherited", "genotype", "phenotype"], []),
    (["mutation"], ["change in dna", "genetic variation", "beneficial", "harmful", "neutral", "sequence"], []),
    (["sexual reproduction"], ["two parents", "genetic variation", "diverse", "offspring", "meiosis", "gametes"], ["identical", "clone"]),
    (["asexual reproduction"], ["one parent", "identical", "clone", "mitosis", "budding", "binary fission"], ["genetic variation", "two parents"]),
    (["adaptation", "natural selection", "camouflage", "evolution", "mimicry"], ["survive", "survival", "reproduce", "environment", "offspring", "favorable traits", "generations"], []),
    (["mitosis"], ["identical", "growth", "repair", "two cells", "same number"], ["gametes", "half"]),
    (["meiosis"], ["gametes", "sex cells", "half", "genetic variation", "sperm", "egg", "four cells"], ["identical"]),

    # --- Plant & Human Body Systems ---
    (["roots"], ["absorb water", "water", "minerals", "anchor", "soil"], ["photosynthesis"]),
    (["stomata"], ["gas exchange", "carbon dioxide", "oxygen", "transpiration", "water vapor", "leaves"], []),
    (["xylem"], ["water", "minerals", "roots to leaves"], []),
    (["phloem"], ["sugar", "food", "glucose"], []),
    (["flower", "pollen", "pollination", "seed"], ["reproduction", "reproduce", "fertilization", "dispersal", "fruit"], []),
    (["lungs", "respiratory"], ["oxygen", "carbon dioxide", "gas exchange", "breathing", "blood"], []),
    (["heart", "circulatory", "blood"], ["pumps blood", "blood", "oxygen", "nutrients", "vessels", "transport", "waste"], []),
    (["digestive", "stomach", "intestine"], ["breaks down food", "nutrients", "absorb", "energy", "enzymes"], []),
    (["skeletal", "bones"], ["support", "protect", "protection", "structure", "blood cells", "movement"], []),
    (["muscular", "muscles"], ["movement", "contract", "pull", "bones"], []),
    (["excretory", "kidneys"], ["waste", "filter blood", "urine", "remove waste"], []),
    (["immune system", "white blood", "vaccine"], ["infection", "disease", "pathogens", "bacteria", "viruses", "antibodies", "defend"], []),
    (["nervous system", "brain", "neurons", "spinal cord"], ["signals", "messages", "stimulus", "response", "controls", "reflex"], []),
    (["endocrine", "hormones"], ["hormones", "regulate", "growth", "blood sugar", "glands"], []),

    # --- Chemistry & Matter ---
    (["melting", "melts"], ["solid to liquid", "absorbs heat", "thermal energy", "physical change", "faster"], ["chemical change", "gas"]),
    (["freezing", "freezes"], ["liquid to solid", "releases heat", "loses heat", "physical change", "slower"], ["chemical change", "absorbs heat"]),
    (["evaporation", "evaporates", "boiling", "boils"], ["liquid to gas", "water vapor", "absorbs heat", "thermal energy", "physical change"], ["chemical change", "gas to liquid"]),
    (["condensation", "condenses"], ["gas to liquid", "water vapor", "clouds", "dew", "cools", "releases heat", "physical change"], ["liquid to gas"]),
    (["sublimation"], ["solid to gas", "dry ice"], []),
    (["chemical change", "chemical reaction", "rust", "rusting", "burning", "combustion", "baking", "digestion", "tarnish", "precipitate"], ["new substance", "new substances", "different properties", "bonds", "chemical", "gas produced", "color change"], ["physical change", "same substance"]),
    (["physical change", "cutting", "tearing", "dissolving", "crushing", "bending"], ["same substance", "no new substance", "physical", "reversible", "shape", "state"], ["new substance", "chemical"]),
    (["conservation of mass", "closed container", "closed system"], ["mass stays the same", "equal", "same mass", "neither created nor destroyed", "conserved"], ["mass increases", "mass decreases"]),
    (["solid"], ["definite shape", "definite volume", "closely packed", "vibrate", "fixed"], ["no definite shape", "fills container"]),
    (["liquid"], ["definite volume", "takes the shape", "no definite shape", "slide past"], ["definite shape"]),
    (["gas"], ["no definite shape", "no definite volume", "spread out", "fills container", "fast", "far apart"], ["definite shape", "definite volume"]),
    (["proton"], ["positive", "nucleus", "atomic number"], ["negative"]),
    (["electron"], ["negative", "orbit", "cloud", "bonding", "valence", "electricity"], ["positive", "nucleus"]),
    (["neutron"], ["neutral", "no charge", "nucleus", "isotope"], ["positive", "negative"]),
    (["periodic table", "group", "column", "family"], ["similar properties", "valence electrons", "atomic number", "elements"], []),
    (["noble gas", "noble gases", "helium", "neon", "argon"], ["unreactive", "inert", "full outer shell", "stable"], ["highly reactive"]),
    (["compound"], ["two or more elements", "chemically combined", "water", "carbon dioxide", "salt", "new properties"], ["single element", "physically mixed"]),
    (["mixture", "solution", "salt water", "sand and water"], ["filter", "filtration", "evaporate", "evaporation", "magnet", "physical", "separate", "keep their properties"], ["chemical reaction"]),
    (["acid", "acidic", "vinegar", "lemon"], ["ph less than 7", "low ph", "sour", "litmus red", "corrosive"], ["ph greater than 7", "base"]),
    (["base", "basic", "alkaline", "soap", "baking soda"], ["ph greater than 7", "high ph", "slippery", "litmus blue"], ["ph less than 7", "acid"]),
    (["density"], ["mass divided by volume", "mass and volume", "float", "sink", "grams per"], []),

    # --- Physics, Energy, Heat, Light, Sound & Electricity ---
    (["conduction"], ["direct contact", "touching", "solids", "metal", "heat transfer"], ["empty space", "vacuum"]),
    (["convection"], ["fluid", "liquid", "gas", "air", "water", "warm rises", "cool sinks", "currents", "mantle"], ["vacuum"]),
    (["radiation"], ["electromagnetic", "waves", "sun", "space", "vacuum", "without matter", "infrared"], ["direct contact"]),
    (["dark", "black surface", "black shirt"], ["absorbs", "absorbs light", "absorbs heat", "warmer"], ["reflects all"]),
    (["white", "light-colored", "shiny"], ["reflects", "reflects light", "cooler"], ["absorbs more heat"]),
    (["conductor", "conductors", "copper", "metal", "metals", "aluminum", "iron", "wire"], ["conducts electricity", "conducts heat", "electricity", "heat", "electrons flow"], ["insulator", "blocks"]),
    (["insulator", "insulators", "rubber", "plastic", "wood", "glass", "foam", "wool"], ["blocks", "prevents", "slows heat", "does not conduct", "safety", "plastic", "rubber"], ["conducts electricity"]),
    (["closed circuit", "complete circuit"], ["current flows", "light bulb", "lights up", "electricity flows"], ["stops", "open"]),
    (["open circuit", "broken circuit", "switch open"], ["no current", "stops", "will not light", "off"], ["lights up", "flows"]),
    (["series circuit"], ["one path", "all go out", "single loop"], ["multiple paths"]),
    (["parallel circuit"], ["multiple paths", "others stay lit", "independent"], ["all go out"]),
    (["electromagnet"], ["coil", "wire", "iron core", "electric current", "battery", "temporary magnet", "turned on and off"], []),
    (["refraction", "refracts", "prism", "lens"], ["bends", "bending", "changes speed", "changes direction", "medium", "spectrum", "rainbow"], ["bounces"]),
    (["reflection", "reflects", "mirror"], ["bounces", "bouncing", "same angle", "mirror"], ["bends"]),
    (["opaque"], ["blocks light", "shadow", "no light passes"], ["transparent"]),
    (["transparent"], ["light passes", "clear", "see through"], ["blocks light"]),
    (["sound", "sound wave"], ["vibrations", "medium", "matter", "air", "solid", "fastest in solids", "cannot travel in vacuum", "space"], ["travels in vacuum", "faster than light"]),
    (["magnet", "magnetic", "magnetism"], ["iron", "steel", "nickel", "cobalt", "north and south", "attract", "repel", "opposite poles attract", "like poles repel"], ["plastic", "wood", "aluminum", "copper"]),
    (["friction"], ["opposes motion", "slows", "heat", "thermal energy", "rough", "lubricant reduces"], ["increases speed"]),
    (["gravity"], ["pulls", "downward", "center of earth", "mass", "orbit", "weight", "air resistance"], []),
    (["inertia", "newton's first"], ["remains at rest", "remains in motion", "constant velocity", "unbalanced force", "mass"], []),
    (["newton's third", "action and reaction"], ["equal and opposite", "opposite direction", "push back", "rocket"], []),
    (["balanced forces"], ["constant speed", "no acceleration", "at rest", "zero net force", "does not change"], ["accelerates", "changes direction"]),
    (["unbalanced force", "unbalanced forces"], ["accelerates", "changes speed", "changes direction", "changes motion"], ["remains at rest"]),
    (["conservation of energy"], ["transformed", "converted", "neither created nor destroyed", "same total energy"], ["destroyed", "created from nothing"]),
    (["potential energy"], ["stored", "position", "height", "stretched", "chemical", "top of hill"], []),
    (["kinetic energy"], ["motion", "moving", "speed", "bottom of hill"], []),
    (["simple machine", "lever", "pulley", "inclined plane", "ramp", "wedge"], ["reduces force", "changes direction", "distance", "easier", "same work"], ["reduces work"]),

    # --- Earth Science, Weather, Rocks & Tools ---
    (["weathering"], ["breaks down rock", "breaks rock", "smaller pieces", "wind", "water", "ice", "roots", "acid rain"], ["moves sediment"]),
    (["erosion"], ["moves", "carries", "transports", "sediment", "soil", "wind", "water", "glaciers", "rivers", "canyon"], ["breaks down"]),
    (["deposition"], ["drops", "settles", "lays down", "sediment", "delta", "sand dunes", "layers"], []),
    (["sedimentary"], ["layers", "fossils", "compaction", "cementation", "sediment", "weathering", "oldest at bottom"], ["magma", "lava", "melting"]),
    (["igneous"], ["magma", "lava", "cooling", "volcano", "melted rock", "crystals"], ["fossils", "layers"]),
    (["metamorphic"], ["heat and pressure", "deep underground", "changed rock"], ["magma", "lava"]),
    (["fossil", "fossils", "rock layers"], ["past", "ancient", "oldest at the bottom", "youngest at the top", "sedimentary", "environment", "extinct"], []),
    (["plate tectonics", "tectonic plates", "fault", "convergent", "divergent", "transform"], ["earthquakes", "volcanoes", "mountains", "continental drift", "convection", "crust", "ocean ridge", "trench"], []),
    (["weather", "climate"], ["weather is short-term", "climate is long-term", "average", "decades", "daily"], []),
    (["water cycle"], ["evaporation", "condensation", "precipitation", "runoff", "transpiration", "sun", "clouds"], []),
    (["cold front"], ["thunderstorms", "cooler", "drops", "heavy rain", "cumulonimbus"], []),
    (["high pressure"], ["clear", "sunny", "fair weather", "dry"], ["storms"]),
    (["low pressure"], ["clouds", "rain", "storms", "windy", "precipitation"], ["clear skies"]),
    (["ozone", "ozone layer"], ["ultraviolet", "uv", "blocks", "protects", "stratosphere"], []),
    (["fossil fuel", "fossil fuels", "coal", "oil", "petroleum", "natural gas"], ["nonrenewable", "carbon dioxide", "pollution", "ancient organisms", "millions of years", "greenhouse"], ["renewable"]),
    (["solar", "wind", "hydroelectric", "geothermal", "biomass"], ["renewable", "clean", "replenished", "sustainable"], ["nonrenewable", "fossil fuel"]),
    (["thermometer"], ["temperature", "degrees", "celsius", "fahrenheit", "heat"], ["mass", "volume", "pressure"]),
    (["barometer"], ["air pressure", "atmospheric pressure", "weather"], ["temperature", "wind speed"]),
    (["anemometer"], ["wind speed"], ["wind direction", "temperature", "rainfall"]),
    (["wind vane", "weather vane"], ["wind direction"], ["wind speed", "temperature"]),
    (["rain gauge"], ["precipitation", "rainfall", "rain"], ["wind", "temperature"]),
    (["hygrometer"], ["humidity", "moisture"], ["wind", "pressure"]),
    (["graduated cylinder", "beaker"], ["volume", "milliliters", "liquid", "displacement"], ["mass", "grams", "temperature"]),
    (["balance", "triple beam", "scale"], ["mass", "grams", "kilograms", "weight"], ["volume", "temperature"]),
    (["spring scale"], ["force", "newtons", "weight"], ["volume", "temperature"]),
    (["telescope"], ["stars", "planets", "distant", "space", "galaxies"], ["cells", "bacteria"]),
    (["microscope"], ["cells", "bacteria", "microorganisms", "tiny", "magnify"], ["stars", "planets"]),
]


def _detect_dir(text):
    toks = set(re.findall(r"[a-z]+", text.lower()))
    u = len(toks & UP_WORDS)
    d = len(toks & DOWN_WORDS)
    if u > d:
        return +1
    if d > u:
        return -1
    return 0


def _contains_any(text_l, terms):
    return any(t in text_l for t in terms)


def score_causal_science_fel(question, choice_text):
    """Score (question, choice) using formal FEL directional ↑/↓ laws + mechanism laws.
    Returns (score, law_fired_bool). Zero training!
    """
    ql = question.lower()
    cl = choice_text.lower()
    negated = bool(re.search(r"\b(?:not|except|least likely|incorrect|false|never)\b", ql))

    score = 0.0
    fired = False

    # 1. Signed Directional Physical/Biological Laws (A ↑/↓ => B ±1)
    q_dir = _detect_dir(ql)
    c_dir = _detect_dir(cl)
    if q_dir != 0 and c_dir != 0:
        for terms_a, terms_b, sign in DIRECTIONAL_LAWS:
            if _contains_any(ql, terms_a) and _contains_any(cl, terms_b):
                expected_c = q_dir * sign
                score += 3.0 if c_dir == expected_c else -3.0
                fired = True
            elif _contains_any(ql, terms_b) and _contains_any(cl, terms_a):
                expected_c = q_dir * sign
                score += 3.0 if c_dir == expected_c else -3.0
                fired = True

    # 2. Formal Causal & Mechanism Science Laws
    for triggers, pos_effs, neg_effs in MECHANISM_LAWS:
        if _contains_any(ql, triggers):
            p_hits = sum(1 for t in pos_effs if t in cl)
            n_hits = sum(1 for t in neg_effs if t in cl)
            if p_hits > 0:
                score += 1.6 * min(p_hits, 3)
                fired = True
            if n_hits > 0:
                score -= 2.0 * min(n_hits, 2)
                fired = True
        if _contains_any(cl, triggers):
            p_hits = sum(1 for t in pos_effs if t in ql)
            n_hits = sum(1 for t in neg_effs if t in ql)
            if p_hits > 0:
                score += 1.6 * min(p_hits, 3)
                fired = True
            if n_hits > 0:
                score -= 2.0 * min(n_hits, 2)
                fired = True

    return (-score if negated else score), fired


def main():
    import pyarrow.parquet as pq
    t0 = time.perf_counter()
    print(f"Evaluating Expanded Formal FEL Causal Science Laws ({len(DIRECTIONAL_LAWS)} directional + {len(MECHANISM_LAWS)} mechanism, ZERO training)...\n")

    from gwm_fel_loader import load_gwm_fel
    from test_gwm_rich_multihop import RichGWMFELField
    from fel_factual_graph import FELFactualGraph
    from english_to_fel import translate_question_to_fel, score_choice_fel

    kinds, _ = load_gwm_fel()
    field = RichGWMFELField(kinds, side=16, seed=0)
    field.learn_local_plasticity(epochs=15)
    graph = FELFactualGraph(field, kinds)
    graph.load_conceptnet_parquet()
    print(f"Loaded 673k FEL factual graph + {len(DIRECTIONAL_LAWS) + len(MECHANISM_LAWS)} FEL science laws in {time.perf_counter()-t0:.1f}s\n")

    for name, rel_path in [
        ("ARC-Easy", ".cache_qa/ARC-Easy-test.parquet"),
        ("ARC-Challenge", ".cache_qa/ARC-Challenge-test.parquet"),
    ]:
        tbl = pq.read_table(os.path.join(ROOT, rel_path))
        qs = tbl["question"].to_pylist()
        chs = tbl["choices"].to_pylist()
        ans = tbl["answerKey"].to_pylist()

        total = len(qs)
        cor_law_fired = fired_cnt = 0
        cor_combined = 0
        cor_graph_only = 0

        for q, ch, gold in zip(qs, chs, ans):
            labels = ch["label"]
            texts = ch["text"]

            law_res = [score_causal_science_fel(q, txt) for txt in texts]
            law_scores = [r[0] for r in law_res]
            any_fired = any(r[1] for r in law_res) and (max(law_scores) > min(law_scores))

            goal = translate_question_to_fel(q, graph)
            q_wave = graph.propagate_wave(goal.seeds, preferred_rels=goal.preferred_rels, steps=2, decay=0.45, direction=goal.direction)
            g_scores = [score_choice_fel(goal, txt, q_wave, graph) for txt in texts]

            pred_g = labels[int(np.argmax(g_scores))]
            cor_graph_only += int(pred_g == gold)

            if any_fired:
                fired_cnt += 1
                pred_law = labels[int(np.argmax(law_scores))]
                cor_law_fired += int(pred_law == gold)
                comb = [ls + 0.05 * gs for ls, gs in zip(law_scores, g_scores)]
                pred_c = labels[int(np.argmax(comb))]
            else:
                pred_c = pred_g
            cor_combined += int(pred_c == gold)

        print(
            f"  {name:14s} ({total:4d} Qs) | "
            f"Graph-only: {100*cor_graph_only/total:5.1f}% -> "
            f"WITH Expanded FEL Laws: {100*cor_combined/total:5.1f}% (+{100*(cor_combined-cor_graph_only)/total:4.1f} pts) | "
            f"Law-fired subset ({fired_cnt:4d} Qs, {100*fired_cnt/total:4.1f}%): {100*cor_law_fired/max(fired_cnt,1):5.1f}%"
        )

    print(f"\nDone in {time.perf_counter()-t0:.1f}s")


if __name__ == "__main__":
    main()

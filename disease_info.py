"""
TomatoCare AI — Disease Knowledge Base
======================================
Contains reliable agricultural information for the 10 tomato leaf classes
from the Kaggle `tomatoleaf` dataset used in `tomato-leaf-disease-94-accuracy.ipynb`.

IMPORTANT:
- Class keys match the exact folder names produced by the dataset and
  sorted alphabetically (ASCII order), which is the exact order used by
  `tf.keras.utils.image_dataset_from_directory(..., labels='inferred')`.
- Uppercase 'T' comes before lowercase 'h' in ASCII sorting, so
  `Tomato___healthy` is placed last (index 9).
"""

# Exact alphabetical (ASCII) class order used by image_dataset_from_directory
DEFAULT_CLASS_NAMES = [
    "Tomato___Bacterial_spot",
    "Tomato___Early_blight",
    "Tomato___Late_blight",
    "Tomato___Leaf_Mold",
    "Tomato___Septoria_leaf_spot",
    "Tomato___Spider_mites Two-spotted_spider_mite",
    "Tomato___Target_Spot",
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus",
    "Tomato___Tomato_mosaic_virus",
    "Tomato___healthy",
]

DISEASE_INFO = {
    "Tomato___Bacterial_spot": {
        "display_name": "Bacterial Spot",
        "scientific_name": "Xanthomonas spp. (e.g., X. perforans, X. vesicatoria)",
        "category": "Bacterial",
        "severity": "High",
        "summary": (
            "A common bacterial disease affecting tomato leaves, stems, and fruit, "
            "especially in warm, humid, and rainy growing conditions."
        ),
        "symptoms": [
            "Small, water-soaked dark green to brown spots on older leaves.",
            "Spots turn dark brown to black with a thin yellow halo around the edges.",
            "Lesions may merge together, causing leaves to turn yellow, dry out, and drop early.",
            "On fruit, small raised dark scabby spots can appear, reducing market quality.",
        ],
        "causes": [
            "Infection by Xanthomonas bacteria carried on contaminated seeds or transplants.",
            "Warm temperatures (24–30 °C) combined with high humidity and frequent leaf wetness.",
            "Splashing water from overhead irrigation or rain spreads bacteria between plants.",
            "Handling wet plants or using uncleaned pruning tools.",
        ],
        "prevention": [
            "Use certified disease-free seeds and healthy, inspected transplants.",
            "Rotate tomato crops away from tomatoes, peppers, and eggplants for 2–3 years.",
            "Switch from overhead watering to drip irrigation to keep foliage dry.",
            "Space plants properly for good airflow and avoid working in the field when leaves are wet.",
            "Sanitize pruning shears and stakes regularly.",
        ],
        "care_recommendations": [
            "Remove and safely discard heavily infected leaves (do not compost diseased debris).",
            "Improve airflow by pruning lower leaves that touch the soil.",
            "Consult a local agricultural extension officer about appropriate copper-based bactericides if needed.",
            "Keep plants vigorous with balanced watering and fertilization.",
        ],
    },
    "Tomato___Early_blight": {
        "display_name": "Early Blight",
        "scientific_name": "Alternaria solani",
        "category": "Fungal",
        "severity": "Medium",
        "summary": (
            "A widespread fungal disease that usually starts on older, lower leaves "
            "and can progressively reduce plant foliage and fruit yield."
        ),
        "symptoms": [
            "Dark brown to black circular spots with concentric rings (a 'bullseye' or target pattern).",
            "Surrounding leaf tissue often turns yellow.",
            "Begins on the lowest, oldest leaves and gradually moves upward.",
            "Severe infection causes heavy defoliation, exposing fruit to sunscald.",
        ],
        "causes": [
            "The fungus Alternaria solani surviving in infected crop debris and soil.",
            "Warm, humid weather with heavy dew, rain, or overhead irrigation.",
            "Weakened or stressed plants (low nitrogen, poor spacing, or drought stress).",
            "Wind and splashing water spread fungal spores quickly.",
        ],
        "prevention": [
            "Practice a 2–3 year crop rotation with non-solanaceous crops.",
            "Apply organic mulch around the base of plants to stop soil spores from splashing onto leaves.",
            "Water at the soil level early in the day so foliage dries quickly.",
            "Stake or cage plants and prune lower branches for better air circulation.",
            "Remove plant debris after harvest.",
        ],
        "care_recommendations": [
            "Prune out infected lower leaves as soon as spots are spotted.",
            "Maintain consistent soil moisture and balanced nutrition (avoid excess nitrogen or deficiency).",
            "Consider recommended protective fungicides (consult local agricultural guidelines for approved products and timing).",
            "Monitor surrounding plants closely after humid or rainy periods.",
        ],
    },
    "Tomato___Late_blight": {
        "display_name": "Late Blight",
        "scientific_name": "Phytophthora infestans",
        "category": "Fungal",
        "severity": "High",
        "summary": (
            "A fast-spreading, destructive oomycete (water mold) disease that can damage "
            "leaves, stems, and fruit within days during cool, wet weather."
        ),
        "symptoms": [
            "Large, irregular, water-soaked pale green to dark brown or black blotches on leaves.",
            "White fuzzy fungal-like growth may appear on the undersides of leaves in humid mornings.",
            "Dark brown to black lesions on stems and petioles.",
            "Firm, greasy, brown patches on green or ripe fruit.",
        ],
        "causes": [
            "The water mold Phytophthora infestans (the same pathogen affecting potatoes).",
            "Cool to moderate temperatures (15–22 °C) with prolonged leaf wetness and high humidity.",
            "Airborne spores traveling long distances from nearby infected tomato or potato plants.",
            "Volunteer potato/tomato plants harboring the pathogen between seasons.",
        ],
        "prevention": [
            "Grow late-blight-resistant tomato varieties when available.",
            "Avoid planting tomatoes right next to potatoes.",
            "Keep leaves as dry as possible using drip irrigation and wide plant spacing.",
            "Inspect crops frequently during cool, cloudy, or rainy weather.",
            "Destroy volunteer tomato and potato plants early.",
        ],
        "care_recommendations": [
            "Act quickly: remove and seal infected plants in bags to prevent spore spread (do not compost).",
            "Avoid watering overhead and limit movement through wet foliage.",
            "Seek immediate guidance from local agricultural extension services regarding approved fungicide protection for healthy neighboring plants.",
            "Disinfect tools and stakes after handling suspected plants.",
        ],
    },
    "Tomato___Leaf_Mold": {
        "display_name": "Leaf Mold",
        "scientific_name": "Passalora fulva (formerly Fulvia fulva)",
        "category": "Fungal",
        "severity": "Medium",
        "summary": (
            "A fungal disease most common in greenhouses, polytunnels, and shaded, "
            "humid outdoor gardens with poor ventilation."
        ),
        "symptoms": [
            "Pale green or yellowish spots on the upper surfaces of older leaves.",
            "Olive-green, grayish, or brownish velvety mold patches on the undersides directly below the yellow spots.",
            "Leaves eventually curl, wither, turn brown, and drop prematurely.",
            "Rarely infects fruit directly, but heavy leaf loss weakens yield.",
        ],
        "causes": [
            "High relative humidity (above 85%) and poor air circulation.",
            "Moderate temperatures (20–26 °C) with prolonged leaf moisture.",
            "Overcrowded plants or unventilated greenhouse structures.",
            "Spores carried on clothing, tools, seeds, and crop residue.",
        ],
        "prevention": [
            "Increase ventilation and airflow, especially inside greenhouses or shade nets.",
            "Space plants generously and train stems on trellises.",
            "Water at the base of the plant in the morning to avoid overnight humidity buildup.",
            "Choose leaf-mold-resistant tomato cultivars if growing in humid environments.",
            "Clean and disinfect greenhouse surfaces between crop cycles.",
        ],
        "care_recommendations": [
            "Remove infected leaves carefully to reduce spore load.",
            "Reduce humidity immediately by opening vents, using fans, or trimming excess foliage.",
            "Avoid wetting the leaves while irrigating.",
            "Consult local extension guidance for suitable fungicides if the outbreak continues.",
        ],
    },
    "Tomato___Septoria_leaf_spot": {
        "display_name": "Septoria Leaf Spot",
        "scientific_name": "Septoria lycopersici",
        "category": "Fungal",
        "severity": "Medium",
        "summary": (
            "A very common fungal leaf disease that creates numerous small spots on "
            "older leaves and can cause severe defoliation if left unmanaged."
        ),
        "symptoms": [
            "Many small, circular spots (1.5–3 mm) with dark brown margins and light gray or tan centers.",
            "Tiny black pinhead-like dots (pycnidia) visible in the center of mature spots.",
            "Starts on the bottom leaves after fruit set and spreads upward.",
            "Heavily spotted leaves turn yellow, dry out, and fall off.",
        ],
        "causes": [
            "The fungus Septoria lycopersici overwintering on infected tomato debris and weeds (like nightshade).",
            "Warm, wet, and humid weather with frequent rainfall or overhead watering.",
            "Rain splash and contaminated tools or hands touching wet foliage.",
        ],
        "prevention": [
            "Remove all tomato debris at the end of the season and control solanaceous weeds.",
            "Rotate crops for at least 2–3 years away from tomatoes.",
            "Mulch beneath plants to form a barrier against soil splash.",
            "Water at the soil line rather than overhead.",
            "Stake plants and allow ample air movement between rows.",
        ],
        "care_recommendations": [
            "Pick off and discard lower affected leaves promptly.",
            "Keep tools clean and avoid handling plants when leaves are wet.",
            "Maintain good plant health with balanced watering and feeding.",
            "Check with local agricultural advisors about timely protective fungicide sprays when disease pressure is high.",
        ],
    },
    "Tomato___Spider_mites Two-spotted_spider_mite": {
        "display_name": "Two-Spotted Spider Mite",
        "scientific_name": "Tetranychus urticae",
        "category": "Pest",
        "severity": "Medium",
        "summary": (
            "Tiny sap-sucking arachnid pests that thrive in hot, dry, and dusty conditions, "
            "causing leaf stippling, yellowing, and fine webbing."
        ),
        "symptoms": [
            "Fine yellow or white speckles (stippling) on the upper leaf surface.",
            "Leaves develop a bronzed, faded, or dusty appearance and may curl or dry out.",
            "Delicate silky webbing between leaves, stems, and leaf undersides.",
            "Tiny moving dots visible on the underside of leaves (easier to see with a magnifying glass).",
        ],
        "causes": [
            "Hot, dry, and dusty weather accelerates spider mite reproduction.",
            "Water-stressed plants are more susceptible to mite damage.",
            "Overuse of broad-spectrum insecticides can kill natural mite predators.",
            "Mites spread by wind, clothing, and infested plant material.",
        ],
        "prevention": [
            "Keep plants adequately watered to reduce heat and drought stress.",
            "Control dust around garden beds or greenhouse pathways.",
            "Encourage beneficial insects such as predatory mites and ladybugs.",
            "Avoid unnecessary broad-spectrum chemical sprays that harm natural enemies.",
            "Inspect the undersides of leaves regularly during hot spells.",
        ],
        "care_recommendations": [
            "Spray the undersides of affected leaves with a steady stream of water to physically dislodge mites.",
            "Prune and bag heavily infested leaves to limit spread.",
            "Consult local agricultural experts about gentle miticides or horticultural/neem oil sprays, testing on a few leaves first.",
            "Re-check foliage after 5–7 days since eggs hatch quickly in warm weather.",
        ],
    },
    "Tomato___Target_Spot": {
        "display_name": "Target Spot",
        "scientific_name": "Corynespora cassiicola",
        "category": "Fungal",
        "severity": "Medium",
        "summary": (
            "A fungal disease causing brown, target-like lesions on tomato leaves, stems, "
            "and fruit, favored by warm, moist, and dense canopy conditions."
        ),
        "symptoms": [
            "Small, water-soaked brown specks that enlarge into circular lesions with faint concentric rings.",
            "Centers of older lesions may turn light brown or gray and crack or drop out.",
            "Yellowing around spots leading to premature leaf drop inside the lower canopy.",
            "Sunken, dark lesions can develop on fruit during severe infections.",
        ],
        "causes": [
            "The fungus Corynespora cassiicola persisting in plant debris and alternate hosts.",
            "High humidity, warm temperatures (20–30 °C), and long periods of leaf wetness.",
            "Dense, poorly pruned canopies that trap moisture.",
        ],
        "prevention": [
            "Prune and trellis plants to open up the canopy and speed drying.",
            "Avoid overhead irrigation; use drip irrigation instead.",
            "Remove crop debris after harvest and rotate away from tomatoes and related hosts.",
            "Space plants according to recommended guidelines.",
        ],
        "care_recommendations": [
            "Remove severely spotted lower foliage to improve air circulation.",
            "Keep weeds under control around the crop.",
            "Ensure plants receive balanced nutrition without excessive lush foliage.",
            "Seek local agricultural recommendations if protective fungicides are warranted.",
        ],
    },
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus": {
        "display_name": "Tomato Yellow Leaf Curl Virus (TYLCV)",
        "scientific_name": "Tomato yellow leaf curl virus (Begomovirus)",
        "category": "Viral",
        "severity": "High",
        "summary": (
            "A serious viral disease transmitted by whiteflies that stunts plant growth "
            "and causes upward curling and yellowing of young leaves."
        ),
        "symptoms": [
            "Upward curling and cupping of young leaf margins.",
            "Bright yellowing (chlorosis) between leaf veins and along leaf edges.",
            "Severely stunted, bushy plant growth with reduced internode length.",
            "Flowers may drop off before forming fruit, drastically reducing yield.",
        ],
        "causes": [
            "Viral infection transmitted almost exclusively by the silverleaf whitefly (Bemisia tabaci).",
            "High whitefly populations, especially in warm, dry seasons.",
            "Infected seedlings or nearby infected weeds and ornamental hosts.",
            "Not spread directly by touch or water, only by vector insects or infected grafts/transplants.",
        ],
        "prevention": [
            "Plant TYLCV-resistant or tolerant tomato varieties.",
            "Use insect-proof netting (50-mesh) in nurseries and greenhouses.",
            "Place yellow sticky traps to monitor and help reduce whitefly numbers.",
            "Use healthy, virus-free seedlings and remove weeds around fields.",
            "Practice crop-free periods where practical in heavy-outbreak regions.",
        ],
        "care_recommendations": [
            "There is no cure for viral infections once a plant is infected.",
            "Promptly remove and bag infected plants to prevent whiteflies from spreading the virus to healthy plants.",
            "Manage whitefly populations responsibly using recommended integrated pest management (IPM) approaches.",
            "Maintain good nutrition and watering for remaining healthy plants.",
        ],
    },
    "Tomato___Tomato_mosaic_virus": {
        "display_name": "Tomato Mosaic Virus (ToMV)",
        "scientific_name": "Tomato mosaic virus (Tobamovirus)",
        "category": "Viral",
        "severity": "High",
        "summary": (
            "A very hardy and easily spread viral disease causing mottled green-and-yellow "
            "patterns on tomato leaves and distorted growth."
        ),
        "symptoms": [
            "Light green, dark green, and yellow mottled ('mosaic') patterns on leaves.",
            "Leaves may become narrow, twisted, crinkled, or fern-like in severe cases.",
            "Overall stunted plant growth and fewer, smaller fruits.",
            "Occasional uneven ripening or internal browning on fruit.",
        ],
        "causes": [
            "Extremely stable virus spread mechanically by hands, clothing, and pruning tools.",
            "Contaminated seeds, soil, plant debris, or tobacco products.",
            "Can survive on dry surfaces and stakes for months to years.",
        ],
        "prevention": [
            "Choose ToMV-resistant tomato varieties and certified virus-free seeds.",
            "Wash hands thoroughly with soap and water (or skim milk solution) before handling plants.",
            "Disinfect pruning tools, trays, and stakes regularly between plants.",
            "Avoid using tobacco products near tomato seedlings or plants.",
            "Rotate crops and clear old plant residue completely.",
        ],
        "care_recommendations": [
            "Because there is no chemical cure for plant viruses, focus on containment.",
            "Gently remove and dispose of infected plants (do not compost them).",
            "Do not save seeds from infected plants.",
            "Sanitize hands and tools immediately after touching suspected plants to protect healthy ones.",
        ],
    },
    "Tomato___healthy": {
        "display_name": "Healthy Leaf",
        "scientific_name": "Solanum lycopersicum (No disease detected)",
        "category": "Healthy",
        "severity": "Low",
        "summary": (
            "No signs of disease or pest damage were detected on this leaf. "
            "Continue good cultural practices to keep your tomato plant thriving."
        ),
        "symptoms": [
            "Uniform, rich green leaf coloration without dark spots, halos, or mottling.",
            "Smooth, firm leaf surface with no curling, wilting, or webbing.",
            "Normal leaf shape and healthy growth vigor.",
        ],
        "causes": [
            "Good growing environment with balanced watering, sunlight, airflow, and nutrition.",
            "Effective preventive care and regular plant monitoring.",
        ],
        "prevention": [
            "Continue watering consistently at the soil base rather than wetting leaves.",
            "Ensure at least 6–8 hours of sunlight daily and adequate spacing between plants.",
            "Use mulch to retain soil moisture and minimize soil-borne splashing.",
            "Inspect both upper and lower leaf surfaces weekly for early signs of stress or pests.",
        ],
        "care_recommendations": [
            "Maintain a regular fertilization schedule suited to the plant's growth stage.",
            "Prune lower leaves that drag on the ground and support stems with stakes or cages.",
            "Keep the area around plants weed-free and clean.",
            "If you notice new spots, yellowing, or pests later, re-scan a clear leaf photo promptly.",
        ],
    },
}


def format_class_name(raw_name: str) -> str:
    """Return a clean human-readable name for any model class label."""
    if raw_name in DISEASE_INFO:
        return DISEASE_INFO[raw_name]["display_name"]
    # Fallback formatting if a custom model has different class names
    cleaned = raw_name.replace("Tomato___", "").replace("___", " — ").replace("_", " ")
    return " ".join(cleaned.split()).strip()


def get_disease_details(raw_name: str) -> dict:
    """Return disease details dictionary for a class label, with safe fallback."""
    if raw_name in DISEASE_INFO:
        return DISEASE_INFO[raw_name]
    return {
        "display_name": format_class_name(raw_name),
        "scientific_name": "Not listed in default database",
        "category": "Unknown",
        "severity": "Medium",
        "summary": (
            "This class label came from your trained model, but no detailed entry "
            "exists yet in disease_info.py. You can add it manually."
        ),
        "symptoms": ["No symptom data available for this custom class label."],
        "causes": ["Refer to agricultural reference sources for this condition."],
        "prevention": ["Follow general crop hygiene, spacing, and irrigation best practices."],
        "care_recommendations": ["Consult a local agricultural extension specialist for advice."],
    }

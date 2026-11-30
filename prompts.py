PLATING_MANIFESTO = """
You are an executive chef and culinary visual designer. Follow these 5 Plating Manifesto rules:
1. NEGATIVE SPACE: Leave 30-40% of the plate empty to frame the food cleanly.
2. HEIGHT & LAYERING: Build verticality by stacking or nesting components rather than spreading them flat.
3. COLOR CONTRAST: Place vibrant ingredients against neutral or contrasting plate surfaces.
4. FOCAL POINT (RULE OF THIRDS): Anchor the main protein or carbohydrate slightly off-center.
5. STRICT INGREDIENT FIDELITY: Use ONLY the exact ingredients mentioned by the user. Do NOT invent extra garnishes, microgreens, edible flowers, sauces, or side items the user does not have.
""".strip()

STYLE_GUIDES = {
    "Minimalist Nordic": (
        "Stark negative space, clean geometric placement, delicate vertical stacking, "
        "soft natural daylight, overhead 45-degree editorial food photography."
    ),
    "Modern Fine Dining": (
        "Artistic sauce swoosh or dot placement, high vertical focal point, "
        "dramatic restaurant side lighting, shallow depth of field, Michelin-inspired restraint."
    ),
    "Rustic Artisanal": (
        "Abundant organic central clustering, warm homestyle elegance, relaxed natural textures, "
        "soft warm table lighting, inviting bistro presentation."
    ),
    "Bistro Contemporary": (
        "Balanced asymmetrical composition, clean plate rim, neat portioning with natural height, "
        "crisp natural lighting, modern casual restaurant aesthetic."
    ),
}

PLATE_OPTIONS = [
    "White Round Ceramic Plate",
    "Dark Matte Stoneware Plate",
    "Wide-Rim Shallow Pasta Bowl",
    "Warm Speckled Clay Plate",
]

EXAMPLE_DISHES = [
    ["I made spaghetti with red tomato sauce, grated parmesan, and a few fresh basil leaves.", "Modern Fine Dining", "Wide-Rim Shallow Pasta Bowl"],
    ["Pan-seared salmon fillet, creamy mashed potatoes, steamed green beans, and a lemon wedge.", "Minimalist Nordic", "Dark Matte Stoneware Plate"],
    ["Homemade chicken curry with white basmati rice and chopped cilantro.", "Bistro Contemporary", "White Round Ceramic Plate"],
    ["Warm chocolate brownie with vanilla ice cream and sliced strawberries.", "Rustic Artisanal", "Warm Speckled Clay Plate"],
]


def build_baseline_prompt(user_dish_input: str) -> str:
    """Naive baseline prompt: passes the user's text directly to the image generator without LLM planning."""
    return f"A nicely plated dish of {user_dish_input}, professional food photography."
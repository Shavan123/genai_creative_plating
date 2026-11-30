import json
import os
from datetime import datetime
from dotenv import load_dotenv
from PIL import Image

load_dotenv()
RESULTS_DIR = os.getenv("RESULTS_DIR", "results")


def save_experiment_run(
    user_dish_input: str,
    parsed_ingredients: str,
    style: str,
    plate_type: str,
    guided_prompt: str,
    steps_text: str,
    guided_img: Image.Image,
    guided_eval: str,
    baseline_img: Image.Image,
    baseline_eval: str,
) -> str:
    """Saves text inputs, prompts, generated images, and evaluations to a timestamped folder."""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = os.path.join(RESULTS_DIR, f"run_{timestamp}")
    os.makedirs(run_dir, exist_ok=True)

    guided_img.save(os.path.join(run_dir, "1_output_manifesto_guided.png"))
    baseline_img.save(os.path.join(run_dir, "2_output_naive_baseline.png"))

    metadata = {
        "timestamp": timestamp,
        "user_dish_input": user_dish_input,
        "parsed_ingredients": parsed_ingredients,
        "selected_style": style,
        "selected_plate": plate_type,
        "manifesto_guided_prompt": guided_prompt,
        "plating_instructions": steps_text,
        "manifesto_evaluation": guided_eval,
        "baseline_evaluation": baseline_eval,
    }

    with open(os.path.join(run_dir, "experiment_log.json"), "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)

    return run_dir
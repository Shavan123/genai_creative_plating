import json
import re
import torch
from PIL import Image
from models import get_device, get_qwen_vlm, get_sdxl_turbo
from prompts import (
    FEW_SHOT_GROUNDING,
    PLATING_MANIFESTO,
    STYLE_GUIDES,
    condition_a_prime_prompt,
)


def _run_qwen_chat(messages: list[dict], max_new_tokens: int = 350, temperature: float = 0.3) -> str:
    """Runs local inference on Qwen/Qwen3.5-2B for either text-only or image+text prompts."""
    model, processor = get_qwen_vlm()
    inputs = processor.apply_chat_template(
        messages,
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
    ).to(model.device)

    gen_kwargs = {
        "max_new_tokens": max_new_tokens,
        "do_sample": temperature > 0.0,
    }
    if temperature > 0.0:
        gen_kwargs["temperature"] = temperature
        gen_kwargs["top_p"] = 0.9

    with torch.no_grad():
        output_ids = model.generate(**inputs, **gen_kwargs)

    generated_ids = output_ids[0][inputs["input_ids"].shape[-1] :]
    raw_text = processor.decode(generated_ids, skip_special_tokens=True).strip()

    # Strip <think>...</think> blocks if emitted, and clean markdown JSON fences
    raw_text = re.sub(r"<think>.*?</think>", "", raw_text, flags=re.DOTALL).strip()
    if raw_text.startswith("```"):
        raw_text = raw_text.strip("`").removeprefix("json").strip()
    return raw_text


def plan_plating_layout(user_dish_input: str, style: str, plate_type: str) -> dict:
    """System 1 (LLM): Parses user's dish description and designs a Manifesto-compliant layout."""
    client = get_client()
    style_desc = STYLE_GUIDES.get(style, STYLE_GUIDES["Minimalist Nordic"])

    system_prompt = (
        f"{PLATING_MANIFESTO}\n\n"
        "Your task is to take a home cook's casual description of their dish/ingredients and return a JSON object with exactly three keys:\n"
        '1. "parsed_ingredients": A clean comma-separated list of ONLY the ingredients the user actually has.\n'
        '2. "image_prompt": A detailed, realistic food photography prompt (60-90 words) describing how to arrange ONLY those exact ingredients on the requested plate in the chosen aesthetic. Specify exact positions (e.g., off-center, stacked, sauce swoosh), negative space, and lighting. Explicitly forbid adding unmentioned garnishes.\n'
        '3. "plating_steps": A string with 3 concise, numbered steps telling the home cook how to physically assemble the plate.\n'
        "Return ONLY valid JSON without markdown formatting."
    )

    user_prompt = (
        f"User dish/ingredients: {user_dish_input}\n"
        f"Chosen Aesthetic: {style} ({style_desc})\n"
        f"Plate Type: {plate_type}"
    )

    response = client.chat_completion(
        model=LLM_MODEL,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        max_tokens=450,
        temperature=0.4,
    )

    raw_text = response.choices[0].message.content.strip()
    # Strip markdown code fences if the LLM wraps the JSON
    if raw_text.startswith("```"):
        raw_text = raw_text.strip("`").removeprefix("json").strip()

    try:
        plan = json.loads(raw_text)
    except json.JSONDecodeError:
        # Fallback if model returns non-JSON text
        plan = {
            "parsed_ingredients": user_dish_input,
            "image_prompt": (
                f"Realistic food photography of {user_dish_input} plated on a {plate_type} "
                f"in a {style} aesthetic ({style_desc}), generous negative space, clean rim, no extra garnishes."
            ),
            "plating_steps": raw_text,
        }

    return plan


def generate_plating_concepts(
    user_dish_input: str, style: str, plate_type: str
) -> tuple[Image.Image, Image.Image, str, str, str]:
    """Full Multi-System Pipeline: LLM Layout Planning -> Diffusion Rendering (Guided vs. Baseline)."""
    if not user_dish_input or not user_dish_input.strip():
        raise ValueError("Please describe your dish or ingredients first.")

    client = get_client()
    clean_input = user_dish_input.strip()

    # Step 1: LLM Culinary Layout Planner
    plan = plan_plating_layout(clean_input, style, plate_type)
    parsed_ingredients = plan.get("parsed_ingredients", clean_input)
    guided_prompt = plan.get("image_prompt", "")
    steps_text = plan.get("plating_steps", "")

    # Step 2: Render Manifesto-Guided Plating Image
    guided_img = client.text_to_image(
        prompt=guided_prompt,
        model=IMAGE_MODEL,
        width=768,
        height=768,
    )

    # Step 3: Render Naive Baseline Image (for Week 10-11 comparison)
    baseline_prompt = build_baseline_prompt(clean_input)
    baseline_img = client.text_to_image(
        prompt=baseline_prompt,
        model=IMAGE_MODEL,
        width=768,
        height=768,
    )

    return guided_img, baseline_img, guided_prompt, steps_text, parsed_ingredients
import base64
import io
import os
from dotenv import load_dotenv
from PIL import Image
from pipeline import get_client

load_dotenv()
VLM_EVAL_MODEL = os.getenv("VLM_EVAL_MODEL", "Qwen/Qwen2.5-VL-7B-Instruct")


def _image_to_data_url(image: Image.Image) -> str:
    buffer = io.BytesIO()
    image.convert("RGB").save(buffer, format="JPEG", quality=85)
    b64_str = base64.b64encode(buffer.getvalue()).decode("utf-8")
    return f"data:image/jpeg;base64,{b64_str}"


def evaluate_plating(available_ingredients: str, generated_image: Image.Image) -> str:
    """Scores a generated plating image on Ingredient Fidelity and Manifesto Aesthetics."""
    if generated_image is None:
        return "No image available to evaluate."

    client = get_client()
    img_url = _image_to_data_url(generated_image)

    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": img_url}},
                {
                    "type": "text",
                    "text": (
                        f"You are a culinary design evaluator. Compare this generated plating image against "
                        f"the user's actual available ingredients: [{available_ingredients}].\n\n"
                        "Score each criterion from 1 (poor) to 5 (excellent):\n"
                        "- Ingredient Fidelity (1-5): Does the plate use ONLY the listed ingredients without hallucinating extra garnishes, sauces, or sides?\n"
                        "- Negative Space & Balance (1-5): Is 30-40% of the plate clean negative space with a clear focal point?\n"
                        "- Home Reproducibility (1-5): Could a home cook realistically plate their food like this?\n\n"
                        "Format your response cleanly as:\n"
                        "Ingredient Fidelity: X/5\n"
                        "Negative Space & Balance: X/5\n"
                        "Home Reproducibility: X/5\n"
                        "Critique: <2 concise sentences explaining strengths and any hallucinated elements>"
                    ),
                },
            ],
        }
    ]

    response = client.chat_completion(
        model=VLM_EVAL_MODEL,
        messages=messages,
        max_tokens=220,
        temperature=0.2,
    )
    return response.choices[0].message.content.strip()
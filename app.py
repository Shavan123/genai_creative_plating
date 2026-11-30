import gradio as gr
from evaluator import score_plating_image
from logger import save_experiment_run
from pipeline import generate_llm_plan, render_image, run_condition_c_critic
from prompts import (
    BENCHMARK_DISHES,
    PLATE_OPTIONS,
    STYLE_GUIDES,
    build_condition_a_prime_prompt,
)

def handle_generate_plating(user_dish_input, style, plate_type):
    try:
        guided_img, baseline_img, prompt_used, steps, parsed_ingredients = (
            generate_plating_concepts(user_dish_input, style, plate_type)
        )
        guided_score = evaluate_plating(parsed_ingredients, guided_img)
        baseline_score = evaluate_plating(parsed_ingredients, baseline_img)

        saved_path = save_experiment_run(
            user_dish_input=user_dish_input,
            parsed_ingredients=parsed_ingredients,
            style=style,
            plate_type=plate_type,
            guided_prompt=prompt_used,
            steps_text=steps,
            guided_img=guided_img,
            guided_eval=guided_score,
            baseline_img=baseline_img,
            baseline_eval=baseline_score,
        )
        gr.Info(f"Plating concepts generated and saved to '{saved_path}'")
        return guided_img, steps, guided_score, baseline_img, baseline_score, prompt_used
    except Exception as e:
        raise gr.Error(f"Generation failed: {str(e)}")


with gr.Blocks(title="AI Creative Plating Assistant") as demo:
    gr.Markdown(
        "# AI Creative Plating Assistant\n"
        "Describe the dish or ingredients you cooked, pick a plating aesthetic, and get a "
        "**Plating Manifesto**-guided visual concept plus step-by-step assembly instructions."
    )

    with gr.Row():
        # Left Column: Prompt & Aesthetic Controls
        with gr.Column(scale=1):
            dish_input = gr.Textbox(
                label="1. Describe Your Dish or Available Ingredients",
                placeholder="e.g., I made pan-seared salmon, mashed potatoes, and green beans, and want to plate it nicely.",
                lines=4,
            )

            style_dropdown = gr.Dropdown(
                choices=list(STYLE_GUIDES.keys()),
                value="Minimalist Nordic",
                label="2. Select Plating Aesthetic",
            )

            plate_dropdown = gr.Dropdown(
                choices=PLATE_OPTIONS,
                value=PLATE_OPTIONS[0],
                label="3. Select Plate / Vessel",
            )

            generate_btn = gr.Button("Generate Plating Concepts", variant="primary")

            gr.Examples(
                examples=EXAMPLE_DISHES,
                inputs=[dish_input, style_dropdown, plate_dropdown],
                label="Quick-Test Example Dishes",
            )

        # Right Column: Outputs & Baseline Evaluation
        with gr.Column(scale=2):
            with gr.Tabs():
                with gr.Tab("Manifesto-Guided Plating (Our System)"):
                    guided_output = gr.Image(label="Suggested Plating Visual")
                    steps_output = gr.Markdown(label="Actionable Plating Guide")
                    guided_eval = gr.Textbox(
                        label="Automated VLM-as-a-Judge Evaluation",
                        lines=5,
                        interactive=False,
                    )

                with gr.Tab("Naive Baseline Comparison (Research Control)"):
                    gr.Markdown(
                        "*Direct text-to-image generation using your raw input without LLM layout planning:*"
                    )
                    baseline_output = gr.Image(label="Unconstrained Baseline Output")
                    baseline_eval = gr.Textbox(
                        label="Baseline VLM-as-a-Judge Evaluation",
                        lines=5,
                        interactive=False,
                    )

                with gr.Tab("LLM Layout Prompt Inspector"):
                    prompt_debug = gr.Textbox(
                        label="Spatial Prompt Constructed by LLM Planner",
                        lines=5,
                        interactive=False,
                    )

    generate_btn.click(
        fn=handle_generate_plating,
        inputs=[dish_input, style_dropdown, plate_dropdown],
        outputs=[
            guided_output,
            steps_output,
            guided_eval,
            baseline_output,
            baseline_eval,
            prompt_debug,
        ],
    )

if __name__ == "__main__":
    demo.launch()

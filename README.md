# AI Creative Plating Assistant

A Proof-of-Concept (PoC) Creativity Support Tool and experimental testbed developed for the **Generative AI course**. The system bridges the gap between cooking a meal and presenting it visually by translating natural language dish descriptions into structured spatial layouts, rendered plating concepts, and step by step home cook assembly instructions.

---

## Project Type & Overview
This project is implemented as a **Proof-of-Concept (PoC)** rather than a large-scale production system or a reimplementation of an existing repository. It runs on compact, ungated open-weight models inside a single free **Google Colab T4 GPU (15 GB VRAM)**, using a controlled 10-dish text benchmark (`BENCHMARK_DISHES`) to explore the creative workflow and test spatial prompting.

---

## Installation & Usage
No Hugging Face tokens (`HF_TOKEN`) or `.env` files are required because all models are ungated and downloaded automatically at runtime.

1. Open `genai_plating_project.ipynb` in [Google Colab](https://colab.research.google.com/).
2. Enable a GPU via **Runtime $\to$ Change runtime type $\to$ T4 GPU**.
3. Run the notebook cells as needed:
   - **Cell 1 - Setup:** Clones this repository, installs `requirements.txt`, and verifies CUDA availability.
   - **Cell 2 - Sanity Check:** Runs a single dish (`D01`) through Conditions `A'` and `B` to verify VRAM usage, JSON parsing, and image rendering.
   - **Cell 3 - Batch Experiment:** Calls `run_batch()` for `grounding="manifesto"` (all 10 dishes × 4 conditions × 3 seeds) and `grounding="few_shot"` (first 4 dishes × Conditions `B` and `C` × 3 seeds), writing images and logs to `data/`.
   - **Cell 4 - Git Push:** Commits and pushes the updated `data/` folder back to GitHub.
   - **Cell 5 - Summary & Export:** Loads `experiment_records.jsonl` into a `pandas` table, prints mean VLM and CLIP scores per grounding mode and condition, and zips `data/` into `plating_dataset.zip` for download.
   - **Cell 6 - Interactive Demo:** Launches `app.py` with `share=True` for live testing on custom dishes.

*(Note: To only run the live interactive demo, you only need to run **Cell 1 (Setup)** and **Cell 6 (Interactive Demo)**. Cells 2-4 do not need to be rerun, they were used for initial sanity checks and generating the experiment dataset, which is already saved in `data/`.)*

### Using the Interactive Gradio Demo (`app.py`)
1. Use the interactive UI directly in Colab or click the public `https://....gradio.live` link it prints. If running locally, open the URL printed in your terminal.
2. Enter a dish description or list of ingredients, or click one of the preset examples from `BENCHMARK_DISHES[:4]`.
3. Select a Style, Plate Type, Grounding Mode (`manifesto` or `few_shot`), and Seed.
4. Click **Generate & Compare Conditions** to view side by side outputs for:
   - **Condition `A'` (Matched Control)**
   - **Condition `B` (LLM Spatial Plan)**
   - **Condition `C` (Plan + Critic)**
5. Below the images, you can read each condition's VLM rubric score (`Fidelity`, `Balance`, `Repro`, `Total /15`, and critique), the parsed ingredients, the LLM's planned spatial features, home cook assembly steps, and the exact prompts sent to SDXL-Turbo.

---

## Models, Dependencies & Licensing
This project is strictly for non-commercial academic research. All models are loaded via Hugging Face and remain subject to their respective models' original licenses:
- Qwen/Qwen3.5-2B (Alibaba, via transformers) - Used for both spatial layout planning and VLM-as-a-Judge scoring (Apache 2.0).

- stabilityai/sdxl-turbo (Stability AI, via diffusers) - Used for 4-step 512×512 text-to-image rendering (guidance_scale=0.0, CFG-free distilled inference). Subject to the Stability AI Community License Agreement, which also applies to synthetic images stored in data/images/.

- openai/clip-vit-base-patch32 (OpenAI, via transformers) - Used in critic.py for continuous image-text similarity ranking in Condition C and batch logging (MIT License).

### Dependencies (`requirements.txt`)
All Python packages are listed in `requirements.txt` and installed via `pip install -r requirements.txt`:\
torch>=2.2.0\
transformers>=5.0.0\
diffusers>=0.30.0\
accelerate>=0.33.0\
gradio>=5.0.0\
pillow>=10.0.0\
pandas>=2.2.0\
scipy>=1.12.0

---
## Major developmental milestones
On 25-10-26 we had set out work distribution and developed an outline on the form of the project
On 30-11-26 we had a working prototype
On 08-12-26 we had a working and running system that generated images of different dishes
On 16-12-26 the survey was published and shared to our participants
On 20-12-26 we closed the survey and collected the recorded responses

## Authors & Task Allocation
Martijn Biemans(s2168278): prompts.py\
Shavan Sewradj(s3959058): prompts.py, models.py, evaluator.py, pipeline.py, genai_plating_project.ipynb\
Niels van der Goot (s3897265): prompts.py, critic.py, run_experiments.py, app.py, genai_plating_project.ipynb
We all did research in how we should design this system.
Niels and Shavan implemented the code of the AI and Martijn designed the human study. We had weekly meetings on Wednesdays where we would work on the project together and discuss problems we encountered and where we helped each other solve these problems.
The report was written by all three members.
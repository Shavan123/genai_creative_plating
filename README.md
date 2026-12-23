# AI Creative Plating Assistant

A Proof-of-Concept (PoC) Creativity Support Tool and experimental testbed developed for the **Generative AI course**. The system bridges the gap between cooking a meal and presenting it visually by translating natural language dish descriptions into structured spatial layouts, rendered plating concepts, and step by step home cook assembly instructions.

---

## Project Type & Overview
This project is implemented as a **Proof-of-Concept (PoC)** rather than a large-scale production system or a reimplementation of an existing repository. It runs on compact, ungated open-weight models inside a single free **Google Colab T4 GPU (15 GB VRAM)**, using a controlled 10-dish text benchmark (`BENCHMARK_DISHES`) to explore the creative workflow and test spatial prompting.

### Research Question
> **

## Installation & Usage

No Hugging Face tokens (`HF_TOKEN`) or `.env` files are required because all models are ungated and downloaded automatically at runtime.

### Option 1: Google Colab (Recommended)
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

## Models, Dependencies & Licensing
This project is strictly for non-commercial academic research. All models are loaded via Hugging Face and remain subject to their respective models' original licenses:
- Qwen/Qwen3.5-2B (Alibaba, via transformers) - Used for both spatial layout planning and VLM-as-a-Judge scoring (Apache 2.0).

- stabilityai/sdxl-turbo (Stability AI, via diffusers) - Used for 4-step 512×512 text-to-image rendering (guidance_scale=0.0, CFG-free distilled inference). Subject to the Stability AI Community License Agreement, which also applies to synthetic images stored in data/images/.

- openai/clip-vit-base-patch32 (OpenAI, via transformers) - Used in critic.py for continuous image-text similarity ranking in Condition C and batch logging (MIT License).

## Authors
Martijn Biemans(s2168278)\
Shavan Sewradj(s3959058)\
Niels van der Goot (s3897265)
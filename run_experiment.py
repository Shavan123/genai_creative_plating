import itertools
import json
import os
import random
import hashlib
from evaluator import score_plating_image
from models import IMAGE_MODEL_ID, VLM_LLM_MODEL_ID
from pipeline import count_clip_tokens, generate_llm_plan, render_image, run_condition_c_critic, 
from prompts import (
    BENCHMARK_DISHES,
    build_condition_a_prime_prompt,
    build_condition_a_prompt,
)

DEFAULT_SEEDS = [42, 108]

KEEP_PAIRS = {
    frozenset(("A_prime_matched", "B_llm_plan")),
    frozenset(("B_llm_plan", "C_plan_critic")),
    frozenset(("A_naive", "A_prime_matched")),
}

DATASET_DIR = "data"
IMAGES_DIR = os.path.join(DATASET_DIR, "images")
LOG_FILE = os.path.join(DATASET_DIR, "experiment_records.jsonl")
PAIRS_FILE = os.path.join(DATASET_DIR, "pairwise_study_tasks.json")


import itertools
import json
import os
import random
from evaluator import score_plating_image
from models import IMAGE_MODEL_ID, VLM_LLM_MODEL_ID
from pipeline import generate_llm_plan, render_image, run_condition_c_critic
from prompts import (
    BENCHMARK_DISHES,
    condition_a_prime_prompt,
    condition_a_prompt,
)

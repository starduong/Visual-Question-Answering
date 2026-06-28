"""
MNIST-VQA Dataset Generator v3.0
====================================
Generate VQA (Visual Question Answering) dataset from MNIST images on a 3x3 grid.

Strictly adhere to 5 golden rules:
  1. Unique Entities     - no duplicate digits in 1 image (max 9 cells -> 9 digits)
  2. Density Constraint  - 2/3/4/5/6/7/8/9 digits with different ratios per split
                           Train : 5/10/15/20/20/15/10/5   (bell-curve, diverse)
                           Val   : 3/5/10/15/20/20/15/12   (skewed towards more digits)
                           Test  : 2/3/8/12/18/22/20/15    (hardest, many 7-9 digits)
  3. Label Balancing     - "empty"/"no" max 10% per budget / group
  4. Data Pipeline       - output images/ + dataset.json + metadata.json
  5. Curriculum Density  - difficulty increases from train -> val -> test

Generates 5 question groups:
  Group 1 - Absolute Position
  Group 2 - Object Localization
  Group 3 - Relative Position (Spatial Reasoning)
  Group 4 - Existence / Yes-No
  Group 5 - Counting & Identification
"""

import os
import sys
import json
import gzip
import struct
import random
import argparse
import urllib.request
from pathlib import Path
from typing import Optional

import numpy as np
from PIL import Image
from tqdm import tqdm

# ──────────────────────────────────────────────
#  CONSTANTS
# ──────────────────────────────────────────────

# 9 fixed positions on the 3x3 grid (name -> (row, col))
CELL_NAMES: list[str] = [
    "top-left",
    "top-center",
    "top-right",
    "center-left",
    "center",
    "center-right",
    "bottom-left",
    "bottom-center",
    "bottom-right",
]
NAME_TO_RC: dict[str, tuple[int, int]] = {
    name: (i // 3, i % 3) for i, name in enumerate(CELL_NAMES)
}
RC_TO_NAME: dict[tuple[int, int], str] = {v: k for k, v in NAME_TO_RC.items()}

# Output image size
IMG_SIZE = 150  # pixels
CELL_SIZE = IMG_SIZE // 3  # 50px per cell
DIGIT_SIZE = 28  # Original MNIST size 28x28

# Fix #2: Resize digit larger for easier CNN detection
DIGIT_RENDER_SIZE = 36  # resize to 36x36 (instead of 28x28)
DIGIT_OFFSET = (CELL_SIZE - DIGIT_RENDER_SIZE) // 2  # center within the cell

# Fix #3: Random jitter +/-4px to prevent CNN from learning absolute coordinates
MAX_JITTER = 4

# Digit density ratio per image - default values (train)
# Key = number of digits, value = sampling weight
DENSITY_WEIGHTS = {
    2: 0.05, 3: 0.10, 4: 0.15, 5: 0.20,
    6: 0.20, 7: 0.15, 8: 0.10, 9: 0.05,
}

# Density weights per split (curriculum: train -> val -> test getting harder)
# Train: balanced bell-curve around 5-6 digits
DENSITY_WEIGHTS_TRAIN = {
    2: 0.05,  #  5%  - few digits -> easy questions
    3: 0.10,  # 10%
    4: 0.15,  # 15%
    5: 0.20,  # 20%  - peak along with 6
    6: 0.20,  # 20%  - peak along with 5
    7: 0.15,  # 15%
    8: 0.10,  # 10%
    9: 0.05,  #  5%  - max density -> hardest
}
# Val: skewed towards more digits (peak at 6-7)
DENSITY_WEIGHTS_VAL = {
    2: 0.03,
    3: 0.05,
    4: 0.10,
    5: 0.15,
    6: 0.20,
    7: 0.20,
    8: 0.15,
    9: 0.12,
}
# Test: hardest, heavily skewed towards high-density (peak at 7-8)
DENSITY_WEIGHTS_TEST = {
    2: 0.02,
    3: 0.03,
    4: 0.08,
    5: 0.12,
    6: 0.18,
    7: 0.22,
    8: 0.20,
    9: 0.15,
}

# Distribution of question groups for random selection
# Group 3 (Spatial Reasoning) increased because more digits imply more spatial relationships
GROUP_WEIGHTS = {1: 0.22, 2: 0.20, 3: 0.28, 4: 0.15, 5: 0.15}

# Weights for high-density images (7-9 digits): strongly increase Group 2,3 (more objects & relations)
GROUP_WEIGHTS_HIGH_DENSITY = {1: 0.15, 2: 0.25, 3: 0.35, 4: 0.12, 5: 0.13}

# Number of required questions / image per coverage strategy
REQUIRED_GROUPS_PER_IMAGE = [
    1,
    3,
    5,
]  # Absolute, Relative, Counting (local/global/reasoning)

# Maximum "empty" / "no" ratio per group
MAX_NEGATIVE_RATIO = 0.10

# Maximum digits allowed on the 3x3 grid (9 cells)
MAX_DIGITS_PER_IMAGE = 9  # <= 9 cells on the 3x3 grid, using full range 2-9

# MNIST download mirrors
MNIST_URLS = {
    "train-images": "https://raw.githubusercontent.com/fgnt/mnist/master/train-images-idx3-ubyte.gz",
    "train-labels": "https://raw.githubusercontent.com/fgnt/mnist/master/train-labels-idx1-ubyte.gz",
}

# ──────────────────────────────────────────────
#  MNIST LOADER
# ──────────────────────────────────────────────


def download_mnist(data_dir: Path) -> dict[str, np.ndarray]:
    """Download & cache MNIST. Returns {'images': ndarray (N,28,28), 'labels': ndarray (N,)}."""
    data_dir.mkdir(parents=True, exist_ok=True)
    cache_file = data_dir / "mnist_cache.npz"

    if cache_file.exists():
        print("[MNIST] Using existing cache...")
        d = np.load(cache_file)
        return {"images": d["images"], "labels": d["labels"]}

    print("[MNIST] Downloading MNIST data...")
    headers = {"User-Agent": "Mozilla/5.0"}

    # Download images
    req = urllib.request.Request(MNIST_URLS["train-images"], headers=headers)
    with urllib.request.urlopen(req, timeout=60) as r:
        raw = r.read()
    raw_img = gzip.decompress(raw)
    offset = 16
    n = struct.unpack_from(">I", raw_img, 4)[0]
    images = np.frombuffer(raw_img[offset:], dtype=np.uint8).reshape(n, 28, 28)

    # Download labels
    req = urllib.request.Request(MNIST_URLS["train-labels"], headers=headers)
    with urllib.request.urlopen(req, timeout=60) as r:
        raw = r.read()
    raw_lbl = gzip.decompress(raw)
    labels = np.frombuffer(raw_lbl[8:], dtype=np.uint8)

    np.savez_compressed(cache_file, images=images, labels=labels)
    print(f"[MNIST] Saved cache ({n:,} samples) -> {cache_file}")
    return {"images": images, "labels": labels}


def build_digit_bank(mnist: dict) -> dict[int, list[np.ndarray]]:
    """Group MNIST images by digit labels 0-9."""
    bank: dict[int, list[np.ndarray]] = {d: [] for d in range(10)}
    for img, lbl in zip(mnist["images"], mnist["labels"]):
        bank[int(lbl)].append(img)
    return bank


# ──────────────────────────────────────────────
#  IMAGE GENERATION
# ──────────────────────────────────────────────


def make_image(
    placement: dict[str, int],  # {cell_name: digit}
    digit_bank: dict[int, list[np.ndarray]],
    split: str = "train",
) -> Image.Image:
    """
    Create 150x150 image, paste MNIST digits into corresponding cells.
    placement example: {'top-left': 3, 'center': 7, 'bottom-right': 1}

    Fix #2: Digit is resized to DIGIT_RENDER_SIZE (36x36) for easier CNN detection.
    Fix #3: Random jitter +/- MAX_JITTER px to prevent CNN from learning absolute coords.
    Fix #9: Slight background noise (0-9) instead of pure black.
    """
    # Fix #9: Slight random background noise
    bg = np.random.randint(0, 10, (IMG_SIZE, IMG_SIZE), dtype=np.uint8)
    canvas = Image.fromarray(bg, mode="L")

    for cell_name, digit in placement.items():
        row, col = NAME_TO_RC[cell_name]

        # Base position (centered in cell after resize)
        top = row * CELL_SIZE + DIGIT_OFFSET
        left = col * CELL_SIZE + DIGIT_OFFSET

        # Fix #3: Jitter (train only; val/test have no jitter for stable evaluation)
        if split == "train":
            jitter_x = random.randint(-MAX_JITTER, MAX_JITTER)
            jitter_y = random.randint(-MAX_JITTER, MAX_JITTER)
            top += jitter_y
            left += jitter_x

        # Clamp to ensure digit doesn't go outside the cell
        top = max(
            row * CELL_SIZE, min(top, row * CELL_SIZE + CELL_SIZE - DIGIT_RENDER_SIZE)
        )
        left = max(
            col * CELL_SIZE, min(left, col * CELL_SIZE + CELL_SIZE - DIGIT_RENDER_SIZE)
        )

        # Randomly choose 1 sample from bank
        sample = random.choice(digit_bank[digit])
        digit_img = Image.fromarray(sample, mode="L")

        # Fix #2: Resize digit to DIGIT_RENDER_SIZE
        digit_img = digit_img.resize(
            (DIGIT_RENDER_SIZE, DIGIT_RENDER_SIZE),
            Image.Resampling.BILINEAR,
        )

        canvas.paste(digit_img, (left, top))

    return canvas


# ──────────────────────────────────────────────
#  QUESTION TEMPLATES (Fix #4: NLP robustness)
# ──────────────────────────────────────────────

GROUP1_TEMPLATES = [
    "What is the digit at the {cell}?",
    "Which number is in the {cell} cell?",
    "Identify the digit at the {cell} position.",
    "What number appears at the {cell}?",
    "Tell me the digit located at the {cell}.",
    "What digit can be found at the {cell}?",
]

GROUP2_TEMPLATES = [
    "Where is the digit {digit}?",
    "What is the position of the digit {digit}?",
    "In which cell is the digit {digit} located?",
    "Where can I find the digit {digit}?",
    "What cell contains the digit {digit}?",
]

GROUP3_TEMPLATES = [
    "What is the digit {direction} the digit {digit}?",
    "Which number is {direction} digit {digit}?",
    "Identify the digit located {direction} the digit {digit}.",
    "What number can be found {direction} the digit {digit}?",
    "Which digit is positioned {direction} the digit {digit}?",
    "Tell me the digit that is {direction} the digit {digit}.",
    "What digit appears {direction} the digit {digit}?",
]

GROUP4A_TEMPLATES = [
    "Is there a digit at the {cell}?",
    "Does the {cell} cell contain a digit?",
    "Is any number placed at the {cell}?",
    "Is the {cell} position occupied by a digit?",
    "Can you see a digit at the {cell}?",
]

GROUP4B_TEMPLATES = [
    "Is the digit {a} {direction} the digit {b}?",
    "Does digit {a} appear {direction} digit {b}?",
    "Is {a} positioned {direction} {b}?",
    "Can you confirm that digit {a} is {direction} digit {b}?",
    "Is the number {a} located {direction} the number {b}?",
]

GROUP5A_TEMPLATES = [
    "How many digits are there in the image?",
    "What is the total number of digits in this image?",
    "Count the digits in the image.",
    "How many numbers appear in this image?",
    "What is the digit count in the image?",
]

GROUP5B_TEMPLATES = [
    "Is the digit {digit} in the image?",
    "Does the image contain the digit {digit}?",
    "Can you see the number {digit} in this image?",
    "Is the number {digit} present in this image?",
    "Does the digit {digit} appear anywhere in this image?",
]

# ──────────────────────────────────────────────
#  QUESTION GENERATORS (5 GROUPS)
# ──────────────────────────────────────────────


def gen_group1(placement: dict[str, int], neg_budget: list[int]) -> Optional[dict]:
    """
    Group 1 - Absolute Position
    "What is the digit at the [position]?"
    Answer: "0"-"9" or "empty"
    neg_budget[0]: remaining number of "empty" questions that can be generated
    """
    cell = random.choice(CELL_NAMES)
    answer = str(placement[cell]) if cell in placement else "empty"

    # Control empty ratio
    if answer == "empty":
        if neg_budget[0] <= 0:
            # Force asking about an occupied cell
            filled = list(placement.keys())
            if not filled:
                return None
            cell = random.choice(filled)
            answer = str(placement[cell])
        else:
            neg_budget[0] -= 1

    template = random.choice(GROUP1_TEMPLATES)
    return {
        "question": template.format(cell=cell),
        "answer": answer,
        "group": 1,
    }


def gen_group2(placement: dict[str, int]) -> Optional[dict]:
    """
    Group 2 - Object Localization
    "Where is the digit X?"
    Answer: cell name (always has a correct answer because we select an existing digit)
    """
    if not placement:
        return None
    cell = random.choice(list(placement.keys()))
    digit = placement[cell]
    template = random.choice(GROUP2_TEMPLATES)
    return {
        "question": template.format(digit=digit),
        "answer": cell,
        "group": 2,
    }


_DIRECTIONS = {
    "above": (-1, 0),
    "below": (1, 0),
    "to the left of": (0, -1),
    "to the right of": (0, 1),
}


def gen_group3(placement: dict[str, int], neg_budget: list[int]) -> Optional[dict]:
    """
    Group 3 - Relative Position
    "What is the digit [direction] the digit X?"
    Answer: "0"-"9" or "empty"

    Fix #5: Enumerate all valid pairs first, then sample balancedly
    to avoid relation frequency bias.
    """
    if not placement:
        return None

    # Enumerate all possible (direction, src_digit, answer)
    all_valid: list[tuple[str, int, str]] = []  # (direction, src_digit, tgt_digit_str)
    all_empty: list[tuple[str, int]] = []  # (direction, src_digit)

    for direction, (dr, dc) in _DIRECTIONS.items():
        for src_cell, src_digit in placement.items():
            sr, sc = NAME_TO_RC[src_cell]
            tr, tc = sr + dr, sc + dc
            if 0 <= tr < 3 and 0 <= tc < 3:
                tgt_cell = RC_TO_NAME[(tr, tc)]
                if tgt_cell in placement:
                    all_valid.append((direction, src_digit, str(placement[tgt_cell])))
                else:
                    all_empty.append((direction, src_digit))

    if all_valid and (not all_empty or neg_budget[0] <= 0 or random.random() < 0.75):
        direction, src_digit, answer = random.choice(all_valid)
    elif all_empty and neg_budget[0] > 0:
        direction, src_digit = random.choice(all_empty)
        answer = "empty"
        neg_budget[0] -= 1
    elif all_valid:
        direction, src_digit, answer = random.choice(all_valid)
    else:
        return None

    template = random.choice(GROUP3_TEMPLATES)
    return {
        "question": template.format(direction=direction, digit=src_digit),
        "answer": answer,
        "group": 3,
    }


def gen_group4_a(placement: dict[str, int]) -> Optional[dict]:
    """
    Group 4A - "Is there a digit at the [position]?"
    Answer: "yes" / "no"
    """
    if random.random() < 0.5:
        # Force a yes question
        if not placement:
            return None
        cell = random.choice(list(placement.keys()))
        answer = "yes"
    else:
        # Force a no question
        empty_cells = list(set(CELL_NAMES) - set(placement.keys()))
        if not empty_cells:
            cell = random.choice(list(placement.keys()))
            answer = "yes"
        else:
            cell = random.choice(empty_cells)
            answer = "no"

    template = random.choice(GROUP4A_TEMPLATES)
    return {
        "question": template.format(cell=cell),
        "answer": answer,
        "group": 4,
    }


def gen_group4_b(placement: dict[str, int]) -> Optional[dict]:
    """
    Group 4B - "Is the digit A [direction] the digit B?"
    Answer: "yes" / "no"
    """
    digits_present = list(placement.values())
    if len(digits_present) < 2:
        return None

    direction = random.choice(list(_DIRECTIONS.keys()))
    dr, dc = _DIRECTIONS[direction]

    true_pairs = []
    for b_cell, b_digit in placement.items():
        br, bc = NAME_TO_RC[b_cell]
        ar, ac = br + dr, bc + dc
        if (ar, ac) in RC_TO_NAME:
            a_cell = RC_TO_NAME[(ar, ac)]
            if a_cell in placement:
                true_pairs.append((placement[a_cell], b_digit))

    if true_pairs and random.random() < 0.5:
        a_digit, b_digit = random.choice(true_pairs)
        answer = "yes"
    else:
        # Create a random "no" question
        a_digit = random.choice(digits_present)
        remaining = [d for d in digits_present if d != a_digit]
        if not remaining:
            return None
        b_digit = random.choice(remaining)
        actual_answer = "no"
        for b_cell, bd in placement.items():
            if bd == b_digit:
                br, bc = NAME_TO_RC[b_cell]
                ar, ac = br + dr, bc + dc
                if (ar, ac) in RC_TO_NAME:
                    if placement.get(RC_TO_NAME[(ar, ac)]) == a_digit:
                        actual_answer = "yes"
                        break
        answer = actual_answer

    template = random.choice(GROUP4B_TEMPLATES)
    return {
        "question": template.format(a=a_digit, direction=direction, b=b_digit),
        "answer": answer,
        "group": 4,
    }


def gen_group5_a(placement: dict[str, int]) -> dict:
    """
    Group 5A - "How many digits are there in the image?"
    Answer: "2"-"9" (corresponding to n_digits)
    """
    template = random.choice(GROUP5A_TEMPLATES)
    return {
        "question": template,
        "answer": str(len(placement)),
        "group": 5,
    }


def gen_group5_b(placement: dict[str, int]) -> dict:
    """
    Group 5B - "Is the digit X in the image?"
    Answer: "yes" / "no"
    """
    digits_present = set(placement.values())
    digits_absent = set(range(10)) - digits_present

    if digits_absent and random.random() < 0.5:
        digit = random.choice(list(digits_absent))
        answer = "no"
    else:
        digit = random.choice(list(digits_present))
        answer = "yes"

    template = random.choice(GROUP5B_TEMPLATES)
    return {
        "question": template.format(digit=digit),
        "answer": answer,
        "group": 5,
    }


# ──────────────────────────────────────────────
#  QA GENERATOR PER IMAGE
# ──────────────────────────────────────────────


def generate_qa_for_image(
    placement: dict[str, int],
    n_questions: int = 4,
    neg_ratio: float = MAX_NEGATIVE_RATIO,
) -> list[dict]:
    """
    Generate n_questions diverse questions for an image.
    Ensures at least 1 local (g1), 1 reasoning (g3), 1 global (g5).
    For 5-6 digits: more spatial pairs are available -> utilize Group 3 more.

    neg_ratio controls the overall "empty"/"no" ratio (only for G1, G3).
    Groups 4 and 5B are self-balancing for Yes/No (~50%).
    """
    n_digits = len(placement)

    # Calculate total budget for the whole image (only applies to Group 1, 3)
    total_neg_budget = max(1, round(n_questions * neg_ratio))

    neg_budget_g1 = [max(0, total_neg_budget // 2)]
    neg_budget_g3 = [max(0, total_neg_budget - neg_budget_g1[0])]

    questions: list[dict] = []
    used_groups: set[int] = set()

    def try_add(q_dict: Optional[dict]) -> bool:
        if q_dict:
            questions.append(q_dict)
            used_groups.add(q_dict["group"])
            return True
        return False

    # ── Step 1: Force 1 question per core group ──
    for _ in range(5):  # retry loop
        if 1 not in used_groups:
            try_add(gen_group1(placement, neg_budget_g1))
        if 3 not in used_groups and len(questions) < n_questions:
            try_add(gen_group3(placement, neg_budget_g3))
        if 5 not in used_groups and len(questions) < n_questions:
            if random.random() < 0.5:
                try_add(gen_group5_a(placement))
            else:
                try_add(gen_group5_b(placement))
        if len(questions) >= 3:
            break

    # ── Step 2: For 5+ digits add 1 required Group 2 question ──
    #    (more digits -> Object Localization is more valuable)
    if n_digits >= 5 and 2 not in used_groups and len(questions) < n_questions:
        try_add(gen_group2(placement))

    # ── Step 2b: For 7+ digits add 1 required Group 4 question ──
    #    (more digits -> Yes/No existence is richer)
    if n_digits >= 7 and 4 not in used_groups and len(questions) < n_questions:
        if random.random() < 0.5:
            try_add(gen_group4_a(placement))
        else:
            try_add(gen_group4_b(placement))

    # ── Step 3: Fill up to n_questions according to group distribution ──
    gen_funcs = {
        1: lambda: gen_group1(placement, neg_budget_g1),
        2: lambda: gen_group2(placement),
        3: lambda: gen_group3(placement, neg_budget_g3),
        4: lambda: (
            gen_group4_a(placement)
            if random.random() < 0.5
            else gen_group4_b(placement)
        ),
        5: lambda: (
            gen_group5_a(placement)
            if random.random() < 0.5
            else gen_group5_b(placement)
        ),
    }

    # Select appropriate group weights based on density
    if n_digits >= 7:
        # 7-9 digits: strongly increase Group 2,3 (many objects & spatial relations)
        effective_weights = GROUP_WEIGHTS_HIGH_DENSITY
    elif n_digits >= 5:
        # 5-6 digits: slightly increase Group 3
        effective_weights = {1: 0.18, 2: 0.22, 3: 0.35, 4: 0.12, 5: 0.13}
    else:
        effective_weights = GROUP_WEIGHTS

    groups = list(effective_weights.keys())
    weights = [effective_weights[g] for g in groups]

    max_attempts = n_questions * 12
    attempts = 0
    while len(questions) < n_questions and attempts < max_attempts:
        g = random.choices(groups, weights=weights, k=1)[0]
        q = gen_funcs[g]()
        if q:
            # Avoid fully duplicate questions within the same image
            if q["question"] not in [x["question"] for x in questions]:
                questions.append(q)
        attempts += 1

    return questions[:n_questions]


# ──────────────────────────────────────────────
#  DATASET BUILDER
# ──────────────────────────────────────────────


def generate_dataset(
    output_dir: str | Path,
    n_train: int = 50_000,
    n_val: int = 5_000,
    n_test: int = 5_000,
    q_per_image: int = 4,
    data_cache_dir: str | Path = "mnist_cache",
    seed: int = 42,
) -> None:
    """
    Main function to generate the entire dataset.

    output_dir/
    ├── train/
    │   ├── images/        <- .png images
    │   ├── dataset.json   <- QA pairs list
    │   └── metadata.json  <- split statistics
    ├── val/
    └── test/
    """
    random.seed(seed)
    np.random.seed(seed)

    output_dir = Path(output_dir)
    data_cache_dir = Path(data_cache_dir)

    # Load MNIST
    mnist = download_mnist(data_cache_dir)
    digit_bank = build_digit_bank(mnist)
    print(f"[INFO] Digit bank: {[f'{d}:{len(v)}' for d, v in digit_bank.items()]}")

    splits = {
        "train": n_train,
        "val": n_val,
        "test": n_test,
    }

    # Density weights per split - using predefined constants
    DENSITY_WEIGHTS_BY_SPLIT = {
        "train": DENSITY_WEIGHTS_TRAIN,
        "val": DENSITY_WEIGHTS_VAL,
        "test": DENSITY_WEIGHTS_TEST,
    }

    for split_name, n_images in splits.items():
        split_dir = output_dir / split_name
        img_dir = split_dir / "images"
        img_dir.mkdir(parents=True, exist_ok=True)

        all_qa: list[dict] = []
        # Tracking actual density distribution for metadata logging
        density_counts: dict[int, int] = {
            k: 0 for k in range(2, MAX_DIGITS_PER_IMAGE + 1)
        }

        dw = DENSITY_WEIGHTS_BY_SPLIT[split_name]
        d_keys = list(dw.keys())
        d_vals = list(dw.values())

        print(
            f"\n[{split_name.upper()}] Generating {n_images:,} images x {q_per_image} questions..."
        )
        print(f"  Density weights (2-9 digits): {dw}")

        for idx in tqdm(range(n_images), desc=split_name, ncols=80):
            # 1. Choose digit count (density) based on split
            n_digits = random.choices(d_keys, weights=d_vals, k=1)[0]
            n_digits = min(n_digits, MAX_DIGITS_PER_IMAGE)  # safety clamp
            density_counts[n_digits] += 1

            # 2. Choose random positions (no overlapping cells)
            cells = random.sample(CELL_NAMES, n_digits)

            # 3. Choose unique digits (no duplicates in image)
            digits = random.sample(range(10), n_digits)

            placement = dict(zip(cells, digits))

            # 4. Generate image (jitter only for train)
            img_filename = f"img_{idx:06d}.png"
            img_path = img_dir / img_filename
            img = make_image(placement, digit_bank, split=split_name)
            img.save(img_path)

            # 5. Generate questions - scale up q_per_image for images with more digits
            #    to take advantage of more spatial pairs
            effective_q = q_per_image
            if n_digits >= 8:
                effective_q = min(q_per_image + 4, 10)  # 8-9 digits: extremely many relations
            elif n_digits >= 6:
                effective_q = min(q_per_image + 3, 9)   # 6-7 digits: many relations
            elif n_digits >= 5:
                effective_q = min(q_per_image + 2, 8)
            elif n_digits >= 4:
                effective_q = min(q_per_image + 1, 6)

            questions = generate_qa_for_image(placement, n_questions=effective_q)

            for qa in questions:
                all_qa.append(
                    {
                        "image": f"images/{img_filename}",
                        "question": qa["question"],
                        "answer": qa["answer"],
                        "group": qa["group"],
                        "n_digits": n_digits,
                    }
                )

        # 6. Save dataset.json
        json_path = split_dir / "dataset.json"
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(all_qa, f, ensure_ascii=False, indent=2)

        # 7. Save metadata.json
        meta = {
            "split": split_name,
            "n_images": n_images,
            "n_qa_pairs": len(all_qa),
            "q_per_image_base": q_per_image,
            "density_weights_target": dw,
            "density_counts_actual": {str(k): v for k, v in density_counts.items()},
            "density_ratio_actual": {
                str(k): round(v / n_images, 4) for k, v in density_counts.items()
            },
            "seed": seed,
            "image_size": IMG_SIZE,
            "digit_render_size": DIGIT_RENDER_SIZE,
            "max_jitter": MAX_JITTER if split_name == "train" else 0,
            "grid": "3x3",
            "unique_entities": True,
        }
        meta_path = split_dir / "metadata.json"
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=2)

        # 8. Print statistics
        print_stats(split_name, all_qa, n_images, density_counts)

    print(f"\n[DONE] Dataset saved at: {output_dir.resolve()}")


# ──────────────────────────────────────────────
#  STATISTICS REPORT
# ──────────────────────────────────────────────


def print_stats(
    split: str,
    qa_list: list[dict],
    n_images: int,
    density_counts: dict[int, int] | None = None,
) -> None:
    total = len(qa_list)
    print(f"\n{'-'*60}")
    print(f"  STATISTICS: {split.upper()}  |  {n_images:,} images  |  {total:,} QA pairs")
    print(f"{'-'*60}")

    # ── Actual density distribution ──
    if density_counts:
        print("  Density distribution (digits/image):")
        for k in sorted(density_counts):
            cnt = density_counts[k]
            pct = cnt / n_images * 100
            bar = "#" * int(pct / 2)
            print(f"    {k} digits : {cnt:>7,}  ({pct:5.1f}%)  {bar}")

    # ── Group distribution ──
    from collections import Counter

    group_counts = Counter(qa["group"] for qa in qa_list)
    group_names = {
        1: "Absolute Position",
        2: "Object Localization",
        3: "Relative Position",
        4: "Yes/No Existence",
        5: "Counting & ID",
    }
    print("\n  Question group distribution:")
    for g in sorted(group_counts):
        pct = group_counts[g] / total * 100
        bar = "#" * int(pct / 2)
        print(
            f"    Group {g} ({group_names[g]:<22}): {group_counts[g]:>7,} ({pct:5.1f}%)  {bar}"
        )

    # ── Answer label distribution ──
    answer_counts = Counter(qa["answer"] for qa in qa_list)
    print(f"\n  Top-15 frequent answers:")
    for ans, cnt in answer_counts.most_common(15):
        pct = cnt / total * 100
        print(f"    '{ans:<15}' : {cnt:>7,} ({pct:5.1f}%)")

    # ── Negative labels check ──
    neg_count = answer_counts.get("empty", 0) + answer_counts.get("no", 0)
    neg_pct = neg_count / total * 100
    flag = "OK" if neg_pct <= 25 else ("HIGH" if neg_pct <= 35 else "WARNING")
    print(f"\n  Negative labels ratio (empty+no): {neg_pct:.1f}%  [{flag}]")

    # ── Answer diversity check ──
    n_unique = len(answer_counts)
    print(f"  Unique answers count    : {n_unique}")

    # ── n_digits field check ──
    if qa_list and "n_digits" in qa_list[0]:
        nd_counts = Counter(qa["n_digits"] for qa in qa_list)
        print(f"\n  QA by density:")
        for nd in sorted(nd_counts):
            pct = nd_counts[nd] / total * 100
            print(f"    {nd} digits -> {nd_counts[nd]:>8,} QA ({pct:5.1f}%)")

    print(f"{'-'*60}")


# ──────────────────────────────────────────────
#  CLI
# ──────────────────────────────────────────────


def parse_args():
    parser = argparse.ArgumentParser(
        description="MNIST-VQA Dataset Generator",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--output_dir", default="mnist_vqa_dataset", help="Output directory"
    )
    parser.add_argument("--n_train", type=int, default=50_000, help="Number of train images")
    parser.add_argument("--n_val", type=int, default=5_000, help="Number of validation images")
    parser.add_argument("--n_test", type=int, default=5_000, help="Number of test images")
    parser.add_argument("--q_per_image", type=int, default=4, help="Questions per image")
    parser.add_argument(
        "--cache_dir", default="mnist_cache", help="MNIST cache directory"
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument(
        "-t",
        action="store_true",
        help="Use random seed from current timestamp (overrides --seed)",
    )
    parser.add_argument(
        "--mini", action="store_true", help="Quick run mode (500/50/50 images)"
    )
    parser.add_argument(
        "--random_image", type=str, metavar="PATH", help="Generate 1 random image saved to PATH, print QA, and exit"
    )
    return parser.parse_args()


if __name__ == "__main__":
    import time

    args = parse_args()

    # -t: use random seed based on current time
    if args.t:
        args.seed = int(time.time()) % (2**31)
        print(f"[MODE] Random seed from time: {args.seed}")

    if args.mini:
        print("[MODE] Mini mode - quickly generate 600 images to test pipeline (2-9 digits)")
        args.n_train = 500
        args.n_val = 50
        args.n_test = 50

    if args.random_image:
        print(f"[MODE] Generate 1 random image at {args.random_image}")
        random.seed(args.seed)
        np.random.seed(args.seed)
        mnist = download_mnist(Path(args.cache_dir))
        digit_bank = build_digit_bank(mnist)
        
        n_digits = random.randint(2, MAX_DIGITS_PER_IMAGE)
        cells = random.sample(CELL_NAMES, n_digits)
        digits = random.sample(range(10), n_digits)
        placement = dict(zip(cells, digits))
        
        img = make_image(placement, digit_bank, split="test") # Use split='test' so no jitter is applied
        img.save(args.random_image)
        
        # Generate questions based on digit count (auto scale-up just like pipeline)
        effective_q = args.q_per_image
        if n_digits >= 8: effective_q = min(args.q_per_image + 4, 10)
        elif n_digits >= 6: effective_q = min(args.q_per_image + 3, 9)
        elif n_digits >= 5: effective_q = min(args.q_per_image + 2, 8)
        elif n_digits >= 4: effective_q = min(args.q_per_image + 1, 6)
            
        questions = generate_qa_for_image(placement, n_questions=effective_q)
        print(f"\n--- GENERATED IMAGE {args.random_image} ---")
        print(f"Digit count (Density): {n_digits}")
        print("Sample questions (QA pairs):")
        for i, qa in enumerate(questions, 1):
            print(f" {i}. Q: {qa['question']}")
            print(f"    A: {qa['answer']} (Group {qa['group']})")
        print("-----------------------------------")
        sys.exit(0)

    generate_dataset(
        output_dir=args.output_dir,
        n_train=args.n_train,
        n_val=args.n_val,
        n_test=args.n_test,
        q_per_image=args.q_per_image,
        data_cache_dir=args.cache_dir,
        seed=args.seed,
    )

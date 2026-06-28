import os
import random
from pathlib import Path
import torch
import numpy as np
import gradio as gr
from PIL import Image

# Import existing files
from generate_dataset import (
    download_mnist,
    build_digit_bank,
    CELL_NAMES,
    MAX_DIGITS_PER_IMAGE,
    make_image,
)
from inference import VQAInference, IDX2ANSWER

# ---------------------------------------------------------
# Initialize Model and MNIST data for image generation (Global)
# ---------------------------------------------------------
print("[*] Initializing MNIST data to generate random images...")
cache_dir = Path("mnist_cache")
mnist_data = download_mnist(cache_dir)
digit_bank = build_digit_bank(mnist_data)

print("[*] Loading VQA model...")
try:
    inferencer = VQAInference(checkpoint_dir="checkpoints_v4")
except Exception as e:
    print(f"[!] Warning: Cannot load model ({e}). App will return mock result if run.")
    inferencer = None

# Temp directory to save images
TEMP_IMG_DIR = "temp_images"
os.makedirs(TEMP_IMG_DIR, exist_ok=True)


# ---------------------------------------------------------
# UI Event Handlers
# ---------------------------------------------------------
def generate_5_images():
    """Function to generate 5 random VQA images."""
    paths = []
    for i in range(5):
        # Pick random number of digits and positions
        n_digits = random.randint(2, MAX_DIGITS_PER_IMAGE)
        cells = random.sample(CELL_NAMES, n_digits)
        digits = random.sample(range(10), n_digits)
        placement = dict(zip(cells, digits))

        # Generate and save image
        img = make_image(placement, digit_bank, split="test")
        img_path = os.path.join(TEMP_IMG_DIR, f"dummy_{i}.png")
        img.save(img_path)
        paths.append(img_path)

    return paths, paths[0]  # Return image list and automatically select the first image


def on_gallery_select(evt: gr.SelectData, state_paths):
    """Callback when clicking an image in Gallery."""
    if state_paths and 0 <= evt.index < len(state_paths):
        return state_paths[evt.index]
    return None


def process_vqa(image_path, question):
    """Process image and question through model (or mock function) to get result."""
    if not image_path:
        return "⚠️ Please select an image first!", ""
    if not question.strip():
        return "⚠️ Please enter a question!", ""

    # If the real model failed to load, use mock
    if inferencer is None:
        return "This is a mock answer (Model failed to load).", "99.99%"

    try:
        # Process using trained model
        img_t = inferencer.process_image(image_path)
        q_t = inferencer.encode_question(question)

        with torch.no_grad():
            logits = inferencer.model(img_t, q_t)
            preds = logits.argmax(dim=-1).item()
            confidence = torch.softmax(logits, dim=-1).max().item()

            answer = IDX2ANSWER.get(preds, "Unknown")
            return answer, f"{confidence:.2%}"
    except Exception as e:
        return f"Prediction error: {e}", ""


def clear_all():
    """Function to clear all UI data."""
    return None, None, "", "", ""


# Sample questions grouped
Q_GROUPS = {
    "Group 1 (Absolute Position)": [
        "What is the digit at the top-left ?",
        "What number appears at the center ?",
    ],
    "Group 2 (Object Localization)": [
        "Where is the digit 5 ?",
        "What is the position of the digit 2 ?",
    ],
    "Group 3 (Relative Position)": [
        "What is the digit below the digit 3 ?",
        "Which number is to the left of digit 9 ?",
    ],
    "Group 4 (Existence - Yes/No)": [
        "Is there a digit at the bottom-right ?",
        "Is the digit 1 above the digit 4 ?",
    ],
    "Group 5 (Counting)": [
        "How many digits are there in the image ?",
        "Is the digit 8 in the image ?",
    ],
}

# ---------------------------------------------------------
# Build Gradio UI (Blocks)
# ---------------------------------------------------------
with gr.Blocks(title="MNIST VQA App") as demo:
    gr.Markdown("# MNIST VQA - Visual Question Answering")

    with gr.Row():
        # --- LEFT COLUMN: Image Area ---
        with gr.Column(scale=1):
            gr.Markdown("### 1. Image Selection Area")
            btn_generate = gr.Button("Generate 5 Random Images", variant="primary")

            # Hidden state to store 5 image paths
            state_gallery_paths = gr.State([])

            # Gallery to show 5 images
            gallery = gr.Gallery(
                label="Random Images",
                show_label=False,  # Set False to prevent overlap
                columns=5,
                height=200,  # Increased height
                allow_preview=False,
                object_fit="contain",
            )

            gr.Markdown("**Selected image for question:**")
            selected_img = gr.Image(
                label="Selected Image", type="filepath", interactive=False
            )

        # --- RIGHT COLUMN: Question & Result Area ---
        with gr.Column(scale=1):
            gr.Markdown("### 2. Question Area")
            txt_question = gr.Textbox(
                label="Enter your question:",
                placeholder="Example: What is the digit at the center ?",
            )

            gr.Markdown("**Or quick select a sample question:**")

            # Create buttons for sample questions
            for group_name, questions in Q_GROUPS.items():
                with gr.Accordion(group_name, open=False):
                    for q in questions:
                        # When button clicked, fill text into txt_question
                        btn_q = gr.Button(q, size="sm")
                        btn_q.click(
                            fn=lambda text=q: text, inputs=[], outputs=[txt_question]
                        )

            gr.Markdown("### 3. Controls and Results")
            with gr.Row():
                btn_submit = gr.Button("🚀 Submit", variant="primary")
                btn_clear = gr.Button("Clear")

            txt_answer = gr.Textbox(label="Result:")
            txt_confidence = gr.Textbox(label="Confidence:")

    # ---------------------------------------------------------
    # Events Binding
    # ---------------------------------------------------------

    # 1. Generate images click
    btn_generate.click(
        fn=generate_5_images, inputs=[], outputs=[state_gallery_paths, selected_img]
    ).then(
        # Pass images from state to display in Gallery
        fn=lambda paths: paths,
        inputs=[state_gallery_paths],
        outputs=[gallery],
    )

    # 2. Select image in Gallery
    gallery.select(
        fn=on_gallery_select, inputs=[state_gallery_paths], outputs=[selected_img]
    )

    # 3. Submit click
    btn_submit.click(
        fn=process_vqa,
        inputs=[selected_img, txt_question],
        outputs=[txt_answer, txt_confidence],
    )

    # 4. Clear click
    btn_clear.click(
        fn=clear_all,
        inputs=[],
        outputs=[gallery, selected_img, txt_question, txt_answer, txt_confidence],
    )

if __name__ == "__main__":
    demo.launch(theme=gr.themes.Soft(), ssr_mode=False)

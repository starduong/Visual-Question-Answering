---
title: MNIST VQA Visual Question Answering Demo
emoji: 🔢
colorFrom: purple
colorTo: gray
sdk: gradio
sdk_version: 6.19.0
python_version: '3.11'
app_file: app.py
pinned: false
---

# MNIST VQA (Visual Question Answering)

This repository contains the Gradio demo and inference code for the **MNIST-VQA** project.

## Project Overview

MNIST-VQA is a Visual Question Answering dataset and model built on top of the classic MNIST digits. The task involves answering questions about images containing multiple handwritten digits (from 2 to 9 digits) arranged on a 3x3 grid. 

The questions are divided into 5 groups:
1. **Absolute Position**: e.g., "What is the digit at the top-left?"
2. **Object Localization**: e.g., "Where is the digit 5?"
3. **Relative Position**: e.g., "What is the digit below the digit 3?"
4. **Existence (Yes/No)**: e.g., "Is there a digit at the bottom-right?"
5. **Counting & Identification**: e.g., "How many digits are there in the image?"

### Links
- **Dataset**: [star092304/mnist-vqa](https://huggingface.co/datasets/star092304/mnist-vqa)
- **Training Code**: `mnist-vqa-v4.ipynb`

## Evaluation Results (V4 - Test Set)

The model achieves an **Overall Accuracy of 98.69%** on the test set.

### Per-Group Accuracy
- **G1 (Absolute Position)**: 99.70%
- **G2 (Object Localization)**: 99.95%
- **G3 (Relative Position)**: 99.72%
- **G4 (Yes/No Existence)**: 91.41%
- **G5 (Counting & ID)**: 99.72%

### Per-Density Accuracy (2–9 digits)
- **2 digits**: 100.00%
- **3 digits**: 99.36%
- **4 digits**: 99.54%
- **5 digits**: 99.65%
- **6 digits**: 99.46%
- **7 digits**: 98.52%
- **8 digits**: 98.05%
- **9 digits**: 97.96%

## Usage

This project provides a Gradio web interface for interacting with the trained model.

1. Install requirements:
```bash
pip install -r requirements.txt
```

2. Run the application:
```bash
python app.py
```

You can generate random images and ask questions about them using the provided UI!
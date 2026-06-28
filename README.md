# Visual Question Answering (VQA) System

A comprehensive implementation of Visual Question Answering (VQA) systems under two distinct tracks: baseline spatial reasoning on synthetic datasets, and real-world vision-language evaluation using state-of-the-art architectures.

---

## Project Overview

This repository demonstrates VQA methodologies across two core paradigms:

1. **Track 1: MNIST-VQA Baseline (Handwritten Digits)**
   - Resolves spatial, numerical, and relational questions over 3x3 grids of handwritten digits.
   - Built from scratch using a custom deep network integrating a CNN visual backbone, a BiGRU textual sequence encoder, and a multi-head **Spatial Cross-Attention** fusion block.
   - Includes an interactive Gradio web application for inference.

2. **Track 2: COCO-VQA (Real-World Scenes)**
   - Evaluates scene-understanding capabilities on the open-domain real-world COCO dataset.
   - Compares traditional decoupled hybrid models (CNN-LSTM, ViT-RoBERTa) with joint visual-linguistic aligned models (CLIP-MLP).

---

## Project Structure

```
.
├── assets/                          # Image assets for documentation
│   ├── vqa_system_overview.png
│   └── vqa_coco_samples.png
├── CLIP/                            # Core modules for CLIP model config
│   ├── VQADataset.py
│   ├── VQAModel.py
│   ├── classifier.py
│   └── encoder.py
├── CNN_LSTM/                        # Core modules for CNN-LSTM model config
│   ├── VQADataset.py
│   ├── VQAModel.py
│   ├── tokenize.py
│   └── train.py
├── ViT_RoBERTa/                     # Core modules for ViT-RoBERTa model config
│   ├── VQADataset.py
│   ├── VQAModel.py
│   ├── classifier.py
│   └── encoder.py
├── mnist_vqa_v4/                    # Track 1: Baseline MNIST-VQA
│   ├── checkpoints_v4/              # Trained weights and checkpoints
│   ├── images/                      # Evaluation plots (Architecture, GradCAM, Confusion Matrix)
│   ├── app.py                       # Gradio demonstration app
│   ├── generate_dataset.py          # Synthetic data generator
│   ├── inference.py                 # Core inference logic
│   └── model.py                     # Custom VQAModelV4 with Spatial Cross-Attention
├── src/                             # Shared pipeline utilities
│   ├── config.py
│   ├── evaluate.py
│   ├── load_data.py
│   ├── predict.py
│   └── train.py
├── Bao_Cao_Do_An_VQA.md             # Comprehensive Academic Report
├── CNN_LSTM.ipynb                   # Jupyter notebook for Track 2 CNN-LSTM experiment
├── VIT_RoBERTa.ipynb                # Jupyter notebook for Track 2 ViT-RoBERTa experiment
├── analysis_data.ipynb              # Notebook analyzing dataset distributions
├── infer.py                         # Inference script for Track 2 CLIP model
├── main_CLIP.py                     # Training script for CLIP-based VQA
├── main_CNN_LSTM.py                 # Training script for CNN-LSTM VQA
├── main_ViT_RoBERTa.py              # Training script for ViT-RoBERTa VQA
├── requirements.txt                 # Unified requirements file
└── README.md                        # Documentation entrypoint (this file)
```

---

## Installation & Setup

Ensure you have Python 3.10+ installed. Clone the repository and install all dependencies:

```bash
# Clone the repository
git clone <repository_url>
cd VQA

# Install required packages
pip install -r requirements.txt
```

---

## Track 1: MNIST-VQA (Handwritten Digits Baseline)

### 1. Overview
The baseline VQA task evaluates the model's capacity for spatial reasoning and logical operations on synthetic images. Digits are randomly placed in a 3x3 grid (150x150 pixels), and questions test absolute coordinates, neighbor relationships, existence, and numerical counts.

### 2. Custom Spatial Cross-Attention Model
The model uses a CNN feature extractor to produce a spatial feature grid and a BiGRU to encode textual question tokens. A multi-head **Spatial Cross-Attention** module aligns the question embeddings directly with the visual grid coordinates, allowing the model to focus on specific grid cells depending on the question context.

<p align="center">
  <img src="mnist_vqa_v4/images/vqa_v4_architecture.png" alt="VQAModelV4 Architecture" width="800">
</p>

### 3. Usage
- **Generate dataset**:
  ```bash
  python mnist_vqa_v4/generate_dataset.py
  ```
- **Train and evaluate**: Check out the implementation and step-by-step training process in `mnist_vqa_v4/mnist-vqa-v4.ipynb`.
- **Interactive UI**: Launch the local Gradio interface:
  ```bash
  cd mnist_vqa_v4
  python app.py
  ```

### 4. Track 1 Evaluation Results (V4 - Test Set)
The model achieves an **Overall Accuracy of 98.69%** on the test set.

| Question Group | Focus Area | Accuracy |
| :--- | :--- | :---: |
| **G1** | Absolute Position (e.g. top-left digit) | **99.70%** |
| **G2** | Object Localization (e.g. cell containing 5) | **99.95%** |
| **G3** | Relative Position (e.g. digit below 3) | **99.72%** |
| **G4** | Yes/No Existence (e.g. is cell empty?) | **91.41%** |
| **G5** | Counting & Identification (e.g. number of digits) | **99.72%** |

#### Metrics & Interpretability Visualizations

| Training History | Confidence Calibration |
| :---: | :---: |
| ![Training History](mnist_vqa_v4/images/training_history_v4.png) | ![Calibration](mnist_vqa_v4/images/confidence_calibration_v4.png) |

| Confusion Matrix | GradCAM Attention Focus |
| :---: | :---: |
| ![Confusion Matrix](mnist_vqa_v4/images/confusion_matrix_v4_test.png) | ![GradCAM](mnist_vqa_v4/images/gradcam_test_50_samples.png) |

---

## Track 2: COCO-VQA (Real-World Scenes)

### 1. Overview
The second track scales the system to evaluate real-world scenarios on the COCO dataset, answering binary (Yes/No) questions about open-domain images.

<p align="center">
  <img src="assets/vqa_system_overview.png" alt="VQA System Pipeline" width="800">
</p>

### 2. Dataset Setup
Download the COCO VQA dataset [here](https://drive.google.com/file/d/1kc6XNqHZJg27KeBuoAoYj70_1rT92191/view). Extract the zip contents into the workspace, organizing folders as follows:

```
data/
  ├── val2014-resised/
  ├── vaq2.0.TrainImages.txt
  ├── vaq2.0.DevImages.txt
  └── vaq2.0.TestImages.txt
```

<p align="center">
  <img src="assets/vqa_coco_samples.png" alt="COCO VQA Sample QA Pairs" width="800">
</p>

### 3. Model Architectures & Training Commands

#### A. CNN - LSTM (Decoupled Baseline)
Extracts image feature vectors using a pre-trained **ResNet50** and encodes questions using a traditional **LSTM**.
```bash
python main_CNN_LSTM.py --cnn_model_name resnet50
```

#### B. ViT - RoBERTa (Transformer-based Hybrid)
Utilizes a Vision Transformer (**ViT**) for visual representation and a robustly optimized BERT (**RoBERTa**) model for textual encoding.
```bash
python main_ViT_RoBERTa.py --img_feature_extractor_name google/vit-base-patch16-224 --text_tokenizer_name roberta-base
```

#### C. CLIP (Joint Latent Space Alignment)
Leverages a pre-trained **CLIP** (`ViT-B-32` with `laion2b_e16` weights) which embeds images and text into a shared multi-modal latent space.
```bash
python main_CLIP.py --clip_model_type ViT-B-32 --clip_pretrained laion2b_e16
```

### 4. Inference
To test the CLIP model directly on sample inputs:
1. Download the [pretrained model checkpoint](https://drive.google.com/file/d/1ImjfxHVFkPXZvwri_MiBNV2OWu5Dl2D1/view?usp=sharing) and place it in the root folder.
2. Execute the inference script:
   ```bash
   python infer.py --img_path "./sample/COCO_val2014_000000262376.jpg" --question "Is this a big building ?"
   ```

### 5. Track 2 Evaluation Results (VQA-COCO Test Set)

| Image Encoder | Text Encoder | Fusion Mechanism | Test Accuracy |
| :--- | :--- | :--- | :---: |
| CNN (ResNet50) | LSTM | Concatenation + Classifier | **54.00%** |
| ViT (google/vit-base) | RoBERTa | LSTM Fusion + Classifier | **63.00%** |
| **CLIP (ViT-B-32)** | **CLIP (ViT-B-32)** | **Latent Concatenation + MLP** | **73.00%** |

---

## Key Takeaways

1. **Spatial Anchoring is Essential for Grids**: On synthetic task grids (MNIST-VQA), a dedicated **Spatial Cross-Attention** block yields a remarkable **98.69%** accuracy, learning to focus specifically on coordinate-based targets.
2. **Aligned Latent Embeddings Excel in Open-Domain Scenes**: For real-world Visual QA (COCO-VQA), joint vision-language encoders (CLIP) outclass independent vision and language models (73% vs 54% - 63%) by leveraging representations pre-aligned on rich semantic pairings.

---

## References
- **Academic Project Framework (AIO2023)**
- [PyTorch Documentation](https://pytorch.org/docs/stable/index.html)
- [HuggingFace Hub & Transformers](https://huggingface.co/)
- [OpenCLIP Project Repository](https://github.com/mlfoundations/open_clip)

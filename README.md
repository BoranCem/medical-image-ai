# Medical Image AI

An educational medical image analysis project that explores chest X-ray classification using deep learning. The project includes a binary PneumoniaMNIST model and a six-label ChestMNIST model, with a Streamlit interface for running predictions and viewing Grad-CAM visualizations.

> **Important:** This project is for educational and research purposes only. It is not a medical device and must not be used to diagnose, rule out, or make treatment decisions about any person. Model scores are not calibrated clinical probabilities.

## Features

- **Pneumonia detection prototype:** classifies a 28×28 grayscale chest X-ray as Normal or Pneumonia.
- **Multi-label chest X-ray analysis:** uses a ResNet18 model to produce scores for six findings.
- **Per-class decision thresholds:** applies a separate validation-selected threshold to each multi-label output.
- **Grad-CAM visualization:** highlights image regions that influence a selected model output.
- **Streamlit interface:** provides model selection, image upload, predictions, and evaluation information.

## Models and datasets

### 1. PneumoniaMNIST — binary classification

- Dataset: [PneumoniaMNIST](https://medmnist.com/)
- Input: 28×28 grayscale image
- Model: custom CNN (`PneumoniaCNN`)
- Output classes: `Normal`, `Pneumonia`
- Checkpoint expected by the app: `models/pneumonia_cnn_weighted.pth`

### 2. ChestMNIST — six-label classification

- Dataset: [ChestMNIST](https://medmnist.com/)
- Input: 128×128 grayscale image
- Model: ResNet18 adapted for one-channel input and six output units
- Loss used for the selected experiment: Asymmetric Loss (ASL)
- Checkpoint expected by the app: `models/best_model.pth`

The six output labels are:

1. Atelectasis
2. Cardiomegaly
3. Effusion
4. Infiltration
5. Mass
6. Pneumothorax

The multi-label model produces an independent score for each finding. The app applies the corresponding per-class threshold from `results/final_evaluation/optimal_thresholds.json` to display its threshold-based result.

### Thresholds and evaluation notes

The selected thresholds were chosen per class using validation data. The resulting threshold-optimized F1 scores are therefore validation results, not independent test-set estimates. The project also compares loss functions and training seeds in its experiment notebooks.

The selected Seed 42 ASL model achieved the following validation summary:

| Metric | Value |
|---|---:|
| Macro AUROC | 0.8283 |
| Macro mAP | 0.3427 |
| Micro F1 (default threshold 0.5) | 0.3945 |
| Macro F1 (default threshold 0.5) | 0.3881 |
| Micro F1 (validation-optimized thresholds) | 0.4163 |
| Macro F1 (validation-optimized thresholds) | 0.4078 |

These metrics describe performance on the validation split used during model selection and threshold optimization. They should not be interpreted as clinical performance.

## Project structure

```text
medical-image-ai/
├── app.py
├── model.py
├── chestmnist_evaluation.py
├── requirements.txt
├── README.md
├── .gitignore
├── models/
│   ├── best_model.pth                 # local checkpoint; not tracked by Git
│   └── pneumonia_cnn_weighted.pth     # local checkpoint; not tracked by Git
├── notebooks/
│   ├── MultiLabel_Chest_XRay.ipynb
│   ├── ResNet18_6Class_Experiment.ipynb
│   ├── 08_ResNet18_Loss_Function_Comparison.ipynb
│   ├── 09_ResNet18_ASL_MultiSeed.ipynb
│   ├── 10_ResNet18_GradCAM.ipynb
│   ├── 11_ResNet18_Final_Evaluation.ipynb
│   ├── tarin-model.ipynb
│   └── train_model.ipynb
└── results/
    ├── evaluation_results.json
    ├── training_history.json
    ├── final_evaluation/
    │   ├── class_metrics.csv
    │   ├── final_summary.csv
    │   ├── final_summary.json
    │   └── optimal_thresholds.json
    ├── gradcam_result/
    │   ├── gradcam_multilabel_image_4826.png
    │   ├── gradcam_multilabel_predictions.csv
    │   └── gradcam_selected_samples.csv
    └── experiments/
        └── ...
```

The structure above highlights the main project files and result folders. Notebook filenames and experiment subfolders may evolve as the project is organized.

## Setup and run locally

Python 3.11 is recommended.

### 1. Clone the repository

```bash
git clone https://github.com/BoranCem/medical-image-ai.git
cd medical-image-ai
```

### 2. Create and activate a virtual environment

Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

macOS / Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

For PyTorch installation options that match your operating system and hardware, see the [official PyTorch installation guide](https://pytorch.org/get-started/locally/).

### 4. Add the model checkpoints

Place the trained checkpoint files in the `models/` directory using these exact filenames:

```text
models/
├── best_model.pth
└── pneumonia_cnn_weighted.pth
```

The checkpoint files are not included in the Git repository because model weights can be large. You must obtain the trained checkpoints separately and place them in this directory before using the corresponding model in the app.

### 5. Run the app

```bash
streamlit run app.py
```

Streamlit will print a local URL in the terminal. Open that URL in your browser.

## Experiments and notebooks

The notebooks document the model development workflow, including:

- Initial binary PneumoniaMNIST training
- Multi-label ChestMNIST experiments
- ResNet18 experiments and regularization
- Loss-function comparison (including BCE variants and ASL)
- Multi-seed ASL experiments
- Grad-CAM visualization
- Final validation evaluation and per-class threshold selection

Experiment outputs and evaluation artifacts are stored under `results/`.

## Grad-CAM limitations

Grad-CAM visualizations show regions that influenced a selected model output. They do not identify or confirm lesions, provide a medical explanation, or prove that a finding is present. Interpret these visualizations only as exploratory model-inspection tools.

## References

- [MedMNIST](https://medmnist.com/)
- [MedMNIST v2 paper](https://doi.org/10.1016/j.patter.2023.100872)
- [PyTorch](https://pytorch.org/)
- [Torchvision](https://pytorch.org/vision/stable/index.html)
- [Streamlit documentation](https://docs.streamlit.io/)
- [Google Colab](https://colab.research.google.com/)

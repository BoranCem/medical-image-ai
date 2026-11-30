import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import torch
from PIL import Image
from torchvision import transforms

from model import PneumoniaCNN, create_multilabel_resnet18, GradCAM


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Chest X-Ray AI",
    page_icon="🩻",
    layout="wide",
)

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
RESULTS_DIR = BASE_DIR / "results"

PNEUMONIA_MODEL_PATH = MODELS_DIR / "pneumonia_cnn_weighted.pth"
MULTILABEL_MODEL_PATH = MODELS_DIR / "best_model.pth"

PNEUMONIA_EVALUATION_PATH = RESULTS_DIR / "evaluation_results.json"
PNEUMONIA_HISTORY_PATH = RESULTS_DIR / "training_history.json"

MULTILABEL_RESULTS_DIR = RESULTS_DIR / "final_evaluation"
THRESHOLDS_PATH = MULTILABEL_RESULTS_DIR / "optimal_thresholds.json"
MULTILABEL_METRICS_PATH = MULTILABEL_RESULTS_DIR / "class_metrics.csv"
MULTILABEL_SUMMARY_PATH = MULTILABEL_RESULTS_DIR / "final_summary.json"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

CLASS_NAMES = [
    "Atelectasis",
    "Cardiomegaly",
    "Effusion",
    "Infiltration",
    "Mass",
    "Pneumothorax",
]


# ============================================================
# MODEL LOADING
# ============================================================

@st.cache_resource
def load_pneumonia_model():
    if not PNEUMONIA_MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Pneumonia model checkpoint not found: {PNEUMONIA_MODEL_PATH}"
        )

    loaded_model = PneumoniaCNN()
    state_dict = torch.load(
        PNEUMONIA_MODEL_PATH,
        map_location=DEVICE,
        weights_only=True,
    )
    loaded_model.load_state_dict(state_dict)
    loaded_model.to(DEVICE)
    loaded_model.eval()
    return loaded_model


@st.cache_resource
def load_multilabel_model():
    if not MULTILABEL_MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Multi-label model checkpoint not found: {MULTILABEL_MODEL_PATH}"
        )

    loaded_model = create_multilabel_resnet18(num_classes=6)

    checkpoint = torch.load(
        MULTILABEL_MODEL_PATH,
        map_location=DEVICE,
        weights_only=False,
    )

    # The training notebook saved the weights under "model_state_dict".
    # This fallback also supports a checkpoint containing only the state dict.
    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]
    else:
        state_dict = checkpoint

    loaded_model.load_state_dict(state_dict)
    loaded_model.to(DEVICE)
    loaded_model.eval()
    return loaded_model


# ============================================================
# DATA LOADING
# ============================================================

@st.cache_data
def load_json(path_string):
    path = Path(path_string)
    if not path.exists():
        return None
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


@st.cache_data
def load_csv(path_string):
    path = Path(path_string)
    if not path.exists():
        return None
    return pd.read_csv(path)


thresholds = load_json(str(THRESHOLDS_PATH))
multilabel_metrics = load_csv(str(MULTILABEL_METRICS_PATH))
multilabel_summary = load_json(str(MULTILABEL_SUMMARY_PATH))


# ============================================================
# IMAGE TRANSFORMS
# ============================================================

pneumonia_transform = transforms.Compose([
    transforms.Grayscale(num_output_channels=1),
    transforms.Resize((28, 28)),
    transforms.ToTensor(),
])

multilabel_transform = transforms.Compose([
    transforms.Grayscale(num_output_channels=1),
    transforms.Resize((128, 128)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5], std=[0.5]),
])


# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:
    st.title("🩻 Chest X-Ray AI")
    st.caption("Medical Image Analysis Project")
    st.divider()

    selected_model = st.radio(
        "Select analysis model",
        ["Pneumonia Detection", "Multi-label Analysis"],
    )

    st.divider()
    st.subheader("Project Information")

    if selected_model == "Pneumonia Detection":
        st.write("**Architecture:** Custom CNN")
        st.write("**Dataset:** PneumoniaMNIST")
        st.write("**Input:** 28 × 28 grayscale")
        st.write("**Outputs:** Normal / Pneumonia-associated")
    else:
        st.write("**Architecture:** ResNet18")
        st.write("**Dataset:** ChestMNIST")
        st.write("**Input:** 128 × 128 grayscale")
        st.write("**Outputs:** Six labels")
        st.write("**Loss:** Asymmetric Loss")

    st.divider()
    st.caption(f"Running device: {DEVICE}")
    st.caption("Educational project only.")


# ============================================================
# MAIN PAGE
# ============================================================

st.title("Chest X-Ray Analysis Dashboard")

st.write(
    "Explore two deep-learning approaches for chest X-ray image analysis."
)

st.warning(
    "Educational prototype only. This application is not a medical "
    "diagnostic tool and must not be used for clinical decisions. "
    "Model scores are experimental outputs, not clinically calibrated probabilities."
)

analysis_tab, evaluation_tab = st.tabs([
    "🩻 Image Analysis",
    "📊 Model Evaluation",
])


# ============================================================
# TAB 1: IMAGE ANALYSIS
# ============================================================

with analysis_tab:
    st.subheader("Upload X-Ray Image")

    uploaded_file = st.file_uploader(
        "Choose a chest X-ray image",
        type=["jpg", "jpeg", "png"],
        key="xray_uploader",
    )

    if uploaded_file is None:
        st.info("Please upload a chest X-ray image to start the analysis.")
    else:
        try:
            image = Image.open(uploaded_file).convert("RGB")
        except Exception as exc:
            st.error(f"Could not open the uploaded image: {exc}")
            st.stop()

        image_col, info_col = st.columns([1, 1])

        with image_col:
            st.image(
                image,
                caption="Uploaded Chest X-Ray",
                use_container_width=True,
            )

        with info_col:
            st.subheader("Image Information")
            st.write(f"**File name:** {uploaded_file.name}")
            st.write(f"**Image size:** {image.width} × {image.height}")
            st.write("**Original format:** RGB")

            if selected_model == "Pneumonia Detection":
                st.write("**Model input:** 28 × 28 grayscale")
            else:
                st.write("**Model input:** 128 × 128 grayscale")

        st.divider()

        selected_gradcam_class = None
        show_gradcam = False

        if selected_model == "Multi-label Analysis":
            if thresholds is None:
                st.error(
                    "Threshold file not found. Expected: "
                    "results/final_evaluation/optimal_thresholds.json"
                )
                st.stop()

            selected_gradcam_class = st.selectbox(
                "Grad-CAM target class",
                CLASS_NAMES,
            )
            show_gradcam = st.checkbox(
                "Generate Grad-CAM visualization",
                value=False,
            )

        analyze_button = st.button(
            "🔍 Analyze Image",
            type="primary",
            use_container_width=True,
        )

        if analyze_button:
            if selected_model == "Pneumonia Detection":
                try:
                    model = load_pneumonia_model()
                    input_tensor = pneumonia_transform(image).unsqueeze(0).to(DEVICE)

                    with torch.inference_mode():
                        logits = model(input_tensor)
                        probabilities = torch.softmax(logits, dim=1)[0]

                    normal_score = float(probabilities[0].item())
                    pneumonia_score = float(probabilities[1].item())
                    prediction = int(torch.argmax(probabilities).item())

                    st.divider()
                    st.subheader("Pneumonia Detection Results")

                    if prediction == 0:
                        st.success("Model prediction: Normal")
                    else:
                        st.warning("Model prediction: Pneumonia-associated")

                    col1, col2 = st.columns(2)
                    col1.metric("Normal score", f"{normal_score * 100:.2f}%")
                    col2.metric(
                        "Pneumonia-associated score",
                        f"{pneumonia_score * 100:.2f}%",
                    )

                    st.write("**Score distribution**")
                    st.write("Normal")
                    st.progress(normal_score)
                    st.write("Pneumonia-associated")
                    st.progress(pneumonia_score)

                except Exception as exc:
                    st.error(f"Could not run the Pneumonia CNN model: {exc}")

            else:
                try:
                    model = load_multilabel_model()
                    input_tensor = (
                        multilabel_transform(image)
                        .unsqueeze(0)
                        .to(DEVICE)
                    )

                    with torch.inference_mode():
                        logits = model(input_tensor)
                        probabilities = torch.sigmoid(logits)[0].cpu().numpy()

                    threshold_values = np.array(
                        [float(thresholds[name]) for name in CLASS_NAMES]
                    )
                    predictions = probabilities >= threshold_values

                    st.divider()
                    st.subheader("Multi-label Analysis Results")
                    st.caption(
                        "Each class is evaluated independently using its "
                        "validation-optimized threshold."
                    )

                    result_rows = []
                    for index, class_name in enumerate(CLASS_NAMES):
                        result_rows.append({
                            "Class": class_name,
                            "Score": float(probabilities[index]),
                            "Threshold": float(threshold_values[index]),
                            "Prediction": (
                                "Positive" if predictions[index] else "Not positive"
                            ),
                        })

                    result_df = pd.DataFrame(result_rows)
                    display_df = result_df.copy()
                    display_df["Score"] = display_df["Score"].map(
                        lambda value: f"{value * 100:.2f}%"
                    )
                    display_df["Threshold"] = display_df["Threshold"].map(
                        lambda value: f"{value:.2f}"
                    )
                    st.dataframe(
                        display_df,
                        hide_index=True,
                        use_container_width=True,
                    )

                    positive_classes = [
                        CLASS_NAMES[i]
                        for i, is_positive in enumerate(predictions)
                        if is_positive
                    ]

                    if positive_classes:
                        st.warning(
                            "The model crossed its configured threshold for: "
                            + ", ".join(positive_classes)
                        )
                    else:
                        st.info(
                            "The model did not cross the configured threshold "
                            "for any of the six classes."
                        )

                    st.write("**Class score distribution**")
                    chart_df = pd.DataFrame({
                        "Class": CLASS_NAMES,
                        "Score": probabilities,
                        "Threshold": threshold_values,
                    }).set_index("Class")
                    st.bar_chart(chart_df, y=["Score", "Threshold"])

                    st.caption(
                        "Thresholds were optimized on validation data. "
                        "These outputs are not diagnoses."
                    )

                    if show_gradcam and selected_gradcam_class is not None:
                        st.divider()
                        st.subheader("Grad-CAM Visualization")
                        class_index = CLASS_NAMES.index(selected_gradcam_class)

                        cam_generator = GradCAM(
                            model,
                            target_layer=model.layer4[-1],
                        )

                        try:
                            # Grad-CAM requires gradients; do not use inference_mode here.
                            cam_tensor = cam_generator.generate(
                                input_tensor,
                                class_index,
                            )

                            cam = cam_tensor[0, 0].cpu().numpy()
                            cam_generator.close()

                            gray_image = image.convert("L").resize((128, 128))
                            gray_rgb = gray_image.convert("RGB")

                            heatmap_rgb = (
                                plt.get_cmap("jet")(cam)[:, :, :3] * 255
                            ).astype(np.uint8)
                            heatmap_image = Image.fromarray(heatmap_rgb)

                            overlay = Image.blend(
                                gray_rgb,
                                heatmap_image,
                                alpha=0.40,
                            )

                            cam_col1, cam_col2 = st.columns(2)
                            with cam_col1:
                                st.image(
                                    gray_rgb,
                                    caption="Resized grayscale input",
                                    use_container_width=True,
                                )
                            with cam_col2:
                                st.image(
                                    overlay,
                                    caption=f"Grad-CAM: {selected_gradcam_class}",
                                    use_container_width=True,
                                )

                            st.caption(
                                "Grad-CAM highlights regions that influenced "
                                "the selected model output. It does not identify "
                                "or confirm a lesion."
                            )
                        except Exception as exc:
                            cam_generator.close()
                            st.error(f"Could not generate Grad-CAM: {exc}")

                except Exception as exc:
                    st.error(f"Could not run the ResNet18 model: {exc}")


# ============================================================
# TAB 2: MODEL EVALUATION
# ============================================================

with evaluation_tab:
    if selected_model == "Pneumonia Detection":
        st.subheader("Pneumonia CNN Performance")

        pneumonia_evaluation = load_json(str(PNEUMONIA_EVALUATION_PATH))
        pneumonia_history = load_json(str(PNEUMONIA_HISTORY_PATH))

        if pneumonia_evaluation is None:
            st.warning(
                "Pneumonia evaluation file was not found at "
                "results/evaluation_results.json."
            )
        else:
            normal = pneumonia_evaluation["normal"]
            pneumonia = pneumonia_evaluation["pneumonia"]
            accuracy = pneumonia_evaluation["accuracy"] * 100

            col1, col2, col3, col4 = st.columns(4)
            col1.metric("Accuracy", f"{accuracy:.2f}%")
            col2.metric("Normal F1", f"{normal['f1_score'] * 100:.2f}%")
            col3.metric(
                "Pneumonia F1",
                f"{pneumonia['f1_score'] * 100:.2f}%",
            )
            col4.metric(
                "Pneumonia Recall",
                f"{pneumonia['recall'] * 100:.2f}%",
            )

            report_df = pd.DataFrame({
                "Metric": ["Precision", "Recall", "F1-score", "Support"],
                "Normal": [
                    normal["precision"],
                    normal["recall"],
                    normal["f1_score"],
                    normal["support"],
                ],
                "Pneumonia": [
                    pneumonia["precision"],
                    pneumonia["recall"],
                    pneumonia["f1_score"],
                    pneumonia["support"],
                ],
            })
            st.subheader("Classification Report")
            st.dataframe(report_df, hide_index=True, use_container_width=True)

            cm = pneumonia_evaluation.get("confusion_matrix")
            if cm is not None:
                st.subheader("Confusion Matrix")
                fig, ax = plt.subplots(figsize=(5, 4))
                image_plot = ax.imshow(cm, cmap="Blues")
                ax.set_xticks([0, 1], labels=["Normal", "Pneumonia"])
                ax.set_yticks([0, 1], labels=["Normal", "Pneumonia"])
                ax.set_xlabel("Predicted label")
                ax.set_ylabel("Actual label")
                for row in range(2):
                    for col in range(2):
                        ax.text(
                            col, row, str(cm[row][col]),
                            ha="center", va="center", color="black",
                        )
                fig.colorbar(image_plot, ax=ax)
                st.pyplot(fig)
                plt.close(fig)

            if pneumonia_history is not None:
                st.subheader("Training History")
                train_losses = pneumonia_history.get("train_loss", [])
                val_losses = pneumonia_history.get("val_loss", [])
                train_accuracies = pneumonia_history.get("train_accuracy", [])
                val_accuracies = pneumonia_history.get("val_accuracy", [])

                if train_losses and len({
                    len(train_losses),
                    len(val_losses),
                    len(train_accuracies),
                    len(val_accuracies),
                }) == 1:
                    history_df = pd.DataFrame({
                        "Training loss": train_losses,
                        "Validation loss": val_losses,
                        "Training accuracy": train_accuracies,
                        "Validation accuracy": val_accuracies,
                    }, index=range(1, len(train_losses) + 1))
                    st.line_chart(history_df)

            st.caption(
                "These metrics describe the existing PneumoniaMNIST model "
                "evaluation and do not establish clinical effectiveness."
            )

    else:
        st.subheader("ResNet18 Multi-label Performance")
        st.caption(
            "Metrics below were calculated on the validation split. "
            "F1 thresholds were optimized using that same validation split."
        )

        if multilabel_summary is None or multilabel_metrics is None:
            st.warning(
                "Multi-label evaluation files were not found. Check "
                "results/final_evaluation/."
            )
        else:
            macro_auroc = multilabel_summary.get("Macro AUROC")
            macro_map = multilabel_summary.get("Macro mAP")
            micro_f1 = multilabel_summary.get("Micro F1 (Optimized)")
            macro_f1 = multilabel_summary.get("Macro F1 (Optimized)")

            col1, col2, col3, col4 = st.columns(4)
            col1.metric(
                "Macro AUROC",
                f"{macro_auroc:.4f}" if macro_auroc is not None else "N/A",
            )
            col2.metric(
                "Macro mAP",
                f"{macro_map:.4f}" if macro_map is not None else "N/A",
            )
            col3.metric(
                "Micro F1 (optimized)",
                f"{micro_f1:.4f}" if micro_f1 is not None else "N/A",
            )
            col4.metric(
                "Macro F1 (optimized)",
                f"{macro_f1:.4f}" if macro_f1 is not None else "N/A",
            )

            st.subheader("Per-class Metrics")
            st.dataframe(
                multilabel_metrics.round(4),
                hide_index=True,
                use_container_width=True,
            )

            if "Class" in multilabel_metrics.columns:
                chart_columns = [
                    column for column in ["AUROC", "mAP", "F1 (Optimized)"]
                    if column in multilabel_metrics.columns
                ]
                if chart_columns:
                    st.subheader("Class Performance Comparison")
                    chart_data = multilabel_metrics.set_index("Class")[
                        chart_columns
                    ]
                    st.bar_chart(chart_data)

            st.subheader("Validation-optimized Thresholds")
            if thresholds is not None:
                threshold_df = pd.DataFrame({
                    "Class": list(thresholds.keys()),
                    "Threshold": list(thresholds.values()),
                })
                st.dataframe(
                    threshold_df,
                    hide_index=True,
                    use_container_width=True,
                )

            st.caption(
                "Validation metrics are experimental results, not independent "
                "clinical test results. ChestMNIST labels and model predictions "
                "may be noisy or uncertain."
            )


# ============================================================
# FOOTER
# ============================================================

st.divider()
st.caption(
    "Chest X-Ray AI | Educational Deep Learning Project | "
    "Not for medical diagnosis"
)

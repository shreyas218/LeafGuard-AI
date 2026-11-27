"""
LeafGuard: AI-Based Leaf Disease Detection and Severity Assessment
Single-file prototype for the first implementation milestone.

Expected dataset structure:
dataset/
  Healthy/
    image1.jpg
  Fungal/
    image2.jpg
  Bacterial/
    image3.jpg

Put only relevant leaf-image classes in the dataset folder. The app automatically
splits images into training and validation sets. Severity is a visual heuristic,
not a validated agronomic measurement.
"""
import json
import os
from pathlib import Path

import numpy as np
import streamlit as st
from PIL import Image, ImageOps

st.set_page_config(page_title="LeafGuard | Leaf Health AI", page_icon="🌿", layout="wide")

IMG_SIZE = (224, 224)
MODEL_PATH = Path("leafguard_cnn.keras")
LABELS_PATH = Path("leafguard_classes.json")
SUPPORTED = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# ---------- Helpers ----------
def list_class_folders(dataset_dir):
    root = Path(dataset_dir)
    if not root.exists() or not root.is_dir():
        return []
    return sorted(
        p.name for p in root.iterdir()
        if p.is_dir() and any(f.suffix.lower() in SUPPORTED for f in p.rglob("*") if f.is_file())
    )

def count_images(dataset_dir, classes):
    counts = {}
    for class_name in classes:
        folder = Path(dataset_dir) / class_name
        counts[class_name] = sum(
            1 for f in folder.rglob("*")
            if f.is_file() and f.suffix.lower() in SUPPORTED
        )
    return counts

def build_cnn(number_of_classes):
    import tensorflow as tf
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(224, 224, 3)),
        tf.keras.layers.Rescaling(1.0 / 255),
        tf.keras.layers.Conv2D(32, 3, padding="same", activation="relu"),
        tf.keras.layers.MaxPooling2D(),
        tf.keras.layers.Conv2D(64, 3, padding="same", activation="relu"),
        tf.keras.layers.MaxPooling2D(),
        tf.keras.layers.Conv2D(128, 3, padding="same", activation="relu"),
        tf.keras.layers.MaxPooling2D(),
        tf.keras.layers.GlobalAveragePooling2D(),
        tf.keras.layers.Dropout(0.3),
        tf.keras.layers.Dense(128, activation="relu"),
        tf.keras.layers.Dropout(0.2),
        tf.keras.layers.Dense(number_of_classes, activation="softmax"),
    ])
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model

def build_mobilenetv2(number_of_classes):
    import tensorflow as tf

    base_model = tf.keras.applications.MobileNetV2(
        input_shape=(224, 224, 3),
        include_top=False,
        weights="imagenet"
    )

    # Freeze pretrained layers initially
    base_model.trainable = False

    inputs = tf.keras.layers.Input(shape=(224, 224, 3))

    # MobileNetV2 preprocessing
    x = tf.keras.applications.mobilenet_v2.preprocess_input(inputs)

    x = base_model(x, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(0.3)(x)

    outputs = tf.keras.layers.Dense(
        number_of_classes,
        activation="softmax"
    )(x)

    model = tf.keras.Model(inputs, outputs)

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    return model


def estimate_severity(pil_image):
    """
    Prototype-only estimate: measures brown/yellow pixels in a leaf-like region.
    This can be wrong for different crops, lighting, backgrounds and healthy leaves.
    """
    image = ImageOps.exif_transpose(pil_image).convert("RGB").resize((224, 224))
    arr = np.asarray(image).astype(np.float32)
    r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]

    # Approximate leaf pixels: green pixels or non-green brown/yellow lesion pixels.
    green = (g > r * 1.02) & (g > b * 0.90) & (g > 35)
    brown_yellow = (r > g * 0.90) & (r > b * 1.10) & (r > 55) & (g > 35)
    candidate = green | brown_yellow
    candidate_count = int(candidate.sum())

    if candidate_count < 100:
        return "Uncertain", None, "Could not isolate enough leaf-like pixels for a useful estimate."

    lesion_ratio = float((brown_yellow & candidate).sum() / candidate_count)
    if lesion_ratio < 0.08:
        level = "Mild"
    elif lesion_ratio < 0.22:
        level = "Moderate"
    else:
        level = "Severe"

    return level, lesion_ratio * 100, "Rough color-based estimate only; confirm visually and with an agriculture expert."



def get_leaf_guidance(predicted_class):
    """Return cautious, class-level guidance; this binary model does not identify diseases."""
    label = predicted_class.strip().lower()

    if "bad" in label:
        return {
            "status": "Possible unhealthy leaf",
            "description": (
                "The model classified this image as a bad leaf based on visual patterns "
                "learned from the training images. This is a broad unhealthy/abnormal "
                "category, not a diagnosis of a particular disease."
            ),
            "symptoms": [
                "Look for brown or black spots, yellowing, or unusual discoloration.",
                "Check for curling, wilting, holes, or damaged leaf edges.",
                "Inspect whether similar symptoms appear on nearby leaves."
            ],
            "causes": [
                "Possible causes include fungal or bacterial disease, pests, watering "
                "stress, nutrient imbalance, or physical damage.",
                "The model cannot distinguish among these causes."
            ],
            "actions": [
                "Keep the plant under observation and avoid handling healthy plants "
                "immediately after touching affected leaves.",
                "Avoid overhead watering and improve air circulation around the plant.",
                "Remove badly damaged leaves only when appropriate for the plant, and "
                "clean tools after use.",
                "Check the plant species and obtain a disease-specific diagnosis before "
                "using any pesticide or treatment."
            ],
        }

    if "good" in label or "healthy" in label:
        return {
            "status": "Likely healthy-looking leaf",
            "description": (
                "The model classified this image as a good leaf because its visual "
                "patterns are closer to the good-leaf examples in its training data. "
                "This does not guarantee that the plant is disease-free."
            ),
            "symptoms": [
                "The image may show relatively even colour and no obvious damage "
                "matching the bad-leaf examples.",
                "Inspect both sides of the leaf for small spots, pests, or early changes."
            ],
            "causes": [
                "No disease cause is indicated by this good-leaf prediction."
            ],
            "actions": [
                "Continue appropriate watering and provide suitable light for the plant.",
                "Maintain good air circulation and check leaves regularly.",
                "Monitor new growth for spots, yellowing, wilting, or pests."
            ],
        }

    return {
        "status": "Class-specific guidance unavailable",
        "description": (
            f"The model returned the class '{predicted_class}'. The current guidance "
            "is designed for the Good Leaf / Bad Leaf labels."
        ),
        "symptoms": ["Inspect the leaf visually for spots, discolouration, pests, or damage."],
        "causes": ["This model output does not identify a specific cause."],
        "actions": [
            "Confirm the meaning of this class label in the training dataset.",
            "Seek a plant-specific diagnosis before selecting a treatment."
        ],
    }


# ---------- UI ----------
st.title("🌿 LeafGuard")
st.caption("AI-based leaf disease detection and preliminary severity assessment")
st.info("Prototype milestone: dataset loading, CNN training, evaluation, prediction and an initial severity heuristic.")

with st.sidebar:
    st.header("Project controls")
    pages = ["2. Diagnose a Leaf", "3. Project Status"]

if Path("dataset_split/train").exists():
    pages.insert(0, "1. Train & Evaluate")

page = st.radio("Choose a module", pages)
st.divider()
st.caption("Model file")
st.write("Found" if MODEL_PATH.exists() else "Not trained yet")
st.caption("Dataset folder must contain one subfolder per class.")

if page == "1. Train & Evaluate":
    st.subheader("Dataset and CNN training")
    dataset_dir = st.text_input(
    "Dataset folder path",
    value="dataset_split",
    help="Uses train, validation and test subfolders."
)
    classes = list_class_folders(Path("dataset_split/train"))
    if classes:
        counts = count_images(Path("dataset_split/train"), classes)
        st.success(f"Found {len(classes)} classes and {sum(counts.values())} images.")
        st.write("Class counts")
        st.dataframe(
            [{"Class": k, "Images": v} for k, v in counts.items()],
            use_container_width=True,
            hide_index=True,
        )
        if len(classes) < 2:
            st.warning("At least two class folders are required for classification.")
        if sum(counts.values()) < 20:
            st.warning("There are very few images. Training may not produce reliable results.")
    else:
        st.warning("No class folders with images were found. Create a folder per class, for example dataset/Healthy and dataset/Fungal.")
    col1, col2, col3 = st.columns(3)
    with col1:
        epochs = st.number_input("Epochs", min_value=1, max_value=50, value=5, step=1)
    with col2:
        batch_size = st.selectbox("Batch size", [8, 16, 32], index=1)
    with col3:
        st.write("Dataset split")
        st.info("70% Train | 15% Validation | 15% Test")

    if st.button("Train CNN", type="primary", disabled=(len(classes) < 2)):

        try:
            import tensorflow as tf
            from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
            from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

            train_path = Path("dataset_split/train")
            val_path = Path("dataset_split/validation")
            test_path = Path("dataset_split/test")

            with st.spinner("Loading training, validation and test images..."):

                if not all(p.exists() for p in [train_path, val_path, test_path]):
                    st.error("Dataset split folders not found. Run split_dataset.py first.")
                    st.stop()

                train_ds = tf.keras.utils.image_dataset_from_directory(
                    train_path,
                    image_size=IMG_SIZE,
                    batch_size=int(batch_size),
                    label_mode="int",
                    shuffle=True,
                    seed=42
                )

                class_names = train_ds.class_names

                val_ds = tf.keras.utils.image_dataset_from_directory(
                    val_path,
                    class_names=class_names,
                    image_size=IMG_SIZE,
                    batch_size=int(batch_size),
                    label_mode="int",
                    shuffle=False
                )

                test_ds = tf.keras.utils.image_dataset_from_directory(
                    test_path,
                    class_names=class_names,
                    image_size=IMG_SIZE,
                    batch_size=int(batch_size),
                    label_mode="int",
                    shuffle=False
                )

                autotune = tf.data.AUTOTUNE
                train_ds = train_ds.prefetch(buffer_size=autotune)
                val_ds = val_ds.prefetch(buffer_size=autotune)
                test_ds = test_ds.prefetch(buffer_size=autotune)

                model = build_cnn(len(class_names))

                callbacks = [
                    EarlyStopping(
                        monitor="val_loss",
                        patience=3,
                        restore_best_weights=True
                    ),
                    ReduceLROnPlateau(
                        monitor="val_loss",
                        factor=0.5,
                        patience=2,
                        min_lr=0.00001
                    )
                ]

                st.info("CNN training started. Please wait...")

                history = model.fit(
                    train_ds,
                    validation_data=val_ds,
                    epochs=int(epochs),
                    callbacks=callbacks,
                    verbose=1
                )

                st.success("Training completed. Evaluating on unseen test images...")

                y_true = np.concatenate([y.numpy() for _, y in test_ds])
                probabilities = model.predict(test_ds, verbose=0)
                y_pred = np.argmax(probabilities, axis=1)

                accuracy = accuracy_score(y_true, y_pred)

                report = classification_report(
                    y_true,
                    y_pred,
                    labels=list(range(len(class_names))),
                    target_names=class_names,
                    output_dict=True,
                    zero_division=0
                )

                matrix = confusion_matrix(
                    y_true,
                    y_pred,
                    labels=list(range(len(class_names)))
                )

                model.save(MODEL_PATH)
                LABELS_PATH.write_text(
                    json.dumps(class_names, indent=2),
                    encoding="utf-8"
                )

            st.success("Model saved successfully!")

            m1, m2, m3 = st.columns(3)
            m1.metric("Test accuracy", f"{accuracy * 100:.2f}%")
            m2.metric(
                "Training accuracy",
                f"{history.history['accuracy'][-1] * 100:.2f}%"
            )
            m3.metric(
                "Validation accuracy",
                f"{history.history['val_accuracy'][-1] * 100:.2f}%"
            )

            st.subheader("Test classification report")

            rows = []
            for name in class_names:
                item = report[name]
                rows.append({
                    "Class": name,
                    "Precision": round(item["precision"], 3),
                    "Recall": round(item["recall"], 3),
                    "F1-score": round(item["f1-score"], 3),
                    "Support": int(item["support"])
                })

            st.dataframe(rows, use_container_width=True, hide_index=True)

            st.subheader("Test confusion matrix")
            st.dataframe(matrix, use_container_width=True)

            st.subheader("Training and validation accuracy")
            st.line_chart({
                "Training accuracy": history.history["accuracy"],
                "Validation accuracy": history.history["val_accuracy"]
            })

            st.subheader("Training and validation loss")
            st.line_chart({
                "Training loss": history.history["loss"],
                "Validation loss": history.history["val_loss"]
            })

            st.caption(
                "Final test metrics are calculated on images not used during training. "
                "Keep this test set separate when comparing future models."
            )

        except Exception as exc:
            st.error(f"Training failed: {exc}")
            st.markdown(
                "Check TensorFlow installation, dataset folders and image files."
            )

    # MobileNetV2 training - separate from the original CNN
    if st.button("Train MobileNetV2", type="secondary"):

        try:
            import tensorflow as tf
            from sklearn.metrics import (
                classification_report,
                confusion_matrix,
                accuracy_score
            )
            from tensorflow.keras.callbacks import (
                EarlyStopping,
                ReduceLROnPlateau
            )

            train_path = Path("dataset_split/train")
            val_path = Path("dataset_split/validation")
            test_path = Path("dataset_split/test")

            mobilenet_path = Path("leafguard_mobilenetv2.keras")

            if not all(p.exists() for p in [train_path, val_path, test_path]):
                st.error("Dataset split folders not found.")
                st.stop()

            with st.spinner("Loading datasets for MobileNetV2..."):

                train_ds = tf.keras.utils.image_dataset_from_directory(
                    train_path,
                    image_size=IMG_SIZE,
                    batch_size=int(batch_size),
                    label_mode="int",
                    shuffle=True,
                    seed=42
                )

                class_names = train_ds.class_names

                val_ds = tf.keras.utils.image_dataset_from_directory(
                    val_path,
                    class_names=class_names,
                    image_size=IMG_SIZE,
                    batch_size=int(batch_size),
                    label_mode="int",
                    shuffle=False
                )

                test_ds = tf.keras.utils.image_dataset_from_directory(
                    test_path,
                    class_names=class_names,
                    image_size=IMG_SIZE,
                    batch_size=int(batch_size),
                    label_mode="int",
                    shuffle=False
                )

                autotune = tf.data.AUTOTUNE
                train_ds = train_ds.prefetch(autotune)
                val_ds = val_ds.prefetch(autotune)
                test_ds = test_ds.prefetch(autotune)

            model = build_mobilenetv2(len(class_names))

            callbacks = [
                EarlyStopping(
                    monitor="val_loss",
                    patience=3,
                    restore_best_weights=True
                ),
                ReduceLROnPlateau(
                    monitor="val_loss",
                    factor=0.5,
                    patience=2,
                    min_lr=0.00001
                )
            ]

            st.info("MobileNetV2 training started...")

            history = model.fit(
                train_ds,
                validation_data=val_ds,
                epochs=int(epochs),
                callbacks=callbacks,
                verbose=1
            )

            st.success("MobileNetV2 training completed!")

            y_true = np.concatenate(
                [y.numpy() for _, y in test_ds]
            )

            probabilities = model.predict(test_ds, verbose=0)
            y_pred = np.argmax(probabilities, axis=1)

            accuracy = accuracy_score(y_true, y_pred)

            report = classification_report(
                y_true,
                y_pred,
                labels=list(range(len(class_names))),
                target_names=class_names,
                output_dict=True,
                zero_division=0
            )

            matrix = confusion_matrix(
                y_true,
                y_pred,
                labels=list(range(len(class_names)))
            )

            # Save MobileNetV2 separately
            model.save(mobilenet_path)

            st.success("MobileNetV2 saved successfully!")

            m1, m2, m3 = st.columns(3)

            m1.metric("MobileNetV2 test accuracy", f"{accuracy * 100:.2f}%")
            m2.metric(
                "Training accuracy",
                f"{history.history['accuracy'][-1] * 100:.2f}%"
            )
            m3.metric(
                "Validation accuracy",
                f"{history.history['val_accuracy'][-1] * 100:.2f}%"
            )

            st.subheader("MobileNetV2 classification report")

            rows = []

            for name in class_names:
                item = report[name]

                rows.append({
                    "Class": name,
                    "Precision": round(item["precision"], 3),
                    "Recall": round(item["recall"], 3),
                    "F1-score": round(item["f1-score"], 3),
                    "Support": int(item["support"])
                })

            st.dataframe(
                rows,
                use_container_width=True,
                hide_index=True
            )

            st.subheader("MobileNetV2 confusion matrix")
            st.dataframe(matrix, use_container_width=True)

            st.subheader("MobileNetV2 training accuracy")
            st.line_chart({
                "Training accuracy": history.history["accuracy"],
                "Validation accuracy": history.history["val_accuracy"]
            })

            st.subheader("MobileNetV2 training loss")
            st.line_chart({
                "Training loss": history.history["loss"],
                "Validation loss": history.history["val_loss"]
            })

        except Exception as exc:
            st.error(f"MobileNetV2 training failed: {exc}")



elif page == "2. Diagnose a Leaf":

    st.subheader("AI Leaf Disease Diagnosis")

    model_choice = st.selectbox(
        "Choose AI model",
        ["MobileNetV2", "Original CNN"]
    )

    mobilenet_path = Path("leafguard_mobilenetv2.keras")

    if model_choice == "MobileNetV2":
        selected_model_path = mobilenet_path
    else:
        selected_model_path = MODEL_PATH

    uploaded = st.file_uploader(
        "Upload a leaf image",
        type=["jpg", "jpeg", "png", "bmp", "webp"]
    )

    st.markdown("### Or use your camera")

    camera_photo = st.camera_input("Capture a leaf image")

    image_source = camera_photo if camera_photo is not None else uploaded

    if image_source is not None:

        image = Image.open(image_source).convert("RGB")

        prediction_result = None

        left, right = st.columns([1, 1])

        with left:
            st.image(
                image,
                caption="Selected leaf image",
                use_container_width=True
            )

        with right:
            st.markdown("### Diagnosis")

            if selected_model_path.exists() and LABELS_PATH.exists():

                try:
                    import tensorflow as tf

                    model = tf.keras.models.load_model(selected_model_path)

                    class_names = json.loads(
                        LABELS_PATH.read_text(encoding="utf-8")
                    )

                    resized = ImageOps.fit(image, IMG_SIZE)

                    array = np.asarray(
                        resized,
                        dtype=np.float32
                    )[None, ...]

                    probabilities = model.predict(array, verbose=0)[0]

                    best = int(np.argmax(probabilities))
                    prediction_result = class_names[best]

                    st.success(f"Model used: {model_choice}")

                    
                    # Professional diagnosis dashboard
                    st.markdown("## 🌿 LeafGuard Diagnosis")

                    prediction = class_names[best]
                    confidence = float(probabilities[best]) * 100

                    # Prediction summary
                    result_col1, result_col2 = st.columns(2)

                    with result_col1:
                        st.metric(
                            "Predicted class",
                            prediction.title()
                        )

                    with result_col2:
                        st.metric(
                            "Model confidence",
                            f"{confidence:.2f}%"
                        )

                    # Confidence chart
                    st.markdown("### 📊 Class probabilities")
                    st.bar_chart({
                        class_names[i].title(): float(probabilities[i]) * 100
                        for i in range(len(class_names))
                    })

                except Exception as exc:
                    st.error(f"Could not load the model: {exc}")

            else:
                st.warning(
                    f"{model_choice} model not found. "
                    "Train this model first in Train & Evaluate."
                )

        # Leaf health explanation
        if prediction_result is not None:
            guidance = get_leaf_guidance(prediction_result)

            st.divider()
            st.markdown("## 🌱 Understanding Your Leaf")

            st.subheader(guidance["status"])
            st.write(guidance["description"])

            detail_col1, detail_col2 = st.columns(2)

            with detail_col1:
                with st.container(border=True):
                    st.markdown("### 🔎 What to inspect")
                    for item in guidance["symptoms"]:
                        st.markdown(f"- {item}")

                    st.markdown("### 🦠 Possible causes")
                    for item in guidance["causes"]:
                        st.markdown(f"- {item}")

            with detail_col2:
                with st.container(border=True):
                    st.markdown("### 💡 Recommended actions")
                    for item in guidance["actions"]:
                        st.markdown(f"- {item}")

            st.warning(
                "Treatment note: LeafGuard predicts only Good Leaf or Bad Leaf. "
                "It cannot identify the exact disease, pathogen, or crop. "
                "These recommendations are general care suggestions, not a "
                "confirmed cure. Do not apply pesticides or fungicides based "
                "only on this prediction."
            )

        # Severity assessment
        severity, ratio, note = estimate_severity(image)

        st.divider()
        
        st.markdown("## 📈 Preliminary Severity Assessment")

        severity_col1, severity_col2 = st.columns(2)

        with severity_col1:
            st.metric("Estimated severity", severity)

        with severity_col2:
            if ratio is not None:
                st.metric(
                    "Discolored pixels",
                    f"{ratio:.1f}%"
                )

        st.caption(note)

        st.info(
            "Important: This severity estimate is calculated separately "
            "from the AI classification using leaf colour information. "
            "Therefore, a Good Leaf prediction can still show a high "
            "discoloration estimate. This does not mean the AI has "
            "identified a disease. Lighting, shadows, natural leaf "
            "colour and image quality can affect this estimate."
        )

        st.warning(
            "This is a preliminary colour-based estimate, not a validated "
            "measurement of disease severity. Confirm symptoms visually "
            "and consult an agriculture expert before choosing treatment."
        )


elif page == "3. Project Status":
    st.subheader("Implementation checklist")
    status_items = [
        ("Dataset folder scan and class counts", True),
        ("Image resizing and normalization", True),
        ("Baseline CNN architecture", True),
        ("Training / validation split", True),
        ("Accuracy, precision, recall and F1-score", True),
        ("Confusion matrix and training curves", True),
        ("Image upload and prediction UI", True),
        ("Initial severity heuristic", True),
        ("Transfer-learning model comparison", False),
        ("Field-condition robustness testing", False),
        ("Validated lesion segmentation and severity labels", False),
        ("Save diagnosis history to SQLite", False),
    ]
    for label, done in status_items:
        st.checkbox(label, value=done, disabled=True)
    st.caption("This checklist describes code paths included in the prototype, not completed experiments. Training and testing still need to be run on your actual dataset.")
    st.subheader("Next steps")
    st.markdown("""
    1. Verify that each folder contains the correct disease label.
    2. Train the baseline CNN and save the validation metrics.
    3. Add a pretrained MobileNetV2 or ResNet model for comparison.
    4. Evaluate on a separate test set and real field photos.
    5. Replace the heuristic severity estimate with a validated lesion-segmentation method.
    """)

st.divider()
st.caption("LeafGuard academic prototype • CNN baseline • TensorFlow/Keras • Streamlit")
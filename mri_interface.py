import json
import os
import re
import subprocess
import sys
import time
import shutil
from contextlib import redirect_stdout
from functools import lru_cache
from io import StringIO
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from werkzeug.datastructures import FileStorage
from werkzeug.utils import secure_filename


BASE_DIR = Path(__file__).resolve().parent
DOWNLOADS_DIR = Path(r"C:\Users\pc\Downloads")
DESKTOP_CNN_DIR = Path(r"C:\Users\pc\Desktop\CNN")
TRAIN_DIR = DOWNLOADS_DIR / "Training"
TEST_DIR = DOWNLOADS_DIR / "Testing"
KMEANS_SCRIPT = DOWNLOADS_DIR / "mri_kmeans_classification_3.py"
KMEANS_BINARY_SCRIPT = DESKTOP_CNN_DIR / "mri_kmeans_classification_3.py"
CAH_SCRIPT = DOWNLOADS_DIR / "mri_cah_classification.py"
CNN_SCRIPT = DOWNLOADS_DIR / "CNN part.py"

STATIC_DIR = BASE_DIR / "static"
GENERATED_DIR = STATIC_DIR / "generated"
UPLOAD_DIR = STATIC_DIR / "uploads"
KMEANS_OUTPUT_DIR = GENERATED_DIR / "kmeans"
KMEANS_BINARY_OUTPUT_DIR = GENERATED_DIR / "kmeans_binary"
CAH_OUTPUT_DIR = GENERATED_DIR / "cah"
CNN_OUTPUT_DIR = GENERATED_DIR / "cnn"
CACHE_DIR = BASE_DIR / ".cache"
CNN_MODEL_PATH = CACHE_DIR / "brain_tumor_cnn.keras"
CNN_METADATA_PATH = CACHE_DIR / "brain_tumor_cnn_metadata.json"

CLASSES = ["glioma_tumor", "meningioma_tumor", "no_tumor", "pituitary_tumor"]
KMEANS_IMAGE_ORDER = [
    "etape1_images_brutes.png",
    "etape2_pretraitement.png",
    "etape3_segmentation_tumor.png",
    "etape3_segmentation_sain.png",
    "etape3_segmentation_classes.png",
    "etape5a_coude.png",
    "etape6_nuages_3phases.png",
    "etape6b_correct_vs_incorrect.png",
    "etape7_evaluation.png",
    "etape7_galerie.png",
]
KMEANS_BINARY_IMAGE_ORDER = [
    "etape1_images_brutes.png",
    "etape2_pretraitement.png",
    "etape3_segmentation_tumor.png",
    "etape3_segmentation_sain.png",
    "etape3_segmentation_classes.png",
    "etape5a_coude.png",
    "etape6_nuages_3phases.png",
    "etape6b_correct_vs_incorrect.png",
    "etape7_evaluation.png",
    "etape7_galerie.png",
]
CAH_IMAGE_ORDER = [
    "cah_etape1_images_brutes.png",
    "cah_etape2_pretraitement.png",
    "cah_etape3_segmentation_tumor.png",
    "cah_etape3_segmentation_sain.png",
    "cah_etape3_segmentation_classes.png",
    "cah_etape6_dendrogramme.png",
    "cah_dendrogramme_reel.png",
    "cah_etape7_nuages_3phases.png",
    "cah_etape7b_correct_incorrect.png",
    "cah_etape8_evaluation.png",
    "cah_etape8_galerie.png",
    "cah_visualisation_clusters_pca.png",
    "cah_galerie_clusters.png",
]
CLASS_LABELS = {
    "glioma_tumor": "Glioma Tumor",
    "meningioma_tumor": "Meningioma Tumor",
    "no_tumor": "No Tumor",
    "pituitary_tumor": "Pituitary Tumor",
}
KMEANS_CLASS_DESCRIPTIONS = {
    "glioma_tumor": "Cas avec tumeur de type glioma utilises dans le pipeline K-Means (k = 4).",
    "meningioma_tumor": "Cas avec tumeur de type meningioma utilises dans le pipeline K-Means (k = 4).",
    "no_tumor": "Cas sains sans tumeur, utiles pour comparer la segmentation et verifier l'absence de region tumorale.",
    "pituitary_tumor": "Cas avec tumeur pituitaire utilises dans le pipeline K-Means (k = 4).",
}


for directory in [GENERATED_DIR, UPLOAD_DIR, KMEANS_OUTPUT_DIR, KMEANS_BINARY_OUTPUT_DIR, CAH_OUTPUT_DIR, CNN_OUTPUT_DIR, CACHE_DIR]:
    directory.mkdir(parents=True, exist_ok=True)


def as_static_path(path: Path) -> str:
    return path.relative_to(STATIC_DIR).as_posix()


def ensure_runtime_paths():
    missing = []
    for label, path in {
        "Training": TRAIN_DIR,
        "Testing": TEST_DIR,
        "Script K-Means": KMEANS_SCRIPT,
        "Script CAH": CAH_SCRIPT,
        "Script CNN": CNN_SCRIPT,
    }.items():
        if not path.exists():
            missing.append(f"{label}: {path}")
    if missing:
        raise FileNotFoundError("Elements manquants:\n" + "\n".join(missing))


def ensure_binary_kmeans_paths():
    missing = []
    for label, path in {
        "Training binaire": DESKTOP_CNN_DIR / "Training",
        "Testing binaire": DESKTOP_CNN_DIR / "Testing",
        "Script K-Means binaire": KMEANS_BINARY_SCRIPT,
    }.items():
        if not path.exists():
            missing.append(f"{label}: {path}")
    if missing:
        raise FileNotFoundError("Elements manquants:\n" + "\n".join(missing))


def class_counts(base_dir: Path):
    counts = []
    for class_name in CLASSES:
        class_dir = base_dir / class_name
        total = 0
        if class_dir.exists():
            total = sum(1 for item in class_dir.iterdir() if item.is_file())
        counts.append({"name": class_name, "count": total})
    return counts


def parse_kmeans_accuracy(log_text: str):
    match = re.search(r"Accuracy globale\s*:\s*([0-9.]+)%", log_text)
    if match:
        return float(match.group(1))
    match = re.search(r"accuracy=\s*([0-9.]+)%", log_text, flags=re.IGNORECASE)
    if match:
        return float(match.group(1))
    return None


def filter_kmeans_binary_log(log_text: str) -> str:
    kept_lines = []
    for raw_line in log_text.splitlines():
        line = raw_line.strip()
        if not line:
            if kept_lines and kept_lines[-1] != "":
                kept_lines.append("")
            continue

        lower = line.lower()

        if (
            "analyse images" in lower
            or lower.startswith("...")
            or "pipeline termin" in lower
            or "fichiers génér" in lower
            or "sauvegard" in lower
        ):
            continue

        if any(token in line for token in ["ETAPE", "ÉTAPE", "Ã‰TAPE"]):
            if kept_lines and kept_lines[-1] != "":
                kept_lines.append("")
            kept_lines.append(line)
            continue

        if "Classification MRI" in line or "Segmentation avanc" in line:
            kept_lines.append(line)
            continue

        if "Convergence" in line or "inertie=" in lower:
            kept_lines.append(line)
            continue

        if "images Ã—" in line or "images ×" in line:
            kept_lines.append(line)
            continue

        if "Accuracy globale" in line:
            kept_lines.append(line)
            continue

        if (
            line.startswith("Classe")
            or line.startswith("tumor")
            or line.startswith("no_tumor")
            or line.startswith("Cluster K-Means")
            or line.startswith("Cluster 0")
            or line.startswith("Cluster 1")
            or set(line) <= {"-", "â", "”", "€", "¢"}
        ):
            kept_lines.append(line)

    while kept_lines and kept_lines[-1] == "":
        kept_lines.pop()
    return "\n".join(kept_lines)


def binary_class_counts(base_dir: Path):
    tumor_total = 0
    no_tumor_total = 0
    for class_dir in base_dir.iterdir():
        if not class_dir.is_dir():
            continue
        count = sum(1 for item in class_dir.iterdir() if item.is_file())
        if "no_tumor" in class_dir.name.lower():
            no_tumor_total += count
        else:
            tumor_total += count
    return [
        {"name": "tumor", "count": tumor_total},
        {"name": "no_tumor", "count": no_tumor_total},
    ]


@lru_cache(maxsize=1)
def load_kmeans_module():
    import importlib.util

    spec = importlib.util.spec_from_file_location("brain_kmeans_source", KMEANS_SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _sorted_image_files(class_dir: Path):
    files = []
    for pattern in ("*.jpg", "*.jpeg", "*.png", "*.bmp"):
        files.extend(class_dir.glob(pattern))
    return sorted(files, key=lambda path: path.name.lower())


def _save_image_grid(images, output_path: Path, title: str, cmap=None):
    cols = 5
    rows = int(np.ceil(len(images) / cols)) if images else 1
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2.4, rows * 2.4))
    fig.patch.set_facecolor("#0b1220")
    axes = np.array(axes).reshape(rows, cols)
    fig.suptitle(title, fontsize=15, fontweight="bold", color="white")

    for ax in axes.flat:
        ax.axis("off")
        ax.set_facecolor("#111827")

    for ax, image in zip(axes.flat, images):
        if getattr(image, "ndim", 0) == 3:
            ax.imshow(image)
        else:
            ax.imshow(image, cmap=cmap or "gray")
        ax.axis("off")

    plt.tight_layout()
    plt.savefig(output_path, dpi=130, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close()


def build_kmeans_class_bundle(class_name: str):
    ensure_runtime_paths()
    if class_name not in CLASSES:
        raise ValueError(f"Classe inconnue: {class_name}")

    run_kmeans_pipeline(force_rerun=False)
    module = load_kmeans_module()
    class_dir = TRAIN_DIR / class_name
    selected_files = _sorted_image_files(class_dir)[: getattr(module, "N_SAMPLES", 50)]
    if not selected_files:
        raise FileNotFoundError(f"Aucune image trouvee pour {class_name}")

    output_dir = KMEANS_OUTPUT_DIR / "classes" / class_name
    output_dir.mkdir(parents=True, exist_ok=True)

    raw_arrays = []
    processed_arrays = []
    segmented_arrays = []

    for image_path in selected_files:
        raw = Image.open(image_path).convert("L").resize((module.IMG_SIZE, module.IMG_SIZE))
        raw_np = np.array(raw, dtype=np.uint8)
        processed = module.preprocess(raw_np)
        _, _, _, final = module.segment_tumor_full(processed)
        overlay = module.overlay_tumor(processed, final)

        raw_arrays.append(raw_np)
        processed_arrays.append(processed)
        segmented_arrays.append(overlay)

    raw_sheet = output_dir / "raw_gallery.png"
    processed_sheet = output_dir / "processed_gallery.png"
    segmented_sheet = output_dir / "segmented_gallery.png"

    _save_image_grid(raw_arrays, raw_sheet, f"{CLASS_LABELS[class_name]} - Avant traitement", cmap="gray")
    _save_image_grid(
        processed_arrays,
        processed_sheet,
        f"{CLASS_LABELS[class_name]} - Apres pretraitement",
        cmap="inferno",
    )
    _save_image_grid(
        segmented_arrays,
        segmented_sheet,
        f"{CLASS_LABELS[class_name]} - Segmentation / overlay",
    )

    global_bundle = run_kmeans_pipeline(force_rerun=False)
    focus_files = [
        "etape5a_coude.png",
        "etape6_nuages_3phases.png",
        "etape7_evaluation.png",
        "etape7_galerie.png",
    ]
    if class_name == "no_tumor":
        focus_files.insert(0, "etape3_segmentation_sain.png")
    else:
        focus_files.insert(0, "etape3_segmentation_tumor.png")

    focus_images = [img for img in global_bundle["images"] if img["file_name"] in focus_files]
    focus_images.sort(key=lambda item: focus_files.index(item["file_name"]))

    return {
        "class_name": class_name,
        "class_label": CLASS_LABELS[class_name],
        "description": KMEANS_CLASS_DESCRIPTIONS[class_name],
        "sample_count": len(selected_files),
        "train_total": next(item["count"] for item in class_counts(TRAIN_DIR) if item["name"] == class_name),
        "sheets": [
            {
                "title": "Avant traitement",
                "caption": "Les images brutes utilisees par CAMU avant tout pretraitement.",
                "static_path": as_static_path(raw_sheet),
            },
            {
                "title": "Apres pretraitement",
                "caption": "Le code CAMU applique un flou gaussien, une egalisation d'histogramme puis une normalisation.",
                "static_path": as_static_path(processed_sheet),
            },
            {
                "title": "Segmentation / detection",
                "caption": "Overlay du masque de segmentation sur les images preprocesses.",
                "static_path": as_static_path(segmented_sheet),
            },
        ],
        "focus_images": focus_images,
        "accuracy": global_bundle["accuracy"],
    }


def run_kmeans_pipeline(force_rerun: bool = False):
    ensure_runtime_paths()
    log_path = KMEANS_OUTPUT_DIR / "kmeans_stdout.txt"
    results_ready = all((KMEANS_OUTPUT_DIR / name).exists() for name in KMEANS_IMAGE_ORDER)

    if force_rerun or not results_ready:
        command = (
            "import importlib.util, os, pathlib, matplotlib; "
            "matplotlib.use('Agg'); "
            f"script_path = r'{KMEANS_SCRIPT}'; "
            f"dataset_path = r'{TRAIN_DIR}'; "
            f"output_dir = pathlib.Path(r'{KMEANS_OUTPUT_DIR}'); "
            "output_dir.mkdir(parents=True, exist_ok=True); "
            "os.chdir(output_dir); "
            "spec = importlib.util.spec_from_file_location('brain_kmeans_module', script_path); "
            "module = importlib.util.module_from_spec(spec); "
            "spec.loader.exec_module(module); "
            "module.main(dataset_path)"
        )
        env = os.environ.copy()
        env["MPLBACKEND"] = "Agg"
        env["PYTHONIOENCODING"] = "utf-8"
        result = subprocess.run(
            [sys.executable, "-X", "utf8", "-c", command],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=env,
            cwd=str(BASE_DIR),
            check=False,
        )
        log_text = (result.stdout or "") + ("\n" + result.stderr if result.stderr else "")
        log_path.write_text(log_text, encoding="utf-8")
    else:
        log_text = log_path.read_text(encoding="utf-8") if log_path.exists() else ""

    images = []
    for file_name in KMEANS_IMAGE_ORDER:
        image_path = KMEANS_OUTPUT_DIR / file_name
        if image_path.exists():
            images.append(
                {
                    "title": file_name.replace(".png", "").replace("_", " ").title(),
                    "file_name": file_name,
                    "static_path": as_static_path(image_path),
                }
            )

    return {
        "description": (
            "Execution du script CAMU/K-Means original sans modification, avec "
            "generation automatique des figures et des resultats."
        ),
        "classes": CLASSES,
        "train_counts": class_counts(TRAIN_DIR),
        "test_counts": class_counts(TEST_DIR),
        "images": images,
        "log_text": log_text.strip(),
        "accuracy": parse_kmeans_accuracy(log_text),
        "script_path": str(KMEANS_SCRIPT),
        "dataset_path": str(TRAIN_DIR),
        "cnn_script_path": str(CNN_SCRIPT),
    }


def _binary_counts_for_runtime():
    return {
        "train_counts": binary_class_counts(DESKTOP_CNN_DIR / "Training"),
        "test_counts": binary_class_counts(DESKTOP_CNN_DIR / "Testing"),
    }


def _load_kmeans_binary_module():
    import importlib.util

    spec = importlib.util.spec_from_file_location("brain_kmeans_binary_source", KMEANS_BINARY_SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_KMEANS_BINARY_RUNTIME = None


def get_kmeans_binary_runtime(force_rerun: bool = False):
    global _KMEANS_BINARY_RUNTIME

    ensure_binary_kmeans_paths()
    if _KMEANS_BINARY_RUNTIME is not None and not force_rerun:
        return _KMEANS_BINARY_RUNTIME

    output_dir = KMEANS_BINARY_OUTPUT_DIR
    output_dir.mkdir(parents=True, exist_ok=True)
    module = _load_kmeans_binary_module()

    previous_cwd = Path.cwd()
    buffer = StringIO()
    try:
        os.chdir(output_dir)
        with redirect_stdout(buffer):
            km, mu, sig = module.main(str(DESKTOP_CNN_DIR / "Training"))
    finally:
        os.chdir(previous_cwd)

    log_text = buffer.getvalue()
    (output_dir / "kmeans_binary_stdout.txt").write_text(log_text, encoding="utf-8")

    _KMEANS_BINARY_RUNTIME = {
        "module": module,
        "km": km,
        "mu": mu,
        "sig": sig,
        "log_text": log_text.strip(),
    }
    return _KMEANS_BINARY_RUNTIME


def get_kmeans_binary_artifacts(force_rerun: bool = False):
    output_dir = KMEANS_BINARY_OUTPUT_DIR
    log_path = output_dir / "kmeans_binary_stdout.txt"
    results_ready = any((output_dir / name).exists() for name in KMEANS_BINARY_IMAGE_ORDER)

    if force_rerun or not results_ready:
        runtime = get_kmeans_binary_runtime(force_rerun=force_rerun)
        log_text = runtime["log_text"]
    else:
        log_text = log_path.read_text(encoding="utf-8") if log_path.exists() else ""

    images = []
    for file_name in KMEANS_BINARY_IMAGE_ORDER:
        image_path = KMEANS_BINARY_OUTPUT_DIR / file_name
        if image_path.exists():
            images.append(
                {
                    "title": file_name.replace(".png", "").replace("_", " ").title(),
                    "file_name": file_name,
                    "static_path": as_static_path(image_path),
                }
            )

    counts = _binary_counts_for_runtime()
    filtered_log_text = filter_kmeans_binary_log(log_text)
    return {
        "description": (
            "Variante K-Means binaire (k = 2) basee sur le script fourni, avec "
            "classification finale en deux cas: tumeur ou non tumeur."
        ),
        "classes": ["tumor", "no_tumor"],
        "train_counts": counts["train_counts"],
        "test_counts": counts["test_counts"],
        "images": images,
        "log_text": filtered_log_text,
        "accuracy": parse_kmeans_accuracy(log_text),
        "script_path": str(KMEANS_BINARY_SCRIPT),
        "dataset_path": str(DESKTOP_CNN_DIR / "Training"),
    }


def predict_kmeans_binary_image(file: FileStorage):
    runtime = get_kmeans_binary_runtime(force_rerun=False)
    saved_file = _save_uploaded_file(file)

    previous_cwd = Path.cwd()
    buffer = StringIO()
    try:
        os.chdir(KMEANS_BINARY_OUTPUT_DIR)
        with redirect_stdout(buffer):
            predicted_class, cluster_id, distances = runtime["module"].predict_new_image(
                str(saved_file), runtime["km"], runtime["mu"], runtime["sig"]
            )
    finally:
        os.chdir(previous_cwd)

    prediction_image = KMEANS_BINARY_OUTPUT_DIR / "etape8_prediction.png"
    copied_prediction = KMEANS_BINARY_OUTPUT_DIR / f"prediction_{saved_file.stem}.png"
    if prediction_image.exists():
        shutil.copy2(prediction_image, copied_prediction)

    distance_values = np.array(distances, dtype=float)
    inverse = 1.0 / (distance_values + 1e-8)
    scores = inverse / inverse.sum()
    _, best_map = runtime["module"].align_clusters(
        runtime["km"].labels_, runtime["module"].labels_global
    )
    class_names = [runtime["module"].CLASSES[best_map[idx]] for idx in range(len(distance_values))]
    probabilities = [
        {
            "class_name": class_name,
            "value": float(score),
            "percent": round(float(score) * 100, 2),
            "distance": round(float(distance), 4),
        }
        for class_name, score, distance in zip(class_names, scores, distance_values)
    ]
    probabilities.sort(key=lambda item: item["value"], reverse=True)

    return {
        "predicted_class": predicted_class,
        "cluster_id": cluster_id,
        "uploaded_image": as_static_path(saved_file),
        "prediction_image": as_static_path(copied_prediction) if copied_prediction.exists() else None,
        "probabilities": probabilities,
    }


def run_cah_pipeline(force_rerun: bool = False):
    ensure_runtime_paths()
    log_path = CAH_OUTPUT_DIR / "cah_stdout.txt"
    results_ready = any((CAH_OUTPUT_DIR / name).exists() for name in CAH_IMAGE_ORDER)

    if force_rerun or not results_ready:
        command = (
            "import importlib.util, os, pathlib, matplotlib; "
            "matplotlib.use('Agg'); "
            f"script_path = r'{CAH_SCRIPT}'; "
            f"dataset_path = r'{TRAIN_DIR}'; "
            f"output_dir = pathlib.Path(r'{CAH_OUTPUT_DIR}'); "
            "output_dir.mkdir(parents=True, exist_ok=True); "
            "os.chdir(output_dir); "
            "spec = importlib.util.spec_from_file_location('brain_cah_module', script_path); "
            "module = importlib.util.module_from_spec(spec); "
            "spec.loader.exec_module(module); "
            f"module.CLASSES[:] = {CLASSES!r}; "
            "module.main(dataset_path)"
        )
        env = os.environ.copy()
        env["MPLBACKEND"] = "Agg"
        env["PYTHONIOENCODING"] = "utf-8"
        result = subprocess.run(
            [sys.executable, "-X", "utf8", "-c", command],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=env,
            cwd=str(BASE_DIR),
            check=False,
        )
        log_text = (result.stdout or "") + ("\n" + result.stderr if result.stderr else "")
        log_path.write_text(log_text, encoding="utf-8")
    else:
        log_text = log_path.read_text(encoding="utf-8") if log_path.exists() else ""

    images = []
    for file_name in CAH_IMAGE_ORDER:
        image_path = CAH_OUTPUT_DIR / file_name
        if image_path.exists():
            images.append(
                {
                    "title": file_name.replace(".png", "").replace("_", " ").title(),
                    "file_name": file_name,
                    "static_path": as_static_path(image_path),
                }
            )

    return {
        "description": (
            "Execution du script CAH original sans modification, avec generation du "
            "dendrogramme, des nuages de points, de l'evaluation et des sorties visuelles."
        ),
        "classes": CLASSES,
        "train_counts": class_counts(TRAIN_DIR),
        "test_counts": class_counts(TEST_DIR),
        "images": images,
        "log_text": log_text.strip(),
        "accuracy": parse_kmeans_accuracy(log_text),
        "script_path": str(CAH_SCRIPT),
        "dataset_path": str(TRAIN_DIR),
    }


def _create_cnn_generators():
    import pandas as pd
    from sklearn.model_selection import train_test_split
    from tensorflow.keras.preprocessing.image import ImageDataGenerator

    def build_dataframe(base_dir: Path):
        rows = []
        for class_name in CLASSES:
            class_dir = base_dir / class_name
            for image_path in class_dir.iterdir():
                if image_path.is_file():
                    rows.append((str(image_path), class_name))
        return pd.DataFrame(rows, columns=["image_path", "label"])

    train_df = build_dataframe(TRAIN_DIR)
    test_df = build_dataframe(TEST_DIR)

    train_data, valid_data = train_test_split(
        train_df,
        test_size=0.2,
        stratify=train_df["label"],
        random_state=42,
    )

    input_size = (96, 96)
    batch_size = 8
    train_datagen = ImageDataGenerator(rescale=1.0 / 255.0, horizontal_flip=True)
    valid_datagen = ImageDataGenerator(rescale=1.0 / 255.0)

    train_generator = train_datagen.flow_from_dataframe(
        train_data,
        x_col="image_path",
        y_col="label",
        target_size=input_size,
        batch_size=batch_size,
        class_mode="categorical",
    )
    valid_generator = valid_datagen.flow_from_dataframe(
        valid_data,
        x_col="image_path",
        y_col="label",
        target_size=input_size,
        batch_size=batch_size,
        class_mode="categorical",
    )
    test_generator = valid_datagen.flow_from_dataframe(
        test_df,
        x_col="image_path",
        y_col="label",
        target_size=input_size,
        batch_size=batch_size,
        class_mode="categorical",
        shuffle=False,
    )

    return train_generator, valid_generator, test_generator


def _build_cnn_model(notes):
    import tensorflow as tf
    from tensorflow.keras.applications import MobileNetV2
    from tensorflow.keras.layers import Dense, GlobalAveragePooling2D
    from tensorflow.keras.models import Model

    try:
        base_model = MobileNetV2(
            weights="imagenet",
            include_top=False,
            input_shape=(96, 96, 3),
        )
        notes.append("Poids ImageNet charges avec succes.")
    except Exception as exc:
        base_model = MobileNetV2(
            weights=None,
            include_top=False,
            input_shape=(96, 96, 3),
        )
        notes.append(
            "Poids ImageNet indisponibles localement; initialisation sans telechargement. "
            f"Detail: {exc}"
        )

    for layer in base_model.layers:
        layer.trainable = False

    x = base_model.output
    x = GlobalAveragePooling2D()(x)
    x = Dense(128, activation="relu")(x)
    predictions = Dense(len(CLASSES), activation="softmax")(x)

    model = Model(inputs=base_model.input, outputs=predictions)
    model.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"])

    gpu_message = (
        "GPU is available"
        if tf.config.list_physical_devices("GPU")
        else "GPU is not available"
    )
    notes.append(gpu_message)
    return model


def _save_history_plot(history, key, val_key, title, output_path: Path):
    plt.figure(figsize=(8, 4.8))
    plt.plot(history.history[key], color="#1f6feb", linewidth=2.2)
    plt.plot(history.history[val_key], color="#f59e0b", linewidth=2.2)
    plt.title(title)
    plt.xlabel("Epoch")
    plt.ylabel(title)
    plt.legend(["train", "validation"])
    plt.tight_layout()
    plt.savefig(output_path, dpi=140)
    plt.close()


def _save_confusion_matrix(cm, classes, output_path: Path):
    plt.figure(figsize=(7.2, 6))
    plt.imshow(cm, cmap=plt.cm.Blues)
    plt.title("Confusion Matrix")
    plt.colorbar()
    ticks = np.arange(len(classes))
    plt.xticks(ticks, classes, rotation=35, ha="right")
    plt.yticks(ticks, classes)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(j, i, str(cm[i, j]), ha="center", va="center", color="black")
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.tight_layout()
    plt.savefig(output_path, dpi=140)
    plt.close()


def _metadata_exists():
    return CNN_MODEL_PATH.exists() and CNN_METADATA_PATH.exists()


def _load_cnn_metadata():
    return json.loads(CNN_METADATA_PATH.read_text(encoding="utf-8"))


def _save_cnn_metadata(payload):
    CNN_METADATA_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def train_cnn_pipeline(force_retrain: bool = False):
    ensure_runtime_paths()
    if _metadata_exists() and not force_retrain:
        return _load_cnn_metadata()

    import tensorflow as tf
    from sklearn.metrics import classification_report, confusion_matrix
    from tensorflow.keras.callbacks import EarlyStopping

    notes = [
        "Architecture reprise du script CNN original.",
        f"Script source de reference: {CNN_SCRIPT}",
    ]
    start_time = time.time()

    train_generator, valid_generator, test_generator = _create_cnn_generators()
    model = _build_cnn_model(notes)
    early_stopping = EarlyStopping(patience=3, restore_best_weights=True)

    history = model.fit(
        train_generator,
        epochs=5,
        validation_data=valid_generator,
        callbacks=[early_stopping],
        verbose=1,
    )

    test_loss, test_accuracy = model.evaluate(test_generator, verbose=1)
    predictions = model.predict(test_generator, verbose=0)
    predicted_labels = np.argmax(predictions, axis=1)
    classes = list(test_generator.class_indices.keys())
    cm = confusion_matrix(test_generator.classes, predicted_labels)
    report = classification_report(
        test_generator.classes,
        predicted_labels,
        target_names=classes,
        output_dict=True,
        zero_division=0,
    )

    accuracy_path = CNN_OUTPUT_DIR / "cnn_accuracy.png"
    loss_path = CNN_OUTPUT_DIR / "cnn_loss.png"
    cm_path = CNN_OUTPUT_DIR / "cnn_confusion_matrix.png"

    _save_history_plot(history, "accuracy", "val_accuracy", "Accuracy", accuracy_path)
    _save_history_plot(history, "loss", "val_loss", "Loss", loss_path)
    _save_confusion_matrix(cm, classes, cm_path)

    model.save(CNN_MODEL_PATH)
    metadata = {
        "description": (
            "Entrainement CNN base sur le script fourni, avec generation des courbes "
            "Accuracy, Loss, matrice de confusion et prediction interactive."
        ),
        "classes": classes,
        "train_counts": class_counts(TRAIN_DIR),
        "test_counts": class_counts(TEST_DIR),
        "history": {
            "accuracy": [float(x) for x in history.history.get("accuracy", [])],
            "val_accuracy": [float(x) for x in history.history.get("val_accuracy", [])],
            "loss": [float(x) for x in history.history.get("loss", [])],
            "val_loss": [float(x) for x in history.history.get("val_loss", [])],
        },
        "test_accuracy": float(test_accuracy),
        "test_loss": float(test_loss),
        "confusion_matrix": cm.tolist(),
        "classification_report": report,
        "images": [
            {
                "title": "Accuracy",
                "file_name": accuracy_path.name,
                "static_path": as_static_path(accuracy_path),
            },
            {
                "title": "Loss",
                "file_name": loss_path.name,
                "static_path": as_static_path(loss_path),
            },
            {
                "title": "Confusion Matrix",
                "file_name": cm_path.name,
                "static_path": as_static_path(cm_path),
            },
        ],
        "training_seconds": round(time.time() - start_time, 2),
        "notes": notes,
    }
    _save_cnn_metadata(metadata)
    tf.keras.backend.clear_session()
    return metadata


def get_cnn_artifacts(force_retrain: bool = False):
    if force_retrain:
        _load_cnn_model.cache_clear()
    return train_cnn_pipeline(force_retrain=force_retrain)


@lru_cache(maxsize=1)
def _load_cnn_model():
    from tensorflow.keras.models import load_model

    if not CNN_MODEL_PATH.exists():
        train_cnn_pipeline(force_retrain=False)
    return load_model(CNN_MODEL_PATH)


def _save_uploaded_file(file: FileStorage) -> Path:
    allowed = {".png", ".jpg", ".jpeg", ".bmp", ".jfif", ".webp"}
    extension = Path(file.filename or "").suffix.lower()
    if extension not in allowed:
        raise ValueError("Formats acceptes: PNG, JPG, JPEG, BMP, JFIF, WEBP.")

    safe_name = secure_filename(file.filename or "upload.png")
    timestamp_name = f"{int(time.time())}_{safe_name}"
    output_path = UPLOAD_DIR / timestamp_name
    file.save(output_path)
    return output_path


def _save_probability_plot(probabilities, classes, output_path: Path):
    plt.figure(figsize=(7.2, 4.6))
    bars = plt.bar(classes, probabilities, color=["#2563eb", "#0ea5e9", "#10b981", "#f59e0b"])
    plt.ylim(0, 1)
    plt.ylabel("Probability")
    plt.title("Prediction probabilities")
    for bar, prob in zip(bars, probabilities):
        plt.text(bar.get_x() + bar.get_width() / 2, prob + 0.02, f"{prob * 100:.1f}%", ha="center")
    plt.xticks(rotation=20, ha="right")
    plt.tight_layout()
    plt.savefig(output_path, dpi=140)
    plt.close()


def predict_uploaded_image(file: FileStorage):
    metadata = get_cnn_artifacts()
    saved_file = _save_uploaded_file(file)
    model = _load_cnn_model()

    with Image.open(saved_file).convert("RGB") as pil_image:
        resized = pil_image.resize((96, 96))
        img_array = np.asarray(resized, dtype=np.float32) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    prediction = model.predict(img_array, verbose=0)[0]
    predicted_index = int(np.argmax(prediction))
    predicted_class = metadata["classes"][predicted_index]
    confidence = float(np.max(prediction))

    chart_path = CNN_OUTPUT_DIR / f"prediction_{saved_file.stem}.png"
    _save_probability_plot(prediction.tolist(), metadata["classes"], chart_path)

    probabilities = [
        {
            "class_name": class_name,
            "value": float(probability),
            "percent": round(float(probability) * 100, 2),
        }
        for class_name, probability in zip(metadata["classes"], prediction)
    ]
    probabilities.sort(key=lambda item: item["value"], reverse=True)

    return {
        "predicted_class": predicted_class,
        "confidence": round(confidence * 100, 2),
        "probabilities": probabilities,
        "uploaded_image": as_static_path(saved_file),
        "chart_image": as_static_path(chart_path),
    }

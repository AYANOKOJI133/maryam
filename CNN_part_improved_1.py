import os
import itertools
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, classification_report
from sklearn.utils.class_weight import compute_class_weight

import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
from tensorflow.keras.models import Model
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.optimizers import Adam

print("GPU is available" if tf.config.list_physical_devices('GPU') else "GPU is not available")

# ─────────────────────────────────────────────────────────────
#  CONFIG CENTRALE — un seul endroit pour tout modifier
# ─────────────────────────────────────────────────────────────
# COMPROMIS VITESSE / QUALITÉ :
#   128×128 → ~3-5 min  (bon équilibre, recommandé)
#    96×96  → ~1-2 min  (original, plus rapide mais moins précis)
#   224×224 → ~30 min   (optimal théorique, trop lent)
INPUT_SIZE  = (128, 128)   # ← change ici seulement si besoin
BATCH_SIZE  = 32           # 32 est optimal GPU (8 = trop petit, ralentit)
EPOCHS      = 10           # plus d'epochs, EarlyStopping arrêtera si pas d'amélioration
FINE_TUNE_LAYERS = 20      # nombre de couches à débloquer pour le fine-tuning
# ─────────────────────────────────────────────────────────────

# Paths
train_path = r"C:\Users\pc\Desktop\CNN\Training"
test_path  = r"C:\Users\pc\Desktop\CNN\Testing"

# ════════════════════════════════════════════════════════════
#  CHARGEMENT DES DONNÉES
# ════════════════════════════════════════════════════════════
def load_dataframe(path):
    data = []
    for tumor_type in os.listdir(path):
        folder = os.path.join(path, tumor_type)
        if not os.path.isdir(folder):
            continue
        for img in os.listdir(folder):
            if img.lower().endswith(('.jpg', '.jpeg', '.png')):
                data.append((os.path.join(folder, img), tumor_type))
    return pd.DataFrame(data, columns=['image_path', 'label'])

train_df = load_dataframe(train_path)
test_df  = load_dataframe(test_path)

print(f"\nDataset — Train : {len(train_df)} images  |  Test : {len(test_df)} images")
print("Distribution des classes (train) :")
print(train_df['label'].value_counts())

# ════════════════════════════════════════════════════════════
#  SPLIT TRAIN / VALIDATION
# ════════════════════════════════════════════════════════════
train_data, valid_data = train_test_split(
    train_df,
    test_size=0.2,
    stratify=train_df['label'],
    random_state=42
)

# ════════════════════════════════════════════════════════════
#  GÉNÉRATEURS D'IMAGES
#  AMÉLIORATION : augmentation plus riche mais rapide
#  (pas de zoom/rotation lourds → vitesse préservée)
# ════════════════════════════════════════════════════════════
train_datagen = ImageDataGenerator(
    rescale=1./255,
    horizontal_flip=True,
    rotation_range=10,          # légère rotation (IRM peut être légèrement inclinée)
    brightness_range=[0.85, 1.15],  # variation de luminosité réaliste
    zoom_range=0.05             # zoom minimal, ne déforme pas les structures
)
valid_datagen = ImageDataGenerator(rescale=1./255)

train_generator = train_datagen.flow_from_dataframe(
    train_data,
    x_col='image_path',
    y_col='label',
    target_size=INPUT_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical'
)

valid_generator = valid_datagen.flow_from_dataframe(
    valid_data,
    x_col='image_path',
    y_col='label',
    target_size=INPUT_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical'
)

test_generator = valid_datagen.flow_from_dataframe(
    test_df,
    x_col='image_path',
    y_col='label',
    target_size=INPUT_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    shuffle=False
)

# ════════════════════════════════════════════════════════════
#  GESTION DU DÉSÉQUILIBRE DE CLASSES
#  (si une classe a moins d'images, elle est pondérée plus fort)
# ════════════════════════════════════════════════════════════
labels_array = train_data['label'].values
classes_list = np.unique(labels_array)

weights = compute_class_weight(
    class_weight='balanced',
    classes=classes_list,
    y=labels_array
)

# Mapper les poids aux indices de classe du générateur
class_weight_dict = {}
for cls_name, weight in zip(classes_list, weights):
    idx = train_generator.class_indices[cls_name]
    class_weight_dict[idx] = weight

print("\nPoids des classes (équilibrage) :")
for cls_name, weight in zip(classes_list, weights):
    print(f"  {cls_name} : {weight:.3f}")

# ════════════════════════════════════════════════════════════
#  MODÈLE — MobileNetV2 avec fine-tuning partiel
#  AMÉLIORATION : on débloque les 20 dernières couches
#  → meilleure précision SANS changer la vitesse d'inférence
# ════════════════════════════════════════════════════════════
base_model = MobileNetV2(
    weights='imagenet',
    include_top=False,
    input_shape=(*INPUT_SIZE, 3)
)

# Phase 1 : toutes les couches gelées (entraînement rapide de la tête)
for layer in base_model.layers:
    layer.trainable = False

x = base_model.output
x = GlobalAveragePooling2D()(x)
x = Dense(128, activation='relu')(x)
x = Dropout(0.3)(x)              # AMÉLIORATION : dropout pour éviter l'overfitting
predictions = Dense(4, activation='softmax')(x)

model = Model(inputs=base_model.input, outputs=predictions)

model.compile(
    optimizer=Adam(learning_rate=1e-3),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

model.summary()

# ════════════════════════════════════════════════════════════
#  CALLBACKS
#  AMÉLIORATION : ReduceLROnPlateau réduit le learning rate
#  automatiquement si la validation stagne → pas besoin d'attendre
# ════════════════════════════════════════════════════════════
early_stopping = EarlyStopping(
    patience=4,
    restore_best_weights=True,   # restaure les meilleurs poids automatiquement
    monitor='val_accuracy'
)

reduce_lr = ReduceLROnPlateau(
    monitor='val_loss',
    factor=0.5,       # divise le LR par 2 si pas d'amélioration
    patience=2,
    min_lr=1e-6,
    verbose=1
)

# ════════════════════════════════════════════════════════════
#  PHASE 1 — ENTRAÎNEMENT DE LA TÊTE (rapide)
# ════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("  PHASE 1 — Entraînement de la tête (couches de base gelées)")
print("="*60)

start = time.time()

history = model.fit(
    train_generator,
    epochs=EPOCHS,
    validation_data=valid_generator,
    callbacks=[early_stopping, reduce_lr],
    class_weight=class_weight_dict
)

phase1_time = time.time() - start
print(f"\nTemps Phase 1 : {phase1_time:.0f} secondes")

# ════════════════════════════════════════════════════════════
#  PHASE 2 — FINE-TUNING (débloque les dernières couches)
#  AMÉLIORATION : fine-tuning ciblé → meilleure précision
#  sans tout réentraîner → vitesse raisonnable
# ════════════════════════════════════════════════════════════
print("\n" + "="*60)
print(f"  PHASE 2 — Fine-tuning ({FINE_TUNE_LAYERS} dernières couches débloquées)")
print("="*60)

# Débloquer uniquement les N dernières couches de la base
for layer in base_model.layers[-FINE_TUNE_LAYERS:]:
    layer.trainable = True

# Learning rate plus faible pour ne pas écraser les poids pré-entraînés
model.compile(
    optimizer=Adam(learning_rate=1e-4),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

early_stopping_ft = EarlyStopping(
    patience=3,
    restore_best_weights=True,
    monitor='val_accuracy'
)

history_ft = model.fit(
    train_generator,
    epochs=5,
    validation_data=valid_generator,
    callbacks=[early_stopping_ft, reduce_lr],
    class_weight=class_weight_dict
)

total_time = time.time() - start
print(f"\nTemps total d'entraînement : {total_time:.0f} secondes")

# ════════════════════════════════════════════════════════════
#  SAUVEGARDE DU MODÈLE
# ════════════════════════════════════════════════════════════
save_path = r"C:\Users\pc\Desktop\CNN\model_brain_tumor.keras"
model.save(save_path)
print(f"\nModèle sauvegardé : {save_path}")

# ════════════════════════════════════════════════════════════
#  VISUALISATION — COURBES D'ENTRAÎNEMENT
# ════════════════════════════════════════════════════════════
def plot_history(h1, h2, metric):
    """Combine les deux phases dans un seul graphique."""
    values    = h1.history[metric] + h2.history[metric]
    val_vals  = h1.history[f'val_{metric}'] + h2.history[f'val_{metric}']
    sep       = len(h1.history[metric])    # point de séparation entre phases

    plt.figure(figsize=(10, 4))
    plt.plot(values,   c="purple", label="Train")
    plt.plot(val_vals, c="orange", label="Validation")
    plt.axvline(x=sep - 1, color="gray", linestyle="--", linewidth=1,
                label=f"Fine-tuning (epoch {sep})")
    plt.title(f"{metric.capitalize()} — Phase 1 + Fine-tuning")
    plt.ylabel(metric.capitalize())
    plt.xlabel("Epochs")
    plt.legend()
    plt.tight_layout()
    plt.show()

plot_history(history, history_ft, "accuracy")
plot_history(history, history_ft, "loss")

# ════════════════════════════════════════════════════════════
#  ÉVALUATION SUR LE TEST SET
# ════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("  ÉVALUATION FINALE")
print("="*60)

test_score = model.evaluate(test_generator, verbose=1)
print(f"\nTest Accuracy : {test_score[1]*100:.2f}%")
print(f"Test Loss     : {test_score[0]:.4f}")

# Prédictions
preds  = model.predict(test_generator)
y_pred = np.argmax(preds, axis=1)
classes = list(test_generator.class_indices.keys())

# Matrice de confusion
cm = confusion_matrix(test_generator.classes, y_pred)
print("\nMatrice de confusion :")
print(cm)

fig, ax = plt.subplots(figsize=(7, 6))
im = ax.imshow(cm, cmap=plt.cm.Blues)
plt.colorbar(im, ax=ax)
ax.set_title(f"Matrice de confusion — Accuracy : {test_score[1]*100:.1f}%")
tick_marks = np.arange(len(classes))
ax.set_xticks(tick_marks); ax.set_xticklabels(classes, rotation=45, ha='right')
ax.set_yticks(tick_marks); ax.set_yticklabels(classes)
ax.set_xlabel("Prédit"); ax.set_ylabel("Réel")
cm_norm = cm.astype(float) / (cm.sum(axis=1, keepdims=True) + 1e-8)
for i, j in itertools.product(range(cm.shape[0]), range(cm.shape[1])):
    ax.text(j, i, f"{cm[i,j]}\n({cm_norm[i,j]*100:.0f}%)",
            ha="center", va="center",
            color="white" if cm_norm[i,j] > 0.5 else "black",
            fontsize=9)
plt.tight_layout()
plt.show()

print("\nRapport de classification :")
print(classification_report(test_generator.classes, y_pred, target_names=classes))

# ════════════════════════════════════════════════════════════
#  PRÉDICTION D'UNE IMAGE
# ════════════════════════════════════════════════════════════
from tensorflow.keras.preprocessing import image

def predict_image(img_path, model, class_indices):

    if not os.path.exists(img_path):
        print("Image introuvable :", img_path)
        return

    img       = image.load_img(img_path, target_size=INPUT_SIZE)
    img_array = image.img_to_array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    prediction      = model.predict(img_array, verbose=0)
    predicted_index = np.argmax(prediction)
    classes_list    = list(class_indices.keys())
    predicted_class = classes_list[predicted_index]
    confidence      = np.max(prediction)

    print("\n" + "="*45)
    print(f"  Classe prédite : {predicted_class}")
    print(f"  Confiance      : {confidence*100:.2f}%")
    print("="*45)
    print("\nProbabilités par classe :")
    for i, cls in enumerate(classes_list):
        bar = "█" * int(prediction[0][i] * 30)
        print(f"  {cls:<20} {prediction[0][i]*100:5.1f}%  {bar}")

    # Affichage image + barres de probabilités
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))

    ax1.imshow(img)
    ax1.set_title(f"Prédit : {predicted_class}\nConfiance : {confidence*100:.1f}%",
                  fontsize=12)
    ax1.axis("off")

    colors = ["#2ecc71" if c == predicted_class else "#3498db" for c in classes_list]
    probs  = [prediction[0][i] * 100 for i in range(len(classes_list))]
    bars   = ax2.barh(classes_list, probs, color=colors)
    ax2.set_xlabel("Probabilité (%)")
    ax2.set_title("Distribution des probabilités")
    ax2.set_xlim(0, 100)
    for bar, prob in zip(bars, probs):
        ax2.text(bar.get_width() + 1, bar.get_y() + bar.get_height()/2,
                 f"{prob:.1f}%", va='center', fontsize=9)
    plt.tight_layout()
    plt.show()

    return predicted_class, confidence

# ════════════════════════════════════════════════════════════
#  UTILISATION
# ════════════════════════════════════════════════════════════

# 👇 REMPLACE CE CHEMIN PAR LE PATH DE TON IMAGE
img_path = r"C:\Users\pc\Desktop\CNN\Testing\glioma_tumor\image(1).jpg"
# ──────────────────────────────────────────────────────────

predict_image(img_path, model, train_generator.class_indices)

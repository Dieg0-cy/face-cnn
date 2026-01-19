import os
import json
import numpy as np

from tensorflow.keras.optimizers import Adam
from tensorflow.keras.metrics import Precision, Recall
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from sklearn.metrics import classification_report, confusion_matrix

from data.data_process import extract_dataset,build_dataframe,get_loaders

from models.baseline import build_baseline
from models.custom_cnn import build_custom

early_stopping = EarlyStopping(monitor='val_loss', patience =10, restore_best_weights=True, verbose=1)
reduce_lr = ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3, min_lr=1e-7, verbose=1)

callbacks = [early_stopping, reduce_lr]
# -----------------------------
# Configuration
# -----------------------------
ZIP_FILE = "archive.zip"
EXTRACT_PATH = "./raw_images"
INPUT_SHAPE = (224, 224, 3)
BATCH_SIZE = 32
EPOCHS = 30
LEARNING_RATE = 1e-4


# -----------------------------
# Experiment definitions
# -----------------------------
EXPERIMENTS = [
    {
        "name": "baseline",
        "builder": build_baseline
    },
    {
        "name": "custom_flatten",
        "builder": lambda s, c: build_custom(s, c, use_gap=False)
    },
    {
        "name": "custom_gap",
        "builder": lambda s, c: build_custom(s, c, use_gap=True)
    }
]


# -----------------------------
# Utility: run one experiment
# -----------------------------
def run_experiment(name, model_builder, train_data, val_data, num_classes):
    print(f"\n=== Running experiment: {name} ===")

    exp_dir = os.path.join("experiments", name)
    os.makedirs(exp_dir, exist_ok=True)

    # Build model
    model = model_builder(INPUT_SHAPE, num_classes)

    model.compile(
        optimizer=Adam(learning_rate=LEARNING_RATE),
        loss="categorical_crossentropy",
        metrics=["accuracy", Precision(), Recall()]
    )

    #Training
    history = model.fit(
        train_data,
        validation_data=val_data,
        epochs=EPOCHS,
        callbacks=callbacks,
        verbose=1
    )

    # Save training history
    with open(os.path.join(exp_dir, "history.json"), "w") as f:
        json.dump(history.history, f)
    val_data.reset()
    # Evaluation
    preds = model.predict(val_data, verbose=1)
    y_pred = np.argmax(preds, axis=1)
    y_true = val_data.classes
    class_names = list(val_data.class_indices.keys())

    report = classification_report(
        y_true,
        y_pred,
        target_names=class_names, 
        labels=range(num_classes), 
        zero_division=0
    )

    cm = confusion_matrix(y_true, y_pred)

    with open(os.path.join(exp_dir, "metrics.txt"), "w") as f:
        f.write(report)

    np.save(os.path.join(exp_dir, "confusion_matrix.npy"), cm)

    # Save parameter count
    with open(os.path.join(exp_dir, "params.txt"), "w") as f:
        f.write(str(model.count_params()))

    print(f"Finished experiment: {name}")
    print(f"Parameters: {model.count_params()}")


# -----------------------------
# Main execution
# -----------------------------
def main():
    # Dataset setup
    extract_dataset(ZIP_FILE, EXTRACT_PATH)
    df = build_dataframe(EXTRACT_PATH)

    train_data, val_data = get_loaders(
        df,
        img_size=(224, 224),
        batch_size=BATCH_SIZE
    )

    num_classes = len(train_data.class_indices)

    # Run all experiments
    for exp in EXPERIMENTS:
        run_experiment(
            name=exp["name"],
            model_builder=exp["builder"],
            train_data=train_data,
            val_data=val_data,
            num_classes=num_classes
        )


if __name__ == "__main__":
    main()

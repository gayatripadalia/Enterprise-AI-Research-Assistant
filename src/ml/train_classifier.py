from __future__ import annotations

import argparse
import json
import os
import random
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def seed_everything(seed: int = 42) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)


def train(
    dataset_path: Path,
    model_path: Path,
    labels_path: Path,
    *,
    epochs: int = 30,
) -> dict:
    try:
        import pandas as pd
        import tensorflow as tf
        from sklearn.metrics import classification_report
        from sklearn.model_selection import train_test_split
    except ImportError as exc:
        raise SystemExit(
            "TensorFlow training dependencies are missing. "
            "Run: pip install -r requirements-ml.txt"
        ) from exc

    seed_everything()
    tf.keras.utils.set_random_seed(42)
    frame = pd.read_csv(dataset_path).dropna(subset=["text", "label"])
    labels = sorted(frame["label"].unique().tolist())
    label_to_index = {label: index for index, label in enumerate(labels)}
    encoded = frame["label"].map(label_to_index).to_numpy()
    texts = frame["text"].astype(str).to_numpy()

    development_texts, test_texts, development_labels, test_labels = train_test_split(
        texts,
        encoded,
        test_size=0.20,
        random_state=42,
        stratify=encoded,
    )
    train_texts, validation_texts, train_labels, validation_labels = train_test_split(
        development_texts,
        development_labels,
        test_size=0.20,
        random_state=42,
        stratify=development_labels,
    )

    vectorizer = tf.keras.layers.TextVectorization(
        max_tokens=12_000,
        output_mode="tf_idf",
        name="text_vectorization",
    )
    vectorizer.adapt(train_texts)

    inputs = tf.keras.Input(shape=(), dtype=tf.string, name="document_text")
    x = vectorizer(inputs)
    x = tf.keras.layers.UnitNormalization(axis=1)(x)
    x = tf.keras.layers.Dense(
        128,
        activation="relu",
        kernel_regularizer=tf.keras.regularizers.l2(0.001),
    )(x)
    x = tf.keras.layers.Dropout(0.4)(x)
    outputs = tf.keras.layers.Dense(len(labels), activation="softmax")(x)
    model = tf.keras.Model(inputs=inputs, outputs=outputs)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.002),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=6, restore_best_weights=True
        )
    ]
    model.fit(
        train_texts,
        train_labels,
        validation_data=(validation_texts, validation_labels),
        epochs=epochs,
        batch_size=8,
        callbacks=callbacks,
        verbose=2,
    )
    loss, accuracy = model.evaluate(test_texts, test_labels, verbose=0)
    predictions = np.argmax(model.predict(test_texts, verbose=0), axis=1)
    report = classification_report(
        test_labels,
        predictions,
        labels=list(range(len(labels))),
        target_names=labels,
        zero_division=0,
        output_dict=True,
    )

    model_path.parent.mkdir(parents=True, exist_ok=True)
    model.save(model_path)
    metadata = {
        "labels": labels,
        "test_accuracy": round(float(accuracy), 4),
        "test_loss": round(float(loss), 4),
        "training_examples": int(len(train_texts)),
        "validation_examples": int(len(validation_texts)),
        "test_examples": int(len(test_texts)),
        "classification_report": report,
    }
    labels_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the TensorFlow document classifier")
    parser.add_argument(
        "--dataset",
        type=Path,
        default=PROJECT_ROOT / "data" / "dataset" / "document_categories.csv",
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=PROJECT_ROOT / "models" / "tf_classifier.keras",
    )
    parser.add_argument(
        "--labels",
        type=Path,
        default=PROJECT_ROOT / "models" / "labels.json",
    )
    parser.add_argument("--epochs", type=int, default=30)
    return parser.parse_args()


if __name__ == "__main__":
    arguments = parse_args()
    result = train(
        arguments.dataset,
        arguments.model,
        arguments.labels,
        epochs=arguments.epochs,
    )
    print(json.dumps(result, indent=2))

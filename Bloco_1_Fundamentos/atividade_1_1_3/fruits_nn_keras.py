#!/usr/bin/env python
# -*- coding: utf-8 -*-

#Dependeincias
#pip install tensorflow pandas numpy scikit-learn
#python fruits_nn_keras.py

"""
fruits_nn_keras.py
------------------
Rede neural simples (Keras) para classificar frutas usando o mesmo dataset de exemplo.
"""

import numpy as np
import pandas as pd
from dataclasses import dataclass
from typing import List

from sklearn.preprocessing import MultiLabelBinarizer, LabelEncoder
from tensorflow.keras import layers, models, utils, callbacks

@dataclass
class Fruit:
    name: str
    colors: List[str]
    shape: str
    size: str

FRUITS = [
    Fruit("maçã",    ["vermelha", "verde"], "esférica",  "médio"),
    Fruit("banana",  ["amarela"],            "alongada",  "médio"),
    Fruit("cereja",  ["vermelha"],           "esférica",  "pequeno"),
    Fruit("melancia",["verde", "vermelha"],  "ovóide",    "grande"),
    Fruit("uva",     ["roxa", "verde"],      "esférica",  "pequeno"),
    Fruit("laranja", ["laranja"],            "esférica",  "médio"),
    Fruit("pera",    ["verde", "amarela"],   "alongada",  "médio"),
    Fruit("abacaxi", ["amarelo", "marrom"],  "cilíndrica","grande"),
    Fruit("morango", ["vermelha"],           "cônica",    "pequeno"),
    Fruit("kiwi",    ["marrom", "verde"],    "oval",      "pequeno"),
]

def build_dataframe() -> pd.DataFrame:
    return pd.DataFrame([{"name": f.name, "colors": f.colors, "shape": f.shape, "size": f.size} for f in FRUITS])

def vectorize(df: pd.DataFrame):
    mlb = MultiLabelBinarizer()
    colors_bin = mlb.fit_transform(df["colors"])
    colors_df = pd.DataFrame(colors_bin, columns=[f"color_{c}" for c in mlb.classes_])
    cat_df = pd.get_dummies(df[["shape", "size"]], dtype=int)
    X = pd.concat([colors_df, cat_df], axis=1).astype("float32")
    le = LabelEncoder()
    y_idx = le.fit_transform(df["name"])
    y_cat = utils.to_categorical(y_idx)
    artifacts = {
        "mlb_classes_": mlb.classes_.tolist(),
        "one_hot_columns": cat_df.columns.tolist(),
        "feature_order": X.columns.tolist(),
        "label_encoder_classes_": le.classes_.tolist(),
    }
    return X.values, y_cat, le, artifacts

def build_model(input_dim: int, num_classes: int) -> models.Model:
    model = models.Sequential([
        layers.Input(shape=(input_dim,)),
        layers.Dense(8, activation="relu"),
        layers.Dense(num_classes, activation="softmax"),
    ])
    model.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"])
    return model

def main():
    df = build_dataframe()
    X, y_cat, le, artifacts = vectorize(df)
    model = build_model(input_dim=X.shape[1], num_classes=y_cat.shape[1])
    es = callbacks.EarlyStopping(patience=20, restore_best_weights=True, monitor="loss")
    model.fit(X, y_cat, epochs=200, batch_size=4, verbose=0, callbacks=[es])
    loss, acc = model.evaluate(X, y_cat, verbose=0)
    print(f"Acurácia (training set): {acc:.3f}")
    def vectorize_sample(sample_colors, sample_shape, sample_size, artifacts):
        mlb_classes_ = artifacts["mlb_classes_"]
        colors_vec = np.zeros(len(mlb_classes_), dtype=np.float32)
        for c in sample_colors:
            if c in mlb_classes_:
                colors_vec[mlb_classes_.index(c)] = 1.0
        one_hot_columns = artifacts["one_hot_columns"]
        cat_part_df = pd.get_dummies(pd.DataFrame([{"shape": sample_shape, "size": sample_size}]), dtype=int)
        for col in one_hot_columns:
            if col not in cat_part_df.columns:
                cat_part_df[col] = 0
        cat_part_df = cat_part_df[one_hot_columns].astype("float32")
        full = np.concatenate([colors_vec, cat_part_df.values.ravel()], axis=0)
        return full.reshape(1, -1)
    sample = vectorize_sample(["laranja"], "esférica", "médio", artifacts)
    proba = model.predict(sample, verbose=0)[0]
    pred_idx = int(np.argmax(proba))
    pred_label = le.inverse_transform([pred_idx])[0]
    print("Exemplo de predição (['laranja'], 'esférica', 'médio') ->", pred_label)
    print("Distribuição de probas:", {lbl: float(p) for lbl, p in zip(le.classes_, proba)})
    model.save("fruit_nn.keras")
    with open("nn_preprocess_artifacts.json", "w", encoding="utf-8") as f:
        import json
        json.dump(artifacts, f, ensure_ascii=False, indent=2)
    print("Arquivos salvos: fruit_nn.keras, nn_preprocess_artifacts.json")

if __name__ == "__main__":
    main()

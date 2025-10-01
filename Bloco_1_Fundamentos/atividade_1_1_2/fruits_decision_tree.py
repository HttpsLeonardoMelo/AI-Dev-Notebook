#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
fruits_decision_tree.py
---------------------------------
Script completo para classificar frutas com Árvore de Decisão (scikit-learn).
- Dataset embutido com schema: Fruit(name, colors[multi], shape, size)
- Pré-processamento: MultiLabelBinarizer (colors) + one-hot (shape/size)
- Treino, avaliação opcional com holdout, visualizações (matriz de confusão e árvore)
- Salvamento/carregamento de modelo e artefatos
- Predição via linha de comando

Uso (exemplos):
  # 1) Treinar no conjunto inteiro e salvar artefatos
  python fruits_decision_tree.py --train

  # 2) Treinar + avaliar com holdout (ex.: 30% teste) e salvar gráficos
  python fruits_decision_tree.py --train --holdout 0.3 --export-tree-png tree.png --export-cm-png cm.png

  # 3) Fazer predição (requer ter rodado --train antes)
  python fruits_decision_tree.py --predict --colors amarela --shape alongada --size médio

Dependências: scikit-learn, pandas, numpy, joblib, matplotlib
"""
from dataclasses import dataclass
from typing import List, Dict, Any, Tuple
import argparse
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import MultiLabelBinarizer
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import accuracy_score, ConfusionMatrixDisplay, classification_report

MODEL_PATH = "fruit_tree.joblib"
ARTIFACTS_PATH = "preprocess_artifacts.json"

# -------------------------------
# 1) Dataset embutido
# -------------------------------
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
    Fruit("abacaxi", ["amarela", "marrom"],  "cilíndrica","grande"),
    Fruit("morango", ["vermelha"],           "cônica",    "pequeno"),
    Fruit("kiwi",    ["marrom", "verde"],    "esférica",   "pequeno"),
]

def build_dataframe() -> pd.DataFrame:
    return pd.DataFrame([{"name": f.name, "colors": f.colors, "shape": f.shape, "size": f.size} for f in FRUITS])

# -------------------------------
# 2) Pré-processamento
# -------------------------------
def fit_preprocess(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series, Dict[str, Any]]:
    mlb = MultiLabelBinarizer()
    colors_bin = mlb.fit_transform(df["colors"])
    colors_df = pd.DataFrame(colors_bin, columns=[f"color_{c}" for c in mlb.classes_])

    cat_df = pd.get_dummies(df[["shape", "size"]], dtype=int)

    X = pd.concat([colors_df, cat_df], axis=1)
    y = df["name"]

    artifacts = {
        "mlb_classes_": mlb.classes_.tolist(),
        "one_hot_columns": cat_df.columns.tolist(),
        "feature_order": X.columns.tolist(),
    }
    return X, y, artifacts

def vectorize_sample(sample_colors: List[str], sample_shape: str, sample_size: str, artifacts: Dict[str, Any]) -> pd.DataFrame:
    mlb_classes_ = artifacts["mlb_classes_"]
    one_hot_columns = artifacts["one_hot_columns"]
    feature_order = artifacts["feature_order"]

    colors_vec = np.zeros(len(mlb_classes_), dtype=int)
    for c in sample_colors:
        if c in mlb_classes_:
            idx = mlb_classes_.index(c)
            colors_vec[idx] = 1
    colors_part = pd.DataFrame([colors_vec], columns=[f"color_{c}" for c in mlb_classes_])

    cat_part = pd.get_dummies(pd.DataFrame([{"shape": sample_shape, "size": sample_size}]), dtype=int)
    for col in one_hot_columns:
        if col not in cat_part.columns:
            cat_part[col] = 0
    cat_part = cat_part[one_hot_columns]

    X_sample = pd.concat([colors_part, cat_part], axis=1)
    X_sample = X_sample[feature_order]
    return X_sample

# -------------------------------
# 3) Treino
# -------------------------------
def train_model(X: pd.DataFrame, y: pd.Series, max_depth: int = 4) -> DecisionTreeClassifier:
    clf = DecisionTreeClassifier(max_depth=max_depth, random_state=42)
    clf.fit(X, y)
    return clf

# -------------------------------
# 4) Avaliação (opcional com holdout)
# -------------------------------
def evaluate_holdout(X: pd.DataFrame, y: pd.Series, test_size: float, max_depth: int, export_cm_png: str = None) -> DecisionTreeClassifier:
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=42)
    clf = DecisionTreeClassifier(max_depth=max_depth, random_state=42)
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print("Acurácia (teste):", round(acc, 3))
    print("\nRelatório de classificação:")
    print(classification_report(y_test, y_pred, zero_division=0))

    # Matriz de confusão (gráfico)
    disp = ConfusionMatrixDisplay.from_predictions(y_test, y_pred, xticks_rotation=45)
    plt.title("Matriz de confusão - Decision Tree (frutas)")
    plt.tight_layout()
    if export_cm_png:
        plt.savefig(export_cm_png, dpi=150, bbox_inches="tight")
        print(f"Figura salva: {export_cm_png}")
    plt.show()
    return clf

# -------------------------------
# 5) Visualização da árvore
# -------------------------------
def plot_and_optionally_save_tree(clf: DecisionTreeClassifier, feature_names: List[str], class_names: List[str], export_tree_png: str = None):
    plt.figure(figsize=(12, 6))
    plot_tree(clf, feature_names=feature_names, class_names=clf.classes_, filled=True)
    plt.title("Árvore de decisão treinada")
    plt.tight_layout()
    if export_tree_png:
        plt.savefig(export_tree_png, dpi=150, bbox_inches="tight")
        print(f"Figura salva: {export_tree_png}")
    plt.show()

# -------------------------------
# 6) Persistência
# -------------------------------
def save_artifacts(clf: DecisionTreeClassifier, artifacts: Dict[str, Any], model_path: str = MODEL_PATH, artifacts_path: str = ARTIFACTS_PATH):
    joblib.dump(clf, model_path)
    with open(artifacts_path, "w", encoding="utf-8") as f:
        json.dump(artifacts, f, ensure_ascii=False, indent=2)
    print("Modelo salvo em:", model_path)
    print("Artefatos salvos em:", artifacts_path)

def load_model_and_artifacts(model_path: str = MODEL_PATH, artifacts_path: str = ARTIFACTS_PATH):
    clf = joblib.load(model_path)
    with open(artifacts_path, "r", encoding="utf-8") as f:
        artifacts = json.load(f)
    return clf, artifacts

# -------------------------------
# 7) Predição
# -------------------------------
def predict(colors: List[str], shape: str, size: str) -> Tuple[str, Dict[str, float]]:
    clf, artifacts = load_model_and_artifacts()
    X_sample = vectorize_sample(colors, shape, size, artifacts)
    pred = clf.predict(X_sample)[0]
    proba_dict = {}
    if hasattr(clf, "predict_proba"):
        proba = clf.predict_proba(X_sample)[0]
        for cls, p in zip(clf.classes_, proba):
            proba_dict[cls] = float(p)
    return pred, proba_dict

# -------------------------------
# 8) CLI
# -------------------------------
def parse_args():
    p = argparse.ArgumentParser(description="Treinar/predizer frutas com Árvore de Decisão (scikit-learn).")
    p.add_argument("--train", action="store_true", help="Treina e salva o modelo. Valores de --colors/--shape/--size que não existirem no treino serão ignorados (one-hot/binarizado vira 0).")
    p.add_argument("--max_depth", type=int, default=4, help="Profundidade máxima da árvore (padrão: 4).")
    p.add_argument("--holdout", type=float, default=0.0, help="Se > 0, realiza avaliação com split de teste (ex.: 0.3).")
    p.add_argument("--export-tree-png", type=str, default=None, help="Arquivo PNG para salvar a árvore plotada.")
    p.add_argument("--export-cm-png", type=str, default=None, help="Arquivo PNG para salvar a matriz de confusão (se holdout > 0).")
    p.add_argument("--predict", action="store_true", help="Realiza uma predição (requer modelo salvo).")
    p.add_argument("--colors", type=str, default="", help="Cores separadas por vírgula. Ex.: 'amarela,verde'")
    p.add_argument("--shape", type=str, default="", help="Formato. Ex.: 'alongada'")
    p.add_argument("--size", type=str, default="", help="Tamanho. Ex.: 'médio'")
    return p.parse_args()

def main():
    args = parse_args()

    if args.train:
        df = build_dataframe()
        X, y, artifacts = fit_preprocess(df)

        if args.holdout and args.holdout > 0.0:
            print(f"Treinando com holdout de teste = {args.holdout:.2f}")
            clf = evaluate_holdout(X, y, test_size=args.holdout, max_depth=args.max_depth, export_cm_png=args.export_cm_png)
            # Após avaliar com holdout, treina no conjunto inteiro para salvar um modelo final simples
            clf_full = train_model(X, y, max_depth=args.max_depth)
            save_artifacts(clf_full, artifacts)
            plot_and_optionally_save_tree(clf_full, X.columns.tolist(), y.unique().tolist(), export_tree_png=args.export_tree_png)
        else:
            print("Treinando no conjunto inteiro (didático, dataset pequeno).")
            clf = train_model(X, y, max_depth=args.max_depth)
            save_artifacts(clf, artifacts)
            plot_and_optionally_save_tree(clf, X.columns.tolist(), y.unique().tolist(), export_tree_png=args.export_tree_png)

    if args.predict:
        if not (args.colors and args.shape and args.size):
            raise SystemExit("Para prever, informe --colors, --shape e --size")
        colors = [c.strip() for c in args.colors.split(",") if c.strip()]
        label, proba = predict(colors, args.shape.strip(), args.size.strip())
        print("Predição:", label)
        if proba:
            print("Probabilidades:", json.dumps(proba, ensure_ascii=False, indent=2))

if __name__ == "__main__":
    main()

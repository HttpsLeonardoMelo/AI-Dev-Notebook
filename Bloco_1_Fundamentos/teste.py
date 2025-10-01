from dataclasses import dataclass
from typing import List

# /D:/Projects/AI-Dev-Notebook/Bloco_1_Fundamentos/teste.py


@dataclass
class Fruit:
    name: str
    colors: List[str]  # cores possíveis
    shape: str         # formato (ex: esférica, alongada, oval)
    size: str          # tamanho categórico: pequeno, médio, grande


# Lista simples de frutas com cor / formato / tamanho
FRUITS = [
    Fruit("maçã", ["vermelha", "verde"], "esférica", "médio"),
    Fruit("banana", ["amarela"], "alongada", "médio"),
    Fruit("cereja", ["vermelha"], "esférica", "pequeno"),
    Fruit("melancia", ["verde", "vermelha"], "ovóide", "grande"),
    Fruit("uva", ["roxa", "verde"], "esférica", "pequeno"),
    Fruit("laranja", ["laranja"], "esférica", "médio"),
    Fruit("pera", ["verde", "amarela"], "alongada", "médio"),
    Fruit("abacaxi", ["amarelo", "marrom"], "cilíndrica", "grande"),
    Fruit("morango", ["vermelha"], "cônica", "pequeno"),
    Fruit("kiwi", ["marrom", "verde"], "oval", "pequeno"),
]


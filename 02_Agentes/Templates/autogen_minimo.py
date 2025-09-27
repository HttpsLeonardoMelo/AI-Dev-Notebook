"""Exemplo mínimo AutoGen (ilustrativo).
Instalar com: pip install pyautogen
Docs: https://microsoft.github.io/autogen/
"""
import os
from dotenv import load_dotenv
load_dotenv()

# Placeholder de 'agentes' conversando
def dev_agent(msg: str) -> str:
    return f"[Dev] Eu criaria um pipeline RAG para: {msg}"

def reviewer_agent(msg: str) -> str:
    return f"[Reviewer] Valide logs e custo. {msg}"

def dialogue(topic: str):
    a = dev_agent(topic)
    b = reviewer_agent(a)
    print(a)
    print(b)

if __name__ == "__main__":
    dialogue("chat interno da empresa")

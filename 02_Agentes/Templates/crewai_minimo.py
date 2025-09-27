"""Exemplo mínimo CrewAI (ilustrativo).
Instalar com: pip install crewai
Documentação: https://docs.crewai.com/
"""
import os
from dotenv import load_dotenv
load_dotenv()

# Exemplo simples sem chamadas reais (estrutura)
def planner(task: str) -> list[str]:
    # Quebra a tarefa em passos (mock)
    return [f"Pesquisar sobre: {task}", "Sintetizar resposta"]

def run(task: str):
    steps = planner(task)
    print("Plano:")
    for i, s in enumerate(steps, 1):
        print(f"{i}. {s}")
    print("\n(Integrar com LLM e ferramentas reais aqui)")

if __name__ == "__main__":
    run("Como aplicar RAG em um FAQ interno?")

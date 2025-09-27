# 📘 AI Dev Notebook

Este repositório é seu **hub de estudos e experimentos em IA**.

## Como usar
1. Abra no **VS Code** (recomendado) ou Obsidian/Notion para ler os `.md`.
2. Use **Jupyter** no VS Code para executar os `.ipynb`.
3. Siga a ordem sugerida no **Sumário** abaixo.

## Sumário
1. `00_Introducao/Fundamentos_de_IA.md`
2. `01_Modelos/LLMs.md`, `Embeddings.md`, `Fine_Tuning.md`
3. `02_Agentes/O_que_sao_agentes.md`, `Usando_Agentes.md`, `Frameworks_Agentes.md`
4. `03_RAG/Conceito.md`, `Exemplo_RAG.ipynb`
5. `04_Infraestrutura/IA_Local.md`, `Cloud_vs_Local.md`, `Vetorizacao.ipynb`
6. `05_Projetos/` (projetos práticos)

> Padrão de cada página: **Objetivo → Teoria → Exemplo → Insights → Links**

## 🚀 Rápido Começo
1) **Clonar/Extrair** este repositório.
2) **Criar ambiente**: `conda env create -f environment.yml` **ou** `make setup`
3) **Registrar kernel**: `make kernel`
4) **Rodar**: `make run` e abra os notebooks em `03_RAG/` e `04_Infraestrutura/`.

> Configure sua chave no `.env` a partir de `.env.example`.

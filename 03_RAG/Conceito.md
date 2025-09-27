# 📚 RAG – Retrieval-Augmented Generation

## 📌 Objetivo
Habilitar respostas ancoradas em fontes próprias (PDFs, DBs, sites).

## 📖 Pipeline mínimo
1) Ingestão: ler e quebrar docs.
2) Embedding + index.
3) Consulta semântica.
4) *Prompt* com contexto relevante.
5) Pós-processamento (citations, verificação).

## ⚠️ Boas práticas
- Janela de contexto curta → *chunk* menor.
- Avalie com perguntas reais do negócio.
- Logue *queries* e *latência* por etapa.

# 🧩 Embeddings

## 📌 Objetivo
Aprender a representar textos como vetores para busca semântica, clusterização e RAG.

## 📖 Teoria resumida
- Um *embedding* é um vetor d-dim que captura semântica.
- Similaridade: cosseno, L2.
- Usos: recomendação, deduplicação, *semantic caching*, RAG.

## ⚙️ Exemplo prático (conceitual)
```python
texts = ["gato", "cachorro", "carro"]
# ex: usar 'text-embedding-3-large' (OpenAI) ou modelos locais (bge-m3)
# vetor = embed(text)
# sim = cosine(vec1, vec2)
```

## 💡 Insights pessoais
- Quais documentos do meu negócio mais se beneficiam de busca semântica?

## 🔗 Links úteis
- Papers sobre embeddings (e.g., SBERT)

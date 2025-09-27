# 🧠 Large Language Models (LLMs)

## 📌 Objetivo
Compreender LLMs e usá-los em código.

## 📖 Teoria resumida
- Treinados em grandes corpora de texto, aprendem padrões linguísticos.
- Inference = completar texto condicionado ao *prompt*.
- Parâmetros vs tokens (context window), temperatura, top-p.

## ⚙️ Exemplo prático (Python, via OpenAI)
```python
from openai import OpenAI
client = OpenAI()
resp = client.chat.completions.create(
    model="gpt-4o-mini",
    messages=[{"role":"user","content":"Explique LLMs em 1 frase"}]
)
print(resp.choices[0].message.content)
```

## 💡 Insights pessoais
- Onde um LLM faz sentido no meu projeto?

## 🔗 Links úteis
- https://platform.openai.com/docs
- https://karpathy.ai/llm-glossary/

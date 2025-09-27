# 🛠️ Usando Agentes

## 📌 Objetivo
Criar um agente simples que chama uma ferramenta.

## ⚙️ Pseudo-código
```python
while True:
    obs = get_input()
    plan = planner(obs)
    action = tool_use(plan)
    obs2 = observe(action)
```

## 💡 Dicas
- Comece com 1–2 ferramentas (e.g., busca + calendário).
- *Guardrails*: limites, checagens, logs.

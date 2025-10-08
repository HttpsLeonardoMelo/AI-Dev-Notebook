from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt

docs = [
 "O gato dorme no sofá.",
 "O cachorro corre no parque.",
 "Um avião está voando.",
 "O felino repousa na poltrona.",
 "O cão está brincando no jardim.",
 "A aeronave decolou da pista.",
 "Programar em C# é divertido.",
 "Desenvolver APIs REST em .NET é produtivo.",
 "Construir front-ends em React é interessante.",
 "O piloto manobrou o avião com segurança."
]

vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(docs)

def top_k_tfidf(query, k=3):
    qv = vectorizer.transform([query])
    sims = cosine_similarity(qv, X).ravel()
    idx = sims.argsort()[::-1][:k]
    return [(i, docs[i], float(sims[i])) for i in idx]

model = SentenceTransformer("all-MiniLM-L6-v2")  # leve e ótimo p/ semântica
E = model.encode(docs)  # shape: (10, 384)

def top_k_embed(query, k=3):
    qv = model.encode([query])
    sims = cosine_similarity(qv, E).ravel()
    idx = sims.argsort()[::-1][:k]
    return [(i, docs[i], float(sims[i])) for i in idx]

# Comparativo
for q in ["gato deitado", "cachorro parque", "avião no aeroporto", "backend em C# no .NET"]:
    print("\nConsulta:", q)
    print("TF-IDF:", top_k_tfidf(q))
    print("EMB  :", top_k_embed(q))

# Visualização 2D (PCA)
pca = PCA(n_components=2)
points = pca.fit_transform(E)
plt.figure()
for i, (x,y) in enumerate(points):
    plt.scatter(x, y)
    plt.text(x+0.01, y+0.01, str(i+1))
plt.title("Embeddings (PCA) - 10 frases")
plt.xlabel("PC1"); plt.ylabel("PC2")
plt.show()

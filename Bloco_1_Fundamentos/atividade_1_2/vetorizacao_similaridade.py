from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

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

print(top_k_tfidf("gato deitado"))

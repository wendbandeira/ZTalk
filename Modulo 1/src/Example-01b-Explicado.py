# ============================================================
# MÓDULO 1b — Como uma frase vira número e é recuperada
# ============================================================

from sentence_transformers import SentenceTransformer
import numpy as np

model = SentenceTransformer("all-MiniLM-L6-v2")

# -----------------------------------------------------------
# PARTE 1: Visualizando o vetor de uma frase
# -----------------------------------------------------------
# Quando você escreve uma frase, o modelo a transforma em 384 números.
# Esses números capturam o "significado" da frase.

frase = "Qual o prazo de entrega?"
vetor = model.encode(frase)

print("=" * 55)
print("PARTE 1 — A frase vira um vetor de números")
print("=" * 55)
print(f"\nFrase:          '{frase}'")
print(f"Tamanho:        {vetor.shape[0]} dimensões")
print(f"Primeiros 8 números: {vetor[:8].round(4)}")
print(f"(os outros {vetor.shape[0] - 8} números seguem o mesmo padrão...)\n")


# -----------------------------------------------------------
# PARTE 2: Frases parecidas geram vetores parecidos
# -----------------------------------------------------------
# É aqui que a mágica acontece: o modelo foi treinado de forma
# que frases com significado semelhante ficam "próximas" no
# espaço vetorial — mesmo usando palavras diferentes.

frases = [
    "Qual o prazo de entrega?",           # a pergunta original
    "Em quanto tempo o produto chega?",   # mesma ideia, palavras diferentes
    "Qual o preço do produto?",           # assunto diferente (preço, não prazo)
    "Python é uma linguagem de programação",  # assunto totalmente diferente
]

vetores = model.encode(frases)

def similaridade_coseno(v1, v2):
    return np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2))

referencia = vetores[0]

print("=" * 55)
print("PARTE 2 — Frases parecidas ficam 'próximas'")
print("=" * 55)
print(f"\nReferência: '{frases[0]}'\n")
print("Similaridade com cada frase (1.0 = idêntica, 0.0 = sem relação):\n")

for i, frase in enumerate(frases):
    sim = similaridade_coseno(referencia, vetores[i])
    barra = "█" * int(sim * 20)
    print(f"  {sim:.3f} {barra}")
    print(f"         '{frase}'\n")


# -----------------------------------------------------------
# PARTE 3: A "recuperação" — como o RAG busca o documento certo
# -----------------------------------------------------------
# Dado uma pergunta, calculamos a similaridade com cada documento.
# O documento com maior score é o mais relevante.

documentos = [
    "O produto X custa R$299 e tem garantia de 2 anos.",
    "O prazo de entrega para a região Sul é de 5 dias úteis.",
    "Para cancelamentos, ligar para 0800-999-0001 até 30 dias após a compra.",
    "A empresa foi fundada em 2010 e tem sede em São Paulo.",
]

pergunta = "Em quanto tempo meu pedido chega no Sul?"

vetor_pergunta = model.encode(pergunta)
vetores_docs   = model.encode(documentos)

scores = [similaridade_coseno(vetor_pergunta, v) for v in vetores_docs]

print("=" * 55)
print("PARTE 3 — Recuperação: encontrando o documento certo")
print("=" * 55)
print(f"\nPergunta: '{pergunta}'\n")
print("Scores de cada documento:\n")

for i, (doc, score) in enumerate(zip(documentos, scores)):
    marcador = "  <<< MAIS RELEVANTE" if score == max(scores) else ""
    print(f"  [{score:.3f}] {doc}{marcador}")

melhor_idx = int(np.argmax(scores))
print(f"\n→ Documento recuperado:")
print(f"  \"{documentos[melhor_idx]}\"")
print("\n→ Esse trecho seria enviado junto com a pergunta para o LLM responder.")

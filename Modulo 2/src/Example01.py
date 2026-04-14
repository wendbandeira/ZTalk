# ============================================================
# MÓDULO 2 — Embeddings: transformando texto em vetores
# ============================================================

from sentence_transformers import SentenceTransformer
import numpy as np

# -----------------------------------------------------------
# Passo 1: Carregar o modelo de embeddings
# -----------------------------------------------------------
# O all-MiniLM-L6-v2 é um modelo leve e eficiente.
# "MiniLM" = versão comprimida de um modelo maior
# "L6"     = 6 camadas de transformers internamente
# "v2"     = segunda versão, mais precisa
#
# Na primeira execução, ele faz o download (~90 MB).
# Nas próximas execuções, usa o cache local.

model = SentenceTransformer("all-MiniLM-L6-v2")

# -----------------------------------------------------------
# Passo 2: Gerar embeddings de frases simples
# -----------------------------------------------------------
# .encode() recebe uma lista de strings e devolve
# um array NumPy com shape (n_frases, 384).
# Cada linha é o vetor de uma frase.

frases = [
    "prazo de entrega para o Sul",      # frase de referência
    "tempo de envio para região Sul",   # similar em significado
    "quanto custa o frete?",            # relacionada, mas diferente
    "redes neurais e machine learning", # sem relação com entrega
    "o céu está nublado hoje",          # completamente diferente
]

embeddings = model.encode(frases)

# Vamos inspecionar o que foi gerado
print(f"Shape dos embeddings: {embeddings.shape}")
# → (5, 384): 5 frases, cada uma com 384 dimensões

print(f"\nPrimeiros 5 valores do vetor da frase 1:")
print(embeddings[0][:5])
# → números como [-0.032, 0.118, -0.071, 0.203, -0.015]
# São apenas coordenadas no espaço de significados.
# O valor isolado não tem interpretação — o que importa
# é a DISTÂNCIA entre vetores diferentes.

# -----------------------------------------------------------
# Passo 3: Calcular similaridade de cosseno
# -----------------------------------------------------------
# Por que cosseno e não distância euclidiana?
#
# Analogia: imagine duas bússolas apontando para direções.
# A distância euclidiana mede o comprimento da linha entre
# as pontas das agulhas — depende do tamanho das agulhas.
# O cosseno mede o ÂNGULO entre as agulhas — independe do
# tamanho. Para significado, o que importa é a direção,
# não o comprimento do vetor.
#
# cos(θ) = 1.0  → mesma direção = mesmo significado
# cos(θ) = 0.0  → perpendicular  = sem relação
# cos(θ) = -1.0 → oposto         = significados opostos

def similaridade_coseno(v1, v2):
    """
    Calcula o cosseno do ângulo entre dois vetores.

    v1, v2: arrays NumPy 1D (os vetores de embedding)
    retorna: float entre -1 e 1
    """
    # np.dot = produto escalar (soma dos produtos par a par)
    # np.linalg.norm = comprimento (módulo) do vetor
    return np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2))

# -----------------------------------------------------------
# Passo 4: Comparar a frase de referência com todas as outras
# -----------------------------------------------------------
# Vamos usar a frase 0 como "pergunta do usuário"
# e calcular quanto cada outra frase se aproxima dela.

referencia = embeddings[0]  # "prazo de entrega para o Sul"

print("\nComparando com: 'prazo de entrega para o Sul'")
print("-" * 50)

for i in range(1, len(frases)):
    sim = similaridade_coseno(referencia, embeddings[i])
    barra = "█" * int(sim * 30)  # barra visual proporcional
    print(f"  {sim:.3f} {barra}")
    print(f"         → '{frases[i]}'")

# -----------------------------------------------------------
# Passo 5: Usando a função pronta do sentence-transformers
# -----------------------------------------------------------
# Na prática, não precisamos implementar a similaridade à mão.
# A biblioteca já oferece uma função otimizada que calcula
# a similaridade entre TODOS os pares de uma vez (matriz).

from sentence_transformers.util import cos_sim

# Calcula matriz de similaridade completa
# Shape: (5, 5) — similaridade de cada frase com cada outra
matriz = cos_sim(embeddings, embeddings).numpy()

print("\nMatriz de similaridade entre todas as frases:")
print("(1.0 = idênticas, 0.0 = sem relação)\n")

# Cabeçalho abreviado para visualização
labels = ["entrega Sul", "envio Sul", "frete?", "IA/ML", "nublado"]
print(f"{'':>12}", end="")
for l in labels:
    print(f"{l:>12}", end="")
print()

for i, l1 in enumerate(labels):
    print(f"{l1:>12}", end="")
    for j in range(len(labels)):
        val = f"{matriz[i][j]:.2f}"
        print(f"{val:>12}", end="")
    print()

# -----------------------------------------------------------
# Passo 6: Encontrar o mais similar (base do retrieval)
# -----------------------------------------------------------
# Este é o coração do RAG: dada uma pergunta,
# qual documento tem o embedding mais próximo?

pergunta = "Qual o tempo de envio para o Sul do Brasil?"
vetor_pergunta = model.encode([pergunta])

print(f"\nPergunta: '{pergunta}'")
print("\nRanking por similaridade:")

similaridades = cos_sim(vetor_pergunta, embeddings)[0].numpy()
ranking = np.argsort(similaridades)[::-1]  # ordem decrescente

for pos, idx in enumerate(ranking):
    print(f"  #{pos+1}  {similaridades[idx]:.3f}  → '{frases[idx]}'")

print("\n→ O documento #1 seria recuperado pelo RAG para responder a pergunta.")
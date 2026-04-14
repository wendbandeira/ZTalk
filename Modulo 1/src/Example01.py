# ============================================================
# MÓDULO 1 — Demonstração do problema: LLM sem contexto externo
# ============================================================

# Usaremos a sentence-transformers para simular o LLM localmente
# sem precisar de chave de API neste primeiro exemplo.
# O foco aqui é entender o PROBLEMA, não a solução ainda.

from sentence_transformers import SentenceTransformer
import numpy as np

# -----------------------------------------------------------
# Passo 1: Carregar o modelo de embeddings
# -----------------------------------------------------------
# Analogia: estamos "contratando o consultor".
# O modelo all-MiniLM-L6-v2 foi treinado em bilhões de textos
# e sabe representar frases como vetores numéricos.

print("Carregando modelo...")
model = SentenceTransformer("all-MiniLM-L6-v2")
print("Modelo carregado!\n")

# -----------------------------------------------------------
# Passo 2: Simular o "conhecimento interno" do modelo
# -----------------------------------------------------------
# O modelo tem conhecimento geral sobre o mundo, mas não sabe
# nada sobre a SUA empresa ou os SEUS documentos específicos.

conhecimento_geral = [
    "A fotossíntese é o processo pelo qual plantas produzem energia.",
    "A Segunda Guerra Mundial terminou em 1945.",
    "O teorema de Pitágoras relaciona os lados de um triângulo retângulo.",
]

# -----------------------------------------------------------
# Passo 3: Simular documentos INTERNOS da empresa
# -----------------------------------------------------------
# Esses documentos existem na sua empresa, mas o LLM nunca viu.
# É como um manual interno que o consultor jamais leu.

documentos_internos = [
    "O produto X custa R$299 e tem garantia de 2 anos.",
    "O prazo de entrega para a região Sul é de 5 dias úteis.",
    "Para cancelamentos, ligar para 0800-999-0001 até 30 dias após a compra.",
]

# -----------------------------------------------------------
# Passo 4: Transformar ambos em vetores (embeddings)
# -----------------------------------------------------------
# Aqui transformamos o texto em números.
# Cada frase vira um vetor de 384 dimensões — como um "endereço"
# no espaço de significados.

print("Gerando embeddings do conhecimento geral...")
vetores_gerais = model.encode(conhecimento_geral)

print("Gerando embeddings dos documentos internos...")
vetores_internos = model.encode(documentos_internos)

print(f"\nFormato de cada vetor: {vetores_gerais[0].shape}")
print(f"→ Cada frase é representada por {vetores_gerais[0].shape[0]} números\n")

# -----------------------------------------------------------
# Passo 5: Demonstrar o PROBLEMA — pergunta sem contexto
# -----------------------------------------------------------
# O LLM só consegue responder bem se a resposta estiver
# dentro do que ele aprendeu. Documentos internos? Ele não sabe.

pergunta = "Qual o prazo de entrega para o Sul?"
vetor_pergunta = model.encode([pergunta])

# Calculamos a similaridade com o conhecimento GERAL
from numpy.linalg import norm

def similaridade_coseno(v1, v2):
    # Mede o "ângulo" entre dois vetores:
    # 1.0 = idênticos em significado
    # 0.0 = sem relação
    return np.dot(v1, v2) / (norm(v1) * norm(v2))

print(f"Pergunta: '{pergunta}'\n")

scores_gerais   = [(similaridade_coseno(vetor_pergunta[0], vetores_gerais[i]),   t) for i, t in enumerate(conhecimento_geral)]
scores_internos = [(similaridade_coseno(vetor_pergunta[0], vetores_internos[i]), t) for i, t in enumerate(documentos_internos)]

melhor_geral   = max(scores_gerais,   key=lambda x: x[0])
melhor_interno = max(scores_internos, key=lambda x: x[0])

print("Buscando no conhecimento GERAL do modelo:")
for sim, texto in sorted(scores_gerais, reverse=True):
    print(f"  [{sim:.3f}] {texto}")

print("\nBuscando nos documentos INTERNOS da empresa:")
for sim, texto in sorted(scores_internos, reverse=True):
    print(f"  [{sim:.3f}] {texto}")

print(f"\n→ Melhor match no conhecimento geral:  [{melhor_geral[0]:.3f}] \"{melhor_geral[1]}\"")
print(f"→ Melhor match nos docs internos:      [{melhor_interno[0]:.3f}] \"{melhor_interno[1]}\"")
print(f"\n→ Gap: +{melhor_interno[0] - melhor_geral[0]:.3f} a favor dos docs internos.")
print("  O LLM sozinho nunca encontraria essa resposta. É aí que o RAG entra.")
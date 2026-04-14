# ============================================================
# MÓDULO 4 — Chunking de documentos
# ============================================================

from sentence_transformers import SentenceTransformer
import numpy as np
import re

model = SentenceTransformer("all-MiniLM-L6-v2")

# Documento de exemplo — simula um manual interno de empresa
DOCUMENTO = """
Nossa política de frete cobre todas as regiões do Brasil.
Os valores são calculados com base no peso e no destino do pacote.
Frete grátis para compras acima de R$200 na região Sudeste.

Tabela de preços por região:
Região Norte: R$45,00. Prazo de 8 dias úteis.
Região Nordeste: R$38,00. Prazo de 6 dias úteis.
Região Centro-Oeste: R$30,00. Prazo de 4 dias úteis.
Região Sul: R$25,00. Prazo de 5 dias úteis.
Região Sudeste: R$20,00. Prazo de 2 dias úteis.

Política de cancelamento e devolução:
O cliente pode cancelar o pedido em até 30 dias após a compra.
Devoluções devem ser solicitadas pelo telefone 0800-999-0001.
O reembolso é processado em até 10 dias úteis após a devolução.

Atendimento ao cliente:
Nosso suporte funciona de segunda a sexta, das 8h às 18h.
Também atendemos via chat no site, disponível 24 horas.
Para emergências fora do horário, use o e-mail urgente@empresa.com.
""".strip()


# ============================================================
# ESTRATÉGIA 1 — Chunking por tamanho fixo com overlap
# ============================================================
# Analogia: cortar uma fita de papel em pedaços de 20cm,
# mas cada pedaço começa 5cm antes do fim do anterior.
# O "overlap" (sobreposição) garante que contexto não se perca
# na costura entre dois chunks.

def chunk_por_tamanho(texto, tamanho=200, overlap=50):
    """
    Divide o texto em pedaços de N caracteres com sobreposição.

    texto:   string completa do documento
    tamanho: tamanho máximo de cada chunk em caracteres
    overlap: quantos caracteres do chunk anterior repetir
             no início do próximo (evita perda de contexto)

    Retorna: lista de strings (os chunks)
    """
    chunks = []
    inicio = 0

    while inicio < len(texto):
        fim = inicio + tamanho

        # Se não chegamos ao fim do texto, ajustar o corte
        # para não quebrar no meio de uma palavra
        if fim < len(texto):
            # Procura o último espaço antes do limite
            ultimo_espaco = texto.rfind(" ", inicio, fim)
            if ultimo_espaco != -1:
                fim = ultimo_espaco  # corta na palavra inteira

        chunk = texto[inicio:fim].strip()
        if chunk:  # ignora chunks vazios
            chunks.append(chunk)

        # Próximo chunk começa (tamanho - overlap) chars adiante
        # O overlap faz os chunks se "sobreporem" intencionalmente
        inicio += tamanho - overlap

    return chunks


# ============================================================
# ESTRATÉGIA 2 — Chunking por parágrafo com merge
# ============================================================
# Analogia: separar o livro de receitas capítulo por capítulo,
# mas juntar capítulos muito curtos com o próximo
# para que nenhum chunk seja pequeno demais para ter sentido.

def chunk_por_paragrafo(texto, min_chars=100, max_chars=500):
    """
    Divide o texto pelos parágrafos naturais (linhas em branco).

    texto:     string completa do documento
    min_chars: chunks menores que isso são fundidos com o próximo
    max_chars: chunks maiores que isso são subdivididos

    Retorna: lista de strings (os chunks)
    """
    # Separar pelos delimitadores naturais de parágrafo
    # \n\n = linha em branco (parágrafo), \n = quebra simples
    paragrafos = [p.strip() for p in re.split(r'\n\n+', texto)]
    paragrafos = [p for p in paragrafos if p]  # remove vazios

    chunks = []
    buffer = ""  # acumulador para parágrafos pequenos

    for paragrafo in paragrafos:
        # Se o parágrafo é curto demais, acumular no buffer
        if len(paragrafo) < min_chars:
            buffer = (buffer + "\n\n" + paragrafo).strip()
            continue

        # Se tinha algo no buffer, despejar antes
        if buffer:
            chunks.append(buffer)
            buffer = ""

        # Parágrafo grande demais? Subdividir por frases
        if len(paragrafo) > max_chars:
            frases = re.split(r'(?<=[.!?])\s+', paragrafo)
            sub_chunk = ""
            for frase in frases:
                if len(sub_chunk) + len(frase) <= max_chars:
                    sub_chunk = (sub_chunk + " " + frase).strip()
                else:
                    if sub_chunk:
                        chunks.append(sub_chunk)
                    sub_chunk = frase
            if sub_chunk:
                chunks.append(sub_chunk)
        else:
            chunks.append(paragrafo)

    # Despejar o que ficou no buffer
    if buffer:
        chunks.append(buffer)

    return chunks


# ============================================================
# ESTRATÉGIA 3 — Chunking semântico
# ============================================================
# Analogia: em vez de cortar o livro por tamanho ou capítulo,
# você lê o livro e marca onde o ASSUNTO MUDA.
# "Aqui passou de receitas doces para salgadas" — corta aqui.
#
# Implementação:
# 1. Separar o texto em frases
# 2. Gerar embedding de cada frase
# 3. Calcular a similaridade entre frases consecutivas
# 4. Onde a similaridade cai abruptamente = mudança de tema
# 5. Cortar nesses pontos de "quebra semântica"

def chunk_semantico(texto, limiar_quebra=0.3, janela=2):
    """
    Detecta mudanças de tema pelo embedding de frases consecutivas.

    texto:        string completa do documento
    limiar_quebra: queda mínima de similaridade para considerar
                   uma quebra de tema (0 a 1)
                   valores menores = mais chunks (mais sensível)
                   valores maiores = menos chunks (menos sensível)
    janela:       número de frases a considerar ao redor de cada
                  ponto para suavizar ruídos pontuais

    Retorna: lista de strings (os chunks)
    """
    # Separar em frases pelos pontuadores
    frases = re.split(r'(?<=[.!?])\s+|\n', texto)
    frases = [f.strip() for f in frases if len(f.strip()) > 10]

    if len(frases) < 3:
        return [texto]  # texto curto demais para analisar

    # Gerar embeddings de todas as frases de uma vez
    # Mais eficiente do que chamar .encode() frase a frase
    embeddings = model.encode(frases)

    # Calcular similaridade entre frases adjacentes
    # Usamos uma "janela deslizante" para suavizar:
    # em vez de comparar frase[i] com frase[i+1] apenas,
    # comparamos a média das janela frases anteriores
    # com a média das janela frases seguintes
    similaridades = []

    for i in range(janela, len(frases) - janela):
        # Média dos embeddings das frases "antes"
        bloco_antes  = embeddings[i - janela : i]
        media_antes  = bloco_antes.mean(axis=0)

        # Média dos embeddings das frases "depois"
        bloco_depois = embeddings[i : i + janela]
        media_depois = bloco_depois.mean(axis=0)

        # Similaridade entre os dois blocos
        sim = np.dot(media_antes, media_depois) / (
            np.linalg.norm(media_antes) * np.linalg.norm(media_depois)
        )
        similaridades.append((i, sim))

    # Identificar pontos de quebra semântica:
    # onde a similaridade entre blocos cai abaixo do limiar
    media_sim = np.mean([s for _, s in similaridades])
    pontos_de_corte = set()

    for i, sim in similaridades:
        if sim < media_sim - limiar_quebra:
            pontos_de_corte.add(i)

    # Construir os chunks usando os pontos de corte
    chunks = []
    chunk_atual = []

    for i, frase in enumerate(frases):
        chunk_atual.append(frase)
        if i in pontos_de_corte and chunk_atual:
            chunks.append(" ".join(chunk_atual))
            chunk_atual = []

    if chunk_atual:  # último chunk
        chunks.append(" ".join(chunk_atual))

    return [c for c in chunks if c.strip()]


# ============================================================
# Comparar as três estratégias no mesmo documento
# ============================================================

def exibir_chunks(nome, chunks):
    print(f"\n{'='*56}")
    print(f"  {nome}")
    print(f"  Total: {len(chunks)} chunks")
    print(f"{'='*56}")
    for i, chunk in enumerate(chunks):
        print(f"\n  [Chunk {i+1}] ({len(chunk)} chars)")
        # Exibir as primeiras 120 chars para não poluir o output
        preview = chunk[:120] + "..." if len(chunk) > 120 else chunk
        print(f"  {preview}")


print("Documento original:", len(DOCUMENTO), "chars\n")

chunks_tamanho   = chunk_por_tamanho(DOCUMENTO, tamanho=200, overlap=50)
chunks_paragrafo = chunk_por_paragrafo(DOCUMENTO, min_chars=80, max_chars=40
# ============================================================
# MÓDULO 6 — Avaliação com RAGAS + PDF + OpenRouter
# ============================================================

import fitz                          # pymupdf — leitura de PDF
import re
import os
from neo4j import GraphDatabase
from sentence_transformers import SentenceTransformer
from openai import OpenAI            # cliente compatível com OpenRouter
from datasets import Dataset
from ragas import evaluate
from ragas.metrics import (
    faithfulness,           # fidelidade: resposta baseada no contexto?
    answer_relevancy,       # relevância: resposta responde a pergunta?
    context_precision,      # precisão: contexto era necessário?
    context_recall,         # cobertura: contexto cobriu a resposta certa?
)
from ragas.llms import LangchainLLMWrapper
from langchain_openai import ChatOpenAI


# ============================================================
# Parte 1 — Leitura e processamento do PDF
# ============================================================
# Analogia: antes de colocar os livros nas prateleiras da
# biblioteca, você precisa abri-los, digitalizar as páginas
# e separar os capítulos. O PyMuPDF faz exatamente isso —
# abre o PDF e nos entrega o texto de cada página.

def extrair_texto_pdf(caminho_pdf):
    """
    Extrai todo o texto de um PDF, página por página.

    caminho_pdf: caminho para o arquivo .pdf
    retorna: string com o texto completo do PDF
    """
    doc = fitz.open(caminho_pdf)

    paginas = []
    for numero, pagina in enumerate(doc):
        # get_text() retorna o texto da página como string
        # "text" = modo simples, preserva quebras de linha
        texto = pagina.get_text("text")

        if texto.strip():  # ignora páginas em branco
            paginas.append(f"[Página {numero + 1}]\n{texto}")

    doc.close()

    texto_completo = "\n\n".join(paginas)
    print(f"PDF extraído: {len(paginas)} páginas, "
          f"{len(texto_completo)} caracteres")
    return texto_completo


def chunk_por_paragrafo(texto, min_chars=80, max_chars=500):
    """
    Chunking por parágrafo — mesma estratégia do Módulo 4.
    Reutilizamos aqui para processar o conteúdo do PDF.
    """
    paragrafos = [p.strip() for p in re.split(r'\n\n+', texto)]
    paragrafos = [p for p in paragrafos if len(p) > 20]
    chunks, buffer = [], ""

    for para in paragrafos:
        if len(para) < min_chars:
            buffer = (buffer + "\n\n" + para).strip()
            continue
        if buffer:
            chunks.append(buffer)
            buffer = ""
        if len(para) > max_chars:
            frases = re.split(r'(?<=[.!?])\s+', para)
            sub = ""
            for f in frases:
                if len(sub) + len(f) <= max_chars:
                    sub = (sub + " " + f).strip()
                else:
                    if sub:
                        chunks.append(sub)
                    sub = f
            if sub:
                chunks.append(sub)
        else:
            chunks.append(para)

    if buffer:
        chunks.append(buffer)
    return chunks


# ============================================================
# Parte 2 — Indexação do PDF no Neo4j
# ============================================================

def indexar_pdf_no_neo4j(caminho_pdf, doc_id, doc_titulo,
                          driver, modelo):
    """
    Pipeline completo: PDF → chunks → embeddings → Neo4j.

    caminho_pdf: caminho do arquivo PDF
    doc_id:      identificador único para este documento
    doc_titulo:  nome amigável do documento
    driver:      conexão com Neo4j
    modelo:      SentenceTransformer carregado
    """
    # Passo 1: extrair texto do PDF
    texto = extrair_texto_pdf(caminho_pdf)

    # Passo 2: chunkar o texto
    chunks = chunk_por_paragrafo(texto)
    print(f"Chunks gerados: {len(chunks)}")

    # Passo 3: indexar no Neo4j
    with driver.session() as session:
        # Garantir índice vetorial
        session.run("""
            CREATE VECTOR INDEX chunk_embeddings IF NOT EXISTS
            FOR (c:Chunk) ON c.embedding
            OPTIONS {
                indexConfig: {
                    `vector.dimensions`: 384,
                    `vector.similarity_function`: 'cosine'
                }
            }
        """)

        # Criar nó do documento pai
        session.run("""
            MERGE (d:Documento {id: $id})
            SET d.titulo = $titulo,
                d.fonte  = $fonte
        """, {"id": doc_id, "titulo": doc_titulo,
              "fonte": caminho_pdf})

        # Inserir cada chunk com seu embedding
        for i, chunk_texto in enumerate(chunks):
            chunk_id  = f"{doc_id}_chunk_{i}"
            embedding = modelo.encode(chunk_texto).tolist()

            session.run("""
                MERGE (c:Chunk {id: $chunk_id})
                SET c.conteudo  = $conteudo,
                    c.posicao   = $posicao,
                    c.embedding = $embedding
            """, {"chunk_id":  chunk_id,
                  "conteudo":  chunk_texto,
                  "posicao":   i,
                  "embedding": embedding})

            session.run("""
                MATCH (d:Documento {id: $doc_id})
                MATCH (c:Chunk     {id: $chunk_id})
                MERGE (c)-[:PERTENCE_A]->(d)
            """, {"doc_id": doc_id, "chunk_id": chunk_id})

            if i > 0:
                id_ant = f"{doc_id}_chunk_{i-1}"
                session.run("""
                    MATCH (a:Chunk {id: $id_ant})
                    MATCH (b:Chunk {id: $chunk_id})
                    MERGE (a)-[:PROXIMO]->(b)
                """, {"id_ant": id_ant, "chunk_id": chunk_id})

    print(f"PDF indexado com sucesso: {len(chunks)} chunks")


# ============================================================
# Parte 3 — Busca híbrida no Neo4j
# ============================================================

def buscar_contexto(pergunta, driver, modelo, top_k=3):
    """
    Busca vetorial + expansão por grafo.
    Retorna lista de strings (os chunks mais relevantes).
    """
    embedding = modelo.encode(pergunta).tolist()

    with driver.session() as session:
        resultado = session.run("""
            CALL db.index.vector.queryNodes(
                'chunk_embeddings', $top_k, $embedding
            )
            YIELD node AS chunk, score

            MATCH (chunk)-[:PERTENCE_A]->(doc:Documento)
            OPTIONAL MATCH (chunk)-[:PROXIMO]->(prox:Chunk)

            RETURN
                chunk.conteudo AS conteudo,
                score          AS similaridade,
                doc.titulo     AS documento,
                prox.conteudo  AS proximo_chunk
            ORDER BY similaridade DESC
        """, {"top_k": top_k, "embedding": embedding})

        linhas = resultado.data()

    # Consolidar: chunk principal + próximo chunk (contexto extra)
    contexto_chunks = []
    vistos = set()

    for linha in linhas:
        if linha["conteudo"] not in vistos:
            contexto_chunks.append(linha["conteudo"])
            vistos.add(linha["conteudo"])

        if linha["proximo_chunk"] and \
           linha["proximo_chunk"] not in vistos:
            contexto_chunks.append(linha["proximo_chunk"])
            vistos.add(linha["proximo_chunk"])

    return contexto_chunks


# ============================================================
# Parte 4 — Geração de resposta via OpenRouter
# ============================================================
# O OpenRouter usa exatamente o mesmo formato da API OpenAI.
# Basta apontar base_url para api.openrouter.ai e usar
# qualquer model string do catálogo deles.

def criar_cliente_openrouter(api_key):
    """
    Cria o cliente OpenAI apontando para o OpenRouter.
    O catálogo completo de modelos está em:
    https://openrouter.ai/models
    """
    return OpenAI(
        api_key  = api_key,
        base_url = "https://openrouter.ai/api/v1",
    )


def gerar_resposta(pergunta, contexto_chunks, cliente, modelo_llm):
    """
    Monta o prompt com contexto e gera a resposta via OpenRouter.

    pergunta:       string com a pergunta do usuário
    contexto_chunks: lista de strings recuperadas do Neo4j
    cliente:        instância OpenAI (apontando ao OpenRouter)
    modelo_llm:     string do modelo, ex: "google/gemma-3-27b-it:free"
    """
    contexto_texto = "\n\n".join(
        f"[Trecho {i+1}]\n{c}"
        for i, c in enumerate(contexto_chunks)
    )

    prompt = f"""Você é um assistente especializado.
Responda APENAS com base nos trechos abaixo.
Se a resposta não estiver nos trechos, diga:
"Não encontrei essa informação no documento."

=== TRECHOS DO DOCUMENTO ===
{contexto_texto}
=== FIM DOS TRECHOS ===

Pergunta: {pergunta}
Resposta:"""

    resposta = cliente.chat.completions.create(
        model    = modelo_llm,
        messages = [{"role": "user", "content": prompt}],
        max_tokens = 512,
    )

    return resposta.choices[0].message.content.strip()


# ============================================================
# Parte 5 — Interface de perguntas do usuário
# ============================================================

def sessao_interativa(driver, modelo, cliente_or, modelo_llm):
    """
    Loop interativo: o usuário digita perguntas e recebe
    respostas geradas pelo pipeline RAG completo.
    Os pares pergunta/resposta/contexto são coletados
    para avaliação posterior pelo RAGAS.

    Retorna: lista de dicts com todos os dados da sessão
    """
    historico = []  # armazena para avaliação RAGAS

    print("\n" + "="*56)
    print("  Assistente RAG — faça sua pergunta sobre o PDF")
    print("  (digite 'sair' para encerrar e avaliar)")
    print("="*56 + "\n")

    while True:
        pergunta = input("Você: ").strip()

        if pergunta.lower() in ("sair", "exit", "quit"):
            print("\nEncerrando sessão e iniciando avaliação...\n")
            break

        if not pergunta:
            continue

        # Buscar contexto no Neo4j
        chunks = buscar_contexto(pergunta, driver, modelo, top_k=3)

        if not chunks:
            print("Assistente: Nenhum trecho relevante encontrado.\n")
            continue

        # Gerar resposta via OpenRouter
        resposta = gerar_resposta(pergunta, chunks, cliente_or,
                                  modelo_llm)
        print(f"\nAssistente: {resposta}\n")

        # Armazenar para avaliação
        # ground_truth = resposta "correta" de referência.
        # Em produção, você teria um arquivo de QA anotado.
        # Aqui pedimos ao usuário para avaliar manualmente.
        ground_truth = input(
            "  [avaliação] Qual seria a resposta ideal? "
            "(Enter para pular): "
        ).strip() or resposta  # usa a própria resposta se vazio

        historico.append({
            "question":   pergunta,
            "answer":     resposta,
            "contexts":   chunks,      # lista de strings
            "ground_truth": ground_truth,
        })

    return historico


# ============================================================
# Parte 6 — Avaliação com RAGAS
# ============================================================

def avaliar_com_ragas(historico, openrouter_api_key, modelo_llm):
    """
    Executa as métricas RAGAS sobre o histórico da sessão.

    historico: lista de dicts gerada pela sessão_interativa()
    retorna:   DataFrame com scores por pergunta e médias
    """
    if not historico:
        print("Nenhuma pergunta para avaliar.")
        return

    # RAGAS espera um objeto Dataset do HuggingFace
    # com exatamente estas colunas:
    # question, answer, contexts (lista), ground_truth
    dataset = Dataset.from_list(historico)

    # Configurar o LLM avaliador via LangChain + OpenRouter
    # O avaliador usa o LLM para julgar cada resposta
    # (diferente do LLM que gerou as respostas — poderia
    # ser um modelo diferente, mais preciso para avaliação)
    llm_avaliador = ChatOpenAI(
        model       = modelo_llm,
        openai_api_key  = openrouter_api_key,
        openai_api_base = "https://openrouter.ai/api/v1",
    )
    llm_wrapper = LangchainLLMWrapper(llm_avaliador)

    print("Avaliando com RAGAS...\n")

    resultado = evaluate(
        dataset = dataset,
        metrics = [
            faithfulness,      # 0–1: resposta fiel ao contexto?
            answer_relevancy,  # 0–1: resposta relevante à pergunta?
            context_precision, # 0–1: contexto era necessário?
            context_recall,    # 0–1: contexto cobriu a resposta?
        ],
        llm = llm_wrapper,
    )

    # Exibir resultados formatados
    df = resultado.to_pandas()

    print("="*56)
    print("  Resultados da Avaliação RAGAS")
    print("="*56)

    for _, linha in df.iterrows():
        print(f"\nPergunta: {linha['question'][:60]}...")
        print(f"  Fidelidade:          {linha['faithfulness']:.2f}")
        print(f"  Relevância resposta: {linha['answer_relevancy']:.2f}")
        print(f"  Precisão contexto:   {linha['context_precision']:.2f}")
        print(f"  Cobertura contexto:  {linha['context_recall']:.2f}")

    print("\n" + "="*56)
    print("  Médias gerais")
    print("="*56)
    print(f"  Fidelidade média:          "
          f"{df['faithfulness'].mean():.2f}")
    print(f"  Relevância resposta média: "
          f"{df['answer_relevancy'].mean():.2f}")
    print(f"  Precisão contexto média:   "
          f"{df['context_precision'].mean():.2f}")
    print(f"  Cobertura contexto média:  "
          f"{df['context_recall'].mean():.2f}")

    return df


# ============================================================
# Execução principal
# ============================================================

# Configurações — substitua pelos seus valores
OPENROUTER_API_KEY = "sua-chave-openrouter-aqui"
MODELO_LLM         = "google/gemma-3-27b-it:free"
                   # Outros modelos disponíveis no OpenRouter:
                   # "mistralai/mistral-7b-instruct:free"
                   # "meta-llama/llama-3.1-8b-instruct:free"
                   # "anthropic/claude-3.5-sonnet"
                   # "openai/gpt-4o-mini"

CAMINHO_PDF = "seu_documento.pdf"   # coloque seu PDF aqui
DOC_ID      = "documento_principal"
DOC_TITULO  = "Manual da Empresa"

# Inicializar componentes
driver   = GraphDatabase.driver("bolt://localhost:7687",
                                auth=("neo4j", "senha123"))
modelo   = SentenceTransformer("all-MiniLM-L6-v2")
cliente  = criar_cliente_openrouter(OPENROUTER_API_KEY)

# Fase offline: indexar o PDF
print("=== Indexando PDF ===")
indexar_pdf_no_neo4j(CAMINHO_PDF, DOC_ID, DOC_TITULO,
                     driver, modelo)

# Fase online: sessão interativa com o usuário
historico = sessao_interativa(driver, modelo, cliente, MODELO_LLM)

# Avaliação: RAGAS analisa toda a sessão
if historico:
    df_resultados = avaliar_com_ragas(
        historico, OPENROUTER_API_KEY, MODELO_LLM
    )

driver.close()
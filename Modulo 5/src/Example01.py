# ============================================================
# MÓDULO 5 — Pipeline RAG completo com Neo4j + LLM
# ============================================================
# Este arquivo une todos os módulos anteriores em uma classe
# coesa: RAGPipeline. A arquitetura é dividida em dois métodos
# principais: indexar() e perguntar().

from neo4j import GraphDatabase
from sentence_transformers import SentenceTransformer
import anthropic
import numpy as np
import re


# ============================================================
# Classe principal — RAGPipeline
# ============================================================
# Analogia: esta classe é o "escritório" do assistente de
# pesquisa. Dentro dele estão: a conexão com a biblioteca
# (Neo4j), o modelo de leitura (embeddings) e o consultor
# que elabora a resposta final (LLM).

class RAGPipeline:

    def __init__(self, neo4j_uri, neo4j_auth, anthropic_api_key):
        """
        Inicializa os três componentes do pipeline.

        neo4j_uri:        URI do banco (ex: bolt://localhost:7687)
        neo4j_auth:       tupla (usuário, senha)
        anthropic_api_key: chave da API Anthropic para o LLM
        """
        # Componente 1: conexão com o banco de grafos
        self.driver = GraphDatabase.driver(neo4j_uri, auth=neo4j_auth)
        self.driver.verify_connectivity()
        print("Neo4j conectado.")

        # Componente 2: modelo de embeddings
        # IMPORTANTE: o mesmo modelo deve ser usado na indexação
        # e na busca. Modelos diferentes geram espaços vetoriais
        # incompatíveis — a busca retornaria resultados sem sentido.
        self.modelo = SentenceTransformer("all-MiniLM-L6-v2")
        print("Modelo de embeddings carregado.")

        # Componente 3: cliente do LLM (Anthropic Claude)
        self.llm = anthropic.Anthropic(api_key=anthropic_api_key)
        print("Cliente LLM configurado.\n")

    # ----------------------------------------------------------
    # FASE OFFLINE — Indexação
    # ----------------------------------------------------------

    def _criar_indice(self, session):
        """
        Cria o índice vetorial no Neo4j (idempotente).
        Roda apenas uma vez; nas próximas chamadas o IF NOT EXISTS
        garante que não há erro nem recriação desnecessária.
        """
        session.run("""
            CREATE VECTOR INDEX chunk_embeddings IF NOT EXISTS
            FOR (c:Chunk)
            ON c.embedding
            OPTIONS {
                indexConfig: {
                    `vector.dimensions`: 384,
                    `vector.similarity_function`: 'cosine'
                }
            }
        """)

    def _chunk_por_paragrafo(self, texto, min_chars=80, max_chars=500):
        """
        Estratégia de chunking do Módulo 4 — por parágrafo.
        Escolhida aqui como padrão por ser o melhor equilíbrio
        entre qualidade e custo computacional.
        """
        paragrafos = [p.strip() for p in re.split(r'\n\n+', texto)]
        paragrafos = [p for p in paragrafos if p]
        chunks, buffer = [], ""

        for paragrafo in paragrafos:
            if len(paragrafo) < min_chars:
                buffer = (buffer + "\n\n" + paragrafo).strip()
                continue
            if buffer:
                chunks.append(buffer)
                buffer = ""
            if len(paragrafo) > max_chars:
                frases = re.split(r'(?<=[.!?])\s+', paragrafo)
                sub = ""
                for frase in frases:
                    if len(sub) + len(frase) <= max_chars:
                        sub = (sub + " " + frase).strip()
                    else:
                        if sub:
                            chunks.append(sub)
                        sub = frase
                if sub:
                    chunks.append(sub)
            else:
                chunks.append(paragrafo)

        if buffer:
            chunks.append(buffer)
        return chunks

    def indexar(self, documentos):
        """
        FASE OFFLINE: processa e armazena todos os documentos.

        documentos: lista de dicts com chaves:
                    - id:       identificador único
                    - titulo:   nome do documento
                    - conteudo: texto completo
                    - relacoes: lista de (tipo, id_destino) [opcional]

        Para cada documento:
          1. Chunkeia o conteúdo
          2. Gera embedding de cada chunk
          3. Cria nó :Documento e nós :Chunk no Neo4j
          4. Cria relações :PERTENCE_A e :PROXIMO entre chunks
          5. Cria relações semânticas entre documentos
        """
        with self.driver.session() as session:
            self._criar_indice(session)

            for doc in documentos:
                print(f"Indexando: {doc['titulo']}...")

                # Criar nó do documento pai
                session.run("""
                    MERGE (d:Documento {id: $id})
                    SET d.titulo = $titulo
                """, {"id": doc["id"], "titulo": doc["titulo"]})

                # Chunkar e indexar cada pedaço
                chunks = self._chunk_por_paragrafo(doc["conteudo"])

                for i, chunk_texto in enumerate(chunks):
                    chunk_id  = f"{doc['id']}_chunk_{i}"
                    embedding = self.modelo.encode(chunk_texto).tolist()

                    # Nó do chunk com embedding armazenado
                    session.run("""
                        MERGE (c:Chunk {id: $chunk_id})
                        SET c.conteudo  = $conteudo,
                            c.posicao   = $posicao,
                            c.embedding = $embedding
                    """, {
                        "chunk_id":  chunk_id,
                        "conteudo":  chunk_texto,
                        "posicao":   i,
                        "embedding": embedding,
                    })

                    # Relação chunk → documento pai
                    session.run("""
                        MATCH (d:Documento {id: $doc_id})
                        MATCH (c:Chunk     {id: $chunk_id})
                        MERGE (c)-[:PERTENCE_A]->(d)
                    """, {"doc_id": doc["id"], "chunk_id": chunk_id})

                    # Relação de sequência entre chunks vizinhos
                    # Permite navegar para o chunk anterior/próximo
                    # se o contexto não for suficiente
                    if i > 0:
                        id_anterior = f"{doc['id']}_chunk_{i-1}"
                        session.run("""
                            MATCH (ant:Chunk  {id: $id_ant})
                            MATCH (atual:Chunk {id: $id_atual})
                            MERGE (ant)-[:PROXIMO]->(atual)
                        """, {"id_ant": id_anterior,
                              "id_atual": chunk_id})

                    print(f"  chunk {i+1}/{len(chunks)} indexado")

                # Criar relações semânticas entre documentos
                for tipo_rel, id_destino in doc.get("relacoes", []):
                    query = f"""
                        MATCH (a:Documento {{id: $origem}})
                        MATCH (b:Documento {{id: $destino}})
                        MERGE (a)-[:{tipo_rel}]->(b)
                    """
                    session.run(query, {
                        "origem":  doc["id"],
                        "destino": id_destino,
                    })

        print("\nIndexação concluída!")

    # ----------------------------------------------------------
    # FASE ONLINE — Recuperação e Geração
    # ----------------------------------------------------------

    def _buscar_chunks(self, session, pergunta, top_k=3):
        """
        Busca híbrida: similaridade vetorial nos chunks +
        expansão pelo grafo de documentos relacionados.

        top_k: quantos chunks retornar pela busca vetorial.
               Cada chunk pode trazer chunks do mesmo documento
               via relações no grafo — o contexto final pode
               ser maior que top_k.
        """
        embedding = self.modelo.encode(pergunta).tolist()

        resultado = session.run("""
            // Etapa 1: busca vetorial nos chunks
            CALL db.index.vector.queryNodes(
                'chunk_embeddings', $top_k, $embedding
            )
            YIELD node AS chunk, score

            // Etapa 2: subir ao documento pai
            MATCH (chunk)-[:PERTENCE_A]->(doc:Documento)

            // Etapa 3: expandir para documentos relacionados
            OPTIONAL MATCH (doc)-[rel]->(doc_vizinho:Documento)

            // Etapa 4: buscar chunks do documento vizinho
            // (pega os 2 primeiros chunks do vizinho como contexto)
            OPTIONAL MATCH (chunk_vizinho:Chunk)
                -[:PERTENCE_A]->(doc_vizinho)
            WHERE chunk_vizinho.posicao < 2

            RETURN
                chunk.conteudo         AS conteudo_chunk,
                score                  AS similaridade,
                doc.titulo             AS titulo_doc,
                type(rel)              AS tipo_relacao,
                doc_vizinho.titulo     AS titulo_vizinho,
                chunk_vizinho.conteudo AS conteudo_vizinho
            ORDER BY similaridade DESC
        """, {"top_k": top_k, "embedding": embedding})

        return resultado.data()

    def _montar_prompt(self, pergunta, resultados):
        """
        Constrói o prompt que será enviado ao LLM.

        A estrutura é fundamental para a qualidade da resposta:
        - Instrução clara do papel do LLM
        - Contexto delimitado entre marcadores
        - Pergunta explícita no final
        - Instrução para não inventar (grounding)
        """
        # Consolidar chunks sem repetição
        partes_contexto = []
        vistos = set()

        for linha in resultados:
            # Chunk principal (resultado da busca vetorial)
            chave = linha["conteudo_chunk"][:60]
            if chave not in vistos:
                partes_contexto.append(
                    f"[{linha['titulo_doc']}]\n{linha['conteudo_chunk']}"
                )
                vistos.add(chave)

            # Chunk do documento vizinho (resultado do grafo)
            if linha.get("conteudo_vizinho"):
                chave_v = linha["conteudo_vizinho"][:60]
                if chave_v not in vistos:
                    partes_contexto.append(
                        f"[{linha['titulo_vizinho']}]"
                        f" (relacionado via {linha['tipo_relacao']})\n"
                        f"{linha['conteudo_vizinho']}"
                    )
                    vistos.add(chave_v)

        contexto = "\n\n".join(partes_contexto)

        # Prompt estruturado — cada seção tem um propósito:
        # SISTEMA  → define o comportamento geral do LLM
        # CONTEXTO → os documentos recuperados do Neo4j
        # PERGUNTA → o que o usuário quer saber
        prompt = f"""Você é um assistente especializado em atendimento ao cliente.
Responda APENAS com base nas informações do contexto abaixo.
Se a resposta não estiver no contexto, diga exatamente:
"Não encontrei essa informação nos documentos disponíveis."
Não invente informações.

=== CONTEXTO ===
{contexto}
=== FIM DO CONTEXTO ===

Pergunta: {pergunta}

Resposta:"""

        return prompt, contexto

    def perguntar(self, pergunta, top_k=3, verbose=False):
        """
        FASE ONLINE: recebe a pergunta e retorna a resposta.

        pergunta: string com a pergunta do usuário
        top_k:    quantos chunks buscar vetorialmente
        verbose:  se True, exibe o contexto montado

        Retorna: string com a resposta gerada pelo LLM
        """
        print(f"\nPergunta: {pergunta}")
        print("Buscando contexto no Neo4j...")

        with self.driver.session() as session:
            resultados = self._buscar_chunks(session, pergunta, top_k)

        if not resultados:
            return "Nenhum documento relevante encontrado."

        prompt, contexto = self._montar_prompt(pergunta, resultados)

        if verbose:
            print("\n--- Contexto montado ---")
            print(contexto)
            print("------------------------\n")

        print("Gerando resposta com o LLM...")

        # Chamada à API do Claude
        # O prompt completo vai como mensagem do usuário.
        # max_tokens=512 é suficiente para respostas de atendimento.
        resposta = self.llm.messages.create(
            model="claude-sonnet-4-6",
            max_tokens=512,
            messages=[{"role": "user", "content": prompt}]
        )

        # O conteúdo da resposta fica em resposta.content[0].text
        return resposta.content[0].text

    def fechar(self):
        """Encerra a conexão com o Neo4j."""
        self.driver.close()
        print("Conexão com Neo4j encerrada.")


# ============================================================
# Execução — montando e testando o pipeline completo
# ============================================================

# Base de conhecimento — os documentos da empresa
DOCUMENTOS = [
    {
        "id": "doc_frete",
        "titulo": "Política de Frete",
        "conteudo": """Nossa política de frete cobre todas as regiões do Brasil.
Os valores são calculados com base no peso e no destino do pacote.
Frete grátis para compras acima de R$200 na região Sudeste.

Tabela de preços por região:
Região Norte: R$45,00. Prazo de 8 dias úteis.
Região Nordeste: R$38,00. Prazo de 6 dias úteis.
Região Sul: R$25,00. Prazo de 5 dias úteis.
Região Sudeste: R$20,00. Prazo de 2 dias úteis.""",
        "relacoes": [
            ("COMPLEMENTADO_POR", "doc_cancelamento"),
        ]
    },
    {
        "id": "doc_cancelamento",
        "titulo": "Política de Cancelamento",
        "conteudo": """Cancelamentos são aceitos em até 30 dias após a compra.
Para cancelar, ligue para 0800-999-0001 ou acesse a área do cliente.
O reembolso é processado em até 10 dias úteis após a confirmação.

Produtos com avaria na entrega têm direito a troca imediata.
Basta fotografar a embalagem e enviar para suporte@empresa.com.""",
        "relacoes": []
    },
    {
        "id": "doc_garantia",
        "titulo": "Política de Garantia",
        "conteudo": """Todos os produtos têm garantia mínima de 12 meses.
Produtos da linha Premium possuem garantia estendida de 24 meses.
A garantia cobre defeitos de fabricação, não cobre danos por mau uso.

Para acionar a garantia, entre em contato pelo chat do site
ou ligue para 0800-999-0001 com o número do pedido em mãos.""",
        "relacoes": [
            ("RELACIONADO_COM", "doc_cancelamento"),
        ]
    },
]

# Inicializar o pipeline
pipeline = RAGPipeline(
    neo4j_uri        = "bolt://localhost:7687",
    neo4j_auth       = ("neo4j", "senha123"),
    anthropic_api_key= "sua-chave-aqui",  # substitua pela sua chave
)

# Fase offline: indexar os documentos
pipeline.indexar(DOCUMENTOS)

# Fase online: testar com diferentes perguntas
perguntas = [
    "Quanto custa o frete para o Norte do Brasil?",
    "Posso cancelar uma compra feita há 20 dias?",
    "Meu produto chegou com avaria. O que faço?",
    "Qual a garantia de um produto Premium?",
]

for pergunta in perguntas:
    resposta = pipeline.perguntar(pergunta, top_k=2, verbose=False)
    print(f"\nResposta: {resposta}")
    print("-" * 60)

pipeline.fechar()
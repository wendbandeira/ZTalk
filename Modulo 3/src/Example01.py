# ============================================================
# MÓDULO 3 — Graph RAG com Neo4j
# ============================================================

from neo4j import GraphDatabase
from sentence_transformers import SentenceTransformer
import numpy as np

# -----------------------------------------------------------
# Passo 1: Conectar ao Neo4j
# -----------------------------------------------------------
# O GraphDatabase.driver() abre a conexão com o banco.
# URI usa o protocolo "bolt" (binário, mais eficiente que HTTP)
# auth = (usuário, senha) que você definiu no Docker

URI   = "bolt://localhost:7687"
AUTH  = ("neo4j", "senha123")

driver = GraphDatabase.driver(URI, auth=AUTH)

# Verificar conexão
driver.verify_connectivity()
print("Conectado ao Neo4j!")

# -----------------------------------------------------------
# Passo 2: Carregar o modelo de embeddings
# -----------------------------------------------------------
# Mesmo modelo do Módulo 2 — consistência é fundamental.
# Se você indexar com um modelo e buscar com outro,
# os vetores são incompatíveis e a busca retorna lixo.

model = SentenceTransformer("all-MiniLM-L6-v2")
print("Modelo de embeddings carregado!")

# -----------------------------------------------------------
# Passo 3: Definir os documentos e suas relações
# -----------------------------------------------------------
# Aqui mora a diferença do Graph RAG:
# além do conteúdo, definimos COMO os documentos se conectam.
# Isso modela o conhecimento como uma rede, não como uma lista.

documentos = [
    {
        "id": "doc_frete",
        "titulo": "Política de Frete",
        "conteudo": "Nossa política de frete define os critérios de entrega para todo o Brasil.",
        "categoria": "Logística"
    },
    {
        "id": "doc_tabela",
        "titulo": "Tabela de Preços de Frete",
        "conteudo": "Região Norte: R$45. Região Sul: R$25. Região Sudeste: R$20.",
        "categoria": "Logística"
    },
    {
        "id": "doc_prazos",
        "titulo": "Prazos de Entrega por Estado",
        "conteudo": "Pará: 8 dias úteis. São Paulo: 2 dias úteis. Rio Grande do Sul: 5 dias úteis.",
        "categoria": "Logística"
    },
    {
        "id": "doc_cancelamento",
        "titulo": "Política de Cancelamento",
        "conteudo": "Cancelamentos aceitos em até 30 dias. Ligue 0800-999-0001.",
        "categoria": "Atendimento"
    },
]

# Relações entre documentos (grafo de conhecimento)
# Cada tupla é: (id_origem, tipo_relacao, id_destino)
relacoes = [
    ("doc_frete",   "DEFINE_PRECOS",  "doc_tabela"),
    ("doc_frete",   "DEFINE_PRAZOS",  "doc_prazos"),
    ("doc_tabela",  "COMPLEMENTA",    "doc_prazos"),
]

# -----------------------------------------------------------
# Passo 4: Criar índice vetorial no Neo4j
# -----------------------------------------------------------
# O Neo4j suporta busca vetorial nativa desde a versão 5.
# Precisamos criar o índice UMA VEZ antes de inserir dados.
# O índice usa o algoritmo HNSW (Hierarchical Navigable
# Small World) — muito eficiente para alta dimensionalidade.

def criar_indice_vetorial(session):
    """
    Cria o índice vetorial no Neo4j para o campo 'embedding'
    dos nós do tipo 'Documento'.

    dimensions=384 deve bater exatamente com o modelo usado.
    similarityFunction='cosine' é a mesma métrica do Módulo 2.
    """
    session.run("""
        CREATE VECTOR INDEX documento_embeddings IF NOT EXISTS
        FOR (d:Documento)
        ON d.embedding
        OPTIONS {
            indexConfig: {
                `vector.dimensions`: 384,
                `vector.similarity_function`: 'cosine'
            }
        }
    """)
    print("Índice vetorial criado (ou já existia).")

# -----------------------------------------------------------
# Passo 5: Inserir documentos como nós com embeddings
# -----------------------------------------------------------
# Para cada documento:
#   1. Geramos o embedding do conteúdo
#   2. Criamos um nó :Documento no Neo4j
#   3. Armazenamos o embedding como propriedade do nó
#
# MERGE = cria o nó se não existir, atualiza se já existir.
# Isso torna o script idempotente (seguro rodar várias vezes).

def inserir_documentos(session, documentos):
    for doc in documentos:
        # Gerar embedding do conteúdo do documento
        embedding = model.encode(doc["conteudo"]).tolist()
        # .tolist() converte de NumPy array para lista Python
        # necessário porque o driver Neo4j não aceita NumPy arrays

        session.run("""
            MERGE (d:Documento {id: $id})
            SET d.titulo    = $titulo,
                d.conteudo  = $conteudo,
                d.categoria = $categoria,
                d.embedding = $embedding
        """, {
            "id":        doc["id"],
            "titulo":    doc["titulo"],
            "conteudo":  doc["conteudo"],
            "categoria": doc["categoria"],
            "embedding": embedding,
        })
        print(f"  Documento inserido: {doc['titulo']}")

# -----------------------------------------------------------
# Passo 6: Criar relacionamentos entre os nós
# -----------------------------------------------------------
# MATCH localiza os dois nós existentes.
# MERGE cria a relação entre eles se ainda não existir.
# O tipo da relação (ex: DEFINE_PRECOS) fica na query Cypher
# diretamente — não pode ser passado como parâmetro.

def inserir_relacoes(session, relacoes):
    for origem, tipo, destino in relacoes:
        # Montamos a query com o tipo de relação embutido
        query = f"""
            MATCH (a:Documento {{id: $origem}})
            MATCH (b:Documento {{id: $destino}})
            MERGE (a)-[:{tipo}]->(b)
        """
        session.run(query, {"origem": origem, "destino": destino})
        print(f"  Relação criada: {origem} -[{tipo}]-> {destino}")

# -----------------------------------------------------------
# Passo 7: Busca híbrida — vetor + grafo
# -----------------------------------------------------------
# Esta é a grande diferença do Graph RAG:
#
# Etapa A (vetorial): encontra o nó mais similar à pergunta
# Etapa B (grafo):    expande pelos vizinhos conectados
#
# Resultado: não só o documento mais parecido, mas também
# todos os documentos que o enriquecem via relacionamentos.

def buscar_com_grafo(session, pergunta, top_k=1):
    """
    Busca híbrida: similaridade vetorial + traversal de grafo.

    pergunta: string com a pergunta do usuário
    top_k:    quantos documentos vetorialmente similares usar
              como ponto de partida da traversal
    """
    # Gerar embedding da pergunta
    vetor_pergunta = model.encode(pergunta).tolist()

    # Busca vetorial + expansão por grafo em uma query Cypher
    resultado = session.run("""
        // Etapa A: busca vetorial — encontra o(s) nó(s) inicial(is)
        CALL db.index.vector.queryNodes(
            'documento_embeddings',
            $top_k,
            $embedding
        )
        YIELD node AS doc_inicial, score

        // Etapa B: traversal — expande pelos vizinhos (1 hop)
        // OPTIONAL MATCH não falha se não houver vizinhos
        OPTIONAL MATCH (doc_inicial)-[r]->(vizinho:Documento)

        // Retorna tudo: ponto de partida + vizinhos + scores
        RETURN
            doc_inicial.id       AS id_inicial,
            doc_inicial.titulo   AS titulo_inicial,
            doc_inicial.conteudo AS conteudo_inicial,
            score                AS similaridade,
            type(r)              AS tipo_relacao,
            vizinho.titulo       AS titulo_vizinho,
            vizinho.conteudo     AS conteudo_vizinho
        ORDER BY similaridade DESC
    """, {
        "top_k":     top_k,
        "embedding": vetor_pergunta,
    })

    return resultado.data()
    # .data() converte o cursor do Neo4j em lista de dicionários Python

# -----------------------------------------------------------
# Passo 8: Montar o contexto para o LLM
# -----------------------------------------------------------
# Agregamos o documento inicial + todos os vizinhos em um
# bloco de texto coeso — esse é o "contexto" que vai para
# o LLM na Fase 2 do RAG.

def montar_contexto(resultados):
    """
    Consolida os resultados da busca em um texto único
    para ser enviado como contexto ao LLM.
    """
    contexto_partes = []
    ids_vistos = set()  # evitar duplicatas

    for linha in resultados:
        # Adicionar documento inicial (se ainda não foi adicionado)
        if linha["id_inicial"] not in ids_vistos:
            contexto_partes.append(
                f"[{linha['titulo_inicial']}]\n{linha['conteudo_inicial']}"
            )
            ids_vistos.add(linha["id_inicial"])

        # Adicionar vizinho (se existir e não for duplicata)
        if linha["titulo_vizinho"] and linha["titulo_vizinho"] not in ids_vistos:
            contexto_partes.append(
                f"[{linha['titulo_vizinho']}] "
                f"(via {linha['tipo_relacao']})\n{linha['conteudo_vizinho']}"
            )
            ids_vistos.add(linha["titulo_vizinho"])

    return "\n\n".join(contexto_partes)

# -----------------------------------------------------------
# Execução principal
# -----------------------------------------------------------

with driver.session() as session:
    print("\n--- Configurando o banco ---")
    criar_indice_vetorial(session)

    print("\n--- Inserindo documentos ---")
    inserir_documentos(session, documentos)

    print("\n--- Criando relacionamentos ---")
    inserir_relacoes(session, relacoes)

    print("\n--- Testando busca híbrida ---")
    pergunta = "Quanto custa enviar um pacote para o Pará?"
    print(f"Pergunta: '{pergunta}'\n")

    resultados = buscar_com_grafo(session, pergunta, top_k=1)
    contexto   = montar_contexto(resultados)

    print("Contexto montado para o LLM:")
    print("-" * 50)
    print(contexto)
    print("-" * 50)
    print(f"\nTotal de documentos no contexto: {len(set(r['id_inicial'] for r in resultados))}")
    print("(incluindo vizinhos alcançados via grafo)")

driver.close()
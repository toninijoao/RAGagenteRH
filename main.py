import os 
from dotenv import load_dotenv
import streamlit as st
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_groq import ChatGroq
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_core.prompts import ChatPromptTemplate, PromptTemplate

PERSIST_DIRECTORY = "./chroma_rh"

EMBEDDING_MODEL = "intfloat/multilingual-e5-base"

LLM_MODEL = "llama-3.1-8b-instant"

load_dotenv()
api_key = os.getenv("GROQ_API_KEY")

embeddings = HuggingFaceEmbeddings(
    model_name=EMBEDDING_MODEL
)

def carregar_documentos():  # LEITURA DOS DOCS
    """
    Carrega os PDFs de políticas internas de RH
    """

    caminhos = [
        "arquivos/politica_ferias.pdf",
        "arquivos/politica_home_office.pdf",
        "arquivos/politica_ferias.pdf"
    ]

    documentos = []

    for caminho in caminhos:
        loader = PyPDFLoader(caminho)
        docs = loader.load()

        for doc in docs:
            doc.metadata["documento"] = caminho

        documentos.extend(docs)

    return documentos


def gerar_chunks(documentos):   # CHUNKING
    """
    Divide os documentos em chunks semânticos
    """

    splitter = RecursiveCharacterTextSplitter(
        chunk_size = 800,
        chunk_overlap = 200
    )

    return splitter.split_documents(documentos)

def enriquecer_chunks(chunks):   #ENRIQUECIMENTO COM METADADOS / INCREMENTO POR CATEGORIA DAS CHUNKS
    """
    Classifica as chunks por categoria semântica
    """

    for chunk in chunks:
        texto = chunk.page_content.lower()

        if "férias" in texto:
            chunk.metadata["categoria"] = "ferias"

        elif "home office" in texto or "remoto" in texto:
            chunk.metadata["categoria"] = "home_office"

        elif "conduta" in texto or "comportamento" in texto:
            chunk.metadata["categoria"] = "conduta"

        else:
            chunk.metadata["categoria"] = "geral"

    return chunks

@st.cache_resource
def criar_vectorstore(_chunks):    #CHAMAR VECTOR STORE
    """
    Cria ou carrega o banco vetorial;
    O parâmetro _chunks não entra no hash do cache.
    """

    vectorstore = Chroma.from_documents(
        documents = _chunks,
        embedding = embeddings,
        persist_directory = PERSIST_DIRECTORY
    )

    return vectorstore 

def rerank_documentos(pergunta, documentos, llm):    #RERANKING (novo e crucial para resgatar chunks relevantes perdidos)
    """
    Reordena os documentos recuperados com base na relevância, usando o próprio LLM(reranking semantico)
    """

    prompt_rerank = PromptTemplate(
        input_variables = ["pergunta", "texto"],
        template = 
        """
        Você é um especialista em políticas internas de RH.

        Pergunta do usuário: 
        {pergunta}

        Trecho do documento:
        {texto}

        Avalie a relevância desse trecho para responder a pergunta.
        Responda apenas com um número de 0 a 10.
        """

    )

    documentos_com_rank = []

    for doc in documentos:
        score = llm.invoke(
            prompt_rerank.format(
                pergunta = pergunta,
                texto = doc.page_content
            )
        ).content

        try:
            score = float(score.strip())
        except:
            score = 0

        documentos_com_rank.append((score, doc))

    documentos_ordenados = sorted(   #(ordena os chunks do mais relevante ao menos relevante)
        documentos_com_rank,
        key = lambda x: x[0],  #(para dizer que será baseado no score)
        reverse = True          #(para dizer que a ordem é do maior para o menor)
    )

    return [doc for _, doc in documentos_ordenados]   #(retorna apenas os documentos) (_ é apenas uma variavel descartavel)

def responder_pergunta(pergunta, vectorstore):      #pipeline RAG completo
    """
    Pipeline completo:
    -   Recuperação
    -   Reranking
    -   Geração de resposta
    """

    llm = ChatGroq(     #LLM
        model = LLM_MODEL,
        temperature = 0,
        api_key = api_key
    )

    retriever = vectorstore.as_retriever(search_kwargs={"k": 8})
    documentos_recuperados = retriever.invoke(pergunta)

    documentos_rerankeados = rerank_documentos(     #Reranking
        pergunta, 
        documentos_recuperados,
        llm
    )

    contexto_final = documentos_rerankeados[:4]     #Seleciona os melhores chunks

    contexto_texto = "\n\n".join([doc.page_content for doc in contexto_final])

    prompt_final = f"""
    Você é um agente de RH corporativo!
    Responda APENAS e SOMENTE com base nas políticas internas abaixo.

    Contexto:
    {contexto_texto}

    Pergunta:
    {pergunta}
    """

    resposta = llm.invoke(prompt_final)

    return resposta.content, contexto_final

#INTERFACE DO STREAMLIT 

st.set_page_config(page_title = "Agente de RH com RAG", layout = "wide")
st.title("🤖 Agente de RH - Políticas Internas da Empresa")

pergunta = st.text_input("Digite sua pergunta sobre as políticas internas de RH: ")

if pergunta:
    with st.spinner("Consultando políticas internas..."):
        documentos = carregar_documentos()
        chunks = gerar_chunks(documentos)
        chunks = enriquecer_chunks(chunks)
        vectorstore = criar_vectorstore(chunks)
        resposta, fontes = responder_pergunta(pergunta, vectorstore)

    st.subheader("Resposta")
    st.write(resposta)

    st.subheader("Fontes utilizadas")
    for i, doc in enumerate(fontes, start=1):
        st.markdown(f"---TRECHO {i}---")
        st.write(f"DOCUMENTO: {doc.metadata.get('documento')}")
        st.write(f"CATEGORIA: {doc.metadata.get('categoria')}")
        st.write(doc.page_content)
        st.divider()
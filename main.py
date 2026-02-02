import streamlit as st
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader
from dotenv import load_dotenv
import os


# 1. Configuração inicial (deve ser a primeira linha de comando Streamlit)
st.set_page_config(page_title="Analista Jurídico", layout="wide")

# Carrega variáveis de ambiente
load_dotenv()
api_key = os.getenv("OPENAI_API_KEY")

# --- FUNÇÕES DE INTELIGÊNCIA ---

def processar_e_indexar_pdf(arquivo_pdf):
    # 1. Lê o PDF
    leitor = PdfReader(arquivo_pdf)
    texto = "".join([p.extract_text() for p in leitor.pages if p.extract_text()])
    
    # 2. Divide o texto em pedaços (Chunks)
    # Importante para não perder o contexto entre as páginas
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200 # Sobreposição para não cortar frases ao meio
    )
    pedacos = text_splitter.split_text(texto)
    
    # 3. Cria os Embeddings e a Base de Vetores (FAISS)
    embeddings = OpenAIEmbeddings()
    vectorstore = FAISS.from_texts(pedacos, embeddings)
    return vectorstore

# --- INTERFACE ---
st.title("⚖️ Sistema de Análise Jurídica com RAG")
st.markdown("---")

# Sidebar para configurações
with st.sidebar:
    st.header("Configurações")
    modelo_selecionado = st.selectbox("Modelo", ["gpt-3.5-turbo", "gpt-4-turbo"])
    temperatura = st.slider("Criatividade (Temperature)", 0.0, 1.0, 0.2)

arquivo = st.file_uploader("Carrege o seu do PDF (Acórdão, Petição, etc.)", type="pdf")

if arquivo:
    # Usamos o session_state para não reprocessar o PDF a cada pergunta
    if "vetores" not in st.session_state:
        with st.spinner("Criando base de conhecimento (Embeddings)..."):
            st.session_state.vetores = processar_e_indexar_pdf(arquivo)
            st.success("Documento indexado!")

    pergunta = st.text_input("Sua dúvida jurídica sobre este documento: Ex: Qual a fundamentação legal da condenação?")

    if pergunta:
        with st.spinner("Buscando nos autos..."):
            # 4. Busca os trechos mais relevantes (Similares à pergunta)
            documentos_relevantes = st.session_state.vetores.similarity_search(pergunta, k=3)
            contexto_filtrado = "\n\n".join([doc.page_content for doc in documentos_relevantes])

            # 5. Executa a Chain com o contexto específico
            prompt = PromptTemplate.from_template("""
            Você é um especialista jurídico. Use os trechos do processo abaixo para responder à pergunta.
            Se não encontrar a resposta no texto, diga que não há informações suficientes no documento.

            TRECHOS RELEVANTES: {contexto}

            PERGUNTA: {pergunta}
            """)

            llm = ChatOpenAI(model=modelo_selecionado, temperature=temperatura, api_key=api_key)
            chain = prompt | llm | StrOutputParser()
            
            resposta = chain.invoke({"contexto": contexto_filtrado, "pergunta": pergunta})
            st.subheader("Análise Detalhada:")
            st.write(resposta)

            with st.expander("Ver trechos originais utilizados"):
                st.write(contexto_filtrado)
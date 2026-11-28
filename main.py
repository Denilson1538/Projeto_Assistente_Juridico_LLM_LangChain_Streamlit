import os
import streamlit as st
from dotenv import load_dotenv
from pypdf import PdfReader
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter

# 1. Configuração inicial da página (deve ser o primeiro comando Streamlit)
st.set_page_config(page_title="Analista Jurídico", page_icon="⚖️", layout="wide")

# Carrega variáveis de ambiente
load_dotenv()
api_key = os.getenv("OPENAI_API_KEY")

# --- CARREGAMENTO DO CSS EXTERNO ---
def carregar_css(caminho_arquivo):
    with open(caminho_arquivo, encoding="utf-8") as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

carregar_css("style.css")

# --- FUNÇÕES DE INTELIGÊNCIA ---
def processar_e_indexar_pdfs(arquivos_pdf):
    texto_completo = ""
    for arquivo in arquivos_pdf:
        leitor = PdfReader(arquivo)
        texto_arquivo = "".join([p.extract_text() for p in leitor.pages if p.extract_text()])
        texto_completo += f"\n\n--- INÍCIO DO DOCUMENTO: {arquivo.name} ---\n{texto_arquivo}"

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )
    pedacos = text_splitter.split_text(texto_completo)

    embeddings = OpenAIEmbeddings(api_key=api_key)
    vectorstore = FAISS.from_texts(pedacos, embeddings)
    return vectorstore

def responder_pergunta(pergunta, modelo, temperatura):
    documentos_relevantes = st.session_state.vetores.similarity_search(pergunta, k=6)
    contexto_filtrado = "\n\n".join([doc.page_content for doc in documentos_relevantes])

    prompt = PromptTemplate.from_template("""
    Você é um especialista jurídico. Use os trechos dos processos abaixo para responder à pergunta.
    Se não encontrar a resposta no texto, diga que não há informações suficientes nos documentos.

    TRECHOS RELEVANTES: {contexto}

    PERGUNTA: {pergunta}
    """)

    llm = ChatOpenAI(model=modelo, temperature=temperatura, api_key=api_key)
    chain = prompt | llm | StrOutputParser()
    resposta = chain.invoke({"contexto": contexto_filtrado, "pergunta": pergunta})
    return resposta, contexto_filtrado

# --- INICIALIZAÇÃO DO ESTADO ---
if "mensagens" not in st.session_state:
    st.session_state.mensagens = []
if "arquivos_atuais" not in st.session_state:
    st.session_state.arquivos_atuais = []

# --- SIDEBAR (Upload de múltiplos PDFs e Parâmetros) ---
with st.sidebar:
    st.markdown("### ⚖️ Analista Jurídico")
    st.caption("Carregue os autos para iniciar a análise.")

    arquivos = st.file_uploader(
        "Upload dos PDFs (Acórdão, Petição...)",
        type="pdf",
        accept_multiple_files=True
    )

    if arquivos:
        nomes_atuais = sorted([a.name for a in arquivos])
        if st.session_state.arquivos_atuais != nomes_atuais:
            with st.spinner(f"Indexando {len(arquivos)} documento(s)..."):
                st.session_state.vetores = processar_e_indexar_pdfs(arquivos)
                st.session_state.arquivos_atuais = nomes_atuais
            st.success(f"{len(arquivos)} documento(s) indexado(s)!")
        else:
            st.info(f"{len(arquivos)} documento(s) ativo(s).")
    else:
        st.session_state.arquivos_atuais = []
        if "vetores" in st.session_state:
            del st.session_state.vetores

    st.markdown("---")
    temperatura = st.slider("Criatividade (Temperature)", 0.0, 1.0, 0.2)

# --- BARRA SUPERIOR (Seletor de Modelo + Novo Chat) ---
col_espaco, col_modelo, col_novo = st.columns([5.2, 2.2, 1.8])
with col_modelo:
    modelo_selecionado = st.selectbox(
        "Modelo",
        ["gpt-6-luna","gpt-4o-mini", "gpt-4o"],
        label_visibility="collapsed"
    )
with col_novo:
    if st.button("✨ Novo Chat", type="primary", use_container_width=True):
        st.session_state.mensagens = []
        st.rerun()

# --- ÁREA PRINCIPAL ---
pergunta_usuario = None

# Tela de boas-vindas (exibida quando não há histórico)
if len(st.session_state.mensagens) == 0:
    st.markdown('<div class="center-logo">❖</div>', unsafe_allow_html=True)
    st.markdown('<div class="welcome-sub">Olá 👋</div>', unsafe_allow_html=True)
    st.markdown('<div class="welcome-title">Como posso ajudar na análise?</div>', unsafe_allow_html=True)

    c1, c2, c3 = st.columns(3)
    with c1:
        if st.button("📘\n\nQual é a fundamentação legal principal da decisão?", use_container_width=True):
            pergunta_usuario = "Qual é a fundamentação legal principal da decisão?"
    with c2:
        if st.button("📑\n\nFaça um resumo dos pedidos e do resultado do processo.", use_container_width=True):
            pergunta_usuario = "Faça um resumo dos pedidos e do resultado do processo."
    with c3:
        if st.button("⚖️\n\nQuais são os prazos ou valores de condenação citados?", use_container_width=True):
            pergunta_usuario = "Quais são os prazos ou valores de condenação citados?"

# Histórico de mensagens
for msg in st.session_state.mensagens:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if "fontes" in msg and msg["fontes"]:
            with st.expander("Ver trechos originais utilizados"):
                st.write(msg["fontes"])

# Input fixo no rodapé
input_chat = st.chat_input("Pergunte qualquer coisa sobre os processos...")
if input_chat:
    pergunta_usuario = input_chat

# Processamento da pergunta
if pergunta_usuario:
    if "vetores" not in st.session_state:
        st.warning("⚠️ Por favor, carregue pelo menos um arquivo PDF na barra lateral antes de fazer uma pergunta.")
    else:
        st.session_state.mensagens.append({"role": "user", "content": pergunta_usuario})
        with st.chat_message("user"):
            st.markdown(pergunta_usuario)

        with st.chat_message("assistant"):
            with st.spinner("Buscando nos autos..."):
                resposta, fontes = responder_pergunta(pergunta_usuario, modelo_selecionado, temperatura)
                st.markdown(resposta)
                with st.expander("Ver trechos originais utilizados"):
                    st.write(fontes)

        st.session_state.mensagens.append({
            "role": "assistant",
            "content": resposta,
            "fontes": fontes
        })
        st.rerun()

# Aviso discreto
st.markdown(
    '<div class="disclaimer">O Analista Jurídico pode exibir informações imprecisas. Verifique sempre os trechos originais dos autos.</div>',
    unsafe_allow_html=True
)
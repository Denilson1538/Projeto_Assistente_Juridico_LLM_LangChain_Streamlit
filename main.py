import os
import re
import streamlit as st
from dotenv import load_dotenv
from pypdf import PdfReader
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.documents import Document
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter

# 1. Configuração inicial da página (deve ser o primeiro comando Streamlit)
st.set_page_config(page_title="Analista Jurídico", page_icon="⚖️", layout="wide")

# Carrega variáveis de ambiente
load_dotenv()
api_key = os.getenv("OPENAI_API_KEY")

# Perguntas frequentes padrão (usadas caso o modelo não retorne sugestões)
SUGESTOES_PADRAO = [
    "Quais são os principais riscos jurídicos identificados neste processo?",
    "Há algum prazo recursal ou obrigação de fazer pendente?",
    "Quais provas ou documentos foram citados como determinantes?"
]

# --- CARREGAMENTO DO CSS EXTERNO ---
def carregar_css(caminho_arquivo):
    with open(caminho_arquivo, encoding="utf-8") as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

carregar_css("style.css")

# --- FUNÇÕES DE INTELIGÊNCIA ---
def processar_e_indexar_pdfs(arquivos_pdf):
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )
    documentos = []

    for arquivo in arquivos_pdf:
        leitor = PdfReader(arquivo)
        for num_pagina, pagina in enumerate(leitor.pages, start=1):
            texto_pagina = pagina.extract_text()
            if texto_pagina:
                pedacos = text_splitter.split_text(texto_pagina)
                for pedaco in pedacos:
                    documentos.append(
                        Document(
                            page_content=pedaco,
                            metadata={
                                "source": arquivo.name,
                                "page": num_pagina
                            }
                        )
                    )

    embeddings = OpenAIEmbeddings(api_key=api_key)
    vectorstore = FAISS.from_documents(documentos, embeddings)
    return vectorstore

def responder_pergunta(pergunta, modelo, temperatura):
    arquivos_ativos = st.session_state.arquivos_atuais
    documentos_relevantes = []

    # Busca trechos equilibrados de CADA arquivo anexado
    k_por_arquivo = max(3, 8 // max(1, len(arquivos_ativos)))
    for nome_arquivo in arquivos_ativos:
        docs_arquivo = st.session_state.vetores.similarity_search(
            pergunta,
            k=k_por_arquivo,
            filter={"source": nome_arquivo}
        )
        documentos_relevantes.extend(docs_arquivo)

    # Identifica explicitamente o arquivo e a página em CADA trecho
    blocos_formatados = []
    for doc in documentos_relevantes:
        origem = doc.metadata.get("source", "Desconhecido")
        pagina = doc.metadata.get("page", "?")
        blocos_formatados.append(f"[ARQUIVO: {origem} | PÁGINA: {pagina}]\n{doc.page_content}")

    contexto_filtrado = "\n\n---\n\n".join(blocos_formatados)
    lista_arquivos = ", ".join(arquivos_ativos)

    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            """Você é um analista jurídico sênior especializado em revisão processual.
            Documentos anexados nesta conversa: {lista_arquivos}.
            Regras obrigatórias:
            1. Responda exclusivamente com base nos trechos fornecidos.
            2. Cada trecho começa com a etiqueta [ARQUIVO: nome | PÁGINA: X]. Use isso para distinguir rigorosamente um processo do outro.
            3. Sempre cite o nome do arquivo e a página ao mencionar fatos, datas, partes ou valores.
            4. Nunca misture informações de arquivos diferentes. Se a informação não constar em um documento, informe isso claramente.
            5. Ao final da sua resposta, adicione exatamente a linha `---SUGESTOES---` seguida de 3 perguntas curtas e frequentes que um advogado faria a seguir sobre este caso (uma por linha, sem explicações extras)."""
        ),
        (
            "human",
            """TRECHOS RELEVANTES DOS AUTOS:
            {contexto}

            PERGUNTA:
            {pergunta}"""
        )
    ])

    llm = ChatOpenAI(model=modelo, temperature=temperatura, api_key=api_key)
    chain = prompt | llm | StrOutputParser()
    resposta_bruta = chain.invoke({
        "lista_arquivos": lista_arquivos,
        "contexto": contexto_filtrado,
        "pergunta": pergunta
    })

    # Separa a resposta das sugestões geradas
    if "---SUGESTOES---" in resposta_bruta:
        partes = resposta_bruta.split("---SUGESTOES---", 1)
        resposta = partes[0].strip()
        linhas = [l.strip() for l in partes[1].strip().splitlines() if l.strip()]
        sugestoes = [re.sub(r"^[\d\-\*\.\)\s]+", "", l).strip() for l in linhas][:3]
    else:
        resposta = resposta_bruta.strip()
        sugestoes = SUGESTOES_PADRAO

    if not sugestoes:
        sugestoes = SUGESTOES_PADRAO

    # Escapa o cifrão ($) para o Streamlit não interpretar valores em R$ como fórmula LaTeX
    resposta = resposta.replace("$", "\\$")

    return resposta, contexto_filtrado, sugestoes

# --- INICIALIZAÇÃO DO ESTADO ---
if "mensagens" not in st.session_state:
    st.session_state.mensagens = []
if "arquivos_atuais" not in st.session_state:
    st.session_state.arquivos_atuais = []
if "sugestoes" not in st.session_state:
    st.session_state.sugestoes = []

# --- SIDEBAR (Upload de múltiplos PDFs, Modelo e Temperatura) ---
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
    modelo_selecionado = st.selectbox(
        "Modelo",
        ["gpt-6-luna", "gpt-4o-mini", "gpt-4o"]
    )
    temperatura = st.slider("Criatividade (Temperature)", 0.0, 1.0, 1.0)

# --- BARRA SUPERIOR (Apenas Novo Chat) ---
col_espaco, col_novo = st.columns([7.5, 1.8])
with col_novo:
    if st.button("✨ Novo Chat", type="primary", use_container_width=True):
        st.session_state.mensagens = []
        st.session_state.sugestoes = []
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

# Sugestões clicáveis após a última resposta
if len(st.session_state.mensagens) > 0 and st.session_state.sugestoes:
    st.caption("💡 Perguntas sugeridas:")
    for i, sug in enumerate(st.session_state.sugestoes):
        if st.button(f"↪ {sug}", key=f"sugestao_{len(st.session_state.mensagens)}_{i}"):
            pergunta_usuario = sug

# Input fixo no rodapé
input_chat = st.chat_input("Pergunte qualquer coisa sobre os processos...")
if input_chat:
    pergunta_usuario = input_chat

# Processamento da pergunta
if pergunta_usuario:
    if "vetores" not in st.session_state:
        st.warning("⚠️ Por favor, carregue pelo menos um arquivo PDF na barra lateral antes de fazer uma pergunta.")
    else:
        pergunta_exibicao = pergunta_usuario.replace("$", "\\$")
        st.session_state.mensagens.append({"role": "user", "content": pergunta_exibicao})
        with st.chat_message("user"):
            st.markdown(pergunta_exibicao)

        with st.chat_message("assistant"):
            with st.spinner("Buscando nos autos..."):
                resposta, fontes, sugestoes = responder_pergunta(
                    pergunta_usuario, modelo_selecionado, temperatura
                )
                st.markdown(resposta)
                with st.expander("Ver trechos originais utilizados"):
                    st.write(fontes)

        st.session_state.mensagens.append({
            "role": "assistant",
            "content": resposta,
            "fontes": fontes
        })
        st.session_state.sugestoes = sugestoes
        st.rerun()

# Aviso discreto
st.markdown(
    '<div class="disclaimer">O Analista Jurídico pode exibir informações imprecisas. Verifique sempre os trechos originais dos autos.</div>',
    unsafe_allow_html=True
)
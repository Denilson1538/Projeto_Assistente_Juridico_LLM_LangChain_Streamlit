import os
import re
import base64
from concurrent.futures import ThreadPoolExecutor, as_completed
import fitz  # PyMuPDF
import streamlit as st
from dotenv import load_dotenv
from pydantic import BaseModel, Field
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.documents import Document
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter

from auth import (
    inicializar_banco,
    autenticar_usuario,
    criar_usuario,
    listar_usuarios,
    excluir_usuario,
)

# 1. Configuração inicial da página (deve ser o primeiro comando Streamlit)
st.set_page_config(page_title="Analista Jurídico", page_icon="⚖️", layout="wide")

# Carrega variáveis de ambiente e inicializa o banco SQLite
load_dotenv()
api_key = os.getenv("OPENAI_API_KEY")
inicializar_banco()

MODELOS_TEMP_FIXA = {"gpt-6-luna"}

SUGESTOES_PADRAO = [
    "Quais são os principais riscos jurídicos identificados neste processo?",
    "Há algum prazo recursal ou obrigação de fazer pendente?",
    "Quais provas ou documentos foram citados como determinantes?"
]

# --- SCHEMA PYDANTIC PARA A FICHA RESUMO ---
class FichaProcesso(BaseModel):
    numero_processo: str = Field(description="Número do processo ou 'Não informado'")
    autor: str = Field(description="Nome do autor/requerente ou 'Não informado'")
    reu: str = Field(description="Nome do réu/requerido ou 'Não informado'")
    vara_comarca: str = Field(description="Vara, tribunal ou comarca ou 'Não informado'")
    valor_causa_ou_condenacao: str = Field(description="Valor da causa ou da condenação ou 'Não informado'")
    pedido_principal: str = Field(description="Resumo objetivo em 1 frase do pedido ou objeto principal")
    status_atual: str = Field(description="Fase/decisão mais recente identificada nos autos")

# --- CARREGAMENTO DO CSS EXTERNO ---
def carregar_css(caminho_arquivo):
    with open(caminho_arquivo, encoding="utf-8") as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

carregar_css("style.css")

# --- AUTENTICAÇÃO ---
def verificar_login():
    if st.session_state.get("autenticado", False):
        return True

    _, col_centro, _ = st.columns([1.2, 1.4, 1.2])
    with col_centro:
        st.markdown('<div class="center-logo">⚖️</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="welcome-title" style="font-size: 1.6rem; margin-bottom: 8px;">Analista Jurídico</div>',
            unsafe_allow_html=True
        )
        st.markdown(
            '<div class="welcome-sub" style="margin-bottom: 24px;">Faça login para acessar o sistema</div>',
            unsafe_allow_html=True
        )

        with st.form("form_login"):
            usuario = st.text_input("Usuário", placeholder="Digite seu usuário")
            senha = st.text_input("Senha", type="password", placeholder="Digite sua senha")
            entrar = st.form_submit_button("Entrar", type="primary", use_container_width=True)

            if entrar:
                perfil = autenticar_usuario(usuario.strip(), senha)
                if perfil:
                    st.session_state["autenticado"] = True
                    st.session_state["usuario_atual"] = usuario.strip()
                    st.session_state["perfil_atual"] = perfil
                    st.rerun()
                else:
                    st.error("Usuário ou senha incorretos.")

    return False

if not verificar_login():
    st.stop()

# --- FÁBRICA DE LLM (TRATA MODELOS COM TEMPERATURA FIXA) ---
def criar_llm(modelo, temperatura=0.0, streaming=False):
    temp_final = 1.0 if modelo in MODELOS_TEMP_FIXA else temperatura
    return ChatOpenAI(
        model=modelo,
        temperature=temp_final,
        api_key=api_key,
        streaming=streaming
    )

# --- FUNÇÕES DE INTELIGÊNCIA E OCR PARALELO VIA VISÃO ---
def transcrever_imagem_ocr(img_b64):
    llm_visao = ChatOpenAI(
        model="gpt-4o-mini",
        temperature=0.0,
        api_key=api_key,
        timeout=60,
        max_retries=2
    )
    mensagem = HumanMessage(
        content=[
            {
                "type": "text",
                "text": "Transcreva fielmente todo o texto desta página jurídica (números, datas, valores, nomes). Retorne apenas o texto, sem comentários."
            },
            {
                "type": "image_url",
                "image_url": {"url": f"data:image/jpeg;base64,{img_b64}"}
            }
        ]
    )
    return llm_visao.invoke([mensagem]).content

def processar_e_indexar_pdfs(arquivos_pdf):
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )
    documentos = []
    amostra_inicial = []

    barra = st.progress(0, text="Abrindo PDFs...")

    for arquivo in arquivos_pdf:
        arquivo.seek(0)
        pdf_bytes = arquivo.read()

        doc_fitz = fitz.open(stream=pdf_bytes, filetype="pdf")
        total_paginas = len(doc_fitz)

        textos_por_pagina = {}
        imagens_para_ocr = {}

        # 1ª passada: lê texto nativo ou gera imagem se a página for escaneada
        for i in range(total_paginas):
            num_pagina = i + 1
            barra.progress(
                num_pagina / total_paginas,
                text=f"Analisando {arquivo.name}: pág. {num_pagina}/{total_paginas}..."
            )
            pagina = doc_fitz.load_page(i)
            texto = (pagina.get_text("text") or "").strip()

            if len(texto) >= 30:
                textos_por_pagina[num_pagina] = texto
            else:
                pix = pagina.get_pixmap(dpi=120)
                imagens_para_ocr[num_pagina] = base64.b64encode(pix.tobytes("jpeg")).decode("utf-8")

        doc_fitz.close()

        # 2ª passada: OCR em paralelo apenas nas páginas escaneadas
        if imagens_para_ocr:
            concluidas = 0
            total_ocr = len(imagens_para_ocr)
            barra.progress(0, text=f"OCR em {arquivo.name}: 0/{total_ocr} páginas...")

            with ThreadPoolExecutor(max_workers=8) as executor:
                futuros = {
                    executor.submit(transcrever_imagem_ocr, img_b64): num_p
                    for num_p, img_b64 in imagens_para_ocr.items()
                }
                for futuro in as_completed(futuros):
                    num_p = futuros[futuro]
                    try:
                        textos_por_pagina[num_p] = futuro.result()
                    except Exception as e:
                        st.warning(f"Erro no OCR pág. {num_p} de {arquivo.name}: {e}")
                        textos_por_pagina[num_p] = ""
                    concluidas += 1
                    barra.progress(
                        concluidas / total_ocr,
                        text=f"OCR em {arquivo.name}: {concluidas}/{total_ocr} páginas..."
                    )

        # Monta os chunks na ordem correta das páginas
        for num_pagina in range(1, total_paginas + 1):
            texto_pagina = textos_por_pagina.get(num_pagina, "")
            if texto_pagina.strip():
                if num_pagina <= 2:
                    amostra_inicial.append(
                        f"[ARQUIVO: {arquivo.name} | PÁG {num_pagina}]\n{texto_pagina[:2000]}"
                    )
                for pedaco in text_splitter.split_text(texto_pagina):
                    documentos.append(
                        Document(
                            page_content=pedaco,
                            metadata={"source": arquivo.name, "page": num_pagina}
                        )
                    )

    barra.progress(1.0, text="Gerando vetores de busca (FAISS)...")

    if not documentos:
        barra.empty()
        return None, ""

    embeddings = OpenAIEmbeddings(api_key=api_key)
    vectorstore = FAISS.from_documents(documentos, embeddings)
    barra.empty()
    return vectorstore, "\n\n".join(amostra_inicial)

def gerar_ficha_resumo(amostra_texto, modelo):
    llm = criar_llm(modelo, temperatura=0.0)
    llm_estruturado = llm.with_structured_output(FichaProcesso)

    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "Extraia os dados processuais dos trechos abaixo. Se houver mais de um processo, resuma os dados principais de forma consolidada. Nunca invente dados ausentes."
        ),
        ("human", "{texto}")
    ])

    chain = prompt | llm_estruturado
    return chain.invoke({"texto": amostra_texto[:12000]})

def montar_historico_langchain(mensagens, limite=6):
    historico = []
    for msg in mensagens[-limite:]:
        if msg["role"] == "user":
            historico.append(HumanMessage(content=msg["content"]))
        else:
            historico.append(AIMessage(content=msg["content"]))
    return historico

def reescrever_pergunta_com_memoria(pergunta, historico_lc, modelo):
    if not historico_lc:
        return pergunta

    llm = criar_llm(modelo, temperatura=0.0)
    prompt_reescrita = ChatPromptTemplate.from_messages([
        (
            "system",
            "Com base no histórico da conversa, reescreva a última pergunta do usuário para que ela seja totalmente autossuficiente para busca em documentos jurídicos. Se a pergunta já for clara e independente, devolva-a exatamente como está. Não responda à pergunta."
        ),
        MessagesPlaceholder("chat_history"),
        ("human", "{pergunta}")
    ])
    chain = prompt_reescrita | llm | StrOutputParser()
    return chain.invoke({"chat_history": historico_lc, "pergunta": pergunta}).strip()

def buscar_contexto_equilibrado(pergunta_busca):
    arquivos_ativos = st.session_state.arquivos_atuais
    documentos_relevantes = []

    k_por_arquivo = max(3, 8 // max(1, len(arquivos_ativos)))
    for nome_arquivo in arquivos_ativos:
        docs_arquivo = st.session_state.vetores.similarity_search(
            pergunta_busca,
            k=k_por_arquivo,
            filter={"source": nome_arquivo}
        )
        documentos_relevantes.extend(docs_arquivo)

    blocos_formatados = []
    for doc in documentos_relevantes:
        origem = doc.metadata.get("source", "Desconhecido")
        pagina = doc.metadata.get("page", "?")
        blocos_formatados.append(f"[ARQUIVO: {origem} | PÁGINA: {pagina}]\n{doc.page_content}")

    return "\n\n---\n\n".join(blocos_formatados)

def criar_stream_resposta(pergunta, contexto_filtrado, historico_lc, modelo, temperatura):
    lista_arquivos = ", ".join(st.session_state.arquivos_atuais)

    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            """Você é um analista jurídico sênior especializado em revisão processual.
            Documentos anexados nesta conversa: {lista_arquivos}.
            Regras obrigatórias:
            1. Responda exclusivamente com base nos trechos fornecidos e no histórico da conversa.
            2. Cada trecho começa com a etiqueta [ARQUIVO: nome | PÁGINA: X]. Use isso para distinguir rigorosamente um processo do outro.
            3. Sempre cite o nome do arquivo e a página ao mencionar fatos, datas, partes ou valores.
            4. Nunca misture informações de arquivos diferentes. Se a informação não constar em um documento, informe isso claramente."""
        ),
        MessagesPlaceholder("chat_history"),
        (
            "human",
            """TRECHOS RELEVANTES DOS AUTOS:
            {contexto}

            PERGUNTA:
            {pergunta}"""
        )
    ])

    llm = criar_llm(modelo, temperatura=temperatura, streaming=True)
    chain = prompt | llm | StrOutputParser()

    for chunk in chain.stream({
        "lista_arquivos": lista_arquivos,
        "chat_history": historico_lc,
        "contexto": contexto_filtrado,
        "pergunta": pergunta
    }):
        # Escapa o $ em tempo real para o Streamlit não renderizar R$ como LaTeX
        yield chunk.replace("$", "\\$")

def gerar_sugestoes_followup(pergunta, resposta, modelo):
    try:
        llm = criar_llm(modelo, temperatura=0.3)
        prompt = ChatPromptTemplate.from_messages([
            (
                "system",
                "Gere exatamente 3 perguntas curtas e práticas que um advogado faria a seguir com base na pergunta e na resposta abaixo. Retorne apenas as 3 perguntas, uma por linha, sem numeração ou texto extra."
            ),
            ("human", "PERGUNTA: {pergunta}\n\nRESPOSTA: {resposta}")
        ])
        chain = prompt | llm | StrOutputParser()
        bruto = chain.invoke({"pergunta": pergunta, "resposta": resposta[:2000]})
        linhas = [re.sub(r"^[\d\-\*\.\)\s]+", "", l).strip() for l in bruto.splitlines() if l.strip()]
        return linhas[:3] if linhas else SUGESTOES_PADRAO
    except Exception:
        return SUGESTOES_PADRAO

# --- INICIALIZAÇÃO DO ESTADO ---
if "mensagens" not in st.session_state:
    st.session_state.mensagens = []
if "arquivos_atuais" not in st.session_state:
    st.session_state.arquivos_atuais = []
if "sugestoes" not in st.session_state:
    st.session_state.sugestoes = []
if "ficha_resumo" not in st.session_state:
    st.session_state.ficha_resumo = None
if "pagina_atual" not in st.session_state:
    st.session_state.pagina_atual = "chat"

# --- SIDEBAR (Modelo, Temperatura, Upload de PDFs, Navegação Admin e Logout) ---
with st.sidebar:
    st.markdown("### ⚖️ Analista Jurídico")
    st.caption("Carregue os autos para iniciar a análise.")

    modelo_selecionado = st.selectbox(
        "Modelo",
        ["gpt-6-luna", "gpt-4o-mini", "gpt-4o"]
    )

    if modelo_selecionado in MODELOS_TEMP_FIXA:
        temperatura = 1.0
        st.slider(
            "Criatividade (Temperature)",
            0.0, 1.0, 1.0,
            disabled=True,
            help="Este modelo usa temperatura fixa em 1.0."
        )
    else:
        temperatura = st.slider("Criatividade (Temperature)", 0.0, 1.0, 0.2)

    st.markdown("---")
    arquivos = st.file_uploader(
        "Upload dos PDFs (Acórdão, Petição...)",
        type="pdf",
        accept_multiple_files=True
    )

    if arquivos:
        nomes_atuais = sorted([a.name for a in arquivos])
        if st.session_state.arquivos_atuais != nomes_atuais:
            with st.spinner(f"Indexando {len(arquivos)} documento(s) e gerando ficha..."):
                vetores, amostra = processar_e_indexar_pdfs(arquivos)
                if vetores is None:
                    st.error("Não foi possível extrair texto dos PDFs enviados (mesmo com OCR).")
                    st.session_state.arquivos_atuais = []
                    st.session_state.ficha_resumo = None
                else:
                    st.session_state.vetores = vetores
                    st.session_state.arquivos_atuais = nomes_atuais
                    try:
                        st.session_state.ficha_resumo = gerar_ficha_resumo(amostra, modelo_selecionado)
                    except Exception:
                        st.session_state.ficha_resumo = None
                    st.success(f"{len(arquivos)} documento(s) indexado(s)!")
        else:
            st.info(f"{len(arquivos)} documento(s) ativo(s).")
    else:
        st.session_state.arquivos_atuais = []
        st.session_state.ficha_resumo = None
        if "vetores" in st.session_state:
            del st.session_state.vetores

    # Botão de navegação exclusivo para administradores
    if st.session_state.get("perfil_atual") == "admin":
        st.markdown("---")
        if st.session_state.pagina_atual == "chat":
            if st.button("⚙️ Gerenciar Usuários", use_container_width=True):
                st.session_state.pagina_atual = "usuarios"
                st.rerun()
        else:
            if st.button("💬 Voltar ao Chat", use_container_width=True):
                st.session_state.pagina_atual = "chat"
                st.rerun()

    st.markdown("---")
    st.caption(f"👤 Conectado como: **{st.session_state.get('usuario_atual', '')}**")
    if st.button("🚪 Sair", use_container_width=True):
        st.session_state.clear()
        st.rerun()

# --- PÁGINA DEDICADA: GERENCIAR USUÁRIOS (APENAS ADMIN) ---
if st.session_state.pagina_atual == "usuarios" and st.session_state.get("perfil_atual") == "admin":
    col_titulo, col_voltar = st.columns([6, 2])
    with col_titulo:
        st.markdown("## ⚙️ Gerenciar Usuários")
    with col_voltar:
        if st.button("← Voltar ao Chat", use_container_width=True):
            st.session_state.pagina_atual = "chat"
            st.rerun()

    st.markdown("---")
    col_form, col_lista = st.columns([1.1, 1.2], gap="large")

    with col_form:
        st.markdown("#### Cadastrar novo usuário")
        with st.form("form_novo_usuario", clear_on_submit=True):
            novo_user = st.text_input("Novo usuário", placeholder="Ex: maria.silva")
            nova_senha = st.text_input("Senha", type="password", placeholder="Digite a senha")
            novo_perfil = st.selectbox("Perfil", ["usuario", "admin"])
            if st.form_submit_button("Cadastrar", type="primary", use_container_width=True):
                ok, msg = criar_usuario(novo_user, nova_senha, novo_perfil)
                if ok:
                    st.success(msg)
                    st.rerun()
                else:
                    st.error(msg)

    with col_lista:
        st.markdown("#### Usuários cadastrados")
        for uname, uperfil in listar_usuarios():
            c_nome, c_del = st.columns([4, 1], vertical_alignment="center")
            c_nome.markdown(f"**{uname}** — `{uperfil}`")
            if uname != st.session_state.get("usuario_atual"):
                if c_del.button("🗑️", key=f"del_{uname}", help=f"Excluir {uname}"):
                    excluir_usuario(uname)
                    st.rerun()
            else:
                c_del.caption("você")

    st.stop()

# --- BARRA SUPERIOR (Apenas Novo Chat) ---
col_espaco, col_novo = st.columns([7.5, 1.8])
with col_novo:
    if st.button("✨ Novo Chat", type="primary", use_container_width=True):
        st.session_state.mensagens = []
        st.session_state.sugestoes = []
        st.rerun()

# --- FICHA RESUMO AUTOMÁTICA (exibida quando há PDF carregado) ---
if st.session_state.ficha_resumo:
    ficha = st.session_state.ficha_resumo
    with st.expander("📋 Ficha Resumo Automática dos Autos", expanded=False):
        f1, f2 = st.columns(2)
        with f1:
            st.markdown(f"**Processo:** {ficha.numero_processo}")
            st.markdown(f"**Autor:** {ficha.autor}")
            st.markdown(f"**Réu:** {ficha.reu}")
        with f2:
            st.markdown(f"**Vara / Comarca:** {ficha.vara_comarca}")
            st.markdown(f"**Valor:** {ficha.valor_causa_ou_condenacao.replace('$', '\\$')}")
            st.markdown(f"**Status:** {ficha.status_atual}")
        st.markdown(f"**Objeto / Pedido Principal:** {ficha.pedido_principal.replace('$', '\\$')}")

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

# Processamento da pergunta com Memória + Streaming
if pergunta_usuario:
    if "vetores" not in st.session_state:
        st.warning("⚠️ Por favor, carregue pelo menos um arquivo PDF na barra lateral antes de fazer uma pergunta.")
    else:
        historico_lc = montar_historico_langchain(st.session_state.mensagens)

        pergunta_exibicao = pergunta_usuario.replace("$", "\\$")
        st.session_state.mensagens.append({"role": "user", "content": pergunta_exibicao})
        with st.chat_message("user"):
            st.markdown(pergunta_exibicao)

        with st.chat_message("assistant"):
            with st.spinner("Consultando autos..."):
                pergunta_busca = reescrever_pergunta_com_memoria(
                    pergunta_usuario, historico_lc, modelo_selecionado
                )
                fontes = buscar_contexto_equilibrado(pergunta_busca)

            resposta_completa = st.write_stream(
                criar_stream_resposta(
                    pergunta_usuario, fontes, historico_lc, modelo_selecionado, temperatura
                )
            )

            with st.expander("Ver trechos originais utilizados"):
                st.write(fontes)

        sugestoes = gerar_sugestoes_followup(pergunta_usuario, resposta_completa, modelo_selecionado)

        st.session_state.mensagens.append({
            "role": "assistant",
            "content": resposta_completa,
            "fontes": fontes
        })
        st.session_state.sugestoes = sugestoes
        st.rerun()

# Aviso discreto
st.markdown(
    '<div class="disclaimer">O Analista Jurídico pode exibir informações imprecisas. Verifique sempre os trechos originais dos autos.</div>',
    unsafe_allow_html=True
)
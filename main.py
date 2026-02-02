import streamlit as st
from langchain_openai import ChatOpenAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from pypdf import PdfReader
from dotenv import load_dotenv
import os

# 1. Configuração inicial (deve ser a primeira linha de comando Streamlit)
st.set_page_config(page_title="Analista Jurídico", layout="wide")

# Carrega variáveis de ambiente
load_dotenv()
api_key = os.getenv("OPENAI_API_KEY")

# 2. Funções de suporte com Cache para performance
@st.cache_data
def processar_pdf(arquivo_enviado):
    try:
        leitor = PdfReader(arquivo_enviado)
        texto = ""
        for pagina in leitor.pages:
            conteudo = pagina.extract_text()
            if conteudo:
                texto += conteudo
        return texto
    except Exception as e:
        return f"Erro ao ler PDF: {e}"

# 3. Interface Principal
st.title("⚖️ Especialista Jurídico IA")
st.markdown("---")

# Sidebar para configurações
with st.sidebar:
    st.header("Configurações")
    modelo_selecionado = st.selectbox("Modelo", ["gpt-3.5-turbo", "gpt-4-turbo"])
    temperatura = st.slider("Criatividade (Temperature)", 0.0, 1.0, 0.2)

# Área de Upload
arquivo = st.file_uploader("Arraste seu PDF (Acórdão, Petição, etc.)", type="pdf")

if arquivo:
    with st.status("Processando documento...", expanded=False) as status:
        texto_extraido = processar_pdf(arquivo)
        status.update(label="Documento lido com sucesso!", state="complete")
    
    pergunta = st.text_area("O que deseja analisar?", placeholder="Ex: Qual a fundamentação legal da condenação?")

    if st.button("Analisar"):
        if not api_key:
            st.error("Chave API não encontrada. Verifique seu arquivo .env")
        else:
            with st.spinner("Aguardando resposta da IA..."):
                # Setup LangChain
                prompt = PromptTemplate.from_template("""
                Você é um especialista jurídico sênior. Analise o documento abaixo:
                
                CONTEÚDO: {contexto}
                
                PERGUNTA: {pergunta}
                """)
                
                llm = ChatOpenAI(model=modelo_selecionado, temperature=temperatura, api_key=api_key)
                chain = prompt | llm | StrOutputParser()
                
                try:
                    resposta = chain.invoke({"contexto": texto_extraido[:10000], "pergunta": pergunta}) # Limite de 10k chars para teste
                    st.subheader("Análise Detalhada")
                    st.info(resposta)
                except Exception as e:
                    st.error(f"Erro na chamada da OpenAI: {e}")
else:
    st.info("Aguardando upload de arquivo para iniciar.")
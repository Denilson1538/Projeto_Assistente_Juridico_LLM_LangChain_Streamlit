# Analista Jurídico Inteligente (RAG)
Este projeto é uma aplicação de **Inteligência Artificial Generativa** desenvolvida para auxiliar na análise de documentos jurídicos complexos, como acórdãos e petições. Utilizando a técnica de **RAG (Retrieval-Augmented Generation)**, o sistema é capaz de ler arquivos PDF e responder a perguntas baseando-se estritamente no conteúdo fornecido.

## Tecnologias e Frameworks
Como parte de um stack moderno de **Data Science e IA**, este projeto utiliza:
* **Python**: Linguagem base para análise de dados e automação.
* **LangChain**: Framework para orquestração de LLMs e cadeias de pensamento.
* **Streamlit**: Interface web para visualização e interação em tempo real.
* **OpenAI Embeddings**: Transformação de texto em vetores para busca semântica.
* **FAISS**: Banco de dados vetorial (Vector Store) para busca de similaridade eficiente.
* **PyPDF**: Extração e processamento de texto de arquivos PDF.

## Arquitetura do Sistema
O fluxo de dados segue os princípios de **Big Data e Analytics**:
1. **Ingestão**: Carregamento do PDF através da interface Streamlit.
2. **Fragmentação (Chunking)**: Divisão do texto usando `RecursiveCharacterTextSplitter` para manter o contexto semântico.
3. **Indexação**: Criação de vetores numéricos que representam o significado dos parágrafos.
4. **Recuperação**: Busca dos trechos mais relevantes do documento com base na pergunta do usuário.
5. **Geração**: A IA processa os trechos encontrados e formula uma resposta técnica como um especialista jurídico.

## Pré-requisitos
Certifique-se de ter as seguintes bibliotecas instaladas no seu ambiente:

pip install streamlit langchain langchain-openai langchain-community pypdf faiss-cpu python-dotenv

Você também precisará de um arquivo .env configurado com sua chave:
OPENAI_API_KEY=sua_chave_aqui

## Como Executar
No terminal, dentro da pasta do projeto App_LangChain, execute:
streamlit run main.py






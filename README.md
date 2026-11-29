# Analista Jurídico Inteligente (RAG)

Aplicação de **Inteligência Artificial Generativa** desenvolvida para auxiliar profissionais do Direito na revisão, análise e comparação de processos e peças jurídicas (petições iniciais, contestações, sentenças e acórdãos).

Utilizando **RAG (Retrieval-Augmented Generation)** com memória de conversa, suporte a múltiplos PDFs, OCR paralelo para documentos escaneados e controle de acesso por perfil, o sistema responde exclusivamente com base nos autos anexados, citando sempre o **arquivo** e a **página** de origem.

---

## Funcionalidades Principais

- **Análise Multi-PDF com Recuperação Equilibrada:** Permite subir vários processos ou peças simultaneamente. A busca vetorial aplica filtros por documento (`metadata`), garantindo contexto balanceado e evitando mistura de informações entre processos distintos.
- **Citação Rigorosa de Fontes:** Toda resposta referencia explicitamente o nome do arquivo e o número da página, com um painel expansível para auditoria dos trechos originais utilizados.
- **OCR Paralelo para PDFs Escaneados:** Leitura nativa em alta velocidade via **PyMuPDF (`fitz`)**. Caso uma página seja digitalizada (imagem sem texto selecionável), o sistema aciona automaticamente um fallback de OCR em paralelo (`ThreadPoolExecutor`) usando visão computacional (`gpt-4o-mini`) com barra de progresso em tempo real.
- **Ficha Resumo Automática (Structured Outputs):** Ao indexar os documentos, o sistema extrai automaticamente — via **Pydantic** — um cartão consolidado com número do processo, autor, réu, vara/comarca, valor da causa/condenação, pedido principal e status atual.
- **Memória de Conversa (*History-Aware RAG*):** Reescreve perguntas dependentes de contexto (ex.: *"E qual o prazo disso?"*) antes de consultar o banco vetorial, mantendo a continuidade da análise.
- **Respostas em Streaming e Sugestões de Follow-up:** Renderização de texto em tempo real (`st.write_stream`) seguida por 3 sugestões clicáveis de próximas perguntas jurídicas relevantes ao caso.
- **Seleção de Modelos:** Suporte a `gpt-6-luna`, `gpt-4o-mini` e `gpt-4o`, com ajuste automático de temperatura para modelos de temperatura fixa.
- **Autenticação e Gestão de Usuários (SQLite):** Tela de login com senhas protegidas por hash **PBKDF2-SHA256 + salt aleatório** (`hmac.compare_digest`), perfis de acesso (`admin` e `usuario`) e uma página dedicada para administradores cadastrarem e removerem contas.

---

## Tecnologias e Frameworks

- **Python 3.10+**
- **Streamlit:** Interface web interativa com tema customizado (`style.css` + `.streamlit/config.toml`).
- **LangChain (`langchain-openai`, `langchain-community`, `langchain-core`):** Orquestração de prompts, histórico, streaming e cadeias RAG.
- **OpenAI API:** Modelos de linguagem/visão (`gpt-6-luna`, `gpt-4o-mini`, `gpt-4o`) e `OpenAIEmbeddings`.
- **FAISS:** Banco de dados vetorial em memória para busca semântica com filtragem por metadados.
- **PyMuPDF (`fitz`):** Extração de texto de alta performance e renderização de páginas escaneadas para OCR.
- **Pydantic:** Extração estruturada de dados processuais para a Ficha Resumo.
- **SQLite3 / Hashlib / HMAC:** Persistência local de usuários e autenticação segura (bibliotecas nativas do Python).

---

## Arquitetura do Sistema

1. **Autenticação (`auth.py`):** Valida credenciais no banco `usuarios.db` e controla o acesso à página de gerenciamento de usuários para perfis `admin`.
2. **Ingestão e OCR (`main.py`):** Os PDFs são lidos via `fitz`. Páginas com texto nativo são extraídas diretamente; páginas escaneadas são convertidas em JPEG (120 DPI) e transcritas em paralelo via `ThreadPoolExecutor`.
3. **Fragmentação e Indexação:** O texto é dividido com `RecursiveCharacterTextSplitter` (`chunk_size=1000`, `chunk_overlap=200`), enriquecido com metadados (`source` e `page`) e indexado no **FAISS**.
4. **Extração Estruturada:** As primeiras páginas de cada arquivo alimentam um schema Pydantic (`FichaProcesso`) para gerar a Ficha Resumo.
5. **Recuperação com Memória:** A pergunta do usuário é reescrita com base nas últimas interações e usada em buscas equilibradas por arquivo no FAISS.
6. **Geração em Streaming:** O LLM gera a resposta em tempo real vinculada estritamente aos trechos recuperados e sugere as próximas perguntas.


# Pré-requisitos e Instalação

##Clone o repositório e crie um ambiente virtual:
python -m venv .venv
# Windows:
.venv\Scripts\activate
# Linux/macOS:
source .venv/bin/activate

## Instale as dependências:
pip install streamlit langchain langchain-openai langchain-community langchain-text-splitters faiss-cpu pymupdf pydantic python-dotenv

## Configure o arquivo .env na raiz do projeto:
OPENAI_API_KEY=sua_chave_openai_aqui
APP_USER=admin
APP_PASSWORD=sua_senha_segura

## Proteja arquivos sensíveis no .gitignore:
.env
usuarios.db
.venv/
__pycache__/

# Como Executar:
streamlit run main.py

---

## Estrutura do Projeto

```text
Projeto_Assistente_Juridico_LLM_LangChain_Streamlit/
├── .streamlit/
│   └── config.toml        # Configuração do tema claro nativo do Streamlit
├── auth.py                # Autenticação, hash de senhas e CRUD de usuários (SQLite)
├── main.py                # Aplicação principal Streamlit + pipeline RAG/OCR
├── style.css              # Estilização customizada da interface
├── .env                   # Variáveis de ambiente (não versionar)
├── .gitignore             # Ignora .env, usuarios.db e .venv
├── usuarios.db            # Banco SQLite criado automaticamente na 1ª execução
└── README.md


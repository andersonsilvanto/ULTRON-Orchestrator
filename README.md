# ULTRON — Multi-Agent Orchestrator

ULTRON é a identidade conversacional da Blue Print API: um assistente orquestrador analítico, objetivo e proativo, estritamente subordinado às políticas de classe de dados, Gates de segurança e aprovação humana. O Gateway usa **FastAPI**, **Pydantic v2** e **LiteLLM** para rotear chamadas entre provedores locais e cloud elegíveis.

---

## 📋 Visão Geral

O **Blue Print API** atua como um gateway corporativo unificado para LLMs (Large Language Models), oferecendo:
- **Roteamento Inteligente por Alias**: Mapeamento abstrato de modelos (`rapido`, `raciocinio`, `local`) resolvidos dinamicamente para o backend mais adequado.
- **Segurança e Camada de Acesso**: Autenticação robusta via Bearer Token (`GATEWAY_API_KEY`) validada por comparação segura de *hashes* (`secrets.compare_digest`).
- **Classificação de Dados (*Data Classes*)**: Suporte a dados `public`, `internal` e `private`, aplicando restrições rígidas (ex: dados privados são restritos exclusivamente a provedores locais em loopback como Ollama).
- **Resiliência e Fallback por Tiers**: Classificação de provedores por níveis de confiabilidade e desempenho (`T1`, `T2`, `T3`).
- **Suporte a Streaming e Ferramentas**: Compatibilidade com padrão OpenAI para chat completions, streaming SSE (*Server-Sent Events*) e tool calling / function calling.
- **Identidade ULTRON**: Conversa por texto e voz, memória local em camadas e ações sempre subordinadas à confirmação humana.

---

## 🏗️ Arquitetura e Estrutura de Pastas

O projeto segue uma arquitetura modular em Python, separando regras de roteamento, validação de esquemas, configuração e segurança:

```text
Blue_Print_API/
├── app/
│   ├── __init__.py          # Pacote principal da aplicação
│   ├── main.py              # Ponto de entrada FastAPI, chat, voz e health
│   ├── assistant/
│   │   ├── contracts.py     # Contratos Pydantic para sessão, fatos e ações
│   │   ├── memory.py        # Memória de sessão SQLite e fatos aprovados
│   │   ├── service.py       # Persona, roteamento seguro e confirmação de ações
│   │   ├── tools.py         # Catálogo de ferramentas de leitura e ações pendentes
│   │   └── voice.py         # STT local opcional e integração TTS gratuita
│   ├── gateway.py           # Seleção comum de provedores, cotas e invocação resiliente
│   ├── models_config.py     # Esquemas Pydantic para validação de modelos e configuração
│   ├── routing.py           # Lógica de resolução de aliases e seleção de provedores
│   ├── resilience.py        # Retentativas, backoff, cooldown e seleção resiliente
│   ├── quota.py             # Contadores atômicos de RPM/RPD e limites por modelo
│   ├── evaluator.py         # Avaliação sob demanda sem executar código gerado
│   ├── security.py          # Middleware e dependências de autenticação (Bearer Token)
│   ├── pipeline/
│   │   ├── contracts.py     # Contratos Pydantic das tarefas, Gates e propostas de diff
│   │   ├── supervisor.py    # Máquina de estados persistente e orquestração do pipeline
│   │   ├── gate1_spec.py    # Gate 1: especificação estruturada
│   │   ├── gate2_coder.py   # Gate 2: proposta de código em dry-run
│   │   ├── gate3_qa.py      # Gate 3: QA estático e sandbox isolado
│   │   └── gate4_docs.py    # Gate 4: documentação verificável
│   ├── telemetry/
│   │   ├── __init__.py
│   │   └── store.py         # SQLite allowlist para metadados operacionais
│   ├── paths.py             # Separação de recursos e dados persistentes desktop
│   ├── cli.py               # Terminal interativo para o Gateway local
│   └── ui/
│       └── index.html       # Painel local autocontido, sem Node/npm
├── tools/
│   ├── guardrails.py        # Allowlist de domínios/apps e classificação de ações
│   ├── registry.py          # Registro tipado e schemas de function calling
│   ├── skills_config.py     # Validação da allowlist local
│   ├── windows_actions.py   # Ações seguras de navegador, métricas e volume
│   └── windows_automation.py # Automação Windows, allowlist e telemetria
├── rag/
│   ├── embeddings.py        # Embeddings locais via Ollama
│   ├── indexer.py           # Indexador CLI legado para ChromaDB persistido
│   └── local_rag.py         # Embeddings Ollama e busca incremental com LanceDB
├── scripts/
│   ├── build_exe.ps1
│   ├── iniciar_orquestradora.bat
│   └── iniciar_orquestradora.ps1
├── launcher_desktop.py      # Inicialização do backend e abertura do HUD no Windows
├── config/
│   ├── models.yaml          # Configuração YAML central de aliases e provedores de IA
│   └── skills.yaml          # Allowlist de domínios, apps e ações locais
├── tests/
│   ├── test_chat.py         # Testes automatizados para endpoints de chat/completions
│   ├── test_health.py       # Testes automatizados para checagem de saúde e segurança
│   ├── test_telemetry.py    # Testes de privacidade e persistência SQLite
│   ├── test_resilience.py   # Retentativas, fallback e cooldown
│   ├── test_quota_evaluator.py # Cotas e avaliador de provedores
│   ├── test_pipeline_gate1.py  # Contratos, Gate 1 e evidências da Supervisora
│   ├── test_pipeline_gate2.py  # Escopo, diffs dry-run e endpoint do pipeline
│   ├── test_pipeline_gate3.py  # QA estático e sandbox isolado
│   ├── test_pipeline_gate4.py  # Documentação e aprovação humana
│   ├── test_ui_dashboard.py    # Interface, histórico e failover por credencial
│   └── test_cli_launcher.py    # CLI, launcher e organização documental
├── docs/
│   ├── INDEX.md              # Índice documental
│   ├── desktop-distribution.md # Empacotamento desktop onefile
│   └── Documento_Consolidado_Orquestradora_Multiagente_v3_2.pdf
├── requirements-dev.lock    # Dependências fixadas do projeto (Lockfile)
├── .env.example             # Exemplo de variáveis de ambiente
└── README.md                # Documentação oficial do projeto
```

---

## 🚀 Tecnologias Utilizadas

- **Python 3.10+** (Testado em ambiente Python 3.15)
- **FastAPI**: Framework web assíncrono de alta performance para construção de APIs.
- **Pydantic v2**: Validação rigorosa de dados e gerenciamento de configurações tipadas.
- **LiteLLM**: Camada de abstração e unificação para chamadas a dezenas de provedores de LLM.
- **Uvicorn**: Servidor ASGI de produção.
- **Pytest**: Suite de testes automatizados com cobertura via `TestClient`.
- **PyYAML**: Leitura e validação de configurações estruturadas.

---

## ⚙️ Pré-requisitos

- **Python 3.10 ou superior** instalado no sistema.
- **Gerenciador de ambiente virtual** (`venv`).
- Provedor de LLM configurado (ex: Ollama rodando localmente em `http://127.0.0.1:11434` para o modelo `llama3.1:8b`).

---

## 🛠️ Instalação e Configuração Local

1. **Clone o repositório**:
   ```bash
   git clone https://github.com/andersonsilvanto/Blue_Print_API.git
   cd Blue_Print_API
   ```
2. **Crie e ative um ambiente virtual**:
   ```bash
   python -m venv .venv
   # No Windows (PowerShell):
   .\.venv\Scripts\Activate.ps1
   # No Windows (Git Bash / MSYS):
   source .venv/Scripts/activate
   # No Linux / macOS:
   source .venv/bin/activate

3. **Instale as dependências**:
   ```bash
   pip install -r requirements.txt
   ```

4. **Configure as variáveis de ambiente**:
   Copie o arquivo de exemplo `.env.example` para `.env` e ajuste os valores:
   ```bash
   cp .env.example .env
   ```
   Exemplo de conteúdo para o `.env`:
   ```env
   GATEWAY_API_KEY=sua-chave-secreta-aqui
   GEMINI_API_KEY=
   GROQ_API_KEY=
   SAMBANOVA_API_KEY=
   OPENROUTER_API_KEY=
   TELEMETRY_RETENTION_DAYS=30
   ASSISTANT_MEMORY_WINDOW_MESSAGES=12
   ASSISTANT_MEMORY_RETENTION_DAYS=30
   VOICE_TTS_ENGINE=edge_tts
   VOICE_TTS_NAME=pt-BR-AntonioNeural
   VOICE_STT_ENGINE=browser
   PROVIDER_MAX_ATTEMPTS=4
   PROVIDER_FAILURE_THRESHOLD=3
   PROVIDER_COOLDOWN_SECONDS=30
   PROVIDER_BACKOFF_BASE_SECONDS=0.5
   PROVIDER_BACKOFF_MAX_SECONDS=8
   ```
   A telemetria é removida automaticamente na inicialização quando ultrapassa o prazo configurado (30 dias por padrão).
   As chamadas ao provedor tentam até quatro candidatos, respeitam `Retry-After` para HTTP 429 e aplicam backoff exponencial com jitter para falhas transitórias. Provedores com falhas consecutivas entram em cooldown temporário; esses limites podem ser ajustados pelas variáveis acima. As chaves cloud são opcionais: se vazias ou ausentes, o Gateway ignora o candidato sem revelar a variável nem tentar chamá-lo. Ollama local não exige chave.

   O assistente mantém as últimas 12 mensagens por sessão em `data/assistant_memory.sqlite3`, com retenção configurável de 30 dias. Fatos de longo prazo só são gravados após aprovação explícita e ficam em `.context/memory/facts.json`, diretório ignorado pelo Git. Classes de dados `private` e sessões que já contiveram dados privados usam somente o alias local e falham fechadas se Ollama não estiver elegível. Ferramentas de leitura são executadas automaticamente; gravação de fatos e criação de tarefas do Pipeline geram ações pendentes que exigem confirmação.

   O chat do assistente aceita schemas de function calling do catálogo `tools/`, executa até três chamadas de ferramenta por turno e persiste respostas `role=tool` com seus `tool_call_id` no SQLite. O status transitório `EXECUTING_TOOL` pode ser consultado em `/api/assistant/status/{session_id}` e é exibido pelo HUD.

   O RAG principal usa LanceDB em `data/vectordb/` e fica ativo por padrão (`rag.enabled` em `config/models.yaml`). Instale o modelo com `ollama pull nomic-embed-text` e indexe uma pasta pelo card **RAG local · LanceDB** no HUD; o estado do índice também está disponível em `GET /rag/status`. A indexação é incremental, percorre `.py`, `.kt`, `.java`, `.md`, `.yaml` e `.txt`, e ignora diretórios de dependências e build. Se Ollama estiver offline, o chat continua sem contexto recuperado. O antigo comando `python -m rag.indexer --path <diretorio>` continua disponível para o índice ChromaDB em `data/vector_store/`.

   No Python 3.15, instale as dependências do lock com `python -m pip install --no-deps -r requirements.txt`: o ChromaDB declara uma dependência no ONNX Runtime que não está disponível para essa versão; os fluxos de RAG deste projeto usam embeddings do Ollama.

   As ferramentas locais do Windows são limitadas por `config/skills.yaml`. `open_app` só inicia aliases configurados, sem shell; `open_url` só abre domínios allowlisted, e `search_youtube` monta uma URL de resultados codificada. `get_system_telemetry` fornece CPU, RAM, disco e bateria como tool-call e em `GET /system/telemetry`; o HUD atualiza esses indicadores a cada 15 segundos.

5. **Ajuste o arquivo de configuração de modelos (`config/models.yaml`)**:
   Os aliases `assistente`, `jarvis`, `rapido` e `raciocinio` tentam Gemini (`gemini-3.5-flash-lite`) primeiro, seguido por Groq, SambaNova Cloud e OpenRouter. Ollama fica isolado no alias `local`; indisponibilidade do serviço local não interrompe os aliases de assistente. Gemini está aprovado para `public`, `internal` e `private`; Groq, SambaNova e OpenRouter aceitam `public` e `internal`; Ollama aceita as três classes somente no alias `local`. A política do Gateway continua bloqueando o envio remoto de dados `private` e mantém sessões privadas no Ollama local. Uma sessão que já conteve dados `private` permanece local mesmo que uma mensagem posterior venha marcada como `public`. O roteador falha fechadamente quando não há candidato que atenda classe de dados e tier. As chaves cloud são armazenadas no Cofre do Windows e habilitam/aprovam automaticamente seus provedores; Gemini e Ollama vêm habilitados e aprovados na configuração padrão. Disponibilidade, preços e limites gratuitos dependem do fornecedor e podem mudar; a configuração não certifica nem garante cotas gratuitas.

   Cada provedor aceita `rpm_limit`, `rpd_limit`, `max_tokens_per_request`, `last_validated` e `privacy_policy_approved`. Os limites omitidos usam tetos locais conservadores de 60 requisições/minuto, 1000/dia e 4096 tokens por requisição; eles não representam cotas verificadas do fornecedor. O sistema aprova automaticamente provedores cloud ao salvar suas chaves no Cofre, conforme a configuração desta versão.

   As chamadas são contabilizadas por provedor/modelo em janelas UTC de minuto e dia. Quando não há cota configurada disponível, a API responde HTTP 429 com `BLOQUEADA_POR_COTA` e não rebaixa o tier.

   Para avaliar sob demanda um provedor configurado, execute `python -m app.evaluator <provider_key> --json`. O utilitário faz chamadas sintéticas para conectividade/autenticação, JSON estruturado e geração de código; não imprime payloads, não executa código gerado e não aprova automaticamente o provedor. As chaves devem estar no ambiente conforme o LiteLLM espera.

---

## Download & Execução Rápida (Windows 10/11)

O build local gera até dois arquivos em `dist\`:

- `ULTRON-Orchestrator.exe`: versão portátil, sem instalação. Execute-a diretamente de qualquer pasta; não requer Python nem terminal visível.
- `Setup-ULTRON-Orchestrator.exe`: instalador tradicional, com atalho no Menu Iniciar, opção marcada por padrão para criar ícone na Área de Trabalho e opção de iniciar o app ao concluir. O desinstalador aparece em Aplicativos Instalados e preserva os dados do usuário.

O instalador é compilado automaticamente quando o Inno Setup 6 (`ISCC.exe`) está instalado ou disponível no `PATH`. Sem ele, o build ainda gera o executável portátil e informa como habilitar a criação do instalador.

Quando uma versão for publicada, os arquivos distribuídos estarão na página [Releases do GitHub](https://github.com/andersonsilvanto/ULTRON-Orchestrator/releases). Na primeira inicialização, o token local é criado no Gerenciador de Credenciais do Windows e o HUD abre sem exigir uma chave externa. Use **🔑 Chaves & Provedores** para cadastrar e testar chaves Groq, Gemini, SambaNova Cloud ou OpenRouter, ou siga o guia para iniciar Ollama localmente. Os dados e configurações do usuário ficam em `%LOCALAPPDATA%\ULTRON-Orchestrator`; desinstalar o aplicativo não remove essa pasta.

### Correções deste ciclo e atualização segura

O histórico técnico desta release está em [CHANGELOG_RELEASE.md](./CHANGELOG_RELEASE.md).

Este ciclo corrige inicialização, roteamento e disponibilidade dos provedores:

1. **Gateway vazio após reabrir o aplicativo:** a interface não iniciava automaticamente o `POST /settings/keys/auto-login` local e o estado do navegador podia divergir do Gerenciador de Credenciais do Windows (`keyring`). Agora o HUD recupera o token local no carregamento e sincroniza o campo **GATE**, o modal **Chaves & Provedores** e o `Authorization: Bearer` das chamadas seguintes.
2. **Gemini e fallback principal:** aliases de assistente agora priorizam `gemini-3.5-flash-lite`. O teste real identificou que `gemini-2.5-flash` retorna HTTP 404 para contas novas; configurações existentes são migradas. Groq, SambaNova Cloud e OpenRouter seguem em fallback, sem depender de Ollama.
3. **Provedor inelegível ou Cerebras descontinuado:** políticas não aprovadas impediam candidatos de rotearem, mesmo com credenciais presentes. Ao salvar uma chave cloud, o provedor correspondente é habilitado e aprovado na configuração ativa. Cerebras foi removido por falta de tier gratuito recorrente e substituído por `sambanova_oss` (SambaNova Cloud).
4. **Ollama indisponível e recursos ausentes no executável:** o conector LiteLLM precisa do prefixo de modelo e `base_url` do Ollama corretos; recursos empacotados também precisam ser resolvidos a partir de `_MEIPASS`, em vez do diretório de trabalho. Ollama permanece isolado no alias `local`; o roteamento passa suas opções corretamente, registra falhas e separa recursos somente de leitura dos dados graváveis do usuário. O modo CPU evita a falha de memória Vulkan observada no teste real com `llama3.1:8b`.

**Atualizar sem conflito:** feche todas as instâncias do ULTRON antes de atualizar. Para uma instalação anterior feita pelo instalador, execute o novo `Setup-ULTRON-Orchestrator.exe` e mantenha o diretório de instalação existente; o instalador atualiza o mesmo aplicativo. Para a versão portátil, feche o aplicativo e substitua o executável no local onde ele é usado. Não é necessário apagar a pasta `%LOCALAPPDATA%\ULTRON-Orchestrator`: ela mantém as configurações, o estado e os dados do usuário.

**Configurar as chaves uma vez:** na primeira execução, o token do Gateway é criado no Cofre do Windows e o HUD faz login local automaticamente. Abra **🔑 Chaves & Provedores**, salve cada chave Groq, Gemini, SambaNova Cloud ou OpenRouter e use **Testar Conexão** para validá-la. As chaves salvas habilitam os provedores para o fallback automático. Para uso local, inicie o Ollama e confirme que o modelo necessário está instalado (por exemplo, `ollama pull llama3.1:8b`); não é necessária uma chave de nuvem para usar os provedores locais.

Para gerar o executável localmente, clone o repositório, instale as dependências com `python -m pip install -r requirements.txt` e execute `.\scripts\build_exe.ps1` no PowerShell.

## 🏃 Executando a Aplicação

Para iniciar o servidor de desenvolvimento localmente com Uvicorn:

```bash
uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```

Abra `http://127.0.0.1:8000/ui` para usar o painel visual local; `/` redireciona para a mesma interface. A página é HTML/CSS/JavaScript autocontida e não requer Node/npm. O token do Gateway pode ser mantido no `localStorage` do navegador; a seção **Chaves & Provedores** salva o token e as chaves cloud suportadas no Windows Credential Manager via `keyring`. O painel mostra apenas o estado configurado, nunca os valores. Quando o token já estiver no cofre, o HUD local pode iniciar uma sessão autenticada com cookie `HttpOnly`, `SameSite=Strict`; as APIs continuam protegidas. As variáveis de ambiente e `.env` são fallback, não são gravadas pelo aplicativo. Mantenha o servidor vinculado a loopback ao usar essa interface.

No **HUD ULTRON**, o canvas central desenha anéis e ondas radiais reativos ao espectro real (`AudioContext`/`AnalyserNode`, FFT 128) do áudio reproduzido e da entrada do microfone. Speech Synthesis e repouso usam modulação visual sintética; o estado informa “AGUARDANDO COMANDO”, “ESCUTANDO VOCÊ...”, “ANALISANDO NO ROTEADOR...”, “EXECUTANDO FERRAMENTA LOCAL...” ou “ULTRON FALANDO...”. **Falar com ULTRON** inicia/para a captura; **Interromper Fala** cancela imediatamente áudio MP3 ou síntese do navegador. O HUD mostra provedor, cotas, fatos aprovados e ações pendentes de confirmação.

Memória de curto prazo fica em SQLite local por sessão e janela/retenção configuráveis; fatos de longo prazo só são salvos após aprovação. Ferramentas de leitura permitidas podem executar automaticamente; escrita de fatos e criação de tarefas aguardam decisão humana. O roteador alterna candidatos cloud configurados e modelos Ollama locais respeitando credenciais, cotas, cooldown, tier e classe de dados; mensagens `private` permanecem locais.

### Abrir com um clique no Windows

Execute `scripts\iniciar_orquestradora.bat` ou `scripts\iniciar_orquestradora.ps1`. O launcher copia `.env.example` para `.env` quando necessário, substitui `GATEWAY_API_KEY=change-me` por uma chave aleatória segura, inicia Uvicorn em segundo plano apenas se a porta local estiver livre, aguarda o health check autenticado e abre `http://127.0.0.1:8000/ui`. A chave atual é exibida no console do launcher para inserção na interface; trate essa saída como segredo. O servidor permanece vinculado a `127.0.0.1`.

### Terminal interativo

O CLI usa o `httpx` já instalado pelo projeto e não requer Node/npm ou `rich`. Ele obtém `GATEWAY_API_KEY` do Windows Credential Manager e usa ambiente ou `.env` como fallback, sem mostrá-la:

```powershell
.\.venv\Scripts\python.exe -m app.cli
.\.venv\Scripts\python.exe -m app.cli providers
.\.venv\Scripts\python.exe -m app.cli chat --alias rapido --data-class public --message "Olá"
.\.venv\Scripts\python.exe -m app.cli ultron --session-id minha-sessao
.\.venv\Scripts\python.exe -m app.cli pipeline --objective "Revisar o módulo" --files app\module.py tests\test_module.py --tier T2 --data-class internal
.\.venv\Scripts\python.exe -m app.cli approve <run_id>
```

Sem subcomando, o CLI abre um prompt interativo com `providers`, `chat`, `pipeline`, `approve`, `ultron`, `help` e `quit`. `ultron` mantém conversa contínua usando o identificador de sessão, mostra ferramentas/provedor e pergunta `[s/N]` antes de confirmar qualquer ação pendente. O comando `pipeline` imprime os diffs revisáveis, o resultado do QA e as propostas Gate 4; `approve` solicita uma decisão humana se `--decision` não for informado. O CLI não aplica diffs nem executa código proposto.

O documento normativo vigente é a v3.2, listado em [`docs/INDEX.md`](docs/INDEX.md).

---

## 🧪 Executando os Testes

O projeto conta com uma suíte completa de testes unitários e de integração utilizando `pytest`:

```bash
pytest
```

---

## Privacidade e telemetria

O gateway persiste metadados operacionais em `data/telemetry.sqlite3`: timestamp,
provedor/modelo/alias, classe de dados, tipo de tarefa, latência, status, tentativas,
código de erro e contagens de tokens quando informadas pelo provedor. Prompts, respostas,
mensagens, ferramentas, cabeçalhos e credenciais não fazem parte do esquema e não são
gravados.

O registro inicial precisa ser gravado antes de chamar o provedor; se o SQLite estiver
indisponível ou seu esquema não for reconhecido, a chamada falha explicitamente sem
contatar o provedor. O arquivo fica dentro do projeto e é ignorado pelo Git. Não há
conteúdo de prompts, respostas ou argumentos de tools no esquema. Registros que
ultrapassam `TELEMETRY_RETENTION_DAYS` (30 dias por padrão) são removidos durante a
inicialização; não há limpeza periódica enquanto o processo permanece ativo.

Classe de dados ausente ou inválida é tratada como `private`. Dados privados só podem
ser roteados a Ollama em endereço HTTP(S) loopback válido; sem candidato elegível, o
gateway bloqueia a chamada sem fallback remoto.

## 🔌 Endpoints Principais da API

Todas as rotas protegidas exigem o cabeçalho de autorização HTTP Bearer:
`Authorization: Bearer <GATEWAY_API_KEY>`

### 1. Health Check
- **Rota**: `GET /health`
- **Descrição**: Verifica a saúde do serviço e valida a integridade das credenciais do gateway.
- **Exemplo de Resposta (`200 OK`)**:
  ```json
  {
    "status": "ok"
  }
  ```

### 2. Diagnóstico de provedores
- **Rota**: `GET /health/providers`
- **Descrição**: Retorna tier, classes de dados permitidas, estado `healthy`, `cooldown` ou `disabled` e uso/limites atuais de RPM/RPD para cada provedor configurado. A resposta não inclui URLs nem credenciais.

### 3. Painel e status consolidado
- **Interface**: `GET /ui` (página pública estática; `/` redireciona para `/ui`).
- **API**: `GET /api/dashboard/status` (Bearer Token obrigatório).
- **Descrição**: Consolida o estado seguro dos provedores e cotas, as últimas 20 execuções da telemetria (somente metadados), e execuções do pipeline aguardando aprovação ou concluídas. Chaves, prompts e respostas nunca são retornados.

### 4. Chat Completions (OpenAI-compatible)
- **Rota**: `POST /v1/chat/completions` (conforme especificação LiteLLM/OpenAI integrada em `app/main.py`)
- **Descrição**: Encaminha requisições síncronas ou em streaming SSE conforme alias, classe de dados e tier. Preserva `tools`, `tool_choice` e `tool_calls`; a API encaminha as ferramentas ao modelo, mas não as executa. Respostas incluem `X-Provider-Name` e `X-Provider-Model` para identificar o candidato que atendeu a chamada.

### 5. Pipeline inicial (Gates 1, 2, 3, 4a e 4b)
- **Rota**: `POST /pipeline/run`
- **Autenticação**: Bearer Token do gateway.
- **Entrada**: objeto `task_spec` com objetivo, critérios de aceite, `allowed_files`, `data_class` e `min_tier`. Os aliases opcionais `gate1_alias` e `gate2_alias` usam `raciocinio` e `rapido` por padrão.
- **Saída**: `run_id`, estado da execução, `ProjectSpec` validada, diffs unificados, `qa_report`, propostas de documentação `technical_4a`/`final_4b` e status de aprovação. Propostas de código fora de `allowed_files` ou com path traversal são rejeitadas.
- **Dry-run**: o Gate 2 nunca sobrescreve nem cria arquivos. O histórico registra o SHA-256 dos diffs como evidência, sem persistir o código proposto. Após os gates aprovados, o estado aguarda revisão humana; código proposto nunca é executado automaticamente no host.
- **Gate 3**: por padrão, `sandbox_config.mode` é `static_only`; valida sintaxe Python com `ast.parse`, verifica padrões de risco e executa Ruff em arquivos temporários, sem importar nem executar o código proposto. O estado só aguarda revisão humana quando os gates passam; falhas de QA interrompem o pipeline.
- **Sandbox opcional**: solicite `sandbox_config.mode: "docker_isolated"` para executar testes propostos em contêiner sem rede, somente leitura, usuário não privilegiado e limites de recursos. O runner usa pytest quando disponível na imagem; caso contrário, usa `unittest` e falha se não encontrar testes executáveis. Para testes pytest, configure uma imagem que já inclua pytest. Apenas os arquivos propostos são montados em um workspace temporário; `.env`, diretório pessoal e socket Docker não são montados. Se Docker/daemon estiver indisponível, a execução falha fechada e não é executada no host.
- **Gate 4a/4b**: após QA aprovado, são geradas propostas técnicas/finais com fontes verificadas em `TaskSpec`, `ProjectSpec`, `CodeProposal`, caminhos permitidos e `QAReport`. `documentation_diffs` são revisáveis, não gravados no disco; a execução termina com `documentation_status: "pending_human_approval"`. O estado persistido guarda apenas hashes e evidências sanitizadas.
- **Privacidade**: o roteamento reutiliza as políticas do Gateway; dados `private` só podem usar Ollama local em loopback. Configure provedores elegíveis para os aliases e tiers requeridos antes de executar o pipeline; a configuração inicial pode falhar fechado quando não há candidatos aprovados.

Exemplo de requisição:

```json
{
  "task_spec": {
    "task_id": "feature-example",
    "objective": "Add the requested feature",
    "allowed_files": ["app/example.py", "tests/test_example.py"],
    "acceptance_criteria": ["The focused test passes"],
    "data_class": "internal",
    "min_tier": "T2"
  },
  "sandbox_config": {
    "mode": "static_only"
  }
}
```

### 6. Aprovação humana do pipeline
- **Rota**: `POST /pipeline/runs/{run_id}/approve`
- **Autenticação**: Bearer Token do gateway.
- **Entrada**: `{"approved": true, "reviewer": "Anderson Silvanto", "notes": "Revisado"}`.
- **Saída**: estado `APROVADA` ou `REPROVADA` e status de documentação correspondente. A decisão só pode ser aplicada uma vez e somente após a proposta Gate 4; outros estados retornam HTTP 409.
- **Auditoria**: reviewer, notas e decisão são representados no histórico por hashes; seus valores brutos não são persistidos.

### 7. Assistente conversacional e memória
- `POST /api/assistant/chat` recebe `session_id`, `message`, `alias` e `data_class`; usa memória recente e fatos aprovados compatíveis com a classificação.
- `GET /api/assistant/sessions/{session_id}` retorna a janela de mensagens sanitizadas da sessão.
- `POST /api/assistant/actions/{action_id}/confirm` aceita `{"approved": true}` ou `{"approved": false}`. A confirmação aprovada salva o fato ou inicia a tarefa do Pipeline; a rejeição não executa a ação.
- Ferramentas automáticas limitam-se a data/hora, estado sanitizado de provedores/cotas e leitura de `.context/activeContext.md`/fatos aprovados. Nenhuma ferramenta executa comandos ou modifica arquivos sem aprovação explícita.
- A telemetria operacional não recebe prompts, respostas, conteúdo de ferramenta ou argumentos. Configure `ASSISTANT_MEMORY_WINDOW_MESSAGES` e `ASSISTANT_MEMORY_RETENTION_DAYS`; não versionar `.context/memory/`.

Exemplo de conversa (sempre com Bearer Token):

```json
{
  "session_id": "sessao-tecnica-01",
  "message": "Verifique o estado dos provedores.",
  "alias": "assistente",
  "data_class": "internal"
}
```

Uma chamada de escrita retorna `pending_actions`; para efetivá-la, envie `{"approved": true}` ao endpoint `/api/assistant/actions/{action_id}/confirm`. Para rejeitar, envie `{"approved": false}`. Aprovação e rejeição são de uso único.

### 8. Voz bidirecional ULTRON
- `POST /api/voice/speak` recebe texto de até 4.000 caracteres e retorna MP3 por streaming quando `VOICE_TTS_ENGINE=edge_tts` e o pacote opcional está disponível. O Edge TTS só recebe classe `public`; para `internal`/`private`, use a voz local do navegador (`speechSynthesis`).
- `POST /api/voice/transcribe` recebe multipart `audio` WAV/WEBM/MP3 de até 10 MB. O backend só transcreve quando `VOICE_STT_ENGINE=faster_whisper` e usa modelo já presente no cache local (`local_files_only`); sem pacote/modelo, orienta o uso de SpeechRecognition do navegador. Arquivos temporários são removidos depois do streaming/transcrição.
- Configure `VOICE_TTS_ENGINE=edge_tts|browser`, `VOICE_TTS_NAME=pt-BR-AntonioNeural` e `VOICE_STT_ENGINE=browser|faster_whisper`. `edge-tts` e `faster-whisper` são opcionais; o projeto não baixa nem instala modelos automaticamente.
- Abra `/ui` e escolha **HUD ULTRON** para usar o canvas reativo ao áudio, push-to-talk ou modo contínuo, envio automático de fala, resposta falada e interrupção instantânea. O visualizador lê as frequências do áudio MP3 reproduzido e, quando autorizado, do microfone; `speechSynthesis` e o estado de repouso têm animação sintética. O painel também mostra provedor/cotas, fatos aprovados e cartões de aprovação/rejeição. Para dados `private`, o HUD exige reconhecimento local explícito do navegador ou transcrição local no backend.

### 9. CLI ULTRON
- Inicie a conversa contínua autenticada com `.\.venv\Scripts\python.exe -m app.cli ultron --session-id minha-sessao`. O identificador pode ser reutilizado para recuperar a memória da sessão.
- Use `--alias` e `--data-class` para escolher uma rota elegível. Ferramentas acionadas e provedor/modelo são exibidos; cada ação pendente pergunta `Confirmar ação? [s/N]` antes de enviar a decisão ao Gateway.

## Distribuição desktop Windows

Execute `.\scripts\build_exe.ps1` no Windows para gerar `dist\ULTRON-Orchestrator.exe` em modo onefile/windowed. Para outros PCs Windows 10/11, distribua somente esse executável — não a pasta `dist` nem um ZIP. Recursos empacotados são somente leitura; SQLite, RAG, estado do Pipeline e overrides de `models.yaml` ficam em `%LOCALAPPDATA%\ULTRON-Orchestrator`. Consulte [docs/desktop-distribution.md](./docs/desktop-distribution.md) para detalhes.

Na primeira inicialização, o token do Gateway é criado no Keyring do Windows e o HUD abre automaticamente. Use **🔑 Chaves & Provedores** para salvar, revelar, copiar ou testar credenciais Groq/Gemini e verificar o Ollama. Se não houver um motor ativo, o HUD exibe um guia de configuração. Consulte [Configuração inicial e provedores](./docs/zero-friction-onboarding.md).

---

## 💡 Exemplos de Uso

### Verificando a Saúde da API com cURL
```bash
curl -X GET "http://127.0.0.1:8000/health" \
     -H "Authorization: Bearer sua-chave-secreta-aqui"
```

---

## 👥 Autor

Desenvolvido por [Anderson Silvanto](https://github.com/andersonsilvanto).

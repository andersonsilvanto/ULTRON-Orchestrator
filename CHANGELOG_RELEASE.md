# Changelog de Release — 2026-12-11

## ULTRON-Orchestrator

### Correções

- **Auto-login do Gateway:** ao reabrir o HUD, o campo GATE podia ficar vazio porque a UI não chamava automaticamente `POST /settings/keys/auto-login`. Isso deixava o estado do navegador dessincronizado do Gerenciador de Credenciais do Windows (`keyring`) e resultava em `Invalid or missing gateway credentials`. A UI agora recupera o token pela rota local, sincroniza o GATE, o modal **Chaves & Provedores** e o cabeçalho Bearer das próximas requisições. Salvar ou regenerar o token também atualiza a sessão ativa.
- **Gemini principal e políticas:** Gemini `gemini-3.5-flash-lite` agora é o primeiro candidato de `assistente`, `jarvis`, `rapido` e `raciocinio`, habilitado e aprovado para `public`, `internal` e `private`; a política do Gateway continua mantendo dados `private` no Ollama local. O E2E confirmou que `gemini-2.5-flash` é rejeitado pela API em contas novas; a configuração e a migração de instalações antigas passam a usar o modelo recomendado pela API. Groq, SambaNova Cloud e OpenRouter seguem na fila de fallback; Ollama fica somente no alias `local`, portanto indisponibilidade local não derruba os aliases do assistente.
- **Substituição Cerebras por SambaNova:** o tier gratuito recorrente do Cerebras foi descontinuado. O provedor `sambanova_oss` usa a API OpenAI-compatible da SambaNova Cloud (`gpt-oss-120b`); salvar `SAMBANOVA_API_KEY` no Cofre do Windows o habilita automaticamente. Uma migração de inicialização remove a credencial Cerebras obsoleta do cofre.
- **Ollama e LiteLLM:** chamadas locais podiam falhar com `provider_unavailable` por configuração inadequada do conector/modelo e por uso de memória da GPU Vulkan. O roteamento agora define o modelo e `base_url` local apropriados, encaminha as opções do Ollama para execução em CPU e registra falhas de provedor. Quando todos os candidatos falham, a resposta e o log incluem a causa sanitizada, sem expor chaves. Recursos congelados, incluindo `config/models.yaml` e a UI, são resolvidos a partir do bundle PyInstaller; dados graváveis permanecem em `%LOCALAPPDATA%\ULTRON-Orchestrator`.

### Guia rápido de instalação e uso

1. Feche qualquer instância do ULTRON. Para atualizar uma instalação existente, execute `Setup-ULTRON-Orchestrator.exe` e mantenha o diretório de instalação atual. Para a versão portátil, substitua o executável no local de uso depois de fechá-lo.
2. Abra o ULTRON pelo Menu Iniciar ou execute a versão portátil. O token local do Gateway é recuperado automaticamente do Cofre do Windows; não é necessário digitá-lo novamente.
3. Em **🔑 Chaves & Provedores**, salve cada chave Groq, Gemini, SambaNova Cloud ou OpenRouter uma vez e use **Testar Conexão**. Os provedores com credenciais salvas ficam disponíveis no fallback automático.
4. Para usar Ollama, inicie o serviço e instale o modelo desejado, por exemplo `ollama pull llama3.1:8b`. Os provedores locais não precisam de chave de nuvem.

O instalador preserva as configurações e os dados em `%LOCALAPPDATA%\ULTRON-Orchestrator`; desinstalar o aplicativo não remove essa pasta.

### Verificação desta release

- `pytest -v`: 200 testes passaram; 0 falharam.
- E2E real autenticado: `/health` retornou HTTP 200 e `/api/assistant/chat` com `alias=assistente`, `data_class=internal` retornou HTTP 200 usando `gemini-3.5-flash-lite`; a resposta foi registrada na sessão.
- O teste inicial confirmou que a API rejeita `gemini-2.5-flash` para novas contas (HTTP 404); a configuração foi atualizada para o modelo recomendado e instalações existentes recebem migração em memória.
- PyInstaller e Inno Setup geraram o executável portátil e o instalador Windows.

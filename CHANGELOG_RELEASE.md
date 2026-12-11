# Changelog de Release — 2026-12-11

## ULTRON-Orchestrator

### Correções

- **Auto-login do Gateway:** ao reabrir o HUD, o campo GATE podia ficar vazio porque a UI não chamava automaticamente `POST /settings/keys/auto-login`. Isso deixava o estado do navegador dessincronizado do Gerenciador de Credenciais do Windows (`keyring`) e resultava em `Invalid or missing gateway credentials`. A UI agora recupera o token pela rota local, sincroniza o GATE, o modal **Chaves & Provedores** e o cabeçalho Bearer das próximas requisições. Salvar ou regenerar o token também atualiza a sessão ativa.
- **Elegibilidade e privacidade dos provedores:** as configurações locais podiam vir desabilitadas ou com `privacy_policy_approved: false`, impedindo o roteador de encontrar um candidato para a classe de dados solicitada (`model_unavailable`). Ollama agora vem habilitado e aprovado para as classes configuradas. Ao salvar uma chave de API válida no cofre, o provedor de nuvem correspondente é habilitado e aprovado na configuração ativa, permitindo o fallback conjunto sem editar YAML.
- **Ollama e LiteLLM:** chamadas locais podiam falhar com `provider_unavailable` por configuração inadequada do conector/modelo e por uso de memória da GPU Vulkan. O roteamento agora define o modelo e `base_url` local apropriados, encaminha as opções do Ollama para execução em CPU e registra falhas de provedor. Recursos congelados, incluindo `config/models.yaml` e a UI, são resolvidos a partir do bundle PyInstaller; dados graváveis permanecem em `%LOCALAPPDATA%\ULTRON-Orchestrator`.

### Guia rápido de instalação e uso

1. Feche qualquer instância do ULTRON. Para atualizar uma instalação existente, execute `Setup-ULTRON-Orchestrator.exe` e mantenha o diretório de instalação atual. Para a versão portátil, substitua o executável no local de uso depois de fechá-lo.
2. Abra o ULTRON pelo Menu Iniciar ou execute a versão portátil. O token local do Gateway é recuperado automaticamente do Cofre do Windows; não é necessário digitá-lo novamente.
3. Em **🔑 Chaves & Provedores**, salve cada chave Groq, Gemini, Cerebras ou OpenRouter uma vez e use **Testar Conexão**. Os provedores com credenciais salvas ficam disponíveis no fallback automático.
4. Para usar Ollama, inicie o serviço e instale o modelo desejado, por exemplo `ollama pull llama3.1:8b`. Os provedores locais não precisam de chave de nuvem.

O instalador preserva as configurações e os dados em `%LOCALAPPDATA%\ULTRON-Orchestrator`; desinstalar o aplicativo não remove essa pasta.

### Verificação desta release

- `pytest -v`: 194 testes passaram; 0 falharam.
- Testes E2E locais confirmaram auto-login, UI, `/health`, configurações, chat com Ollama e chat oficial do assistente.
- PyInstaller e Inno Setup geraram o executável portátil e o instalador Windows.

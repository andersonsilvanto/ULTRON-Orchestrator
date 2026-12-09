# Configuração inicial e provedores

Ao iniciar o servidor, o ULTRON cria um `gateway_token` aleatório com
`secrets.token_urlsafe(32)` e o salva no Keyring do sistema quando ainda não
existe. O HUD local autentica-se com um cookie `HttpOnly`; o token não precisa
ser digitado para abrir a interface.

No HUD, abra **🔑 Chaves & Provedores** para:

- visualizar o estado e a versão mascarada das credenciais;
- revelar ou copiar uma chave salva somente após autenticação local;
- salvar ou atualizar as chaves Groq e Gemini no cofre do Windows;
- regenerar, mostrar e copiar o token do Gateway;
- testar a conexão com Groq, Gemini, Gateway local e Ollama.

O painel nunca inclui valores completos nas respostas de status. A rota
`GET /api/settings/keys?reveal=true` retorna valores do Keyring sob demanda e
exige autenticação do Gateway; o acesso ao HUD e à configuração inicial é
restrito a loopback e origem local. Não compartilhe nem cole chaves em chats,
logs ou arquivos versionados.

## Provedores gratuitos

- **Groq:** obtenha uma chave em <https://console.groq.com/keys>.
- **Gemini:** obtenha uma chave em <https://aistudio.google.com/apikey>.
- **Ollama local, sem chave:** instale Ollama, inicie `ollama serve` e baixe um
  modelo, por exemplo `ollama pull llama3.1:8b`.

Se nenhum provedor estiver pronto na primeira execução, o HUD abre um guia de
boas-vindas com esses passos. O serviço continua acessível para configurar
credenciais mesmo quando o Keyring ou Ollama não está disponível; erros do
cofre e de conexão são exibidos no painel em vez de interromper a inicialização.

As credenciais armazenadas no Keyring são carregadas pelo roteador sem reiniciar
o executável. Configurar uma chave Groq ou Gemini ativa o respectivo provedor,
respeitando as classes de dados e demais políticas definidas em `models.yaml`.

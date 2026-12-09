# Distribuição desktop para Windows

O build desktop usa PyInstaller no modo `--onefile`. Depois de executar
`scripts\build_exe.ps1`, a distribuição consiste exclusivamente em:

```text
dist\ULTRON-Orchestrator.exe
```

Para instalar em outro computador Windows 10/11, copie somente esse executável
e inicie-o. Não é necessário distribuir a pasta `dist`, os arquivos de build ou
um ZIP. O processo inicia o backend limitado a `127.0.0.1` e exibe o HUD em uma
janela desktop nativa via PyWebView.

O executável contém os recursos padrão de UI e configuração. Na primeira
inicialização, `config\models.yaml` é copiado para
`%LOCALAPPDATA%\ULTRON-Orchestrator\config\models.yaml`; alterações posteriores
nesse arquivo são mantidas como overrides do usuário. Bancos SQLite, estado do
Pipeline, índices RAG e logs ficam sob `%LOCALAPPDATA%\ULTRON-Orchestrator`.
No modo de desenvolvimento, os dados permanecem em `.\data`.

O executável usa o WebView2/Edge instalado no Windows; mantenha o runtime
WebView2 disponível no computador de destino.

O arquivo `.exe` não inclui modelos Ollama nem credenciais de provedores. Para
usar RAG/LLMs locais, instale e inicie o Ollama separadamente. Configure as
chaves de provedores pelo painel **🔑 Chaves & Provedores** do HUD. Na primeira
inicialização, o token do Gateway é gerado e guardado automaticamente no
Keyring; se nenhum motor estiver pronto, o HUD apresenta um guia para configurar
Groq, Gemini ou Ollama. Consulte [Configuração inicial e provedores](./zero-friction-onboarding.md).

## Gerar o executável

No Windows, instale as dependências do projeto no `.venv` e execute:

```powershell
python -m pip install -r requirements.txt
.\scripts\build_exe.ps1
```

O build usa `--onefile --windowed --clean --noconfirm` e valida que o único
artefato em `dist\` seja `ULTRON-Orchestrator.exe`.

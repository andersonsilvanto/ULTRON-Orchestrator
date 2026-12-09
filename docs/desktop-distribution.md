# Distribuição desktop para Windows

O build desktop usa PyInstaller no modo `--onefile`. Depois de executar
`scripts\build_exe.ps1`, `dist\` contém o executável portátil e, quando o Inno
Setup 6 está instalado, o instalador tradicional:

```text
dist\ULTRON-Orchestrator.exe
dist\Setup-ULTRON-Orchestrator.exe
```

`ULTRON-Orchestrator.exe` é a versão portátil: copie somente esse arquivo para
outro computador Windows 10/11 e execute-o. Não requer instalação, Python, a
pasta `dist`, arquivos de build ou um ZIP.

`Setup-ULTRON-Orchestrator.exe` instala o aplicativo em `{autopf}\ULTRON-Orchestrator`
no modo escolhido (por padrão, instalação do usuário atual sem elevação). Cria
atalho no Menu Iniciar, oferece um ícone na Área de Trabalho marcado por padrão
e exibe uma opção para iniciar o app ao terminar. O desinstalador fica
registrado em Aplicativos Instalados. A desinstalação remove o programa e seus
atalhos, mas preserva `%LOCALAPPDATA%\ULTRON-Orchestrator`.

Ambas as opções iniciam o backend limitado a `127.0.0.1` e exibem o HUD em uma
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

O build usa `--onefile --windowed --clean --noconfirm` e valida os artefatos em
`dist\`. Se o Inno Setup 6 estiver instalado (ou `ISCC.exe` estiver no `PATH`),
o script também compila `installer\ultron_setup.iss` para
`dist\Setup-ULTRON-Orchestrator.exe`. Sem o compilador, gera a versão portátil
e mostra um aviso.

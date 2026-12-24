# Google Drive e colaboração local

Em **Arquivo → Google Drive**, use um ID público do tipo aplicativo Web com Drive API ativada e a origem JavaScript exata mostrada no painel. Use localhost ou HTTPS. Clique em Conectar e, após carregar o Google Identity Services, em Autorizar. Habilite pop-ups nessa origem. Apenas o ID fica no armazenamento local. O token permanece em memória durante o diálogo. Fechar descarta o token e mantém a autorização na conta Google.

O escopo [drive.file](https://developers.google.com/workspace/drive/api/guides/api-specific-auth) lista arquivos autorizados para esse aplicativo. **Salvar uma cópia** cria um novo arquivo .irstnb com as saídas. Clique em Atualizar e no nome para importar .irstnb. O limite de importação é 16 MiB. Para um arquivo preexistente fora do escopo, baixe-o pelo Drive e abra no Kalmar pelo menu Arquivo. A autenticação usa o [fluxo de token no navegador](https://developers.google.com/identity/oauth2/web/guides/use-token-model). Carregar o login permite que o script do Google rode na página do notebook. Não informe segredo de cliente.

Em duas abas da mesma sessão, ative **Arquivo → Colaborar entre abas** em ambas. Cada salvamento anuncia apenas o número da revisão. A aba receptora consulta o servidor com a própria chave. Em caso de conflito, baixe a cópia local antes de recarregar. A sincronização é por notebook salvo, sem mesclagem automática por caractere. A opção termina ao recarregar a página.

Execute `python3 notebook/tests/drive-tabs.py` com Playwright e Chrome ou Chromium. O teste usa duas abas reais com servidor e Google simulados.

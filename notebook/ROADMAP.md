# Kalmar Saturn Rustbook

O formato de notebook é exclusivamente `.irstnb`. As referências abaixo orientam a experiência do editor Rust. Os itens da coluna de entrega estão pendentes.

| Onda | Área | Estado atual | Próxima entrega e teste de aceitação |
|---|---|---|---|
| 1 | Execução NVIDIA | AdamW com mini-batches e cuBLAS FP32, FP16 e BF16 em blocos residentes na VRAM da RTX 3080 validado no Docker, inclusive após reiniciar o servidor, recarregar e alternar exemplos. | Validar o caminho nativo com dispositivos NVIDIA visíveis ao processo. |
| 1 | Continuidade | Cópias de tensores e parâmetros, retomada de Adam e AdamW com histórico de perda por época e arquivos binários persistentes por sessão com KALMAR_CHECKPOINTS=1. | Adicionar cotas e gestão de arquivos binários pela interface. |
| 1 | Execução remota | O painel seleciona nós para o Transformer sintético em CUDA com NCCL residente por execução. Validado com duas GB10. | Conectar um kernel por SSH ou HTTPS autenticado, interromper e reconectar sem duplicar trabalho. |
| 2 | Editor | Ctrl+Espaço usa análise Rust e sugestões locais. | Manter rust-analyzer ativo por sessão com dependências do notebook. Incluir hover, diagnósticos, definição, referências, renomeação e formatação por célula. |
| 2 | Depuração | Pausa por instrução e reprodução independente da célula com GDB. | Inspecionar frames do processo ativo, expressões observadas, entrada e saída de funções e breakpoints condicionais. |
| 2 | Saídas | Markdown, tabelas, gráficos por época e tensores. | Renderizar matemática, formulários, controles interativos Rust, saída incremental e progresso cancelável. |
| 3 | Área de trabalho | Um documento ativo por sessão, uploads CSV e Parquet. | Abas para vários documentos, painéis divididos, árvore de arquivos, terminal isolado, console conectado e gerenciador de kernels. |
| 3 | Dados e ambientes | Dependências preparadas na imagem e leitores de dados. | Ambientes reproduzíveis por notebook, gerenciador de crates com versão travada, segredos fora do documento e comparação de versões por célula. |
| 4 | Compartilhamento | Sincronização por revisão entre abas. Drive cria cópias e abre arquivos autorizados. | Validar OAuth real, atualizar arquivos por ID, resolver conflitos, oferecer cursores simultâneos, comentários e permissões por usuário. |
| 4 | Extensibilidade | Ferramentas e visualizações integradas. | API de extensões com permissões explícitas e publicação de relatórios HTML estáticos, preservando o formato nativo. |

## Referências funcionais

- [Google Colab e limites dos ambientes](https://research.google.com/colaboratory/faq.html)
- [Colab e execução em hardware próprio](https://research.google.com/colaboratory/local-runtimes.html)
- [Jupyter Notebook e células](https://jupyter-notebook.readthedocs.io/en/stable/notebook.html)
- [JupyterLab e área de trabalho](https://jupyterlab.readthedocs.io/en/stable/user/index.html)
- [Depuração no JupyterLab](https://jupyterlab.readthedocs.io/en/stable/user/debugger.html)
- [Colaboração em tempo real](https://jupyterlab-realtime-collaboration.readthedocs.io/en/latest/)

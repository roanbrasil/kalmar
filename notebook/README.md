# Kalmar Notebook

Editor web com células Rust e Markdown. Cada processo do servidor controla um documento e um kernel Evcxr persistente. Os exemplos usam as crates do workspace. O formato de intercâmbio é ipynb. O editor importa os textos das células e exporta também as saídas de texto. Arquivos .rs são trechos de código para o REPL.

## Nesta máquina

Na raiz do Kalmar, escolha um modo e abra a URL impressa no terminal.

    bash notebook/start.sh --cpu
    bash notebook/start.sh --gpu

Use Shift+Enter para avançar e Ctrl+Enter para executar a célula atual. Clique duas vezes no Markdown para editar. Executar tudo para no primeiro erro. Reiniciar interrompe a execução e descarta variáveis e uploads. Os documentos em .kalmar permanecem em disco, incluindo as saídas salvas. Ao mudar de laboratório, exporte antes de substituir as células. Reinicie o kernel para limpar definições anteriores.

Para abrir outro notebook independente, use outra porta e outro nome.

    KALMAR_PORT=8845 KALMAR_SESSION=tensores bash notebook/start.sh --cpu

## Preparação em outro Linux x86-64

Use Cargo estável recente, GCC, curl e Rust 1.88 com rust-src para o REPL. O modo CPU requer Bubblewrap e namespaces de usuário. O instalador usa Evcxr 0.21.1 e tenta compilar a mesma versão se a glibc for antiga.

    source ~/.cargo/env
    rustup toolchain install 1.88 --profile minimal --component rust-src
    bash notebook/build.sh --cpu
    bash notebook/test.sh --cpu

Para CUDA, instale Docker com runtime NVIDIA, driver compatível, cuBLAS 13, cuDNN 9 e o alvo PTX do Rust nightly. O script de inicialização detecta as bibliotecas nativas locais ou aceita KALMAR_LIBS com até três diretórios separados por dois pontos. Monte somente diretórios de bibliotecas confiáveis. A compilação de kernels usa o alvo nvptx64-nvidia-cuda.

    rustup target add nvptx64-nvidia-cuda --toolchain nightly
    bash notebook/build.sh --gpu
    bash notebook/test.sh --gpu

O binário de computação valida as saídas com referências pequenas em CPU. Os tempos de GPU variam conforme carga e aquecimento. O GEMM usa grades 3D para lotes, blocos 16×16 e tratamento de bordas. O laboratório compara uma implementação direta, outra com tiles e a primeira matriz do lote com cuBLAS. O scan aceita 1 a 256 elementos por bloco. O exemplo multi-GPU distribui dois produtos independentes por dispositivo e exige duas GPUs visíveis.

## Acesso remoto e colaboração

O servidor escuta em loopback. No cliente, encaminhe a mesma porta pelo SSH e abra localmente a URL do servidor.

    ssh -N -L 8844:127.0.0.1:8844 usuario@maquina

O link inclui uma chave aleatória com permissão para executar código. Compartilhe apenas com pessoas de confiança. A sessão e o kernel serão comuns. Recarregue para receber alterações salvas por outra pessoa. Uma revisão divergente impede sobrescrever a versão em disco. A colaboração é por revisão, sem edição simultânea de texto. Uma nova inicialização gera outra chave.

Os kernels ficam sem rede. O modo CPU usa Bubblewrap com /usr e as crates acessíveis para leitura, sem cota de memória. Docker limita memória, CPUs e processos e pode expor todas as GPUs. Use dados de teste e código confiável. Uploads CSV ou Parquet de até 16 MiB são temporários, a prévia mostra até 500 registros. Os exemplos usam caminhos em /data. A saída de uma célula tem limite de 1,5 MB e a execução tem limite de 120 segundos.

## Escopo

- Editor, execução sequencial, estado compartilhado entre células, salvamento, tabelas filtráveis, gráfico de dispersão, métricas e comparação de regressão com uma referência pela média.
- Tensor denso f64 em CPU com eixos arbitrários, broadcasting explícito, produtos em lote de dimensões compatíveis, derivadas do produto e fita de diferenciação automática tensorial e leitura e escrita de NPY.
- Atenção causal com cache KV em CPU recebe Q, K e V já projetados. É uma referência para softmax online em blocos. Integração com FlashAttention, treinamento de LLM e diferenciação de todas as operações de eixo ainda estão em aberto.
- Os kernels CUDA operam sobre exemplos f32. A execução genérica das operações de Tensor em GPU e a validação física em múltiplas GPUs continuam pendentes.

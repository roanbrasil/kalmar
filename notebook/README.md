# Kalmar Saturn Rustbook

![Kalmar Saturn Rustbook](../assets/kalmar-saturn-rustbook.png)

O editor inicia em inglês com fundo branco. O cabeçalho permite alternar entre inglês, francês, português e espanhol e escolher fundo preto. Ao trocar de exemplo, a sessão preserva células, resultados e contagens de execução. O arquivo `.irsnb` contém apenas o notebook ativo. Voltar a um exemplo recupera os resultados exibidos. As variáveis continuam vinculadas ao kernel em uso.

Para usar o analisador semântico com Ctrl+Espaço, instale `rust-analyzer` e `rust-src` no toolchain usado por `.kalmar/rust`. A inspeção GDB recompila uma célula Rust independente em ambiente isolado. Use uma linha executável e consulte a pilha e as variáveis locais. Veja também [Google Drive e colaboração entre abas](DRIVE-TABS.md).

Editor web com células Rust e Markdown. Cada processo do servidor controla um documento e um kernel Evcxr persistente. Os exemplos usam as crates do workspace. Use **Abrir notebook** e **Baixar .irsnb**. O formato nativo é JSON UTF-8 com `format: "kalmar"`, `language: "rust"`, `version: 1`, título e células `rust` ou `md`. A sessão local é salva automaticamente. Para abrir o editor, rode `bash notebook/open.sh --cpu` na raiz e mantenha o terminal aberto. Arquivos .rs são trechos de código para o REPL.

## Continuar em outro kernel

Abra **Variáveis do Rust** depois de executar uma célula com uma variável do tipo `Tensor` ou `nn::Params`. Clique em **Salvar** ao lado do nome. Depois de reiniciar o kernel ou trocar CPU por GPU, escolha **Restaurar** no mesmo exemplo. A restauração pede confirmação antes de substituir uma variável existente. A cópia conserva os valores `f64` bit a bit, as dimensões e, para parâmetros, a ordem dos pesos e o estado do gerador aleatório. A arquitetura e o otimizador precisam ser recriados separadamente.

As cópias são locais à sessão, visíveis a quem tem acesso à sessão e incluídas nas versões marcadas. Elas não acompanham downloads nem exportações para o Drive. Cada cópia admite até 1 MiB codificado em hexadecimal, com até 32 dimensões por tensor e 4.096 tensores por conjunto de parâmetros. O botão × remove a cópia atual. Versões anteriores podem mantê-la.

Uma atualização do executável do servidor não recompila os kernels já abertos. Recompile os ambientes CPU e CUDA usados e abra uma nova sessão se os métodos de cópia não estiverem disponíveis.

## Área de trabalho

A barra de menus agrupa Arquivo, Editar, Exibir, Inserir, Célula, Executar, Kernel, Ferramentas e Ajuda. Use **Ctrl+K** para pesquisar comandos, **Exibir** para trocar o tema ou a numeração de linhas e **Arquivos** para enviar, reutilizar, baixar ou excluir CSV e Parquet da sessão. A exclusão exige confirmação. Reiniciar limpa os uploads. O histórico de execução da aba registra até 50 células.

Ao importar .irsnb, a interface preserva metadados, IDs válidos, anexos e as saídas originais até limpar ou reexecutar a célula. HTML importado aparece como texto. A opção de exportar sem saídas remove resultados, contagens e o estado de widgets, mas o código e os demais metadados ainda podem conter informações pessoais. Revise-os antes de compartilhar.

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
- Atenção incremental com cache KV em CPU para Q, K e V projetados. A atenção causal em blocos e o decoder abaixo são APIs separadas.

## Waves 7 a 10

Execute os laboratórios **CPU e SIMD**, **Precisão mista**, **Transformer**, **FlashAttention CUDA** e **Distribuição**. Para atualizar instalações existentes, repita a preparação do kernel no modo escolhido. O servidor e o código das células continuam em Rust.

### Wave 7 — execução de matrizes

Em uma célula, use `execution::Engine::Simd.matmul(&a, &b, execution::Precision::F32)?`. Há uma referência escalar Cpu, seleção SIMD pela crate matrixmultiply, Cuda(id) e Ssh(host). Cada dimensão das matrizes deve estar entre 1 e 4096. Os dados de entrada e saída do Tensor permanecem em CPU e cada operação CUDA inicia um processo e copia os dados. Não use o tempo total como medida isolada do kernel.

### Wave 8 — precisão

`Tensor::pack` armazena F32, F16, BF16 ou Int8. Para F16 e BF16 a CPU reproduz o arredondamento e acumula em FP32. A GPU usa cuBLAS com operandos de 16 bits, acumulação e saída FP32. INT8 usa quantização simétrica por tensor e arredondamento para o par mais próximo. A multiplicação acumula em i32 e aplica as escalas uma vez por saída. Cada operando viaja em um byte. O backend CUDA usa cuBLAS com preenchimento para dimensões não alinhadas. WGPU expande os bytes em i32 para o shader. CPU e Simd compartilham o caminho inteiro. Atualize os workers de todos os nós antes de usar INT8. Dados não finitos ou incompatíveis com a precisão do produto geram erro.

### Wave 9 — texto e atenção

O kernel CUDA escrito em Rust aplica a estratégia de FlashAttention com softmax online causal, uma warp por consulta e blocos de 32 chaves. A entrada tem forma [tokens, largura], com até 4096 tokens, largura total até 4096 e até 32 canais por cabeça. É uma implementação própria de referência. O backward da fita roda em CPU e recalcula probabilidades por linha.

Para treinar o decoder de um bloco em um arquivo UTF-8 com 2 a 512 caracteres distintos, use o comando abaixo. O exemplo escolhe 80% do texto para treino, reserva o final para avaliação e imprime 64 caracteres de continuação gulosa. O modelo fica em memória. A avaliação requer ao menos uma janela completa no trecho reservado.

    cargo run --locked -p kalmar-tensor --example train_text -- notebook/README.md 100

O decoder usa embeddings de tokens e posições, pesos de saída compartilhados, RMSNorm, atenção multicabeça, SiLU e Adam. O treinamento é didático em CPU. O kernel CUDA atende inferência da atenção e não treina o decoder inteiro.

### Wave 10 — particionamento

`execution::distributed` divide as linhas da primeira matriz, replica a segunda e reúne os resultados na ordem original. Requer entre 1 e 64 trabalhadores e pelo menos uma linha por trabalhador. Não há recuperação de falha parcial ou treinamento distribuído. O teste multi exige duas placas distintas. O exemplo híbrido combina CPU, GPU e SSH. Execute os testes SSH fora do notebook, pois os kernels não têm rede.

Para preparar o trabalhador em um Raspberry Pi ARM64, compile na máquina de desenvolvimento e coloque o executável em ~/kalmar-worker no Pi. Ele lê uma tarefa da entrada padrão e termina, sem serviço ou porta adicional.

    rustup target add aarch64-unknown-linux-musl
    rustc --edition 2021 --target aarch64-unknown-linux-musl -C linker=rust-lld -O crates/kalmar-compute/src/bin/kalmar-worker.rs -o target/kalmar-worker
    export KALMAR_HOST=usuario@raspberry
    scp target/kalmar-worker "$KALMAR_HOST:kalmar-worker"
    cargo test --locked -p kalmar-tensor --test waves -- --ignored remote

Com a imagem GPU pronta, ajuste KALMAR_CUDA_LIB se necessário para apontar ao diretório de cuBLAS 13. Execute cada teste conforme o equipamento disponível.

    export KALMAR_COMPUTE="$PWD/notebook/cuda-worker.sh"
    cargo test --locked -p kalmar-tensor --test waves -- --ignored gpu
    cargo test --locked -p kalmar-tensor --test waves -- --ignored hybrid
    cargo test --locked -p kalmar-tensor --test waves -- --ignored multi

## Estudar um Transformer em Rust

Na barra lateral, escolha **Transformer · encoder e decoder** e execute tudo em uma sessão nova. O [notebook](samples/transformer.irsnb) mostra tokens, embeddings, posições, projeções Q/K/V, atenção bidirecional, máscara causal, atenção cruzada, blocos residuais e treino com Adam. Compare os mapas das duas cabeças e acompanhe a geração até o token de fim. Varie a temperatura, top-k e top-p. As duas frases medem memorização. O treino desse exemplo usa CPU mesmo em sessões com CUDA.

O servidor inicia o Evcxr em segundo plano. O cache preparado na construção contém dependências compiladas. Cada sessão extrai uma cópia privada e executa as células ao vivo. Aguarde o preparo inicial antes de medir o tempo das células. Para renovar apenas o cache CPU após atualizar as crates, rode `bash notebook/cache-cpu.sh`.

## Fluxos de trabalho

Usei como referências o [editor do Jupyter](https://jupyter-notebook.readthedocs.io/en/stable/notebook.html), os [recursos do Notebook 7](https://jupyter-notebook.readthedocs.io/en/stable/notebook_7_features.html) e as [opções de compartilhamento do Colab](https://research.google.com/colaboratory/faq.html).

| Área | Disponível no Kalmar | Pendente |
|---|---|---|
| Navegação e edição | Sumário, busca e substituição, divisão e união, desfazer alterações estruturais, sugestões locais com Tab | Análise semântica de projetos Rust inteiros |
| Execução | Rodar intervalos, reiniciar e executar tudo, tempos por célula, ocultar saídas | Entrada em funções e pilha de chamadas |
| Documentos | Dez versões locais marcadas, restauração e exportação sem resultados | Edição simultânea, permissões do Drive e sincronização |
| Intercâmbio | Código, Markdown, metadados, saídas de texto, imagens raster, erros e JSON | Execução de widgets de terceiros e edição de todos os tipos MIME |

Pressione Esc e depois H para ajuda. Em modo de comando, A e B inserem células, M e Y mudam o tipo e D duas vezes exclui a célula. Use Ctrl+Shift+- no editor para dividir no cursor.

## Produtos de matrizes em máquinas diferentes

Execute no host. O kernel isolado não recebe chaves SSH. Para cada nó CUDA, instale o binário kalmar-compute compilado para a arquitetura do nó em `~/.local/lib/kalmar/v02/compute` e coloque kalmar.ptx ao lado. Com dois nós GB10 acessíveis por SSH e a imagem CUDA local, rode

    export KALMAR_SPARK1='alias-do-primeiro-worker' KALMAR_SPARK2='alias-do-segundo-worker'
    export KALMAR_COMPUTE="$PWD/notebook/cuda-worker.sh"
    cargo test --locked -p kalmar-tensor --test waves -- --ignored sparks

O teste usa primeiro os dois nós e depois inclui a GPU local quando KALMAR_COMPUTE está definido. Para testar somente os dois nós, remova essa variável do ambiente.

Para o backend portátil WGPU, consulte os adaptadores disponíveis no host. O teste usa o índice zero. Verifique se o adaptador é físico ou de software antes de interpretar tempos.

    cargo build --locked -p kalmar-wgpu
    target/debug/kalmar-wgpu list
    export KALMAR_WGPU="$PWD/target/debug/kalmar-wgpu"
    cargo test --locked -p kalmar-tensor --test waves -- --ignored portable

### Variáveis da sessão

Abra **Variáveis do Rust** na barra lateral para ver os nomes e tipos definidos no kernel. A lista acompanha as execuções enquanto o painel estiver aberto. A lista inicial mostra apenas nomes e tipos e não integra o documento exportado. Reiniciar limpa a lista. Restaurar uma versão do documento não recria as variáveis, então execute novamente as células necessárias.

### Editor e depuração

Abra **Depurar tensores** na barra lateral. Células Rust destacam palavras-chave, comentários, tipos e literais. **Ctrl + Espaço** consulta os tipos já definidos no Evcxr. Tente `Tensor::` para construtores ou `prod.mat` para métodos após executar o laboratório. O índice usa as assinaturas públicas do impl de Tensor em lib.rs e uma seleção de métodos de Vec, String e str. Expressões encadeadas, tipos de terceiros e inferência de código ainda não executado ficam fora desse índice.

Em **Depurar**, clique numa instrução para marcar uma pausa antes dela. **Passo** executa a instrução atual. **Continuar** executa até a próxima pausa ou erro. Cada instrução de nível superior é enviada separadamente ao Evcxr. Um bloco, laço ou chamada inteira constitui um passo. Use anotações de tipo quando a inferência depender de uma instrução posterior. O limite por célula em depuração é 64 KiB e 512 tokens sem espaços. O registro fica na janela de depuração. Fechar preserva o estado do kernel e uma nova execução pode repetir efeitos.

Em **Variáveis do Rust** ou durante uma pausa, clique em **Inspecionar** para calcular forma, quantidade de elementos, mínimo, média e máximo dos valores finitos, quantidade de não finitos e amostra de até 32 valores. A inspeção lê todos os elementos do Tensor local e envia apenas o resumo à interface.

### Computação local e servidores de inferência

No cabeçalho, abra **Computação**. Escolha CPU ou GPU NVIDIA e confirme. A troca afeta o kernel da sessão inteira. As células e saídas permanecem no documento. Depois de uma troca bem-sucedida, reenvie os datasets e execute as células necessárias. O servidor inicia o novo kernel antes de encerrar o anterior. Os ambientes CPU e GPU devem estar preparados para permitir a troca nos dois sentidos. A opção GPU disponibiliza CUDA às funções que a utilizam explicitamente.

Nenhuma máquina remota vem configurada. Para habilitar as opções de rede, execute `bash notebook/open.sh --remote` ao iniciar uma sessão. Em **Destino dos prompts**, selecione **IP ou URL personalizada**. Informe o endereço e o nome exato do modelo. O provedor NVIDIA usa `NVIDIA_API_KEY` no servidor.

Em **Meu servidor de IA**, configure a URL base de uma API compatível com OpenAI, por exemplo `http://192.168.1.10:8000/v1` ou `https://example.org/v1`, e o nome exato do modelo. A raiz sem caminho usa `/v1/chat/completions`. Para autenticar um provedor HTTPS externo, configure KALMAR_API_URL com a URL completa de chat, incluindo `/chat/completions`, e KALMAR_API_KEY no ambiente do servidor. A chave personalizada só acompanha a URL HTTPS correspondente. Os prompts HTTP na rede local trafegam sem criptografia. Prefira os perfis SSH dos Spark.

Habilitar URLs personalizadas permite ao portador da chave da sessão enviar pedidos a partir da rede do servidor Kalmar. Não compartilhe o link com pessoas sem essa autorização. O destino remoto recebe o prompt após confirmação. As células Rust, arquivos e variáveis continuam no kernel local.

## Rustbook · CPU e CUDA

Clique em **Rust · CPU** para escolher GPU NVIDIA local e confirme. A troca inicia outro kernel e valida um GEMM com cuBLAS antes de substituir o kernel anterior. Se a inicialização falhar, o seletor mantém o destino solicitado e o indicador continua exibindo o dispositivo ativo. A troca bem-sucedida descarta variáveis e uploads. As saídas antigas ficam no notebook.

Em **CPU / NVIDIA · Tensor**, as funções abaixo usam o dispositivo do kernel. As operações Rust comuns e `Tensor::matmul` continuam em CPU. Use explicitamente os helpers para acelerar matrizes e atenção.

```rust
let a: Tensor = Tensor::ones(vec![3, 2]);
let b: Tensor = Tensor::ones(vec![2, 4]);
let c: Tensor = device_matmul(&a, &b, execution::Precision::F32)?;
let context: Tensor = device_attention(&a, &a, &a, 1)?;
println!("{:?} {:?} {:?}", active_device(), c.shape(), context.shape());
```

O servidor local usa Bubblewrap com dispositivos NVIDIA quando o host expõe os dispositivos e os binários CUDA estão instalados. Para preparar esse ambiente execute `bash notebook/build.sh --native-gpu`. O modo Docker continua disponível com `KALMAR_CUDA_BACKEND=docker`. O teste GEMM confirma o uso de CUDA antes de ativar a GPU.

O painel mostra a preferência da sessão e o indicador mostra o kernel ativo. O botão **Cancelar troca** mantém o kernel atual. Se a GPU falhar, a preferência continua disponível para uma nova tentativa. Ao iniciar, omita `--cpu` para respeitar a preferência salva.

Com `--remote`, abra **Computação** e indique o IP ou alias SSH da máquina que possui `~/.local/lib/kalmar/v02/compute`. Clique em **Test CUDA · GEMM**. O teste envia apenas uma operação sintética e salva o último destino válido no navegador. A operação não altera o kernel local. Ative esse recurso apenas em sessões privadas.

Veja o [levantamento de funcionalidades e próximas ondas](ROADMAP.md).

### Retomar um treinamento com Adam

Abra **Adam · XOR** e execute a célula Rust. Cada execução treina dez épocas em CPU. Após reiniciar o servidor, abra a mesma sessão e execute a célula novamente para continuar. Exclua a cópia **xor** no inspetor para recomeçar.

Em uma célula própria, use `// @training treino` na primeira linha. Reconstrua as camadas na mesma ordem e crie `let mut treino = nn::TrainingState::resume(resume_treino, params, 0.05)?;`. Use `treino.optimizer.apply` sobre `treino.params` e chame `treino.finish_epoch(loss)?` ao fechar cada época. Consulte `treino.losses()`, `treino.steps()` e `treino.epochs()`. A taxa inicial só vale para treinos novos. Ao alterar os dados ou a arquitetura, escolha outro nome ou exclua a cópia anterior. A verificação compara as dimensões dos parâmetros em ordem e não detecta mudanças de semântica.

A cópia é local à sessão e ao exemplo, limitada a 1 MiB codificado e excluída da exportação .irsnb. Ela contém os pesos, gerador de inicialização, hiperparâmetros, momentos e passo do Adam/AdamW e perdas. O salvamento ocorre ao concluir a célula com sucesso. Uma interrupção pode perder as épocas dessa execução. O carregador de dados e geradores aleatórios externos ficam a cargo da célula.

### Treino linear e gráfico por época

Em **Adam · CPU / CUDA**, escolha o dispositivo no menu Rust e execute a célula. A diretiva `// @training linear x5` repete a célula cinco vezes, salva cada resultado e atualiza o gráfico. Use de 1 a 99 repetições. Cada repetição executa todo o código da célula, inclusive eventuais efeitos externos. Uma falha interrompe a sequência.

`linear_epoch` usa uma camada linear sem viés, com entradas [lote, entradas], pesos [entradas, saídas] e alvos [lote, saídas]. Os produtos matriciais da previsão e do gradiente usam FP32 no dispositivo escolhido. O cálculo da perda e a atualização do Adam usam CPU. Para problemas tão pequenos, os custos da transferência e da inicialização do CUDA podem superar o tempo de cálculo.

### Arquivos binários no Rust local

Para estados maiores, use a API de arquivos de `kalmar_tensor::nn::TrainingState` em um processo Rust com acesso a armazenamento persistente.

```rust
state.save_binary("modelo.adam")?;
let restored = nn::TrainingState::load_binary("modelo.adam", 512 * 1024 * 1024)?;
let mut state = nn::TrainingState::resume(Some(restored), params, 0.01)?;
```

O segundo argumento de `load_binary` limita o tamanho do arquivo em bytes. Reconstrua as camadas com `params` na ordem original antes de retomar. A gravação usa um arquivo temporário no mesmo diretório e substitui o destino após sincronizar os dados. O formato preserva valores f64 e dispensa conversão hexadecimal. Use arquivos de origem confiável. Por padrão o kernel escreve em /tmp. O salvamento da diretiva @training continua em hexadecimal com limite de 1 MiB por estado.

### Rede densa com AdamW e checkpoints persistentes

Após atualizar o kernel e o servidor, inicie uma sessão dedicada na raiz do projeto.

```bash
KALMAR_SESSION=meu-treino KALMAR_CHECKPOINTS=1 bash notebook/open.sh --gpu
```

Abra **Dense · AdamW · CPU / CUDA**. Cada execução da célula treina dez épocas e grava `/checkpoints/dense.adam`. Reinicie com o mesmo nome e opção para continuar, inclusive com `--cpu`. O arquivo fica em `.kalmar/meu-treino.checkpoints/`. Use outro nome de arquivo ao mudar o modelo ou os dados. Sem a opção, o exemplo usa /tmp e o arquivo desaparece ao encerrar o kernel.

A pasta persistente permite que todas as células da sessão leiam, alterem e apaguem arquivos nela. Habilite apenas para código confiável. Não há cota de disco. A imagem Docker usa UID 1000 e precisa de permissão de escrita nessa pasta. Os arquivos ficam fora do .irsnb e das versões do editor.

`TrainingState::dense_epoch` recebe matrizes de pesos em ordem, sem viés, com tanh entre camadas e saída linear. Em CUDA os produtos matriciais da passagem direta e da retropropagação e a atualização AdamW usam FP32 na GPU. A CPU calcula ativações, suas derivadas, a perda e os fatores de correção de viés. Há cópias entre CPU e GPU por operação. O exemplo linear anterior continua usando Adam em CPU.

### Blocos de treino na VRAM

O exemplo **Dense · AdamW · CPU / CUDA** usa `dense.dense_epochs(active_device(), &inputs, &targets, 10)?;`. O último argumento controla quantas épocas serão executadas antes de devolver o estado ao Rustbook. O gráfico inclui as perdas individuais. O notebook atualiza o gráfico e o arquivo ao concluir o bloco. Interromper uma execução descarta o progresso desde o último bloco salvo.

Em CUDA, um processo recebe o lote completo e os pesos uma vez. Ativações tanh, perda quadrática, retropropagação e atualizações AdamW usam FP32 na GPU. O host prepara os coeficientes por passo. Os gradientes são consumidos diretamente pela atualização. No fim do bloco, apenas pesos, momentos e perdas voltam ao host. A VRAM é liberada entre chamadas. O caminho CPU repete as atualizações de uma época.

Limites do bloco CUDA local incluem 1 a 1024 épocas, até 64 matrizes de pesos, largura e tamanho do lote de 1 a 4096 e 256 MiB para o conjunto de buffers. O limite de tempo da célula continua valendo. Para medir quatro épocas com a mesma rede e o mesmo dispositivo, execute `python3 -B notebook/tests/resident.py` após preparar o kernel CUDA. O teste mede as chamadas Rust, incluindo criação de processos e transferências.

### Mini-batches e precisão mista

Abra **Mini-batches · cuBLAS**. Com GPU selecionada, o exemplo parte dos mesmos pesos em FP32, FP16 e BF16. Em CPU roda a referência FP32. As 67 amostras formam lotes de 32, 32 e 3 linhas. Dez épocas produzem 30 passos de Adam e dez perdas médias ponderadas pelo número de amostras.

```rust
model.dense_batches(active_device(), &x, &y, 10, 32, execution::Precision::BF16)?;
```

Os lotes são contíguos, sem embaralhamento. O bloco admite até 4096 amostras e 65536 passos. O conjunto completo permanece na GPU. O limite de 256 MiB inclui os buffers de conversão e de gradientes do Kalmar. A biblioteca cuBLAS pode reservar memória adicional. A seleção de kernels depende da GPU e das dimensões.

Em CUDA, os produtos matriciais da passagem direta, dos deltas e dos gradientes usam cuBLAS. Na precisão mista, os operandos são convertidos na GPU e as somas, pesos principais e momentos permanecem em FP32. Não há escalonamento dinâmico da perda. Use FP32 como referência para detectar perda de precisão. O exemplo comparativo reinicia os pesos em cada execução. Para retomar, use `save_binary` e `load_binary` como no exemplo Dense e mantenha os mesmos dados, ordem e tamanho de lote.

Para testar no Chrome com GPU e CPU, execute `python3 -B notebook/tests/mixed.py`. Na RTX 3080, um rastreamento com Nsight Systems para 32 linhas e camadas 32 → 64 → 16 registrou cinco kernels CUTLASS WMMA TensorOp por passo em cada precisão mista.

### Controles de treinamento

Abra **AdamW · Training controls**. A célula usa `nn::TrainingState::fit_dense` e plota perda e taxa de aprendizado. A API recebe `nn::fit::Options` e um destino `Target::Local` ou `Target::Nccl`.

- `batch` define linhas por mini-batch. `accumulate` controla quantos mini-batches contribuem para um passo. O último grupo usa as linhas restantes. Cada gradiente é ponderado pelo número de exemplos.
- `initial_scale` multiplica o gradiente inicial. Overflow na retropropagação reduz a escala pela metade e repete o grupo sem avançar AdamW. O treino falha se isso ocorrer na escala 1. `growth_interval` dobra a escala após passos consecutivos válidos. Zero desativa o crescimento.
- `clip_norm` limita a norma L2 global depois da acumulação e da redução. `Schedule` oferece taxa constante, queda por degraus e cosseno, com índice baseado nas épocas já concluídas.
- `early_stop` recebe paciência e melhoria mínima absoluta do MSE de treino. Mantém o último estado. Não usa validação separada. O relatório inclui taxas, escala final, repetições e cortes. Paciência e escala dinâmica reiniciam a cada chamada.
- A API faz os produtos matriciais no dispositivo escolhido. A CPU coordenadora executa ativações, controle e AdamW. Há transferências por operação. Para blocos residentes sem esses controles, use `dense_batches`.

### NCCL em dois ou mais hosts CUDA

No host coordenador, com SSH configurado para cada máquina e uma rede confiável entre as GPUs, rode o exemplo com os aliases SSH e as interfaces de rede locais de cada nó.

```bash
cargo run --locked -p kalmar-tensor --example train_nccl -- \
  "$KALMAR_SPARK1:$KALMAR_NIC1" "$KALMAR_SPARK2:$KALMAR_NIC2"
```

Cada host usa GPU 0, o worker CUDA em `~/.local/lib/kalmar/v02/compute` e o auxiliar `~/.local/lib/kalmar/nccl-v1/rank`. O auxiliar precisa de CUDA Runtime e NCCL 2. Para compilá-lo em uma máquina com a arquitetura dos nós e essas bibliotecas disponíveis ao linker, use o comando abaixo na raiz do repositório.

```bash
rustc --edition 2021 -O crates/kalmar-compute/device/nccl.rs \
  -L /usr/local/cuda/lib64 -L "$HOME/.local/lib/kalmar/nccl-v1" \
  -C 'link-arg=-Wl,-rpath,$ORIGIN:/usr/local/cuda/lib64' -o rank
```

Instale o binário na pasta indicada em cada host. O protocolo envia o identificador do comunicador via SSH. O NCCL usa sockets diretamente entre nós, sem InfiniBand. Use uma interface confiável. Os workers calculam produtos em paralelo e devolvem os resultados ao coordenador. Ele envia as contribuições de cada nó ao respectivo rank para uma soma NCCL em FP32 por passo e exige resultados iguais antes de atualizar os pesos. A criação de processos por operação tem custo alto. O exemplo mede correção em dados sintéticos. O kernel web isolado não recebe as chaves SSH.

Para reproduzir o teste de equivalência com CPU, exporte as quatro variáveis usadas no exemplo e rode `cargo test --locked -p kalmar-tensor --test controls nccl_sparks -- --ignored --nocapture`.

### Transformer distribuído pelo Rustbook

Inicie uma sessão com SSH habilitado e abra o seletor de dispositivo na barra superior.

```bash
KALMAR_SPARK_CHECKS=1 KALMAR_SESSION=transformer bash notebook/open.sh --cpu
```

Em **Distributed Transformer · NCCL**, digite uma linha por nó, com alias SSH ou IPv4, espaço e nome da interface que conecta as GPUs. Use entre dois e quatro hosts distintos e escolha de 1 a 128 passos. Clique em **Train Transformer**. O kernel de células continua local. O servidor executa um trabalho fixo de demonstração e não envia o conteúdo das células. Os nós informados nesse painel ficam somente na página.

Cada nó usa GPU 0 para uma sequência cíclica de quatro tokens com deslocamento próprio. O decoder causal de 96 parâmetros tem uma cabeça, projeções Q/K/V, softmax com máscara causal, conexões residuais, MLP com ReLU e projeção de saída. A entrada usa vetores one-hot e posições fixas. Cada thread calcula uma derivada por diferenciação automática em modo direto. Essa técnica é adequada a este modelo pequeno. Não há importação de modelos nem de datasets nesse painel.

A execução mantém um processo, um comunicador NCCL e uma alocação CUDA por nó. Cada passo soma os 96 gradientes e a entropia cruzada em uma única operação NCCL em FP32. A atualização SGD usa a média entre nós e taxa 0,2. Apenas o resultado final volta ao servidor, que compara as réplicas byte a byte e verifica os pesos e a curva de perda contra a CPU com tolerância absoluta de 0,0001. Cada execução começa com os mesmos pesos iniciais e libera os recursos ao terminar. O tempo exibido inclui SSH, inicialização e validação.

Para instalar o exemplo em outros hosts com CUDA e NCCL, compile o PTX em uma máquina com o alvo Rust nightly NVPTX e o executável na arquitetura dos nós. Estes comandos partem da raiz do projeto e usam a pasta NCCL da seção anterior.

```bash
rustc +nightly --target nvptx64-nvidia-cuda --emit asm --crate-type lib \
  -C opt-level=3 -C panic=abort crates/kalmar-compute/device/decoder.rs -o decoder.ptx
rustc --edition 2021 -O crates/kalmar-compute/device/nccl.rs \
  -L /usr/local/cuda/lib64 -L "$HOME/.local/lib/kalmar/nccl-v1" \
  -C 'link-arg=-Wl,-rpath,$ORIGIN/../nccl-v1:/usr/local/cuda/lib64' -o rank
```

Instale `rank` e `decoder.ptx` lado a lado em `~/.local/lib/kalmar/decoder-v1/` em cada host. Mantenha o binário anterior de redução em `nccl-v1`. A conexão NCCL usa sockets em uma rede confiável. Para testar pelo Chrome, exporte os dois aliases e interfaces da seção anterior e rode `python3 -B notebook/tests/cluster.py`.

## Where a cell ran

Each executed Rust cell shows a badge next to its time.

| Badge | Meaning |
|---|---|
| `CPU` | No CUDA operation finished during this run. Standard Rust code always runs on the CPU, even in a GPU kernel. |
| `GPU · <device> · n CUDA` | `n` operations finished on that device. The CUDA worker reports the name after it opens the device. |
| `Kernel GPU` | The kernel has a GPU, but its Docker image is too old to report operations. Run `bash notebook/build.sh --gpu`. |

If the GPU cannot start, the notebook keeps the CPU kernel and a banner gives the reason until you choose CPU or a retry works. After an NVIDIA driver update, every new CUDA process fails until you restart the computer. The banner shows the loaded and installed driver versions.

## Close idle sessions

Stopping the server with Ctrl+C or SIGTERM also removes its kernel, container and uploads. The saved notebook stays in `.kalmar`. Set `KALMAR_IDLE_MINUTES` to close a session after that many minutes without requests or running cells. Variables are lost when it closes.

```bash
KALMAR_IDLE_MINUTES=120 bash notebook/open.sh
```

// Portuguese source labels are stable command identifiers. Never walk notebook data.
const translateUi = (() => {
  const labels = new Map();
  for (const row of `
Uma linha por GPU. De 2 a 4 nós dividem o vocabulário e as colunas das projeções. Todos recebem os tokens do prompt.|One line per GPU. Two to four nodes split vocabulary rows and projection columns. All receive the prompt tokens.|Une ligne par GPU. Deux à quatre nœuds se partagent le vocabulaire et les colonnes des projections. Tous reçoivent les jetons.|Una línea por GPU. De dos a cuatro nodos dividen el vocabulario y las columnas de proyección. Todos reciben los tokens.
LLM local · Rust CPU|Local LLM · Rust CPU|LLM local · Rust CPU|LLM local · Rust CPU
Interromper geração|Stop generation|Arrêter la génération|Detener generación
Geração interrompida|Generation stopped|Génération arrêtée|Generación detenida
Carregando modelo local…|Loading local model…|Chargement du modèle local…|Cargando modelo local…
Colunas|Columns|Colonnes|Columnas
Usar checkpoint|Use checkpoint|Utiliser la sauvegarde|Usar checkpoint
Exportar pesos|Export weights|Exporter les poids|Exportar pesos
Com arquivo, informe um prompt. Sem arquivo, use o checkpoint da sessão.|Enter a prompt for imported weights. Without a file, generation uses the session checkpoint.|Saisissez une requête pour les poids importés. Sans fichier, la génération utilise la sauvegarde de session.|Escribe un prompt para los pesos importados. Sin archivo, se usa el checkpoint de la sesión.
Somente inspeção|Inspection only|Inspection uniquement|Solo inspección
Cabeçalho inválido|Invalid header|En-tête invalide|Cabecera inválida
Parâmetros|Parameters|Paramètres|Parámetros
Geração em lote|Batch generation|Génération par lot|Generación por lotes
Um prompt por linha. Até 16 prompts, com saídas em blocos de 16 tokens.|One prompt per line. Up to 16 prompts, with output in blocks of 16 tokens.|Une requête par ligne. Jusqu’à 16 requêtes, par blocs de 16 jetons.|Un prompt por línea. Hasta 16 prompts, con resultados en bloques de 16 tokens.
Separe até quatro hosts por vírgulas. Cada host recebe os pesos e os tokens dos prompts atribuídos a ele.|Separate up to four hosts with commas. Each host receives weights and token IDs for its assigned prompts.|Séparez jusqu’à quatre hôtes par des virgules. Chaque hôte reçoit les poids et les jetons de ses requêtes.|Separa hasta cuatro hosts con comas. Cada host recibe los pesos y los tokens de sus prompts asignados.
Executar lote|Run batch|Exécuter le lot|Ejecutar lote
Interromper lote|Stop batch|Arrêter le lot|Detener lote
Lote interrompido|Batch stopped|Lot arrêté|Lote detenido
Lote incompleto|Incomplete batch|Lot incomplet|Lote incompleto
Contexto|Context|Contexte|Contexto
Comparar CPU e CUDA|Compare CPU and CUDA|Comparer CPU et CUDA|Comparar CPU y CUDA
Latência|Latency|Latence|Latencia
Memória livre / total|Free / total memory|Mémoire libre / totale|Memoria libre / total
IDs iguais|Matching IDs|Identifiants identiques|IDs iguales
Reutilizado|Reused|Réutilisé|Reutilizado
Novo|New|Nouveau|Nuevo
Gerar texto|Generate text|Générer du texte|Generar texto
O host recebe pesos e tokens do prompt.|The host receives weights and prompt tokens.|L’hôte reçoit les poids et les jetons du prompt.|El host recibe pesos y tokens del prompt.
Use o checkpoint desta sessão. Deixe o texto vazio para usar os primeiros tokens.|Use this session’s checkpoint. Leave the prompt blank to use the first tokens.|Utilisez la sauvegarde de cette session. Laissez le champ vide pour utiliser les premiers jetons.|Usa el checkpoint de esta sesión. Deja el campo vacío para usar los primeros tokens.
Texto inicial|Prompt|Texte initial|Texto inicial
Gerar continuação|Generate continuation|Générer la suite|Generar continuación
Transformer distribuído · NCCL|Distributed Transformer · NCCL|Transformer distribué · NCCL|Transformer distribuido · NCCL
Sem arquivo, use dados sintéticos. O treino envia janelas de tokens aos nós. O checkpoint local inclui o texto tokenizado.|Without a file, training uses synthetic data. Nodes receive token windows. Local checkpoints include the tokenized text.|Sans fichier, les données sont synthétiques. Les nœuds reçoivent des séquences de jetons. La sauvegarde locale inclut le texte tokenisé.|Sin archivo se usan datos sintéticos. Los nodos reciben secuencias de tokens. La copia local incluye el texto tokenizado.
Sem checkpoint|No checkpoint|Sans sauvegarde|Sin guardar
Criar ou substituir checkpoint|Create or replace checkpoint|Créer ou remplacer la sauvegarde|Crear o reemplazar la copia
Retomar e salvar|Resume and save|Reprendre et enregistrer|Reanudar y guardar
Erro inicial vs. CPU|Initial error vs. CPU|Écart initial avec le CPU|Error inicial frente a CPU
Nós SSH e interfaces de rede|SSH nodes and network interfaces|Nœuds SSH et interfaces réseau|Nodos SSH e interfaces de red
Um nó por linha. Separe o host e a interface com um espaço.|One node per line. Separate host and interface with a space.|Un nœud par ligne. Séparez l’hôte et l’interface par une espace.|Un nodo por línea. Separa el host y la interfaz con un espacio.
Passos|Steps|Étapes|Pasos
Treinar Transformer|Train Transformer|Entraîner le Transformer|Entrenar Transformer
Use 1 a 4 nós e 1 a 128 passos.|Use 1 to 4 nodes and 1 to 128 steps.|Utilisez 1 à 4 nœuds et 1 à 128 étapes.|Usa de 1 a 4 nodos y de 1 a 128 pasos.
Treinando nas GPUs…|Training on GPUs…|Entraînement sur GPU…|Entrenando en GPU…
Erro máximo vs. CPU|Max error vs. CPU|Écart maximal avec le CPU|Error máximo frente a CPU
Entropia cruzada|Cross-entropy|Entropie croisée|Entropía cruzada
Cópias locais · fora do arquivo .irstnb|Local snapshots · excluded from .irstnb|Copies locales · hors du fichier .irstnb|Copias locales · fuera del archivo .irstnb
Salvos neste exemplo|Saved in this example|Enregistrés dans cet exemple|Guardados en este ejemplo
Restaurar|Restore|Restaurer|Restaurar
Restaurado|Restored|Restauré|Restaurado
Excluir cópia|Delete snapshot|Supprimer la copie|Eliminar copia
Substituir variável|Replace variable|Remplacer la variable|Reemplazar variable
Substituir cópia|Replace snapshot|Remplacer la copie|Reemplazar copia
Cópia inválida|Invalid snapshot|Copie invalide|Copia no válida
Tipo incompatível|Type mismatch|Type incompatible|Tipo incompatible
Kernel indisponível|Kernel unavailable|Noyau indisponible|Kernel no disponible
Sessão cheia. Exclua uma cópia.|Session full. Delete a snapshot.|Session pleine. Supprimez une copie.|Sesión llena. Elimina una copia.
Cancelar troca|Cancel switch|Annuler le changement|Cancelar cambio
Troca cancelada|Switch cancelled|Changement annulé|Cambio cancelado
Trocar CPU ou GPU local|Switch local CPU or GPU|Changer de CPU ou GPU local|Cambiar CPU o GPU local
Kernel ativo|Active kernel|Noyau actif|Kernel activo
Resultados salvos. As variáveis dependem do kernel atual.|Saved outputs. Variables depend on the current kernel.|Résultats enregistrés. Les variables dépendent du noyau actif.|Resultados guardados. Las variables dependen del kernel actual.
Usar|Use|Utiliser|Usar
Aguarde a execução atual.|Wait for the current run.|Attendez la fin de l’exécution.|Espera a que termine la ejecución.
Este dispositivo já está selecionado.|This device is already selected.|Cet appareil est déjà sélectionné.|Este dispositivo ya está seleccionado.
Trocar o kernel descarta variáveis e uploads. As células e saídas ficam no documento. Continuar?|Changing the kernel clears variables and uploads. Cells and outputs stay in the document. Continue?|Changer de noyau supprime les variables et les fichiers. Les cellules et résultats restent dans le document. Continuer ?|Cambiar el kernel elimina variables y archivos. Las celdas y salidas se conservan. ¿Continuar?
Preparando o novo kernel…|Preparing the new kernel…|Préparation du nouveau noyau…|Preparando el nuevo kernel…
Kernel pronto. Execute novamente as células para reconstruir o estado.|Kernel ready. Run the cells again to restore state.|Noyau prêt. Relancez les cellules pour restaurer l’état.|Kernel listo. Ejecuta las celdas para restaurar el estado.
Informe a URL HTTP ou HTTPS sem credenciais e o nome do modelo.|Enter the HTTP or HTTPS URL without credentials and the model name.|Indiquez l’URL HTTP ou HTTPS sans identifiants et le nom du modèle.|Indica la URL HTTP o HTTPS sin credenciales y el nombre del modelo.
Destino salvo nesta aba.|Destination saved for this tab.|Destination enregistrée pour cet onglet.|Destino guardado en esta pestaña.
GDB · Line|GDB · Line|GDB · Ligne|GDB · Línea
Stack · Rust|Stack · Rust|Pile · Rust|Pila · Rust
Preparando Rust|Preparing Rust|Préparation de Rust|Preparando Rust
Restaurar versão|Restore version|Restaurer la version|Restaurar versión
Enviar para|Send to|Envoyer à|Enviar a
Navegador sem BroadcastChannel.|This browser does not support BroadcastChannel.|Ce navigateur ne prend pas en charge BroadcastChannel.|El navegador no admite BroadcastChannel.
Conecte novamente sua conta.|Reconnect your account.|Reconnectez votre compte.|Vuelve a conectar tu cuenta.
Sessão expirada. Conecte novamente.|Session expired. Reconnect.|Session expirée. Reconnectez-vous.|Sesión caducada. Vuelve a conectarte.
Arquivo maior que 16 MiB.|This file exceeds 16 MiB.|Ce fichier dépasse 16 Mio.|El archivo supera los 16 MiB.
Falha ao carregar o login do Google.|Unable to load Google sign-in.|Impossible de charger la connexion Google.|No se pudo cargar el acceso de Google.
Janela de autorização bloqueada ou fechada.|Authorization window blocked or closed.|Fenêtre d’autorisation bloquée ou fermée.|Ventana de autorización bloqueada o cerrada.
Autorize a origem {x}. O Kalmar acessa apenas arquivos criados ou compartilhados com este aplicativo.|Authorize the origin {x}. Kalmar can access only files created with or shared with this app.|Autorisez l’origine {x}. Kalmar accède uniquement aux fichiers créés ou partagés avec cette application.|Autoriza el origen {x}. Kalmar solo accede a archivos creados o compartidos con esta aplicación.
Enviar {x} com todas as células e saídas ao Google Drive?|Upload {x} with all cells and outputs to Google Drive?|Envoyer {x} avec toutes les cellules et les résultats vers Google Drive ?|¿Subir {x} con todas las celdas y salidas a Google Drive?
Excluir o arquivo {x} deste kernel?|Delete {x} from this kernel?|Supprimer {x} de ce noyau ?|¿Eliminar {x} de este kernel?
Substituir {x} ocorrências exatas?|Replace {x} exact matches?|Remplacer {x} occurrences exactes ?|¿Reemplazar {x} coincidencias exactas?
Número da célula (1 a {x})|Cell number (1 to {x})|Numéro de cellule (1 à {x})|Número de celda (1 a {x})
Idioma|Language|Langue|Idioma
Fundo preto|Black background|Fond noir|Fondo negro
Arquivo|File|Fichier|Archivo
Editar|Edit|Édition|Editar
Exibir|View|Affichage|Ver
Inserir|Insert|Insertion|Insertar
Célula|Cell|Cellule|Celda
Executar|Run|Exécution|Ejecutar
Kernel|Kernel|Noyau|Kernel
Ferramentas|Tools|Outils|Herramientas
Ajuda|Help|Aide|Ayuda
Novo notebook|New notebook|Nouveau notebook|Nuevo notebook
Abrir notebook Rust (.irstnb)…|Open Rust notebook (.irstnb)…|Ouvrir un notebook Rust (.irstnb)…|Abrir notebook Rust (.irstnb)…
Abrir exemplo…|Open example…|Ouvrir un exemple…|Abrir ejemplo…
Renomear|Rename|Renommer|Renombrar
Salvar|Save|Enregistrer|Guardar
Marcar versão|Create checkpoint|Créer un point de contrôle|Crear punto de control
Histórico de versões|Version history|Historique des versions|Historial de versiones
Enviar CSV ou Parquet…|Upload CSV or Parquet…|Importer un CSV ou Parquet…|Subir CSV o Parquet…
Baixar notebook (.irstnb)|Download notebook (.irstnb)|Télécharger le notebook (.irstnb)|Descargar notebook (.irstnb)
Baixar sem saídas (.irstnb)|Download without outputs (.irstnb)|Télécharger sans résultats (.irstnb)|Descargar sin salidas (.irstnb)
Baixar código Rust (.rs)|Download Rust code (.rs)|Télécharger le code Rust (.rs)|Descargar código Rust (.rs)
Imprimir ou salvar PDF|Print or save as PDF|Imprimer ou enregistrer en PDF|Imprimir o guardar PDF
Compartilhar sessão|Share session|Partager la session|Compartir sesión
Colaborar entre abas…|Collaborate across tabs…|Collaborer entre onglets…|Colaborar entre pestañas…
Desativar colaboração entre abas|Disable tab sync|Désactiver la synchronisation|Desactivar sincronización
Desfazer alteração de células|Undo cell edit|Annuler la modification|Deshacer edición de celda
Refazer alteração de células|Redo cell edit|Rétablir la modification|Rehacer edición de celda
Recortar célula|Cut cell|Couper la cellule|Cortar celda
Copiar célula|Copy cell|Copier la cellule|Copiar celda
Colar acima|Paste above|Coller au-dessus|Pegar arriba
Colar abaixo|Paste below|Coller en dessous|Pegar abajo
Duplicar célula|Duplicate cell|Dupliquer la cellule|Duplicar celda
Excluir célula|Delete cell|Supprimer la cellule|Eliminar celda
Localizar e substituir|Find and replace|Rechercher et remplacer|Buscar y reemplazar
Comentar ou descomentar|Toggle comment|Commenter ou décommenter|Comentar o descomentar
Mostrar ou ocultar painel|Toggle sidebar|Afficher ou masquer le volet|Mostrar u ocultar panel
Sumário|Contents|Sommaire|Índice
Variáveis e tensores|Variables and tensors|Variables et tenseurs|Variables y tensores
Arquivos do kernel|Kernel files|Fichiers du noyau|Archivos del kernel
Mostrar ou ocultar código|Toggle code|Afficher ou masquer le code|Mostrar u ocultar código
Alternar números de linha|Toggle line numbers|Afficher les numéros de ligne|Alternar números de línea
Expandir todas as saídas|Expand all outputs|Développer tous les résultats|Expandir todas las salidas
Recolher todas as saídas|Collapse all outputs|Réduire tous les résultats|Contraer todas las salidas
Tema claro ou escuro|Toggle light or dark theme|Alterner le thème clair ou sombre|Alternar tema claro u oscuro
Tela cheia|Full screen|Plein écran|Pantalla completa
Rust acima|Rust above|Rust au-dessus|Rust arriba
Rust abaixo|Rust below|Rust en dessous|Rust abajo
Markdown acima|Markdown above|Markdown au-dessus|Markdown arriba
Markdown abaixo|Markdown below|Markdown en dessous|Markdown abajo
Título de seção|Section heading|Titre de section|Título de sección
Tabela Markdown|Markdown table|Tableau Markdown|Tabla Markdown
Código de leitura de dados…|Data loading code…|Code de chargement…|Código de carga de datos…
Editar célula|Edit cell|Modifier la cellule|Editar celda
Converter em Rust|Convert to Rust|Convertir en Rust|Convertir a Rust
Converter em Markdown|Convert to Markdown|Convertir en Markdown|Convertir a Markdown
Mover para cima|Move up|Monter|Subir
Mover para baixo|Move down|Descendre|Bajar
Dividir no cursor|Split at cursor|Scinder au curseur|Dividir en el cursor
Unir com a próxima|Merge with next|Fusionner avec la suivante|Combinar con la siguiente
Ir para célula…|Go to cell…|Aller à la cellule…|Ir a la celda…
Primeira célula|First cell|Première cellule|Primera celda
Última célula|Last cell|Dernière cellule|Última celda
Limpar saída da célula|Clear cell output|Effacer le résultat|Borrar salida de la celda
Executar célula|Run cell|Exécuter la cellule|Ejecutar celda
Executar e avançar|Run and advance|Exécuter et avancer|Ejecutar y avanzar
Executar e inserir abaixo|Run and insert below|Exécuter et insérer en dessous|Ejecutar e insertar abajo
Executar todas|Run all cells|Exécuter toutes les cellules|Ejecutar todas
Executar anteriores|Run cells above|Exécuter les précédentes|Ejecutar anteriores
Da atual até o fim|Run from here|À partir de cette cellule|Desde aquí hasta el final
Depurar célula Rust|Debug Rust cell|Déboguer la cellule Rust|Depurar celda Rust
Limpar todas as saídas|Clear all outputs|Effacer tous les résultats|Borrar todas las salidas
Histórico de execução|Run history|Historique des exécutions|Historial de ejecución
Computação e modelos…|Compute and models…|Calcul et modèles…|Cómputo y modelos…
Variáveis do Rust|Rust variables|Variables Rust|Variables Rust
Interromper e reiniciar|Interrupt and restart|Interrompre et redémarrer|Interrumpir y reiniciar
Reiniciar e executar tudo|Restart and run all|Redémarrer et tout exécuter|Reiniciar y ejecutar todo
Pesquisar comandos|Search commands|Rechercher des commandes|Buscar comandos
Buscar, substituir e restaurar|Find, replace and restore|Chercher, remplacer et restaurer|Buscar, reemplazar y restaurar
Autocompletar Rust|Rust completions|Complétion Rust|Autocompletar Rust
Abrir exemplos do Kalmar|Open Kalmar examples|Ouvrir les exemples Kalmar|Abrir ejemplos de Kalmar
Atalhos do teclado|Keyboard shortcuts|Raccourcis clavier|Atajos de teclado
Manual do notebook|Notebook manual|Manuel du notebook|Manual del notebook
Referência de Rust|Rust reference|Référence Rust|Referencia de Rust
Tutorial do Transformer|Transformer tutorial|Tutoriel Transformer|Tutorial de Transformer
Exemplos|Examples|Exemples|Ejemplos
Arquivos|Files|Fichiers|Archivos
Neste notebook|In this notebook|Dans ce notebook|En este notebook
Laboratórios recentes|Recent labs|Ateliers récents|Laboratorios recientes
Todos os exemplos →|All examples →|Tous les exemples →|Todos los ejemplos →
Transformer · encoder e decoder|Transformer · encoder and decoder|Transformer · encodeur et décodeur|Transformer · codificador y decodificador
Arquivos da sessão|Session files|Fichiers de session|Archivos de la sesión
↑ Enviar CSV ou Parquet|↑ Upload CSV or Parquet|↑ Importer un CSV ou Parquet|↑ Subir CSV o Parquet
↻ Atualizar lista|↻ Refresh list|↻ Actualiser la liste|↻ Actualizar lista
Os arquivos enviados ficam no kernel atual. Baixe uma cópia antes de reiniciar.|Files stay in this kernel. Download a copy before restarting.|Les fichiers restent dans ce noyau. Téléchargez une copie avant de redémarrer.|Los archivos quedan en este kernel. Descarga una copia antes de reiniciar.
Abrir notebook|Open notebook|Ouvrir le notebook|Abrir notebook
Baixar .irstnb|Download .irstnb|Télécharger .irstnb|Descargar .irstnb
Computação|Compute|Calcul|Cómputo
Compartilhar|Share|Partager|Compartir
▶ Executar tudo|▶ Run all|▶ Tout exécuter|▶ Ejecutar todo
Executar…|Run…|Exécuter…|Ejecutar…
Célula atual|Current cell|Cellule active|Celda actual
Acima|Above|Au-dessus|Arriba
Reiniciar e rodar tudo|Restart and run all|Redémarrer et tout exécuter|Reiniciar y ejecutar todo
■ Reiniciar|■ Restart|■ Redémarrer|■ Reiniciar
Fechar|Close|Fermer|Cerrar
Últimas 50 execuções de células Rust nesta aba. A prévia mostra até 8.000 caracteres de cada célula.|Last 50 Rust cell runs in this tab. Previews show up to 8,000 characters per cell.|50 dernières exécutions Rust de cet onglet. Aperçu limité à 8 000 caractères par cellule.|Últimas 50 ejecuciones Rust en esta pestaña. Vista previa de hasta 8000 caracteres por celda.
Limpar histórico|Clear history|Effacer l’historique|Borrar historial
Use Esc para selecionar uma célula e Enter para editá-la.|Press Esc to select a cell and Enter to edit it.|Échap sélectionne une cellule et Entrée permet de la modifier.|Usa Esc para seleccionar una celda y Enter para editarla.
Kernel Rust local|Local Rust kernel|Noyau Rust local|Kernel Rust local
GPU habilita as funções CUDA. Código Rust comum continua na CPU.|GPU enables CUDA functions. Standard Rust code stays on the CPU.|Le GPU active CUDA. Le code Rust standard reste sur le CPU.|La GPU activa CUDA. El código Rust estándar sigue en la CPU.
CPU local|Local CPU|CPU local|CPU local
GPU NVIDIA local|Local NVIDIA GPU|GPU NVIDIA local|GPU NVIDIA local
Aplicar|Apply|Appliquer|Aplicar
Destino dos prompts|Prompt destination|Destination des requêtes|Destino de las consultas
Escolha um servidor de inferência para as células @chat. O kernel Rust permanece local.|Choose an inference server for @chat cells. The Rust kernel stays local.|Choisissez un serveur pour les cellules @chat. Le noyau Rust reste local.|Elige un servidor para las celdas @chat. El kernel Rust sigue siendo local.
Usar o destino da célula|Use cell destination|Utiliser la destination de la cellule|Usar el destino de la celda
IP ou URL personalizada|Custom IP or URL|IP ou URL personnalisée|IP o URL personalizada
API compatível com OpenAI. Para a internet use HTTPS. Não inclua chaves no endereço.|OpenAI-compatible API. Use HTTPS online. Keep keys out of the URL.|API compatible OpenAI. Utilisez HTTPS sur Internet. Évitez les clés dans l’adresse.|API compatible con OpenAI. Usa HTTPS en Internet. No incluyas claves en la dirección.
Servidor|Server|Serveur|Servidor
Modelo|Model|Modèle|Modelo
Salvar destino|Save destination|Enregistrer la destination|Guardar destino
Encontrar próxima|Find next|Rechercher la suite|Buscar siguiente
Substituir tudo|Replace all|Tout remplacer|Reemplazar todo
Versões locais|Local versions|Versions locales|Versiones locales
Atalhos|Shortcuts|Raccourcis|Atajos
Baixar sem saídas|Download without outputs|Télécharger sans résultats|Descargar sin salidas
Depurar célula|Debug cell|Déboguer la cellule|Depurar celda
Clique na instrução para marcar uma pausa. Cada passo altera o kernel da sessão. Fechar mantém o estado.|Click a statement to set a breakpoint. Each step changes the kernel. Closing preserves state.|Cliquez sur une instruction pour définir un point d’arrêt. Chaque pas modifie le noyau. Fermer conserve l’état.|Pulsa una instrucción para marcar una pausa. Cada paso modifica el kernel. Cerrar conserva el estado.
Passo|Step|Pas|Paso
Continuar|Continue|Continuer|Continuar
Variáveis|Variables|Variables|Variables
Painel do notebook|Notebook sidebar|Volet du notebook|Panel del notebook
Título|Title|Titre|Título
Substituir por|Replace with|Remplacer par|Reemplazar por
Sugestões Rust|Rust suggestions|Suggestions Rust|Sugerencias Rust
Desfazer|Undo|Annuler|Deshacer
Filtrar exemplos|Filter examples|Filtrer les exemples|Filtrar ejemplos
Kernel local|Local kernel|Noyau local|Kernel local
Ações rápidas|Quick actions|Actions rapides|Acciones rápidas
Executar intervalo|Run range|Plage à exécuter|Ejecutar intervalo
Refazer|Redo|Rétablir|Rehacer
Digite um comando ou atalho|Enter a command or shortcut|Tapez une commande ou un raccourci|Introduce un comando o atajo
Buscar nas células|Search cells|Rechercher dans les cellules|Buscar en las celdas
Nome exato do modelo|Exact model name|Nom exact du modèle|Nombre exacto del modelo
Abrir painel|Open sidebar|Ouvrir le volet|Abrir panel
Recolher painel|Collapse sidebar|Réduire le volet|Ocultar panel
Menu principal|Main menu|Menu principal|Menú principal
Carregar notebook .irstnb do computador|Open a local .irstnb file|Ouvrir un fichier .irstnb local|Abrir un archivo .irstnb local
Tipo de célula|Cell type|Type de cellule|Tipo de celda
Duplicar|Duplicate|Dupliquer|Duplicar
Excluir|Delete|Supprimer|Eliminar
Depurar|Debug|Déboguer|Depurar
Mostrar ou ocultar saída|Toggle output|Afficher ou masquer le résultat|Mostrar u ocultar salida
Ctrl + Espaço para sugestões de tipos e métodos|Ctrl + Space for type and method suggestions|Ctrl + Espace pour les suggestions|Ctrl + Espacio para sugerencias
Salvo|Saved|Enregistré|Guardado
Alterado|Modified|Modifié|Modificado
Modificada|Modified|Modifiée|Modificada
Executando…|Running…|Exécution…|Ejecutando…
◌ Executando…|◌ Running…|◌ Exécution…|◌ Ejecutando…
Interrompida|Interrupted|Interrompue|Interrumpida
Falhou|Failed|Échec|Falló
Nenhuma variável.|No variables.|Aucune variable.|Sin variables.
Consultando…|Loading…|Chargement…|Consultando…
Nenhuma célula encontrada.|No matching cell.|Aucune cellule trouvée.|No se encontró ninguna celda.
Aguarde a operação atual.|Wait for the current operation.|Attendez la fin de l’opération.|Espera a que termine la operación.
Nenhuma versão marcada.|No checkpoints.|Aucun point de contrôle.|Sin puntos de control.
Selecione duas células vizinhas do mesmo tipo.|Select two adjacent cells of the same type.|Sélectionnez deux cellules voisines du même type.|Selecciona dos celdas contiguas del mismo tipo.
Kernel reiniciado. Variáveis e uploads foram removidos.|Kernel restarted. Variables and uploads were removed.|Noyau redémarré. Variables et fichiers supprimés.|Kernel reiniciado. Se eliminaron variables y archivos.
Lendo arquivos…|Reading files…|Lecture des fichiers…|Leyendo archivos…
Nenhum arquivo enviado.|No files uploaded.|Aucun fichier importé.|No hay archivos subidos.
Baixar|Download|Télécharger|Descargar
Copie uma célula primeiro.|Copy a cell first.|Copiez d’abord une cellule.|Primero copia una celda.
Selecione uma célula Rust.|Select a Rust cell.|Sélectionnez une cellule Rust.|Selecciona una celda Rust.
Nenhum comando encontrado.|No commands found.|Aucune commande trouvée.|No se encontraron comandos.
Nenhuma célula executada nesta aba.|No cells run in this tab.|Aucune exécution dans cet onglet.|Ninguna celda ejecutada en esta pestaña.
Baixar minha cópia|Download my copy|Télécharger ma copie|Descargar mi copia
Recarregar|Reload|Recharger|Volver a cargar
Desativar|Disable|Désactiver|Desactivar
Outra versão foi salva. Salvamento pausado para preservar sua cópia.|Another version was saved. Saving paused to protect your copy.|Une autre version a été enregistrée. Sauvegarde suspendue pour préserver votre copie.|Se guardó otra versión. Guardado en pausa para proteger tu copia.
Colaboração entre abas ativa|Tab sync enabled|Synchronisation des onglets active|Sincronización de pestañas activa
Sincronizado|Synced|Synchronisé|Sincronizado
ID do cliente OAuth para Web|OAuth web client ID|ID client OAuth Web|ID de cliente OAuth web
Aguarde…|Please wait…|Patientez…|Espera…
Conectar|Connect|Connexion|Conectar
Reconectar|Reconnect|Se reconnecter|Reconectar
Atualizar|Refresh|Actualiser|Actualizar
Salvar uma cópia|Save a copy|Enregistrer une copie|Guardar una copia
Autorizar Google Drive|Authorize Google Drive|Autoriser Google Drive|Autorizar Google Drive
Clique em Autorizar para abrir a janela do Google.|Click Authorize to open the Google window.|Cliquez sur Autoriser pour ouvrir la fenêtre Google.|Pulsa Autorizar para abrir la ventana de Google.
Próxima página|Next page|Page suivante|Página siguiente
Escolha um notebook para abrir.|Choose a notebook to open.|Choisissez un notebook à ouvrir.|Elige un notebook para abrir.
Nenhum notebook nesta página.|No notebooks on this page.|Aucun notebook sur cette page.|No hay notebooks en esta página.
Importação cancelada.|Import cancelled.|Importation annulée.|Importación cancelada.
Envio cancelado.|Upload cancelled.|Envoi annulé.|Envío cancelado.
Cópia salva. Atualize a lista para abrir.|Copy saved. Refresh the list to open it.|Copie enregistrée. Actualisez la liste pour l’ouvrir.|Copia guardada. Actualiza la lista para abrirla.
Informe o ID público de um cliente OAuth Web.|Enter a public OAuth web client ID.|Saisissez un ID client OAuth Web public.|Introduce un ID de cliente OAuth web público.
Autorização recusada.|Authorization denied.|Autorisation refusée.|Autorización denegada.
Reiniciar o kernel e remover variáveis e uploads?|Restart the kernel and remove variables and uploads?|Redémarrer le noyau et supprimer les variables et fichiers ?|¿Reiniciar el kernel y eliminar variables y archivos?
Substituir as células atuais? Exporte uma cópia para preservá-las.|Replace the current cells? Export a copy to keep them.|Remplacer les cellules actuelles ? Exportez une copie pour les conserver.|¿Reemplazar las celdas actuales? Exporta una copia para conservarlas.
Descartar alterações locais e carregar a versão salva?|Discard local edits and load the saved version?|Abandonner les modifications et charger la version enregistrée ?|¿Descartar cambios locales y cargar la versión guardada?
Sincronizar versões salvas entre abas deste navegador? Ative em cada aba. O código recebido nunca é executado automaticamente.|Sync saved versions across tabs in this browser? Enable in each tab. Received code never runs automatically.|Synchroniser les versions enregistrées entre les onglets ? Activez dans chaque onglet. Le code reçu ne s’exécute pas automatiquement.|¿Sincronizar versiones guardadas entre pestañas? Activa en cada pestaña. El código recibido nunca se ejecuta automáticamente.
A chave permite executar código nesta sessão. Copiar o link apenas para pessoas de confiança?|The key allows running code in this session. Copy the link for trusted people only?|La clé permet d’exécuter du code. Copier le lien uniquement pour les personnes de confiance ?|La clave permite ejecutar código. ¿Copiar el enlace solo para personas de confianza?
Esc ativa o modo de comando. Enter edita. A e B inserem acima e abaixo. M e Y alternam Markdown e Rust. C, X e V copiam, recortam e colam células. D duas vezes exclui. Z desfaz e Shift + Z refaz.|Esc enters command mode. Enter edits. A and B insert above and below. M and Y switch to Markdown and Rust. C, X and V copy, cut and paste cells. Press D twice to delete. Z undoes and Shift + Z redoes.|Échap active les commandes. Entrée modifie. A et B insèrent avant et après. M et Y passent à Markdown et Rust. C, X et V copient, coupent et collent. D deux fois supprime. Z annule et Maj + Z rétablit.|Esc activa los comandos. Enter edita. A y B insertan arriba y abajo. M e Y cambian a Markdown y Rust. C, X y V copian, cortan y pegan. D dos veces elimina. Z deshace y Mayús + Z rehace.
Ctrl + Enter executa. Shift + Enter avança. Alt + Enter insere abaixo. Tab completa nomes ou indenta. Ctrl + Shift + - divide a célula. Ctrl + S salva.|Ctrl + Enter runs. Shift + Enter advances. Alt + Enter inserts below. Tab completes names or indents. Ctrl + Shift + - splits the cell. Ctrl + S saves.|Ctrl + Entrée exécute. Maj + Entrée avance. Alt + Entrée insère en dessous. Tab complète ou indente. Ctrl + Maj + - scinde la cellule. Ctrl + S enregistre.|Ctrl + Enter ejecuta. Mayús + Enter avanza. Alt + Enter inserta abajo. Tab completa o sangra. Ctrl + Mayús + - divide la celda. Ctrl + S guarda.
`.trim().split("\n")) {
    const words = row.split("|");
    labels.set(words[0],words);
  }
  const patterns = [...labels].filter(([key]) => key.includes("{x}"))
    .map(([key,row]) => [...key.split("{x}"), row]);
  const languages = ["pt","en","fr","es"];
  const preferred = localStorage.getItem("kalmar-language");
  let locale = languages.includes(preferred) ? preferred : "en";
  function translate(text) {
    if (locale === "pt") return text;
    const key = text.trim().replace(/\s+/g," ");
    const row = labels.get(key);
    if (row) return text.replace(text.trim(),row[languages.indexOf(locale)]);
    const prefix = key.match(/^(Célula|Preparando Rust|Restaurar versão|Enviar para) /);
    if (prefix) return text.replace(prefix[1], translate(prefix[1]));
    for (const [start,end,row] of patterns) {
      if (text.startsWith(start) && text.endsWith(end))
        return row[languages.indexOf(locale)].replace("{x}", () => text.slice(start.length,-end.length));
    }
    return text;
  }
  const ignore = "output,code,pre,textarea,script,style,#steps,#outline,#recent,#labs,#tensors,#debugTensors,.syntax,.driveList,#tensorView table,#fileList strong,svg";
  const originals = new WeakMap();
  const attrs = ["title","aria-label","placeholder"];
  function update(node, attr = "") {
    const value = attr ? node.getAttribute(attr) : node.data;
    if (!value) return;
    const values = originals.get(node) || {};
    const pair = values[attr];
    const source = pair && pair.result === value ? pair.source : value;
    const result = translate(source);
    if (!pair && source === result && !labels.has(source.trim().replace(/\s+/g," "))) return;
    values[attr] = {source,result};
    originals.set(node,values);
    if (value !== result) {
      if (attr) node.setAttribute(attr,result);
      else node.data = result;
    }
  }
  function scan(node) {
    if (node.nodeType === 3) {
      if (!node.parentElement?.closest(ignore)) update(node);
      return;
    }
    if (node.nodeType !== 1 || node.closest(ignore) && node.tagName !== "TEXTAREA") return;
    for (const attr of attrs) if (node.hasAttribute(attr)) update(node,attr);
    if (node.tagName !== "TEXTAREA") for (const child of node.childNodes) scan(child);
  }
  function localize() {
    document.documentElement.lang = locale;
    scan(document.body);
  }
  function init() {
    const select = document.getElementById("language");
    select.value = locale;
    select.onchange = () => {
      locale = select.value;
      localStorage.setItem("kalmar-language",locale);
      localize();
    };
    localize();
    new MutationObserver(events => {
      for (const event of events) {
        if (event.type === "childList") {
          if (event.target.closest(ignore)) continue;
          for (const node of event.addedNodes) scan(node);
        } else if (event.type === "attributes") update(event.target,event.attributeName);
        else scan(event.target);
      }
    }).observe(document.body,{childList:true,characterData:true,subtree:true,attributeFilter:attrs});
  }
  const confirm = window.confirm.bind(window);
  window.confirm = message => confirm(translate(String(message)));
  document.addEventListener("DOMContentLoaded", init);
  return translate;
})();

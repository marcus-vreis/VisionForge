# Auditar dados e preservar um experimento

Uma configuração válida não garante que os dados sejam independentes ou que um
treino retomado seja idêntico a uma execução contínua. Este guia descreve as
checagens disponíveis e os limites de cada uma.

## Antes de treinar: auditar os splits

Na GUI de classificação, abra a seção de dados e use **Auditar imagens**. A
auditoria usa as pastas de treino, validação e teste configuradas no formulário.
Ela só começa quando solicitada; editar os caminhos invalida o resultado exibido.
O painel mostra duplicatas exatas, imagens ilegíveis e splits ausentes/vazios.
O CSV de grupos, a opção de grupos estritos e a busca por quase-duplicatas são
opcionais.

```bash
visionforge audit-data datasets/meu_dataset
visionforge audit-data datasets/meu_dataset --json auditoria.json
```

O comando lê imagens em `train`, `val` e `test`, verifica arquivos inválidos e
compara SHA-256 para encontrar imagens com os mesmos bytes em splits diferentes.
Não altera o dataset. Diretórios ausentes ou sem imagens válidas são achados.

Para outro layout, declare todos os splits que deseja comparar:

```bash
visionforge audit-data datasets/meu_dataset --split train=treino --split val=validacao --split test=teste
```

O relatório JSON vai para stdout. `--json` grava também um arquivo novo e recusa
sobrescrever um existente. Os códigos de saída são `0` (nenhum achado), `1`
(achados) e `2` (pedido inválido ou erro de leitura da entrada).

### Quase-duplicatas

```bash
visionforge audit-data datasets/meu_dataset --near-duplicates
```

`--near-duplicates` (no painel, "Procurar quase-duplicatas entre splits") abre
cada imagem e calcula um hash visual de 64 bits (dHash: a imagem em cinza a
9x8 pixels, um bit por par de vizinhos). Duas imagens em splits diferentes cujos
hashes diferem em até 6 bits entram no mesmo grupo, em `near_duplicate_groups`:
é a mesma foto reencodada (PNG e JPEG), redimensionada ou com o brilho mudado,
que vaza o teste para o treino. Pares no mesmo split não são achados; cópias
byte a byte ficam só em `duplicate_groups`. Imagens de uma cor só não têm
estrutura para comparar e ficam de fora. Uma imagem que não decodifica conta
como ilegível. Demora mais que a busca exata, porque decodifica todas as
imagens (ADR-228).

**Limites:** o hash exato só acha os mesmos bytes; o visual não acha recortes,
rotações, espelhamentos nem fotos diferentes do mesmo objeto, e pode juntar
imagens distintas muito parecidas (confira os caminhos). Um relatório limpo não
comprova ausência de toda forma de vazamento. Links de diretório não são seguidos;
links que escapam da raiz são reportados.

## Amostras relacionadas: declarar grupos

Fotos da mesma planta, paciente ou peça podem ter conteúdo diferente e ainda
ser dependentes. Declare essa relação em um CSV UTF-8 com as colunas `path,group`:

```csv
path,group
train/classe_a/foto1.png,planta_001
train/classe_a/foto2.png,planta_001
train/classe_b/foto3.png,planta_002
val/classe_a/foto4.png,planta_003
test/classe_b/foto5.png,planta_004
```

Os caminhos usam `/` e são relativos à raiz do dataset. O exemplo é ilustrativo:
o arquivo real precisa cobrir todas as imagens auditadas, sem repetir caminhos,
com grupos não vazios e sem imagens desconhecidas. Uma imagem que a auditoria
não consegue ler pode constar no CSV: ela sai na lista de ilegíveis e fica fora
da comparação de grupos.

```bash
visionforge audit-data datasets/meu_dataset --groups groups.csv --strict-groups
```

Sem `--strict-groups`, grupos compartilhados aparecem no relatório como
informação. Com a opção, tornam a auditoria inválida. A identidade do grupo é
fornecida pelo pesquisador; o programa não a infere do nome do arquivo.

Na classificação, o mesmo CSV pode orientar o K-fold:

```yaml
block: cross_validation
cross_validation:
  n_folds: 5
  stratified: true
  shuffle: true
  group_manifest: groups.csv
```

Esse fragmento complementa uma configuração de classificação existente. Todas
as imagens do pool de treino precisam ter um grupo; linhas válidas para val/test
podem permanecer no CSV. É necessário ter pelo menos tantos grupos distintos
quanto folds. A divisão mantém cada grupo em apenas um lado de cada fold.

`stratified: true` usa `StratifiedGroupKFold`; `false`, `GroupKFold`. Com
scikit-learn anterior a 1.6, `GroupKFold` exige `shuffle: false`; a aplicação
explica essa restrição antes de construir o modelo. Sem `group_manifest`, o
comportamento anterior do K-fold continua disponível. Esta opção é de CV de
classificação, não uma promessa de CV por grupos para todas as tarefas.

Na GUI de classificação, o formulário de K-fold também aceita o caminho do CSV.
O valor acompanha a configuração ao salvar/exportar YAML.

## Mesma seed, mesmos números

Com `training.deterministic: true` (o padrão), cada treino semeia o Python, o
NumPy e o PyTorch com a `training.seed`. Também liga os kernels determinísticos
do cuDNN e do próprio PyTorch (ADR-199). Em 12/11/2026, numa RTX 5060 Ti com
torch 2.14.1+cu130, duas execuções de cada tarefa (uma época, dados do
`selftest`) repetiram as mesmas métricas.

Duas operações não têm versão determinística na GPU e geram um aviso do PyTorch
no log: a cross-entropy da segmentação (`nll_loss2d`) e o backward do
`roi_align` da detecção torchvision. Nesses dois casos, a repetição observada
não é garantida. Os números também podem mudar entre GPUs, versões do
PyTorch/CUDA e com mais de um worker no DataLoader.

## Retomar um treino

O estado de retomada formato 2 preserva modelo, optimizer, scheduler, scaler,
histórico, melhor época, patience e os estados aleatórios. Arquivos formato 1
continuam legíveis com um aviso sobre a ausência de continuidade aleatória.

Uma retomada solicitada exige um checkpoint utilizável. Arquivo ausente,
ilegível ou incompatível interrompe o pedido antes de preparar o modelo; não
inicia outro treino automaticamente. A consulta ao histórico continua tolerando
arquivos antigos ou danificados. PatchCore não oferece retomada por épocas.

A equivalência foi testada em CPU, no mesmo ambiente, com `num_workers=0`, para
os loops nativos de classificação, regressão, segmentação, autoencoder e detecção
torchvision. A quantidade de épocas e a política de early stopping são mantidas.
Não foi validada equivalência bit a bit em GPU, entre ambientes diferentes ou
com múltiplos workers/prefetch. O backend Ultralytics usa sua própria retomada.

Se o fingerprint registrado comprovar que o dataset mudou, a retomada é recusada.
Mantenha datasets e outputs em pastas separadas: quando outputs estão dentro da
raiz dos dados, o manifesto inclui os próprios artefatos variáveis do treino e
a verificação avisa que a identidade não pode ser comprovada. O método `manifest`
também não detecta alterações de conteúdo que preservem tamanho e caminho.

## Exportar e verificar os registros

No detalhe de um run no histórico, **Baixar bundle do experimento** baixa esse
registro. O download respeita o perfil ativo. Um run em execução ou aguardando
retomada precisa terminar antes da exportação.

Copie o caminho da pasta do run no histórico e substitua `CAMINHO_DO_RUN`:

```bash
visionforge bundle CAMINHO_DO_RUN evidencia.zip
visionforge verify-bundle evidencia.zip
```

O ZIP inclui `run.json` e artefatos de configuração, histórico, predições e
pesos explicitamente selecionados dentro da pasta do run. Um manifesto registra
tamanho e SHA-256; ausências e exclusões ficam anotadas. A exportação recusa um
destino já existente e publica o arquivo completo de forma atômica.

O bundle é um registro verificável: não inclui o dataset, não instala bibliotecas
e não executa arquivos. Gráficos e relatórios fora da seleção são registrados
como excluídos. Verificar hashes detecta alterações em relação ao manifesto,
mas não comprova autoria nem substitui uma assinatura digital ou validação dos
resultados. A verificação não extrai o ZIP.

O ambiente do run registra versões adicionais das bibliotecas e, em um checkout
Git reconhecido do pacote, a revisão e o indicador de alterações locais. Uma
instalação sem esse checkout informa `unknown`; o repositório do pesquisador não
é usado como se fosse o código-fonte do VisionForge.

## Reproduzir um bundle

Quem recebeu o ZIP pode retreinar uma semente dele e comparar o resultado com o
que foi registrado:

```bash
visionforge reproduce evidencia.zip --data PASTA_DO_DATASET
visionforge reproduce evidencia.zip --seed 1 --output saida_repro
```

O comando verifica o bundle (como `verify-bundle`), lê o `run.json` e a
configuração direto do ZIP, sem extraí-lo, e treina pelo mesmo caminho de
`visionforge run`. Funciona com um run único, com um conjunto de réplicas, com
uma comparação pareada, com um sweep e com um K-fold de classificação,
regressão, segmentação ou detecção (seções abaixo).

- **Tarefa própria:** o bundle de uma tarefa de `user_tasks/` (`custom:<chave>`)
  também é reproduzido, mas o bundle não carrega o código da tarefa. Coloque o
  arquivo da tarefa em `user_tasks/` e rode o comando dessa pasta; uma chave que
  nenhum arquivo dali registra sai com código 2 antes de treinar. O log diz de
  qual arquivo veio o código. Um config com `model.custom_model` constrói o
  modelo de `user_models/` da mesma pasta, com o mesmo aviso.
- **Código do pesquisador:** o `run.json` de um treino que usou um arquivo de
  `user_tasks/` ou `user_models/` guarda em `user_code` o nome, o caminho (relativo
  à pasta de trabalho) e um SHA-256 do arquivo, calculado com CRLF lido como LF,
  de modo que o mesmo arquivo dá o mesmo hash no Windows e no Linux. O
  `reproduce` compara esses hashes com os do código local e traz o resultado em
  `user_code` no JSON (`status`: `same`, `different`, `no_record`, `unknown` ou
  `none`) e no log. É só informação: um arquivo diferente não recusa a
  reprodução, não muda o veredito nem o código de saída. Um registro anterior ao
  campo reproduz como antes e o log diz que não há hash para comparar. Só o
  arquivo que define a tarefa ou o modelo entra no hash; um módulo que ele
  importa não entra (ADR-266).
- **Dataset usado:** o `run.json` guarda um fingerprint da pasta do dataset
  (caminhos e tamanhos dos arquivos), e o JSON do `reproduce` traz em `dataset` a
  comparação dele com o do treino novo: `status` `same`, `different` ou `unknown`
  (com `reason`), e de cada lado `digest`, `method`, `n_files` e `total_bytes`. Com
  `different`, o log avisa: o `delta` e o veredito medem também a troca de dados.
  É só informação, como `user_code`: nada é recusado, e o veredito e o código de
  saída não mudam. Sai `unknown` numa comparação pareada, num K-fold de detecção e
  num sweep que varia o dataset, porque o registro do grupo guarda só o
  fingerprint do primeiro treino; num registro sem fingerprint; quando a saída
  fica dentro da pasta do dataset; e num YOLO do Ultralytics cujas pastas diferem
  em até 3 arquivos, porque ele grava um cache de rótulos dentro do dataset e o
  tamanho desse cache muda com o caminho da pasta (ADR-210).

- **Semente:** num run único, a semente registrada (ou `--seed`). Num conjunto
  de réplicas, `--seed` precisa ser uma das sementes do conjunto; sem ela, vale
  a primeira semente que terminou. Num sweep, a semente da vencedora (ou
  `--seed`). Num K-fold, a semente registrada (ou `--seed`), com os mesmos
  folds.
- **Dataset:** `--data` substitui o caminho registrado (na detecção, um arquivo
  vira `data_yaml` e uma pasta vira `base_dir`). Sem `--data`, o caminho
  registrado é usado se existir nesta máquina; um bundle público guarda só o
  nome final da pasta, então nesse caso o comando pede `--data`. Nada é baixado.
  Numa comparação pareada cujas variantes treinaram em datasets diferentes,
  `--data` é recusado com código 2: uma pasta só igualaria as variantes.
- **Saída:** um run novo chamado `<nome>_repro` (`<nome>_s<semente>_repro` nas
  réplicas), em `--output` ou na pasta `outputs` de sempre. O run original não
  é tocado.

A saída padrão é um único JSON com `bundle`, `kind`, `seed`, `run_dir`,
`environment_diff` (versões de Python, torch, torchvision e VisionForge e o
dispositivo, registrados e atuais), `user_code`, `dataset` e, por métrica, `recorded`, `reproduced`,
`delta`, `ci95`, `pi95` e `inside`. As métricas são as finais do teste (ou da
validação, quando a tarefa não tem teste). Nas réplicas, `recorded` é o valor
da mesma semente. Um run ou uma réplica que foi parado antes do fim não serve de
referência: `recorded` e `delta` saem `null`, com um aviso no log.

`ci95` é o intervalo t de 95% registrado para a **média** das sementes
(meia-largura t·s/√n) e aparece só como contexto: uma semente sozinha cai fora
dele com frequência bem maior que 5%, sem que nada esteja errado. O julgamento
(`inside`) usa `pi95`, o intervalo de **predição** de 95% para uma semente nova,
`média ± t(0,975; n−1) · desvio · √(1 + 1/n)`, calculado da `n`, da média e do
desvio registrados (n ≥ 2) e cortado ao domínio da métrica como o `ci95`.
`verdict` vale `inside_interval`, `outside_interval` ou `no_interval` (run
único, ou réplicas sem `pi95`). Códigos de saída: 0 dentro do intervalo de
predição ou sem intervalo, 1 fora dele ou treino com falha, 2 entrada inválida
(bundle, tipo, semente ou dataset), antes de qualquer treino. Os logs do treino
vão para a saída de erro.

### Comparação pareada

Uma comparação pareada publica uma **diferença** entre variantes, então o
veredito é sobre ela (ADR-260). O comando retreina cada variante uma vez, na
mesma semente: `--seed` precisa ser uma semente do grupo que **todas** as
variantes terminaram; sem ela, vale a primeira assim. Cada variante treina com os
`overrides` registrados, num run `<nome>_<variante>_s<semente>_repro`. São V
treinos, contra V·n do original.

Para cada par de variantes (A, B), na ordem do grupo, e cada métrica, as
diferenças registradas `d_s = x_A(s) − x_B(s)` são refeitas a partir das
sementes que as duas terminaram (n pares), com média `d̄` e desvio `s_d`. A
diferença nova `d' = x_A' − x_B'` está dentro se

`d' ∈ d̄ ± t(1 − 0,025/m; n−1) · s_d · √(1 + 1/n)`,

com m = V(V−1)/2 pares: o 5% é dividido entre os pares (Bonferroni). Com duas
variantes, m = 1 e o quantil é o mesmo das réplicas; com três variantes e cinco
sementes, ele passa de 2,776 para 3,961. O intervalo não é cortado ao domínio da
métrica: a diferença de duas métricas em [0, 1] vive em [−1, 1]. Com menos de
dois pares não há intervalo (`no_interval`); com todas as diferenças iguais
(`s_d = 0`), só a mesma diferença passa. O sinal é sempre A − B, também numa
métrica em que menor é melhor (`direction` diz qual é o caso).

Antes de treinar, o comando confere o `mean_difference` e o `n_pairs` de cada
comparação registrada contra as sementes das variantes; se não batem, o bundle
é inconsistente e o comando sai com código 2.

O JSON traz `pairs` (por par e métrica: `variant_a`, `variant_b`, `n_pairs`,
`mean_difference`, `std_difference`, a diferença `recorded` da semente,
`reproduced`, `delta`, `pi95`, `family_size`, `quantile_level`, `t_quantile` e
`inside`) e `variants` (por variante: `run_dir`, as métricas julgadas como numa
semente de réplica e o `verdict` dela). O `verdict` do comando e o código de
saída são os dos pares: 1 se alguma diferença sair do intervalo. O veredito de
cada variante é só informativo: as duas variantes podem mudar juntas (outra GPU,
outra versão de biblioteca) sem que a diferença mude.

O que isso responde: **a diferença pareada se repete numa semente registrada?**
O que não garante: que a significância ou a conclusão da comparação se repetem;
uma semente não pode dizer isso. Com poucas sementes o intervalo é largo, e
"dentro" diz pouco.

### Sweep

Um sweep registra um valor por configuração, todas na mesma semente, e nenhuma
variação entre sementes. Por isso o comando **não dá veredito** para ele
(ADR-267): retreina a configuração vencedora e relata a diferença.

- **O que treina:** a tentativa vencedora (`best_index` do grupo), com os
  `overrides` dela aplicados ao config registrado, na semente dela (a
  `training.seed` do config, ou o override dela se o sweep variou a semente).
  O run se chama como o sweep chamou a tentativa, mais `_repro` (por exemplo
  `<nome>_lr0.003_repro`). `--seed` treina outra semente; aí não há valor
  registrado para comparar (`recorded` e `delta` nulos). É um treino, contra T
  do sweep original.
- **O que compara:** as métricas pelas quais as tentativas foram ordenadas, no
  mesmo split: as de validação num sweep `grid`, `random` ou `optuna`, e as
  finais (teste) numa comparação de modelos de uma seed, que o Histórico grava
  como sweep (`mode: models`). As métricas finais do retreino vêm em
  `evaluation_metrics`, sem valor registrado: o grupo do sweep não guarda o
  teste das tentativas.
- **Sem veredito:** `verdict` é sempre `no_interval` e o código de saída é 0,
  qualquer que seja o delta (1 só se o treino falhar). `no_verdict` diz por
  quê: não há intervalo contra o qual julgar o delta, e o valor da vencedora é
  o maior de T valores com ruído, o que tende a superestimá-lo (viés de
  seleção; Cawley & Talbot 2010, Dodge et al. 2019).

O JSON traz, além das chaves de um run único, `mode`, `ranked_by`,
`metric_direction`, `trial_index`, `overrides`, `split`, `evaluation_metrics`,
`question`, `no_verdict` e `not_guaranteed`.

O que isso responde: **o valor registrado da vencedora se repete na semente
dela?** O que não garante: que a ordem do sweep ou a escolha da vencedora se
repetem. Para afirmar que uma configuração é melhor que outra, use uma
comparação pareada com várias sementes, que tem veredito (seção acima).

- **Classificação:** o sweep de classificação (blocos `grid_search`,
  `random_search` e `model_comparison`) segue a mesma regra, sem veredito
  (ADR-273). A vencedora treina como o treino de classificação simples que ela
  foi (`block: classification`, sem a seção da busca). A busca em grade e a
  aleatória ordenam por `best_val_loss` (validação) e gravam também
  `test_accuracy` e `test_f1` de cada tentativa; as linhas do JSON são essas
  três, com o valor do retreino (`best_val_loss` do `run.json` novo, as de
  teste das métricas finais). `split` continua `validation`, o split de
  `ranked_by`. A comparação de modelos compara as métricas de teste, como a das
  outras tarefas. Numa grade em `suggested_multiplier`, o `lr_multiplier` dos
  `overrides` é descartado: a taxa em que a tentativa treinou já está em
  `training.learning_rate`.
- **Bundle inconsistente:** sai com código 2, antes de procurar o dataset, um
  grupo cujo `mode` não é o do bloco (`grid`, `random`, `models`), um config sem
  a seção do bloco, uma grade ou busca aleatória sem `best_index` (os filhos
  estão na ordem em que rodaram, então não há como saber a vencedora) e uma
  tentativa sem o `model.name` (comparação de modelos) ou sem a taxa que a busca
  escolheu para ela. O `run.json` de uma tentativa isolada, que traz o bloco da
  busca sem o grupo, também sai com código 2.

### K-fold

Um K-fold registra, por métrica, a média, o desvio e o número de folds. O
comando roda o K-fold **inteiro** de novo (K treinos, o custo do original) e
julga a média nova (ADR-268). O veredito é **provisório**; o motivo está no fim
desta seção.

- **O que treina:** o config registrado, com o nome `<nome>_repro`, o mesmo
  K, os mesmos folds e a mesma regra de época. Para isso o grupo do K-fold
  passou a gravar `select_on` (época melhor ou última), `shuffle` e `fold_seed`
  (como o `KFold` do scikit-learn sorteou os folds). Na semente registrada; com
  `--seed`, outra semente nos mesmos folds.
- **Bundle antigo:** um K-fold gravado antes desses campos sai com código 2,
  antes de procurar o dataset, com uma mensagem que nomeia os campos que
  faltam. Rodar o K-fold de novo com esta versão gera um bundle reproduzível.
- **Um fold sozinho:** o bundle da execução de um só fold sai com código 2, com o
  id do K-fold a que ele pertence: um treino comum leria a divisão de treino
  inteira, não a parte daquele fold. O `run.json` do fold guarda `group_kind` e
  `fold` para isso. Um fold de regressão, segmentação ou detecção gravado antes
  desses campos só tem o nome (`<nome>_fold0`); ele é treinado como um run único,
  com um aviso no log e em `possible_fold` no JSON.
- **Classificação:** o K-fold de classificação (bloco `cross_validation`) segue
  a mesma regra (ADR-271). Ele também sorteia os folds por `stratified`
  (`StratifiedKFold` ou `KFold`) e, quando há, pelo CSV de grupos
  (`group_manifest`); esses dois vêm da seção `cross_validation` do config
  gravado, que sempre os guardou. Se essa seção não diz `stratified` ou
  discorda do grupo em `n_folds`, `shuffle`, `fold_seed` ou `select_on`, o
  bundle é inconsistente e sai com código 2. O CSV de grupos é procurado
  dentro do dataset usado (`--data` ou o caminho registrado); se não está lá,
  sai com código 2 antes de treinar. As métricas julgadas são `accuracy` e
  `f1`, as que o K-fold de classificação agrega.
- **Veredito:** para cada métrica, a média nova `m̄'` está dentro se

  `m̄' ∈ m̄ ± t(0,975; n−1) · s · √(2 · (1/n + n_te/n_tr))`,

  com `m̄`, `s` e `n` registrados. Com folds iguais, a meia-largura é 2,63·s
  para K = 5 e 1,47·s para K = 10. O intervalo é cortado ao domínio da métrica, como o `pi95`
  das réplicas. Códigos de saída como nas réplicas: 0 dentro ou sem intervalo,
  1 fora.
- **De onde sai o `n_te/n_tr`:** cada fold do grupo grava `train_size` e
  `val_size` (amostras de treino e de validação; na detecção, imagens), e o
  `n_te/n_tr` é a média das razões `val_size/train_size` dos folds que entraram
  na média registrada (ADR-287). Com folds iguais, isso dá `1/(K−1)`. Com a
  partição inteira e folds desiguais, comuns quando se divide por grupo, dá mais
  que isso e alarga o intervalo: quatro folds de 2, 4, 4 e 10 amostras dão 0,403
  em vez de 0,333, e a meia-largura passa de 3,44·s para 3,64·s. Um K-fold
  gravado entre o ADR-268 e o ADR-287, sem esses campos, continua reproduzível,
  com `1/(K−1)` como aproximação. Cada métrica do relatório diz qual foi usada em
  `test_train_ratio_source`: `fold_sizes` (os tamanhos gravados) ou
  `approximation` (`1/(K−1)`).
- **Por fold:** cada fold novo é comparado com o registrado (delta, sem
  intervalo) quando a semente é a registrada. Nenhum fold é julgado.

O JSON traz, além das chaves de um run único, `n_folds`, `shuffle`,
`fold_seed`, `select_on`, `report_dir`, `folds`, `question`, `not_guaranteed`,
`provisional` e `provisional_reason`; cada métrica traz `pi95`, `t_quantile`,
`test_train_ratio`, `test_train_ratio_source`, `half_width_factor` e o desvio e
o n registrados e novos.

O que isso responde: **a média do K-fold se repete quando ele é rodado de novo
nos folds registrados?** O que não garante: que cada fold se repete, nem que a
estimativa do K-fold esteja certa. Não existe estimador não viesado da
variância de um K-fold (Bengio & Grandvalet 2004), então qualquer intervalo
sobre a média depende de uma aproximação.

**Por que provisório.** A correção `1/n + n_te/n_tr` da variância da média é a
de Nadeau–Bengio, publicada (Nadeau & Bengio 2003; Bouckaert & Frank 2004;
Benavoli et al. 2017, que notam que ela foi pensada para subamostragem e é usada
como aproximação no K-fold). O **fator 2** não é: ele trata o registro e a
reprodução como duas estimativas com essa variância, e é uma inferência deste
projeto, sem essa forma na literatura. A única checagem foi uma simulação de
brinquedo (regressão linear, um dataset sintético, 1000 repetições por cenário):
o intervalo cobriu um K-fold com partição e semente novas em 0,968–1,000 das
repetições e um dataset novo em 0,935–0,986. Não é uma rede, não mediu o
intervalo nos mesmos folds e não substitui uma checagem com um K-fold real. O
intervalo foi derivado para uma partição e uma semente novas; nos mesmos folds
e na mesma semente, a média deve mudar menos (inferência), então o veredito
tende a ser mais tolerante do que lá.

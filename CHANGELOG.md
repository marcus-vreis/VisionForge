# Changelog

All notable changes to VisionForge are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project
follows [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

While the version is below 1.0, the config schema and the HTTP API may change
between minor releases. Configs carry a `schema_version` and are migrated on
load (ADR-039), so a config exported from an older release keeps working.

Every entry links the ADR that records *why* the change was made; the full
reasoning lives in [`docs/dev/DECISIONS.md`](docs/dev/DECISIONS.md).

## [Unreleased]

### Added

- Histórico, página de uma execução: os avisos que o `run.json` grava em `warnings` (modelo colapsado, loss que não caiu, métrica não finita, lote de uma imagem descartado e os demais) aparecem num bloco **Avisos**, acima das métricas. Antes só estavam no arquivo e no log. `GET /api/runs/{id}` passa a devolver `warnings`, lista vazia quando não há nenhum ([ADR-099](docs/dev/DECISIONS.md)).
- Histórico, página de uma execução: a **Causa da falha** aparece junto do estado quando o `run.json` a grava em `error`. Antes, quem falhava por um motivo que não gera aviso (memória da GPU, imagem corrompida, erro no código de uma tarefa própria) aparecia só como "falhou". `GET /api/runs/{id}` passa a devolver `error`, nulo quando o registro não diz; o traceback que a mensagem possa trazer fica de fora e os caminhos locais reconhecidos viram o nome final. Um caminho fora das pastas conhecidas, como `/data/...`, aparece inteiro. O `run.json` não muda ([ADR-182](docs/dev/DECISIONS.md), [ADR-174](docs/dev/DECISIONS.md)).
- Testes de contrato do `run.json` cobrem o que faltava da lacuna de campos não exercitados (`tests/core/test_run_json_yolo_and_trackers.py`): o registro do backend Ultralytics, treinado de verdade por uma época em CPU a partir do arquivo de arquitetura, sem download, e conferido contra o `results.csv` do próprio Ultralytics; o `artifacts.onnx`, gravado pela exportação ONNX real dessa execução, e o que cada leitor faz dele (a página da execução recebe o caminho, o cartão do modelo não o mostra, o bundle e os pacotes de GitHub, Zenodo e Hub não levam o arquivo); e os trackers MLflow, W&B e Comet lendo o registro que cada tarefa grava. Os clientes reais dos três trackers seguem não exercitados (extras opcionais, fora do ambiente de testes): do outro lado há um substituto em memória. `docs/STABILITY.md` (EN e PT), `docs/ROADMAP.md` e `docs/dev/DOMAIN.md` dizem o que passou a ser garantido e o que ainda não é.
- Testes de migração da config partem agora de toda tag `0.x` (`tests/utils/test_config_migration_from_releases.py`): as seis configs de exemplo que cada uma das 33 tags de `v0.1.0` a `v0.24.0` distribui, nas cinco famílias de tarefa, carregam no schema atual e mantêm todo valor que escreveram. Nenhuma precisou de passo novo de migração. As fixtures são cópias byte a byte, uma por conteúdo distinto, conferidas pelo hash do git. O que não é garantido: um campo que o arquivo omite recebe o padrão atual, não o da versão de origem ([ADR-039](docs/dev/DECISIONS.md)).
- Testes de contrato do `run.json` leem mais três registros reais de classificação que já estavam no git: dois da `0.17.0` (um treino concluído e um parado pelo usuário) e um da `0.23.0`, do estudo de variância entre sementes. O registro desse estudo que os testes já liam foi gravado pela `0.14.0`, não pela `0.22.0`, a versão que o publicou; a documentação foi corrigida. Seguem sem registro real a regressão, a anomalia e os grupos de versão anterior, e toda versão além da `0.14.0`, da `0.17.0`, da `0.18.2` e da `0.23.0` (ADR-275).

### Changed

- O SPA é construído com Node 26 (LTS) na imagem Docker (`node:26.15.1-slim`, antes `24.24.0-slim`) e na CI. Quem instala o pacote não precisa de Node, e a faixa aceita para desenvolver (`engines` do `frontend/package.json`) não muda.
- `README.md` e `docs/ROADMAP.md` alinhados à 0.24.0: saem os rótulos "próxima release" do que já foi lançado (`strategy.kind: model_comparison` no YAML, `visionforge export` por plugin, o `reproduce` de tarefa própria e de comparação pareada e o K-fold de detecção); o README passa a dizer o que o `reproduce` faz com sweep e K-fold, também da 0.24.0. Segue marcado só o uso do tamanho exato de cada fold no intervalo do `reproduce` de K-fold (ADR-287). `docs/dev/BACKLOG.md`: contagem de tasks refeita em 2026-12-24, sem mudança (75 de 78 feitas).
- O grupo de um K-fold passa a gravar, em cada fold, `train_size` e `val_size` (amostras de treino e de validação; na detecção, imagens), em todas as tarefas, pela GUI e por `visionforge run`. O `visionforge reproduce` usa esses tamanhos no intervalo da média do K-fold: o `n_te/n_tr` é a média das razões dos folds que entraram na média, em vez da aproximação `1/(K−1)`. Com folds iguais nada muda; com a partição inteira e folds desiguais, comuns quando se divide por grupo, o intervalo fica mais largo (folds de 2, 4, 4 e 10 amostras: 3,64·s em vez de 3,44·s). Cada métrica do relatório diz qual razão foi usada em `test_train_ratio_source` (`fold_sizes` ou `approximation`). Um bundle de K-fold sem esses campos segue reproduzível, com `1/(K−1)`. O fator 2, o quantil t e a regra do veredito não mudam, e o veredito continua provisório. São campos aditivos: `record_version` continua 1 (ADR-287).
- Extras de rastreamento: `mlflow` 3.18.0 → 3.19.0, `wandb` 0.31.2 → 0.32.0 e `comet-ml` 3.59.0 → 3.59.1. O MLflow 3.19.0 migra no próprio arquivo, na primeira abertura, o banco local (`mlflow.db`) criado por uma versão anterior; depois disso uma versão mais antiga do MLflow não o abre, então copie o arquivo antes se quiser voltar.
- Dependências de desenvolvimento: `mypy` 2.4.1 → 2.5.0 (no `pyproject.toml`, no `uv.lock` e no hook do pre-commit) e, no `uv.lock`, `wcmatch` 11.2 → 13.0.2 e `bracex` 3.2.1 → 3.4. Só o `bump-my-version` usa o `wcmatch`. O torch e o torchvision de cada extra não mudam.
- Dependências no `uv.lock` e no `frontend/package-lock.json`: `pyarrow` 24.0.0 → 26.0.1 (indireta, via `datasets` e `mlflow`; o projeto não importa `pyarrow`), `minimatch` 11.0.10 → 11.0.31 e `semver` 6.3.1 → 6.3.2 (as duas de desenvolvimento do frontend; a do `semver` fecha o aviso GHSA-rfgr-cjwv-66j6). Nenhuma muda o comportamento do VisionForge.
- Dependências: no frontend, `js-yaml` 5.6.2, `lucide-react` 1.96.0, `@vitejs/plugin-react` 6.4.0, `typescript-eslint` 8.79.0 e `vite` 8.4.6; no CD, `softprops/action-gh-release` v3.1.1.

### Fixed

- A nota do manifesto do bundle público e a seção "Files" do README dos pacotes do GitHub e do DVC diziam só que os caminhos locais ficam com o nome final. Agora dizem também que os endereços vão sem usuário nem senha. A nota começa pelo mesmo texto de antes, e o `format_version` do manifesto continua 1 ([ADR-174](docs/dev/DECISIONS.md)).
- Exportação para MLflow, W&B e Comet: `data.data_yaml` (detecção) e `cross_validation.group_manifest` iam como parâmetro com o caminho local do arquivo, embora a documentação diga que caminhos não são enviados. Os dois ficam de fora, assim como todo parâmetro de texto em que um caminho da máquina é reconhecido (absoluto do Windows ou POSIX, `file:`, pasta pessoal com `~`), qualquer que seja o nome do campo, o que cobre a config de tarefas próprias. Caminhos relativos e URLs continuam sendo enviados. O reconhecimento é por forma: um texto incomum que pareça caminho também fica de fora. Execuções já enviadas não são alteradas.
- Teste de um modelo Ultralytics salvo (`POST /api/runs/{id}/test`): a validação ignorava `training.workers` do run e, na GPU, abria os 8 processos de carga que são o padrão do Ultralytics, o que no Windows pode esgotar o arquivo de paginação (WinError 1455). Agora usa o valor do run, com `-1` resolvido pela memória da máquina e o mesmo teto do treino.
- O mesmo teste ignorava `training.batch_size` e validava com o lote padrão do Ultralytics (16 imagens), o que pode estourar a memória da GPU num run treinado com lote menor. Agora usa o valor do run. Como a validação do Ultralytics agrupa imagens de proporção parecida, o preenchimento das bordas depende do lote, e o mAP pode diferir um pouco do de um teste anterior do mesmo modelo.
- Bundle público, `config.*` reescrito e relatórios (Zenodo, GitHub, DVC): um caminho local escrito como endereço `file:` (`file:///home/ana/x`, `file:///C:/Users/ana/x`) ou com a pasta pessoal no meio de um texto (`~/x`, `~\x`, `~ana/x`) saía inteiro. Agora fica só o nome final, como nas outras formas. O `~ana` de um endereço da web é mantido, e o que vai para MLflow, W&B e Comet não muda (ADR-174).
- Bundle público, `config.*` reescrito, relatórios e checkpoint enviado ao Hub: uma taxa aproximada como `~ms/step` ou `~imgs/s` era lida como a pasta pessoal de uma conta (`~ana/x`) e virava `step` ou `s`. Agora uma unidade conhecida por outra fica como está; `~/x`, `~\x` e `~ana/x` continuam reduzidos ao nome final (ADR-174).
- MLflow, W&B e Comet: um parâmetro de texto com uma taxa aproximada, como `~ms/step`, ficava de fora do envio, lido como a pasta pessoal de uma conta. Agora ele vai; os trackers e o registro público seguem a mesma regra para o `~`, e `~/x`, `~\x` e `~ana/x` continuam de fora ([ADR-170](docs/dev/DECISIONS.md)).
- Bundle público, `config.*` reescrito e o `run.json` e o `params.yaml` dos pacotes do GitHub e do DVC: um endereço com credencial (`https://usuario:token@host/...`) escrito na config ou no `run.json` ia inteiro. Agora vai sem usuário nem senha, pela mesma regra do checkpoint do Hub; só o usuário `git` sozinho é mantido. O arquivo da execução não muda, e o que já foi publicado também não: se havia um token num endereço, revogue-o ([ADR-174](docs/dev/DECISIONS.md)).
- README dos pacotes do GitHub e do DVC: era escrito a partir do registro bruto, então um nome de modelo com caminho local ou com credencial num endereço (possível em tarefa própria ou num `run.json` importado) saía inteiro nele, embora o `run.json` ao lado já fosse reduzido. Agora os textos do README seguem a mesma regra do registro público ([ADR-174](docs/dev/DECISIONS.md)).
- MLflow, W&B e Comet: um parâmetro de texto com um endereço assim também ia com a credencial. Agora vai sem usuário nem senha. Se um token já foi enviado ao W&B ou ao Comet, revogue-o ([ADR-170](docs/dev/DECISIONS.md)).
- Exportação para o Hugging Face Hub: num texto como `https://a.com","b@c.com`, o que vinha entre o endereço e o `@` era lido como usuário e saía do checkpoint enviado (virava `https://c.com`). Uma aspa seguida de separador agora encerra o endereço ([ADR-174](docs/dev/DECISIONS.md)).
- Exportação para o Hugging Face Hub: o checkpoint do Ultralytics levava os caminhos locais que ele grava dentro do `.pt` (a pasta do run, o `data.yaml` e a raiz do repositório git), com o nome da conta. O `.pt` ou `.pth` enviado agora traz só o nome final de cada um; os pesos e o arquivo da execução não mudam, e um checkpoint sem caminho vai byte a byte como antes. O arquivo não é desserializado para isso. O que já foi enviado não é alterado ([ADR-288](docs/dev/DECISIONS.md)).
- Exportação para o Hugging Face Hub: o checkpoint do Ultralytics leva o endereço do remoto `origin` do repositório git e, se ele tivesse credencial (`https://usuario:token@host/...`), ela ia junto. O arquivo enviado agora traz os endereços sem usuário nem senha; só o usuário `git` sozinho (`ssh://git@host/...`), que não é segredo, é mantido. O arquivo da execução não muda. Quem já enviou um checkpoint de um repositório com token no remoto deve revogar o token ([ADR-288](docs/dev/DECISIONS.md)).
- Exportação para o Hugging Face Hub: um nome de classe com forma de caminho, como os ids do Open Images (`/m/01g317`), perdia o começo no checkpoint enviado (virava `01g317`). Os nomes de classe do modelo agora vão como foram gravados ([ADR-288](docs/dev/DECISIONS.md)).
- Bundle público, `config.*` reescrito, pacotes do GitHub e do DVC, checkpoint enviado ao Hub e parâmetros do MLflow, do W&B e do Comet: um remoto git na forma curta (`usuario@host:pasta/repo.git`) ia com o usuário, embora a nota diga que os endereços vão sem usuário nem senha. Agora vai sem ele; só o usuário `git` é mantido. E-mail, `host:porta`, caminho do Windows e métricas como `mAP@0.5:0.95` não mudam. A regra cobre também o usuário com domínio do Windows (`DOM\usuario@host:pasta/repo.git`), o host IPv6 com zona (`usuario@[fe80::1%eth0]:pasta/repo.git`) e o caminho que começa numa unidade do Windows (`usuario@host:C:\pasta\repo`). Um remoto sem barra no caminho nem `.git` no fim (`usuario@host:repo`) ainda leva o usuário, porque tem a mesma forma de um e-mail seguido de dois-pontos; só sai quando o host é um IP (`usuario@10.0.0.5:repo`), que nenhum e-mail tem. O inverso também vale: um texto com a forma de remoto, como um e-mail colado a dois-pontos e a um texto com barra (`ana@lab.org:sim/nao`), perde o trecho antes do `@`; a métrica escrita `AP@IoU:0.5/0.95` fica como está. Um endereço sem esquema com porta e caminho (`usuario@host:8080/pasta`) também vai sem o usuário. O que já foi publicado não muda ([ADR-174](docs/dev/DECISIONS.md), [ADR-288](docs/dev/DECISIONS.md)).
- Painel do Hugging Face Hub: o aviso sobre o checkpoint citava só os caminhos locais. Agora diz também que os endereços reconhecidos vão sem usuário nem senha ([ADR-288](docs/dev/DECISIONS.md)).
- Regressão, detecção, segmentação, anomalia e tarefas próprias: ao sair da aba da tarefa e voltar, a estratégia do painel voltava para **Treino simples**, enquanto o botão de treinar seguia na escolhida antes (por exemplo, **Rodar sweep**) e o clique não fazia nada. A estratégia escolhida agora continua ao voltar, e o botão roda o que o painel mostra ([ADR-059](docs/dev/DECISIONS.md)).
- Campos numéricos da interface: um número com vírgula decimal era cortado na vírgula sem aviso (`0,0005` virava `0` e `2,5` virava `2`), e num campo como `weight_decay` o treino rodava com esse valor. A vírgula agora vale como ponto, e um texto que não é um número inteiro ou decimal mantém o valor anterior em vez de virar parte dele.
- Classificação e tarefas próprias: nos campos de lista (médias e desvios da normalização, opções de um `choice` no random search) e nos valores extras do grid, o ponto e a vírgula sumiam ao digitar: `0.01` virava `1`, `0.5, 0.5, 0.5` virava `50505` e `resnet18, resnet50` virava uma opção só. O texto agora é lido ao sair do campo ou com Enter, como nos campos numéricos.
- Classificação e tarefas próprias: ao importar um YAML que omite campos, o formulário mostrava 0 nos números e desligadas as chaves omitidas, embora o treino usasse o padrão (com `configs/baseline.yaml`, a augmentação aparecia desligada e rodava ligada; sem `epochs`, entrar e sair do campo gravava 1 época). A importação agora completa o que falta com os padrões do schema; o que o arquivo escreve não muda.
- Classificação, grid search: aplicar a sugestão de otimizador e learning rate do modelo mudava o campo, mas não o primeiro valor do eixo do grid, que treinava com o valor antigo. Os dois agora mudam juntos, como na edição à mão.
- Histórico: ao abrir uma seed logo depois de outra (seed A, voltar ao grupo, seed B), um teste da A que terminasse com a B aberta trocava o nome, as métricas e o checkpoint da página pelos da A, e o resultado da exportação ONNX e as mensagens da A continuavam na página da B. Cada execução agora tem a sua página.
- Histórico: excluir a última execução listada por um filtro (tipo, bloco, status ou aba de tarefa) deixava a lista vazia com o filtro ativo e sem nada na tela que o limpasse. O filtro sem execuções agora volta para "todos".
- Aba **Resultados** da folha de treino, em busca, K-fold, comparação e réplicas: a tabela dos treinos já concluídos sumia enquanto o seguinte não terminava a primeira época. Agora ela continua na tela, abaixo do aviso de espera.
- Folha de treino de uma execução na fila: não tinha nenhum botão para sair dela, e a interface ficava coberta até a vez chegar. Agora ela pode ser minimizada, como a de um treino em andamento, o que dá acesso à fila.
- Histórico, página de uma execução de tarefa própria: oferecia exportar ONNX, inferência em lote, Grad-CAM, rótulos suspeitos e teste em outro dataset, ações que o servidor recusa para essas tarefas. Elas não aparecem mais, e a página usa a cor da tarefa em vez da cor da classificação ([ADR-058](docs/dev/DECISIONS.md)).
- Acompanhamento do treino: ao passar a seguir outra execução com uma consulta da anterior ainda em voo, a resposta atrasada da anterior encerrava o acompanhamento da nova e punha o resultado antigo no lugar. Respostas de uma execução que a página não acompanha mais agora são descartadas.
- Se a conexão caísse justamente ao buscar o resultado de um treino que terminou bem, a folha dizia que o treino falhou e parava de acompanhar. Agora a busca é refeita como a das outras consultas, e o treino aparece como concluído quando o resultado chega.
- Quando o servidor recusava um envio com um motivo próprio (por exemplo, o perfil ainda não entrou numa conta Google para treinar no Colab), a interface dizia sempre "Já existe um experimento em execução". Agora ela mostra o motivo que o servidor deu.
- Experimento com `#`, `?` ou `%` no nome (por exemplo, "teste #3"): o resultado do treino não era encontrado no fim, e as figuras do Histórico, das explicações e dos resultados não abriam. Os endereços agora levam o nome inteiro.
- Um pedido recusado por validação fora do formulário de treino (detectar os splits de uma pasta fora das permitidas no servidor, por exemplo) dizia apenas "Erros de validação no formulário". Agora aparece o motivo que o servidor deu.
- Servidor compartilhado: se a releitura da sessão falhasse logo depois de enviar ou apagar um dataset ou um arquivo de tarefa, a interface passava a se comportar como instalação local, sem o usuário e com botões que o servidor recusa, até a página ser recarregada. Agora ela mantém a sessão que tinha.
- Botão de baixar o model card em markdown (Histórico e página de resultados): quando o servidor não entregava o arquivo, nada acontecia na tela. Agora aparece o motivo.
- Laboratório (**Refazer divisão**, **Incorporar**, **Unir** e **Importar COCO**): trocar o arquivo de grupos ou a pasta depois da análise mantinha a análise anterior, e o dataset novo era gravado com ela, sem respeitar o que estava no campo. Agora a troca descarta a análise e pede outra, e o campo fica travado enquanto uma está em andamento.
- Laboratório: se o servidor reiniciasse durante uma análise, uma varredura ou uma gravação, a tela ficava em "Analisando" para sempre, sem deixar começar outra. Agora ela mostra o motivo e libera o botão. Uma falha passageira na consulta também não deixa mais a mensagem de erro ao lado do resultado.
- Guia da interface: as setas do teclado dentro de um campo do formulário trocavam o passo do guia em vez de mover o cursor. Agora elas ficam com o campo.
- Folha **Datasets**: não era anunciada como diálogo, não recebia o foco ao abrir e não fechava com Esc. Agora ela se comporta como o Laboratório: o foco entra, fica dentro dela e volta ao botão que a abriu, e o botão × tem nome para leitores de tela.
- Regressão e segmentação: um YAML importado com `model.custom_model` (ou, na regressão, `model.timm_model`) treinava esse modelo sem dizer isso na tela, que mostrava só o backbone escolhido; trocar o backbone não mudava o que treinava, e não havia como limpar o campo. As etapas Modelo e Revisão agora dizem qual modelo treina, com o botão que volta à arquitetura da tela, como na classificação ([ADR-208](docs/dev/DECISIONS.md)).
- Classificação, **Réplicas** e **Comparação replicada**: escolher uma das duas desligava o Transfer Learning, e o pedido ia sempre com `block: classification`. Agora o Transfer Learning ligado na etapa Modelo continua ligado e vai com o pedido, e pode ser ligado e desligado com uma das duas escolhida. Um bloco de vários treinos (K-fold, grid, random search) continua dando lugar ao treino simples ([ADR-056](docs/dev/DECISIONS.md)).
- Página da execução: um teste gravado antes de uma retomada do treino (`before_resume` no `run.json`) aparece com a marca "antes da retomada", porque o checkpoint que ele avaliou pode ter mudado depois ([ADR-092](docs/dev/DECISIONS.md)).
- Painel da **Fila**: não era anunciado como diálogo, não recebia o foco ao abrir e não fechava com Esc. Agora ele se comporta como a folha Datasets: o foco entra, fica dentro dele e volta ao botão que o abriu, e o botão × tem nome para leitores de tela. Com um guia aberto, o Esc continua sendo do guia.
- Classificação, random search: o nome de um parâmetro perdia o foco a cada tecla, e um nome que começasse com o de outra linha (`training.lr_min` com `training.lr` já na lista) perdia a tecla que os igualava. O nome agora é lido ao sair do campo ou com Enter, como nos campos de lista, e um nome que outra linha já tem mantém o anterior.
- Classificação, grid search: um valor extra digitado com vírgula decimal (`0,5`) ficava como texto, marcado como inválido. A vírgula agora vale como ponto, como nos outros campos numéricos.
- Um envio recusado por validação com um erro que não diz o campo (sem `loc`) fazia a interface falhar sem mostrar nada. Agora aparece a mensagem sozinha, e Regressão e Segmentação deixam de pôr ": " na frente de um erro que vale para a config inteira.
- Página de resultados: o motivo de um model card que não baixou continuava na tela ao passar para outra execução. Agora ele sai junto com a execução a que se refere.
- Laboratório, **Juntar com outro dataset** e **Exportar para COCO**: uma imagem deixada de fora por estar em subpasta da divisão ou, na união, por ter um rótulo ilegível aparecia com o código do motivo (`in_subfolder`, `bad_label`). Agora a tela diz o motivo por extenso ([ADR-167](docs/dev/DECISIONS.md), [ADR-169](docs/dev/DECISIONS.md)).
- Laboratório, **Importar COCO**: as fotos com orientação EXIF cujas caixas podem estar no quadro errado (`ambiguous_orientation`, `orientation_mismatch`) apareciam como código, entre as imagens alteradas. Agora a prévia as separa em **Fotos para conferir** e diz o que aconteceu e o que conferir ([ADR-169](docs/dev/DECISIONS.md)).
- Explorador de datasets, detecção: o resumo passa a avisar quantas imagens em subpastas da divisão o treino com Ultralytics lerá a mais do que as contadas ali, com a contagem por divisão ([ADR-165](docs/dev/DECISIONS.md)).
- Modo servidor, painel da **Fila**: a dica do botão de remover um treino em espera passa a dizer que um dataset marcado para apagar, já usado por outro treino e mantido só para este, é apagado na hora ([ADR-249](docs/dev/DECISIONS.md)).
- Bundle público, `config.*` reescrito, relatórios (Zenodo, GitHub, DVC) e checkpoint enviado ao Hub: num caminho dentro de um texto, como o erro de uma semente, de um fold ou de um trial, um nome de conta com espaço (`C:\Users\Ana Silva\dados\x.csv`) ficava inteiro, com as pastas seguintes. Agora fica só o nome final. Um espaço em outra pasta do caminho (`C:\dados\Meus Dados\x.csv`) ainda o corta. O que já foi publicado não muda ([ADR-174](docs/dev/DECISIONS.md)).
- Versionar com DVC: se o commit de **Preparar pasta** falhava (git sem nome e e-mail, hook que recusa), preparar de novo respondia "pronta" sem commitar os arquivos do `dvc init`, e um clone do repositório não teria a configuração do DVC. Agora o segundo preparo faz esse commit, ou repete o erro do git ([ADR-176](docs/dev/DECISIONS.md)).
- Versionar com DVC: com `cache.type` hardlink ou symlink no DVC, exportar de novo a mesma execução, o caminho para repetir um `dvc push` que falhou, dava erro 500, porque os pesos na pasta são uma ligação somente leitura para o cache. Agora pesos iguais ficam como estão, e pesos diferentes substituem a ligação sem escrever no cache ([ADR-176](docs/dev/DECISIONS.md)).
- `visionforge run`: uma chave que a config da tarefa não conhece, por erro de digitação (`learing_rate`) ou por estar na seção errada, era descartada em silêncio, e o treino usava o valor padrão. Agora o log avisa com o caminho de cada chave ignorada (`training.learing_rate`), nas cinco tarefas; a config continua carregando. Vale também para a config dentro de um envelope `strategy`.
- K-fold de classificação: a quantidade de pastas de classe não era conferida com `task` e `model.num_classes`, como no treino simples. Com `task: binary` e três pastas, cada fold treinava até o fim e só falhava na avaliação; com `num_classes` maior que o número de pastas, terminava como sucesso. Agora é recusado antes do primeiro fold, com a mesma mensagem do treino simples.
- Grid e random search de classificação: o `best_config.yaml` trazia os hiperparâmetros vencedores, mas mantinha o bloco e o espaço da busca, então `visionforge run best_config.yaml` refazia a busca inteira. Agora o arquivo treina só a config vencedora (`block: classification`); o espaço de busca continua no YAML de origem e no grupo do Histórico.
- Sweep pelo YAML (`strategy.kind: sweep`, modos `random` e `optuna`): um limite escrito `1e-5` chegava como texto, porque o YAML só lê expoente como número com ponto decimal (`1.0e-5`), e o sweep parava com um erro que não citava o campo. Agora o limite é convertido. Um limite que falta, não é número finito ou não é positivo em `log_uniform`, e um eixo de grid que não é lista, são recusados antes do primeiro treino, com o nome do parâmetro.
- Gravação do `run.json`: o arquivo era reescrito no lugar, então uma falha no meio (disco cheio, queda) ao anexar um teste a uma execução já concluída o deixava truncado, e a execução sumia do Histórico com as métricas. Agora todo registro é gravado ao lado e trocado de uma vez: se a gravação falha, o anterior fica. No Windows, a troca é tentada por até um segundo quando outro programa segura o arquivo.
- Teste de uma execução em outro dataset (`POST /api/runs/{id}/test`), nas cinco tarefas: o `run.json` era lido antes da avaliação e regravado inteiro depois, então o que outro teste, uma suíte de robustez ou uma retomada gravasse nesse intervalo sumia sem aviso. Agora o registro é relido na hora de acrescentar o teste, sob uma trava ([ADR-286](docs/dev/DECISIONS.md)).
- Download de dataset do torchvision (CIFAR, MNIST...): baixar de novo para a mesma pasta respondia 500 no Windows e deixava as imagens de validação também em treino, o que infla a métrica de validação. Agora os dois splits continuam separados, também quando o limite de imagens muda entre um download e outro, e em todos os sistemas. Quem repetiu um download no Windows e viu o erro deve baixar outra vez ou apagar a pasta ([ADR-068](docs/dev/DECISIONS.md)).
- GUI: quando o bloco de treino não podia ser importado (instalação danificada, DLL do torch que não carrega), a execução ficava "em andamento" para sempre, sem mensagem. Agora ela termina como falha, com o erro da importação, e a fila segue ([ADR-185](docs/dev/DECISIONS.md)).
- Exportar o cartão do modelo (`GET /api/runs/{id}/export_md`) ou a evidência de réplicas de um experimento com travessão, grego, japonês ou outro caractere fora do latin-1 no nome dava erro 500. Agora baixa. A GUI salva o arquivo com `_` no lugar desses caracteres; o nome exato vai no campo `filename*` da resposta ([ADR-146](docs/dev/DECISIONS.md)).
- GUI: as estatísticas, as amostras e as miniaturas de um dataset ignoravam arquivos `.tif` (só liam `.tiff`), então um conjunto que o treino lê aparecia com 0 imagens. O tamanho de imagem sugerido também os ignorava. Agora os dois são lidos.
- Estatísticas e amostras de dataset de detecção: um `classes.txt` ou `names.txt` salvo em ANSI, com acento nos nomes, dava erro 500 sem dizer qual arquivo corrigir. Agora a resposta é 400, com o nome do arquivo e o pedido para salvá-lo em UTF-8. Um arquivo de rótulos com um byte fora do UTF-8 não derruba mais as estatísticas.
- Tarefas criadas pelo pesquisador: uma métrica devolvida como `np.float32` (o que o numpy e o scikit-learn costumam dar) ou como tensor derrubava a execução na hora de gravar o `run.json`, e o treino terminado se perdia do histórico. Agora ela é gravada como número, nas tarefas com e sem loop próprio.
- Detecção com YOLO/RT-DETR: continuar uma execução parada recomeçava o treino da época 1, sem aviso, porque o Ultralytics apaga do `last.pt` o otimizador e a época quando o laço termina. Agora a execução parada guarda esse estado e continua da época seguinte; o `last.pt` dela fica maior por isso. Uma execução parada em versão anterior, ou encerrada pela parada antecipada, não tem mais o estado: continuar responde com erro em vez de treinar tudo de novo ([ADR-093](docs/dev/DECISIONS.md), [ADR-138](docs/dev/DECISIONS.md)).
- Versionar com DVC: o checkpoint era copiado byte a byte, então um `.pt` do Ultralytics levava ao remoto do DVC os caminhos locais gravados dentro dele, com o nome da conta, e o endereço do `origin` do repositório git, com usuário e token se ele os tivesse. Agora a cópia versionada passa pela mesma redução da exportação para o Hub, e a prévia, o tamanho e o resumo confirmado são os dessa cópia. Os pesos e o arquivo da execução não mudam. O que já foi versionado continua no histórico do git, no cache e no remoto: se havia um token no endereço, revogue-o ([ADR-176](docs/dev/DECISIONS.md), [ADR-288](docs/dev/DECISIONS.md)).
- Sweep, grid e random search de classificação e comparação replicada: variar `model.name` com `model.timm_model` ou `model.custom_model` preenchido treinava o mesmo modelo em todas as tentativas, porque esses campos valem no lugar do nome, e o ranking e os testes pareados saíam como se comparassem arquiteturas. Agora o pedido é recusado antes de treinar, com o nome do campo, como a comparação de modelos já fazia: 422 na API (também no Colab) e erro na CLI (código 2 num envelope `strategy`). Uma variante que esvazia o campo, ou um eixo sobre o próprio campo, continua valendo. Resultados antigos com essa combinação não são corrigidos: confira `config.model` no `run.json` ([ADR-265](docs/dev/DECISIONS.md)).
- Réplicas e comparação replicada de classificação, no envelope `strategy` e na API: uma config com `block: transfer_learning` era aceita, mas cada seed treinava a rede inteira, sem congelar nada, e o `run.json` dizia `transfer_learning`. Agora cada seed treina o bloco que a config pede. Um bloco que não é um treino só (`grid_search`, `cross_validation`...) é recusado antes de treinar, com 422 na API e código 2 na CLI, e também uma variante que muda uma seção que o bloco dela não lê. Execuções antigas não são corrigidas: uma seed com `config.block: transfer_learning` e sem a chave `transfer_learning` no topo do `run.json` foi treinada sem congelar ([ADR-056](docs/dev/DECISIONS.md)).
- Um treino que caía com erro no meio (memória da GPU, imagem corrompida, erro no código de uma tarefa própria) sumia: os pesos e o estado para continuar ficavam na pasta, mas sem `run.json` a execução não aparecia no Histórico nem podia ser retomada. Agora ela fica no Histórico como falha, com o erro e as épocas treinadas, e pode continuar da última época salva. Vale para as cinco tarefas e para as tarefas próprias que usam o loop do VisionForge (estas sem retomada, que já não tinham). Um processo morto pelo sistema ainda não deixa registro. Uma seed, um fold ou uma tentativa de busca que cai aparece como uma execução com falha ([ADR-182](docs/dev/DECISIONS.md), [ADR-095](docs/dev/DECISIONS.md)).
- Continuar uma execução parada apagava os testes feitos com ela (**+ testar** e robustez): o fim do treino regravava o `run.json` com a lista vazia. Agora os testes ficam, nas cinco tarefas, e cada um que já existia ganha `before_resume: true`, porque a retomada pode ter trocado o melhor checkpoint; o cartão do modelo avisa isso no teste. O que uma retomada anterior já apagou não volta ([ADR-092](docs/dev/DECISIONS.md)).
- Detecção com YOLO/RT-DETR: exportar para ONNX regravava o `run.json` lido antes da exportação, então um teste que terminasse enquanto ela rodava sumia da execução. Agora só o caminho do ONNX é acrescentado, sobre o registro do momento ([ADR-286](docs/dev/DECISIONS.md)).
- Modo servidor: anotar no `run.json` que o dataset enviado foi apagado depois do treino podia apagar um teste que terminasse no mesmo instante, porque essa escrita não esperava as outras. Agora ela usa a mesma trava dos testes ([ADR-286](docs/dev/DECISIONS.md)).
- Bundle público, `config.*` reescrito, relatórios (Zenodo, GitHub, DVC) e checkpoint enviado ao Hub: um caminho que terminava na própria pasta da conta (`C:\Users\Ana Silva`, `/home/ana`) virava só o nome final, que é o nome da conta. Agora vira `~`. Num texto sem aspas, só a primeira palavra de um nome com espaço é reconhecida (`C:\Users\Ana Silva vazia` vira `~ Silva vazia`). O que já foi publicado não muda ([ADR-174](docs/dev/DECISIONS.md)).
- Detecção: um `classes.txt` ou `names.txt` fora do UTF-8 (salvo como ANSI, por exemplo) derrubava o treino com um `UnicodeDecodeError` cru. A mensagem agora diz qual arquivo salvar de novo em UTF-8, como a leitura da pasta na tela já dizia.
- Versionar com DVC: disco cheio, falta de permissão ou arquivo em uso ao ler a execução ou gravar no repositório devolvia um erro 500 genérico. A resposta agora traz o motivo do sistema, e o caminho fica só no log ([ADR-176](docs/dev/DECISIONS.md)).
- Detecção com YOLO/RT-DETR: continuar uma execução parada recomeçava o treino da época 1, sem aviso, porque o Ultralytics apaga do `last.pt` o otimizador e a época quando o laço termina. Agora a execução parada guarda esse estado e continua da época seguinte; o `last.pt` dela fica maior por isso. Uma execução parada em versão anterior não tem mais o estado: continuar responde com erro em vez de treinar tudo de novo ([ADR-093](docs/dev/DECISIONS.md), [ADR-138](docs/dev/DECISIONS.md)).
- MLflow: quando o banco local foi gravado por outra versão do MLflow e a instalada se recusa a abri-lo, o Histórico mostrava só `MlflowException`. Agora ele e o log dizem o que houve e o que fazer: copiar o banco e rodar `mlflow db upgrade sqlite:///outputs/mlflow/mlflow.db`, ou atualizar o MLflow se ele for o mais antigo. O VisionForge não migra o banco. No `tracking.json` da execução, `error` vale `DatabaseSchemaMismatch` nesse caso ([ADR-170](docs/dev/DECISIONS.md)).
- Painel do Hugging Face Hub: o aviso dizia que os caminhos e endereços do checkpoint são reduzidos também quando o arquivo era `.onnx` ou `.safetensors`, que vão como foram gravados e podem trazer metadados em texto (o ONNX do Ultralytics cita o `data.yaml` do treino). Para esses dois formatos o aviso agora diz isso ([ADR-288](docs/dev/DECISIONS.md)).
- `visionforge reproduce`: numa comparação pareada cujas variantes treinaram em datasets diferentes (override de `data.base_dir`, como bruto contra limpo), `--data` punha todas no mesmo dataset, e o veredito julgava uma diferença que não é a publicada, sem aviso. Agora o comando recusa com código 2. Sem `--data`, com os caminhos registrados presentes na máquina, segue como antes ([ADR-260](docs/dev/DECISIONS.md)).
- `visionforge reproduce`: um bundle público guarda só o nome final da pasta do dataset, e o comando aceitava, sem avisar, uma pasta com esse nome na pasta atual. Agora um bundle público sempre pede `--data`, como a documentação já dizia ([ADR-210](docs/dev/DECISIONS.md)).
- `visionforge reproduce`: um run único parado antes do fim servia de referência, e o `delta` comparava, por exemplo, 1 época registrada com as 3 do config. Agora `recorded` e `delta` saem `null`, com um aviso no log, como já acontecia com uma réplica parada ([ADR-210](docs/dev/DECISIONS.md)).
- Treinar no Colab: um checkpoint local (`model.weights_path`) ou um modelo de `user_models/` (`model.custom_model`) era aceito, e o treino só falhava na VM, depois de alocada e com o dataset baixado, porque nenhum dos dois é enviado. Agora a resposta é 422 antes de alocar a VM, com o campo a corrigir ([ADR-163](docs/dev/DECISIONS.md)).
- Histórico: um segundo clique em **Continuar** punha na fila outro treino sobre a mesma pasta, porque o estado de retomada fica no disco até o run terminar. Agora a resposta é 409 enquanto o run está em execução ou já espera para continuar ([ADR-092](docs/dev/DECISIONS.md)).
- Histórico: um run aparece como concluído assim que o treino acaba, antes da avaliação no teste e dos gráficos, e nesse intervalo podia ser excluído: o checkpoint sumia e o job terminava como falho. Agora a exclusão e o pacote de evidência respondem 409 para toda pasta criada pelo job em andamento, inclusive folds e trials, até ele terminar.
- GUI: um `sys.exit()` no código de uma tarefa própria (ou de um modelo de `user_models/`) encerrava o servidor inteiro, com os jobs que esperavam na fila. Agora só aquela execução termina como falha, com a mensagem do `sys.exit`, e a fila segue ([ADR-075](docs/dev/DECISIONS.md)).
- GUI: com a memória da GPU cheia (pelo treino em andamento ou por outro programa), pôr outro treino na fila, mesmo em CPU ou no Colab, podia responder 500. Agora ele entra na fila; só um contexto CUDA quebrado recusa o envio ([ADR-122](docs/dev/DECISIONS.md)).
- Modo servidor, dataset marcado para apagar depois do treino: um treino enviado enquanto a pasta era medida, antes da exclusão, era aceito e perdia o dataset; quanto maior a pasta, maior o intervalo. Agora a pasta sai do lugar antes de ser medida, e a fila é relida a cada dataset: quem já esperava na fila mantém o dataset, e quem chega depois é recusado no envio ([ADR-249](docs/dev/DECISIONS.md)).
- Predição em lote de regressão: os filtros de `data.preprocessing` (tons de cinza, CLAHE, wavelet...) com que o modelo foi treinado e avaliado não eram aplicados às imagens da pasta, e o CSV saía com valores errados, sem aviso. Agora são aplicados. Refaça os CSVs de runs treinados com filtro; sem filtro, nada muda ([ADR-041](docs/dev/DECISIONS.md)).
- Predição em lote de classificação (GUI e `block: batch_prediction`) e busca de rótulos suspeitos: os filtros de `data.preprocessing` do treino também não eram aplicados às imagens. Agora são. Refaça os resultados de runs treinados com filtro; sem filtro, nada muda.
- Segmentação: a rotação de treino, ligada por padrão, marcava como classe os cantos que ela abre, em vez de ignorá-los, em máscara PNG de 1 bit (viravam classe 1) e com `ignore_index` negativo (viravam classe 0), e o modelo aprendia esse rótulo falso. Agora os cantos recebem o `ignore_index` em todos os formatos aceitos. Vale retreinar os runs nesses dois casos; com máscara de 8 bits e `ignore_index` 255, o padrão, nada muda ([ADR-037](docs/dev/DECISIONS.md)).
- Regressão e segmentação: os avisos de modelo colapsado (valor quase igual para toda imagem; uma classe só na máscara inteira) nunca chegavam ao `run.json`, e o da segmentação nem ao log. Agora os dois são gravados em `warnings`; o da segmentação olha a última época de validação ([ADR-101](docs/dev/DECISIONS.md)).
- Detecção de anomalias (autoencoder): `training.scheduler` era aceito e ignorado, e o treino inteiro corria com a mesma taxa de aprendizado. Agora a agenda é aplicada a cada época e volta junto quando a execução é retomada; como a tarefa não tem divisão de validação, `plateau` acompanha a perda de treino. Uma execução interrompida numa versão anterior continua com a taxa fixa com que começou ([ADR-038](docs/dev/DECISIONS.md)).
- Tarefa própria (`user_tasks/`): uma época sem nenhum lote (`drop_last=True` com menos imagens que `batch_size`, conjunto vazio, ou um iterador que só pode ser lido uma vez) contava como perda 0,0 e a execução terminava como concluída sem ter treinado. Agora ela falha e diz o que verificar em `build_loaders`.
- Refazer a divisão e incorporar imagens, no Windows e no macOS: um dataset com pastas `Train`/`Val` (ou `images/Train`) saía com a imagem movida nas duas divisões, um vazamento de treino para validação; e com `Data.yaml` ou `Classes.txt` a nova lista de classes era gravada por cima do arquivo do dataset **original**, que os dois dividem por hardlink. Os nomes agora são comparados como o disco os compara, e um arquivo reescrito nunca passa por um hardlink. Quem refez a divisão de um dataset assim deve gerá-la de novo ([ADR-166 e ADR-168](docs/dev/DECISIONS.md)).
- Baixar do Hugging Face: uma imagem sem rótulo (`-1`, comum nas divisões de teste publicadas sem gabarito) era gravada na última classe do dataset, e o teste inteiro virava essa classe. Agora ela fica de fora, com a contagem no log; uma divisão sem nenhum rótulo não é criada, e um dataset sem rótulo algum é um erro. Quem baixou um dataset assim deve baixá-lo de novo em outra pasta.
- Estatística do dataset de segmentação: as classes de uma máscara com paleta (o formato do Pascal VOC) apareciam como o brilho das cores (0, 38, 75) em vez dos ids (0, 1, 2), e uma máscara RGB, que o treino recusa, também ganhava classes. Os valores agora são lidos como o treino os lê.
- `visionforge reproduce`: o bundle de **um** fold de um K-fold de regressão, segmentação ou detecção era lido como um run único: o comando treinava a divisão de treino inteira e terminava com código 0, sem aviso. Agora ele recusa com código 2 e diz qual K-fold reproduzir, como já fazia na classificação. Para isso o `run.json` de cada fold ganha `group_kind` e `fold`. Um fold gravado antes desses campos ainda é reproduzido, com um aviso no log e em `possible_fold` no JSON ([ADR-268](docs/dev/DECISIONS.md)).
- `visionforge reproduce`: com `--data` apontando para outro dataset ou outra versão dele, o relatório não dizia nada, e um `delta` ou um veredito sobre dados trocados passava por resultado da reprodução. Agora o JSON traz `dataset`, a comparação do fingerprint registrado com o do treino novo (`same`, `different` ou `unknown`, com o motivo), e o log avisa quando é outro. É só informação: nada é recusado, e o veredito e o código de saída não mudam ([ADR-210](docs/dev/DECISIONS.md)).
- Modo servidor, dataset marcado para apagar depois do treino: se ele era mantido só porque outro treino na fila ainda o usava, e esse treino era cancelado antes de começar, nada mais o apagava, e ele seguia ocupando a cota. Agora ele é apagado no cancelamento, quando nenhum outro treino o usa, e o registro vai para o `run.json` do treino que o usou. Cancelar um treino cujo dataset nenhum treino leu não apaga nada ([ADR-249](docs/dev/DECISIONS.md)).
- Treino de segmentação ou regressão com uma imagem sobrando no último lote (9 imagens com lote 8, por exemplo): modelos que não treinam com uma imagem por lote, como o DeepLabV3, falhavam na primeira época com um erro cru do BatchNorm. Agora só esse lote é descartado, só para esses modelos, e o `run.json` avisa em `warnings`, com um tamanho de lote que usa todas as imagens. U-Net, FCN e LR-ASPP seguem treinando com os mesmos lotes e os mesmos números. Com `batch_size` 1 ou uma única imagem de treino, esses modelos são recusados antes da primeira época, com o que mudar ([ADR-050](docs/dev/DECISIONS.md)).
- **Juntar com outro dataset** (detecção): rótulos em polígono (YOLO-seg) eram copiados com o id de classe do dataset antigo, e a imagem aparecia como fundo na prévia; no treino a classe saía trocada, sem aviso. Agora o id do polígono é remapeado como o das caixas, com as coordenadas intactas. Uma imagem cujo rótulo tem uma linha que não é caixa nem polígono fica de fora e aparece na lista de descartadas, com o motivo `bad_label` ([ADR-167](docs/dev/DECISIONS.md)).
- **Importar COCO**: fotos de celular guardadas deitadas (orientação EXIF 5 a 8) tinham as caixas normalizadas pelo tamanho deitado, e elas caíam fora do objeto ou sumiam. Agora a largura e a altura do JSON dizem se as caixas foram desenhadas na foto em pé ou na guardada. Quando o JSON não permite saber (tamanho que não bate com nenhum dos dois, ausente, ou foto quadrada), os números ficam como antes e a foto é contada como `ambiguous_orientation`; quando as caixas seguem uma orientação e o treino do Ultralytics abre a foto na outra, como `orientation_mismatch`. A imagem nunca é girada nem regravada ([ADR-169](docs/dev/DECISIONS.md)).
- Detecção YOLO com imagens em subpastas da divisão (`images/train/cam1/…`): o treino lê essas imagens, mas o explorador não as contava, e **Juntar com outro dataset** e **Exportar para COCO** as deixavam de fora dizendo 0 descartadas. Agora o resumo do explorador diz quantas imagens o treino lerá a mais, e a união e a exportação listam cada uma como deixada de fora, com o motivo `in_subfolder`. O que é contado e gravado não mudou ([ADR-165](docs/dev/DECISIONS.md), [ADR-167](docs/dev/DECISIONS.md)).
- Grad-CAM de classificação binária, no Histórico: a primeira classe aparecia como predita em toda imagem, então o acerto ou erro saía trocado em toda imagem que o modelo classifica como positiva, e o mapa das negativas explicava a classe positiva. Agora a classe é a do sinal do logit, como na avaliação, e o mapa explica a classe predita. Gere de novo os mapas de runs binários; o modelo e as métricas não mudam. Pedir pela API uma classe que o modelo não tem (`target_class`) responde 400 com a faixa válida, em vez de 500 ([ADR-053](docs/dev/DECISIONS.md), [ADR-077](docs/dev/DECISIONS.md)).
- Grad-CAM no Histórico: duas imagens com o mesmo nome em pastas diferentes (`gato/001.png` e `cachorro/001.png`), ou `a.jpg` e `a.png` na mesma pasta, gravavam o mesmo arquivo, e a primeira aparecia com a figura e o mapa da última. Agora cada uma tem o seu: o mapa vai para `gradcam/` com as subpastas e a extensão da imagem (`gradcam/gato/001.png_gradcam.png`, antes `gradcam/001_gradcam.png`). Os arquivos já gravados ficam onde estão ([ADR-053](docs/dev/DECISIONS.md)).
- Predição em lote de classificação (GUI e `block: batch_prediction`): imagens `.tif` e `.webp` ficavam de fora do CSV sem aviso, nem como processadas nem como falhas, embora o treino e a predição em lote das outras tarefas as leiam. Agora são lidas; o padrão de `batch_prediction.image_extensions` passa a incluir os dois formatos. Quem escreve a lista na config continua com a sua.
- **Rótulos suspeitos**: imagens `.webp`, `.tif`, `.ppm` e `.pgm`, que o treino lê, ficavam fora da análise sem aviso, e um dataset só nesses formatos respondia que não havia suspeitos. Agora todo formato que o treino lê é analisado. Num dataset que os tem, refaça a análise: os limiares por classe saíam de parte das imagens ([ADR-237](docs/dev/DECISIONS.md)).
- Grad-CAM no Histórico com `alexnet`, `vgg16` e `vgg19`, em classificação e regressão: respondia erro 500 em toda imagem. Agora gera o mapa. Nas outras arquiteturas nada muda ([ADR-053](docs/dev/DECISIONS.md)).
- Exportar ONNX: `vit_b_16` respondia erro 500 sempre, e `vgg16`, `vgg19` e `alexnet`, em classificação e regressão, respondiam em todo tamanho de imagem cujo mapa final não é múltiplo da grade do pooling (48 px na `vgg16` e 128 px na `alexnet`, os casos do teste). Agora os quatro exportam em qualquer tamanho que o modelo aceite, com a mesma saída do PyTorch. O arquivo das arquiteturas que já exportavam não muda ([ADR-100](docs/dev/DECISIONS.md)).
- Predição em lote e exportação ONNX de classificação, regressão, segmentação e anomalia: falhavam quando a pasta do dataset de treino tinha sido renomeada ou apagada, ou quando o arquivo de `model.weights_path` não existia mais, embora nenhuma das duas leia esses caminhos. Agora só o checkpoint da execução é preciso, como no Grad-CAM. Na classificação, as duas também deixam de baixar os pesos do ImageNet de um modelo treinado com `pretrained: true`, que eram substituídos em seguida pelos do checkpoint ([ADR-053](docs/dev/DECISIONS.md)).
- Comparação pareada (comparação replicada na GUI, `strategy.kind: replicated_comparison` e `visionforge reproduce`): ganhos iguais de acurácia entre seeds, como um acerto a mais em 60 imagens, viravam números que diferiam nas últimas casas depois da subtração, e o Wilcoxon ordenava esse ruído em vez de ver o empate. O p-valor saía errado e podia cruzar o alfa: no exemplo do teste (60 imagens, sete seeds, seis com um acerto a mais e uma com um a menos), dava 0,031 e agora dá 0,125. Um ganho idêntico em todas as seeds saía com um tamanho de efeito gigantesco, feito só de ruído, e rótulo "large", e agora sai 0,0, como documentado. Diferenças que só se distinguem pelo erro de ponto flutuante passam a contar como iguais; a escolha do teste e as regras não mudam. Os números já gravados ficam como estão: refaça a comparação se o teste foi o Wilcoxon e a métrica é uma fração de acertos ([ADR-187](docs/dev/DECISIONS.md)).
- Tabelas LaTeX: a da varredura escrevia todo hiperparâmetro com casas fixas, então learning rates pequenos saíam todos como zero, o tamanho do lote ganhava casas decimais e `True` virava número. Agora o valor sai como foi buscado (`3e-06`, `16`, `True`; números com casas, com até 6 algarismos). Em todas as tabelas, uma métrica, um desvio, um intervalo ou um p-valor que as 4 casas fixas zeravam sai com até 4 algarismos (um MSE de `1.2e-05`, por exemplo); os demais continuam com 4 casas, e um valor de módulo até 1e-12 continua `0.0000`, porque nessa faixa é resto de arredondamento ([ADR-061](docs/dev/DECISIONS.md)).
- Segmentação, figura `iou_per_class.png`: uma classe ausente do teste e das predições entrava com IoU 0 na média tracejada, que saía menor que o mIoU da mesma execução. Agora a classe ausente fica sem barra e a linha é a média das presentes, igual ao `test_miou`. As métricas não mudam, só a figura de execuções novas ([ADR-076](docs/dev/DECISIONS.md), [ADR-077](docs/dev/DECISIONS.md)).
- Réplicas, figura `replicates_strip`: uma seed com a métrica indefinida (NaN) fazia a legenda dizer `mean = nan`, ao lado de um relatório com a média das outras seeds. Com `None`, possível numa tarefa própria com loop próprio, a figura derrubava o job depois de todos os treinos, e o grupo não entrava no Histórico. Agora a seed fica sem ponto, como já ficava fora da média ([ADR-061](docs/dev/DECISIONS.md)).
- **Explorar dataset** de detecção: depois de corrigir as coordenadas de uma caixa no arquivo de rótulos, a última varredura guardada continuava aparecendo como atual, com a caixa antiga ainda acusada. Agora uma mudança num arquivo de rótulos ou no número de classes declaradas marca a varredura como desatualizada. As varreduras de detecção guardadas por versões anteriores aparecem como desatualizadas uma vez, até serem refeitas ([ADR-231](docs/dev/DECISIONS.md)).
- **Analisar máscaras** (segmentação): uma máscara PNG com um bloco corrompido no meio do arquivo derrubava a análise inteira, sem dizer qual era. Agora ela conta como ilegível e aparece nos exemplos, como as demais que não abrem, e as outras são analisadas ([ADR-240](docs/dev/DECISIONS.md)).
- O mesmo PNG corrompido no meio do arquivo também derrubava outras telas. A conversão de máscaras coloridas em ids parava na análise; agora a máscara fica de fora, contada como ilegível, e as outras são convertidas ([ADR-285](docs/dev/DECISIONS.md)). A prévia de aumento de dados e a de pré-processamento respondiam 500 quando ele era a primeira imagem da classe; agora respondem 400 com o nome do arquivo. As estatísticas de um dataset de segmentação (`POST /api/segmentation/dataset/stats`) respondiam 500 quando ele estava entre as máscaras de treino lidas para listar as classes; agora ele é ignorado e as classes vêm das outras máscaras.
- Suíte de robustez (`POST /api/runs/{id}/robustness`): recusava uma execução com o checkpoint íntegro quando o arquivo de `model.weights_path`, de onde o treino partiu, não existia mais. Agora só o checkpoint e o split de teste são precisos ([ADR-286](docs/dev/DECISIONS.md)).
- Auditoria do dataset com CSV de grupos (GUI e `visionforge audit-data --groups`): uma imagem corrompida que constava no CSV interrompia tudo com "Unknown group manifest path", como se a linha estivesse errada. Agora a auditoria termina, a imagem aparece entre as ilegíveis e as demais têm os grupos comparados. Um caminho que não existe nos splits continua sendo erro, e o K-fold por grupo não muda ([ADR-136](docs/dev/DECISIONS.md)).
- Regressão: um CSV salvo pelo Excel como "CSV UTF-8" passava na auditoria e na análise de alvos, e era recusado ao treinar com "não tem a(s) coluna(s): image", embora a coluna estivesse lá (o arquivo começa com uma marca invisível, o BOM). Agora o treino, a conferência ao enviar, as estatísticas do dataset e o teste em outro CSV leem o arquivo com ou sem a marca.
- Detecção com YOLO/RT-DETR: um treino encerrado pelo early stopping registrava uma época a mais do que treinou. O histórico, os gráficos e o `total_epochs` contavam como última época a validação final do `best.pt`, que o Ultralytics anuncia como época. Agora o histórico tem só as épocas treinadas: 2 no exemplo do teste, com `patience: 1` e a melhor época na primeira. O `best.pt` e as métricas de teste não mudam, e as runs já gravadas não são reescritas ([ADR-097](docs/dev/DECISIONS.md)).
- Busca em grade e aleatória (classificação): uma tentativa com perda de validação exatamente 0 era tratada como se não tivesse perda e ficava em último lugar. A melhor tentativa e o `best_config.yaml` apontavam outra; agora apontam a de perda 0 (no exemplo do teste, contra uma de 0,67).
- Classificação em várias GPUs: continuar uma run parada falhava com "Missing key(s) in state_dict", porque o estado é gravado sem o prefixo do `DataParallel` e era lido com ele. Agora a run continua da época em que parou. Conferido na CPU com o modelo embrulhado, não em duas GPUs.
- Comparação de arquiteturas (classificação): a arquitetura que o Parar cortou no meio aparecia no Histórico com "continuar", o que terminaria aquele treino sozinho, fora da comparação. Agora ela não é retomável, como já era nas outras tarefas; o melhor checkpoint dela continua na pasta ([ADR-111](docs/dev/DECISIONS.md)).
- README dos pacotes do GitHub e do DVC: a tabela de métricas finais parava na oitava coluna sem avisar, e numa execução de regressão ficavam de fora `test_rmse`, `test_mae` e `test_r2`. Agora ela traz todas. A tabela por época continua com as 8 primeiras colunas e passa a dizer quantas havia ([ADR-175](docs/dev/DECISIONS.md)).
- Detecção de anomalias: o intervalo de 95% do F1 contava como 0 toda reamostra sem imagem anômala, em que o F1 não existe. Com poucos defeitos no teste, um detector sem erros saía com F1 1,0 e intervalo de 0 a 1. Essas reamostras agora são descartadas, como já eram na AUROC, e um teste só de imagens normais, em que o F1 já saía vazio, deixa de trazer o intervalo `0.0 [0.0, 0.0]` ([ADR-076](docs/dev/DECISIONS.md)).
- Regressão: o R² de validação e o de teste eram somados em precisão simples, e com um alvo de média muito maior que a variação (um ano, por exemplo) saíam errados já na segunda ou terceira casa, diferentes do valor no centro do próprio intervalo de confiança. Agora a conta é em precisão dupla e os dois batem. Execuções já gravadas não mudam ([ADR-076](docs/dev/DECISIONS.md)).
- Curva ROC com três classes ou mais: o AUC da linha **macro** na legenda era a área de uma curva aproximada, e num teste pequeno podia diferir do `test_auc_roc` na terceira casa. Agora a legenda mostra a média dos AUC por classe, que é esse número; a curva desenhada não muda ([ADR-098](docs/dev/DECISIONS.md)).
- Classificação `multiclass` com duas classes: o intervalo do AUC era calculado sobre as duas colunas de probabilidade, e o `test_auc_roc` só sobre a segunda. Num modelo muito confiante os dois saíam diferentes, e o intervalo era de outro número. Agora os dois usam a segunda coluna ([ADR-074](docs/dev/DECISIONS.md)).
- Detecção com o backend torchvision (Faster R-CNN, SSD, RetinaNet): os filtros de pré-processamento ficavam gravados na config, mas o treino e a validação liam as imagens originais. Agora usam as filtradas, como no Ultralytics. Uma execução desse backend com filtros gravada antes foi treinada sem eles: treine de novo antes de compará-la ou continuá-la ([ADR-084](docs/dev/DECISIONS.md)).
- Testar uma execução de detecção em outro dataset (`POST /api/runs/{id}/test`): um modelo treinado com filtros de pré-processamento era avaliado nas imagens sem filtro, e o mAP saía de uma entrada diferente da do treino. Agora as imagens do teste passam pelos mesmos filtros, nos dois backends. Testes já gravados não mudam; repita os de execuções Ultralytics com filtros. As execuções torchvision com filtros gravadas antes do item anterior foram treinadas sem eles: treine de novo antes de testar, porque um teste feito agora aplicaria filtros que o modelo nunca viu ([ADR-084](docs/dev/DECISIONS.md)).
- Detecção com a fonte num `data.yaml` (`data.data_yaml`) e filtros de pré-processamento: o VisionForge copiava a pasta em que estava rodando, com o que houvesse nela, e o Ultralytics treinava nas imagens sem filtro, ou a execução parava com `FileNotFoundError`. Agora a combinação é recusada antes de qualquer cópia, com a indicação de apontar `data.base_dir` para a pasta do dataset ou remover os filtros; vale também no Ultralytics com as duas fontes preenchidas, em que só o `data.yaml` era lido. Um `data.yaml` sem filtros funciona como antes. Uma pasta sem as divisões YOLO também é recusada antes da cópia, no treino e no teste de uma execução salva. Uma execução Ultralytics gravada com `data.yaml` e filtros foi treinada sem eles: treine de novo a partir de `data.base_dir` antes de testá-la ou compará-la ([ADR-084](docs/dev/DECISIONS.md)).
- Painel de detecção: com a fonte `data.yaml`, a seção de filtros de pré-processamento fica desabilitada e diz por quê e o que fazer (escolher **Pasta YOLO**), em vez de deixar montar uma combinação que o servidor recusa com 422. Os filtros já escolhidos não vão no treino nem no YAML exportado e reaparecem quando a fonte volta a ser a pasta ([ADR-084](docs/dev/DECISIONS.md)).
- Grad-CAM de segmentação: numa imagem não quadrada, o mapa era calculado sobre o recorte central, sem as laterais, enquanto o treino e a avaliação usam a imagem inteira redimensionada para o quadrado. Agora o modelo recebe a mesma entrada da avaliação. Os mapas já gravados não mudam ([ADR-053](docs/dev/DECISIONS.md)).
- K-fold de regressão, segmentação e detecção: um fold que caía no meio do treino (falta de memória, imagem corrompida) aparecia no Histórico com **Continuar**. Na regressão e na segmentação, continuar treinava as épocas restantes no split de treino inteiro, com as imagens que o fold reservou para validar, e a execução terminava como concluída. Agora ele não é retomável, como já era o fold cortado pelo Parar; o melhor checkpoint continua na pasta. Uma execução `_foldN` que você já tenha continuado assim não vale como fold ([ADR-111](docs/dev/DECISIONS.md)).
- K-fold de classificação: se a entrada do grupo no Histórico não pudesse ser gravada (caminho longo demais no Windows, arquivo travado), o job inteiro aparecia como falho depois de todos os folds treinados. Agora ele termina concluído, com o resultado e o motivo no registro da folha de treino, como já era na busca, na comparação e no K-fold das outras tarefas ([ADR-278](docs/dev/DECISIONS.md)).
- MLflow, W&B e Comet: um treino simples cuja config ainda trazia os eixos de uma busca (o formulário os mantém quando se escolhe **Grid search** ou **Random search** e se volta ao treino simples) perdia a exportação inteira, e repetir o envio falhava igual. Agora os eixos ficam de fora dos parâmetros e o resto é enviado; uma exportação que falhou por isso pode ser repetida ([ADR-170](docs/dev/DECISIONS.md)).
- `visionforge selftest`: rodava com o perfil padrão da pasta atual, e com MLflow, W&B ou Comet ligado nele os treinos sintéticos do teste iam para o projeto real da pessoa, com arquivos gravados em `outputs/` fora da pasta temporária. Agora ele usa perfis próprios, dentro da pasta temporária, e nada é exportado. O que já foi enviado continua lá: são as execuções em que o parâmetro `name` começa com `selftest_` ([ADR-060](docs/dev/DECISIONS.md)).
- `visionforge doctor`: com `CUDA_VISIBLE_DEVICES` vazia ou `-1`, um torch CUDA certo para o driver era chamado de torch só de CPU, e o `--fix` oferecia desinstalá-lo para baixar o mesmo. Agora o doctor diz que a variável é a causa, mantém a instalação e não oferece troca, também no `--json`. O veredito continua sendo falha, porque o treino rodaria na CPU ([ADR-107](docs/dev/DECISIONS.md)).
- `visionforge doctor --fix`: se a instalação do torch falhava depois de o anterior ser removido, o comando podia sair com código 0 e sem aviso, deixando o ambiente sem torch. Agora ele mostra `[FAIL]`, diz que o torch anterior pode já ter sido removido e sai com código 1 ([ADR-107](docs/dev/DECISIONS.md)).
- Detecção Ultralytics (YOLO, RT-DETR): se o computador reiniciava ou o processo morria no meio de uma continuação, as épocas dela sumiam do registro na continuação seguinte: o histórico pulava de uma época para outra adiante, a melhor época podia ser a errada e o Histórico seguia oferecendo **Continuar** numa execução completa. Agora essas épocas voltam do `results.csv` que o Ultralytics grava a cada época. Registros já gravados com o buraco não são corrigidos ([ADR-093](docs/dev/DECISIONS.md)).
- Detecção Ultralytics (YOLO, RT-DETR): com o mAP50-95 empatado entre épocas, comum em validação pequena, o `run.json` indicava a primeira delas como a melhor, com a precisão, o recall e a loss dela, mas o `best.pt` é o da última. Agora a melhor época é a do checkpoint entregue.
- Classificação e segmentação: o aviso de modelo colapsado olhava a última validação, não a da melhor época, que é a do checkpoint avaliado e exportado. Um treino cujo `best_model.pth` previa uma classe só terminava sem aviso quando as épocas seguintes não colapsavam, e um treino com o melhor checkpoint bom era chamado de colapsado. Agora o aviso fala do melhor checkpoint, também numa continuação em que nenhuma época nova o supera: nesse caso ele é validado de novo no fim. Os registros já gravados não mudam ([ADR-099](docs/dev/DECISIONS.md)).
- Classificação, regressão, segmentação, anomalia e detecção torchvision: o melhor checkpoint era gravado por cima do anterior. Se o processo morria durante a gravação, o arquivo ficava cortado; continuar a execução podia levá-la até o fim, marcada como concluída, e só então falhar ao ler o modelo. Agora o arquivo só é trocado depois de gravado por inteiro, e uma continuação regrava o melhor checkpoint quando ele é o da época em que ela parou ([ADR-092](docs/dev/DECISIONS.md)).
- Parar um treino durante a época que o encerra (a última, ou a que aciona o early stopping) deixava o `resume.pt` na pasta: no early stopping, o Histórico oferecia **Continuar** numa execução concluída; na última época, sobrava um arquivo com o modelo e o otimizador. Agora ele só fica quando o treino foi de fato cortado. Vale para classificação, regressão, segmentação, anomalia e detecção torchvision ([ADR-092](docs/dev/DECISIONS.md), [ADR-111](docs/dev/DECISIONS.md)).
- Anomalia, PatchCore: ao montar o modelo, uma imagem preta usada só para medir o tamanho das features passava pelo backbone em modo de treino e alterava as médias e variâncias do BatchNorm. O backbone, descrito como congelado, deixava de ser o do ImageNet. Agora ele não muda. **As execuções novas de PatchCore dão números diferentes das anteriores**: para comparar, rode as duas na mesma versão. Um checkpoint já gravado guarda o backbone com que foi feito e mantém a nota ([ADR-038](docs/dev/DECISIONS.md)).
- Classificação, regressão e segmentação: um checkpoint em `model.weights_path` sem nenhum peso da arquitetura escolhida (o `resume.pt` de uma execução ou o arquivo de outra rede) era aceito com um aviso só no log, e o treino partia de pesos aleatórios. Agora ele é recusado antes do treino, com o motivo. Um checkpoint que serve em parte continua sendo carregado ([ADR-027](docs/dev/DECISIONS.md)).
- Classificação, regressão e segmentação: um checkpoint de execução anterior em `model.weights_path` só servia com o mesmo número de classes ou de alvos; com outro, o treino falhava com um erro do torch. Agora a camada de saída de outro tamanho fica de fora e começa sem treino, com aviso no log, e o resto é carregado, como pede o ajuste num dataset menor. Diferença de forma dentro da rede continua sendo erro, com mensagem que diz quais camadas ([ADR-027](docs/dev/DECISIONS.md)).
- Detecção com backend torchvision: `model.weights_path` era validado e depois ignorado, e o treino partia dos pesos do COCO ou de pesos aleatórios enquanto a config dizia partir do checkpoint. Agora o treino parte dele; com outro número de classes, só a camada de saída começa sem treino (no Faster R-CNN, também a regressão das caixas, que é por classe). Com `model.pretrained` ligado, ficam congeladas as mesmas camadas que ficam com os pesos do COCO (em Faster R-CNN e RetinaNet, também o BatchNorm do backbone), sem baixá-los; com ele desligado, a rede inteira treina. Um arquivo sem nenhum peso do detector é recusado, e a mensagem aponta o que uma execução de detecção grava, `weights/best.pt`. Execuções anteriores com esse campo não usaram o checkpoint ([ADR-027](docs/dev/DECISIONS.md)).
- Aba Código, detecção torchvision: a nota sobre o mAP de validação e o guia `docs/gui/codigo.md` diziam que a melhor época fica em `best_model.pth`, o arquivo das outras tarefas. A detecção grava em `weights/best.pt`, e é isso que os dois dizem agora.
- Teste de um modelo torchvision salvo (`POST /api/runs/{id}/test`): o detector era remontado sem o BatchNorm congelado com que treinou uma execução com `model.pretrained` ligado, e a nota saía de uma rede um pouco diferente da treinada. Agora ele é remontado como no treino, sem baixar os pesos do COCO. **A nota de um teste refeito pode mudar** nas execuções de Faster R-CNN ResNet50 e de RetinaNet treinadas com `model.pretrained` ligado, inclusive nas antigas; os testes já gravados não são reescritos, e os outros detectores dão a mesma nota ([ADR-027](docs/dev/DECISIONS.md)).
- Classificação, regressão, segmentação e detecção torchvision: um arquivo danificado, ou com o modelo inteiro em vez dos pesos, em `model.weights_path` derrubava o treino com um erro interno do torch (no caso do modelo inteiro, um que ainda sugeria desligar a leitura segura). Agora o erro diz qual é o arquivo e como gravar um que sirva. O que era carregado continua sendo ([ADR-027](docs/dev/DECISIONS.md)).
- `feature_extraction` sobre uma rede sem pesos pré-treinados (classificação, regressão e segmentação, inclusive U-Net e modelo próprio sem checkpoint) congelava pesos aleatórios sem dizer nada: o aviso existia no código e nenhum treino o emitia. Agora ele aparece na tela de resultados e no `run.json` ([ADR-101](docs/dev/DECISIONS.md)).
- Colab com dataset do Hugging Face: um dataset cuja divisão de validação se chama `validation` (o nome mais comum no Hub) era baixado inteiro na VM e falhava antes da primeira época, porque o treino procurava a pasta `val`. Agora a divisão é reconhecida como `val`, `validation`, `valid` ou `dev` ([ADR-163](docs/dev/DECISIONS.md)).
- Colab: a validação cruzada com arquivo de grupos mandava para a VM o caminho deste computador, e o treino falhava depois de alocar a máquina. Agora o arquivo que está na pasta do dataset é encontrado na VM; o que está fora dela e a avaliação de um checkpoint local são recusados com 422 antes de alocar ([ADR-163](docs/dev/DECISIONS.md)).
- Colab: sem rede, a pergunta pela conta do perfil derrubava o cartão do Colab com erro 500; e uma falha dela ficava guardada até o token mudar, deixando o perfil numa fila separada da dos outros da mesma conta. Agora o estado aparece sem o e-mail e a pergunta é refeita na próxima vez ([ADR-163](docs/dev/DECISIONS.md)).
- Modo servidor com cota: um `.zip` recusado, ou um envio abandonado que expirou, era apagado mas continuava contando no espaço da pessoa por alguns segundos, e o arquivo corrigido levava 507. Agora o espaço volta na hora ([ADR-246](docs/dev/DECISIONS.md)).
- Model card: o intervalo de confiança, calculado nas imagens de teste, aparecia também na linha da métrica de validação de mesmo nome (`r2` ao lado de `test_r2`), às vezes sem conter o próprio valor. Agora só a métrica de teste leva o intervalo ([ADR-076](docs/dev/DECISIONS.md)).
- Model card de um run com `model.timm_model` ou `model.custom_model`: a arquitetura saía como a do campo `model.name`, que fica no valor padrão (`resnet18`), e um modelo próprio aparecia como pré-treinado. Agora o card traz o modelo treinado, como o Histórico ([ADR-208](docs/dev/DECISIONS.md)).
- Model card da detecção de anomalia com autoencoder: dizia que o modelo era pré-treinado, porque a config traz o campo ligado por padrão. O autoencoder parte sempre de pesos aleatórios, e a linha agora só aparece no PatchCore ([ADR-116](docs/dev/DECISIONS.md)).
- Model card: a tabela de métricas de cada teste em outro conjunto saía colada à lista acima dela, e o GitHub e o Hugging Face a mostravam como texto corrido. Agora ela aparece como tabela.
- Histórico: um K-fold de detecção aparecia sem nenhuma métrica, embora as médias dos folds estivessem gravadas. Agora a linha mostra a média e o desvio de mAP@50 e mAP@50-95, como nas outras tarefas; vale também para os já gravados ([ADR-123](docs/dev/DECISIONS.md)).
- Treino ao vivo: uma época com métrica que não é número (uma correlação indefinida numa tarefa própria, uma loss que divergiu) era enviada como `NaN`, que não é JSON, e sumia do gráfico e do log da tela. Agora o valor chega vazio e a época aparece ([ADR-113](docs/dev/DECISIONS.md)).

## [0.24.0] — 2026-12-24

### Added

- Inferência em lote na segmentação (`POST /api/runs/{id}/batch_predict`): para cada imagem da pasta, grava uma máscara PNG de índices de classe no tamanho da imagem, em `<nome do CSV>_masks/` ao lado do CSV, espelhando as subpastas e com o nome da imagem sem a extensão, o pareamento por nome que o dataset de segmentação usa; o CSV traz `filename`, `mask_path` e a fração de pixels de cada classe (`fraction_0`, `fraction_1`…). Duas imagens que gravariam a mesma máscara (`a.jpg` e `a.png` na mesma pasta) são recusadas com 400 antes de gravar qualquer arquivo. A GUI ainda não mostra o botão para segmentação, e a detecção continua recusada ([ADR-282](docs/dev/DECISIONS.md)).
- O `run.json` ganha versão própria: `record_version`, inteiro, primeira chave de todo registro novo (as cinco tarefas, tarefas e modelos do pesquisador e os quatro tipos de grupo). Hoje vale 1 e só sobe com mudança incompatível do contrato, portanto só em versão major; acrescentar campo não o muda. Um `run.json` sem o campo (todo registro gravado até a `0.23.0`) é versão 1 e continua sendo lido como antes. Um registro de versão mais nova que o VisionForge em uso é recusado com uma mensagem que diz as duas versões e pede para atualizar, em vez de ser lido como se fosse o contrato antigo: o Histórico o deixa fora da lista e registra o motivo no log, e a página da execução, `visionforge reproduce`, a exportação e importação de bundle, os pacotes de GitHub, DVC, Zenodo e Hub, os trackers, os plugins de exportação, a retomada e as ações sobre o modelo salvo o recusam. `config.schema_version` continua versionando só a config (ADR-275).
- Política de estabilidade em [`docs/STABILITY.md`](docs/STABILITY.md) (EN e PT): a garantia cobre os campos do `run.json` que os testes de contrato sustentam e os nomes e templates de `user_tasks/` e `user_models/` que os testes deles sustentam; dentro de uma linha major, campo novo entra em versão minor e remover, renomear ou trocar o tipo só em versão major. A página diz o que não é garantido e as lacunas que os testes ainda não cobrem. O critério 1 da `1.0.0` segue aberto por essas lacunas (ADR-275).
- Testes de contrato do `run.json` fecham quatro lacunas da política de estabilidade, sem mudar código: `metric_cis` de regressão, segmentação e anomalia, as entradas de `tests[]` das cinco tarefas, um `run` de Nível 2 e um modelo de `user_models/` em segmentação (`tests/core/test_run_json_gap_fields.py`, `tests/tasks/test_user_surface_gaps.py`); o `artifacts.onnx`, que só a exportação da detecção com Ultralytics grava, segue de fora.
- Validação cruzada K-fold na detecção, na GUI (opção **K-Fold (CV)** do painel, `POST /api/detection/cv`) e em `visionforge run` (`strategy.kind: cv`). Cada imagem da pasta de treino de `data.base_dir` cai num fold sorteado por `fold_seed`; cada fold treina numa árvore YOLO própria (hardlinks, removida no fim do fold) com o Ultralytics ou o torchvision, e o relatório dá map50_95, map50, precisão e revocação por fold e média ± desvio, com o mesmo grupo no Histórico e a mesma tabela `.tex` das outras tarefas. Uma config que lê os splits de `data.data_yaml` é recusada, e `select_on: last` com o Ultralytics pede `training.patience: 0` (ADR-270).
- Suíte de robustez para classificação, por enquanto só pela API (sem botão na GUI): `POST /api/runs/{id}/robustness` avalia o split de teste do próprio run limpo e sob cinco corrupções determinísticas (ruído gaussiano, desfoque gaussiano, brilho, contraste e JPEG), com severidades 1 a 5 e seed fixa, aplicadas antes da normalização. Cada passada vira uma entrada de `tests[]` com as métricas, o intervalo bootstrap (a partir de 20 imagens), a corrupção, a severidade e a queda relativa da accuracy em relação ao teste limpo. No modo servidor a rota responde 404. `record_version` não muda (ADR-286).
- Segmentação, só na API Python, ainda sem tela: máscaras RGB/RGBA viram máscaras de ids num dataset novo, com mapa cor→id explícito (`visionforge.core.dataset_rgb_masks`); sem mapa, ou com uma cor fora dele, a conversão é recusada e a mensagem lista as cores encontradas com a contagem de pixels, sem adivinhar nenhuma. Os polígonos de uma pasta COCO viram um dataset de segmentação (`analyze_coco_import(masks=True)` e `visionforge.core.dataset_coco_masks`): fundo 0, pixel disputado por duas categorias e região `iscrowd` viram `ignore_index`, e imagem com anotação em RLE, sem polígono ou com polígono malformado fica de fora e é reportada. O erro do treino com máscara RGB passa a apontar a conversão em vez de dizer que o mapa não existe (ADR-285).
- Exportação ONNX: o benchmark de latência aceita um provider do onnxruntime (`benchmark_provider`, padrão `CPUExecutionProvider`; pedido da exportação na GUI e `export_onnx.benchmark_provider` na config). Um provider que o onnxruntime instalado não oferece é recusado antes de exportar, sem gravar o `.onnx`, com a lista dos disponíveis. O `onnx_benchmark.json` e o relatório ganham `provider_requested` e `providers_used`; a validação de paridade continua na CPU. A GUI ainda não tem seletor de provider ([ADR-284](docs/dev/DECISIONS.md)).
- Relatório de evidência de um grupo de réplicas em Markdown, em `GET /api/runs/{run_id}/evidence_md`. Por métrica: média ± IC 95% (t), IC bootstrap e desvio padrão entre seeds, copiados do que o grupo já gravou, sem recálculo. Traz também as seeds pedidas e as usadas (n), o menor p que o teste de postos alcança com esse n, a impressão digital do dataset de cada seed e se ela é igual em todas, o ambiente de cada seed e uma seção com o que não foi medido. Sai no idioma de `X-VF-Lang` (inglês sem o cabeçalho), como o cartão do modelo; outros tipos de grupo recebem 400. No modo servidor, só o dono do grupo baixa. A GUI ainda não tem botão para ele (ADR-281).
- `visionforge reproduce` aceita também o bundle de um sweep de classificação (blocos `grid_search`, `random_search` e `model_comparison`), pela regra dos outros sweeps: retreina a tentativa vencedora (`best_index`) como o treino de classificação simples que ela foi, com os `overrides` dela e na semente dela, e relata a diferença sem veredito (`no_interval`, código de saída 0). Na busca em grade e na aleatória, as linhas comparadas são as que a busca grava por tentativa: `best_val_loss` (validação, a métrica da ordenação), `test_accuracy` e `test_f1`; na comparação de modelos, as métricas de teste. O `lr_multiplier` da grade em `suggested_multiplier` é descartado (a taxa efetiva já está nos `overrides`). Um grupo cujo `mode` não é o do bloco, sem a seção do bloco, uma grade ou busca aleatória sem `best_index` (os filhos estão na ordem em que rodaram) ou uma tentativa sem o `model.name` ou a taxa que a distingue é inconsistente e sai com código 2; o `run.json` de uma tentativa isolada também (ADR-273).
- `visionforge reproduce` aceita também o bundle de um K-fold de classificação (bloco `cross_validation`), pela mesma regra dos outros K-folds: roda o K-fold inteiro de novo nos folds registrados, na semente registrada, e julga a média de `accuracy` e `f1` pelo intervalo corrigido, com veredito provisório e `pi95`. A estratificação e o CSV de grupos vêm da seção `cross_validation` do config gravado; se ela não diz `stratified` ou discorda do grupo, o bundle é inconsistente e sai com código 2, e um CSV de grupos que não está no dataset também. Um K-fold gravado antes do ADR-268 sai com código 2 nomeando os campos que faltam (ADR-271).
- `visionforge reproduce` aceita o bundle de um K-fold de regressão, segmentação ou detecção: roda o K-fold inteiro de novo nos folds registrados (mesmo K, `shuffle`, `fold_seed` e `select_on`, na semente registrada ou na de `--seed`) e julga a média de cada métrica pelo intervalo de predição `m̄ ± t(0,975; n−1) · s · √(2 · (1/n + n_te/n_tr))`, com a correção de Nadeau–Bengio e `n_te/n_tr ≈ 1/(K−1)`. O veredito sai marcado como provisório (`provisional`, `provisional_reason`): o fator 2 é inferência do projeto, checada só numa simulação de brinquedo. O grupo do K-fold de todas as tarefas passa a gravar `select_on`, `shuffle` e `fold_seed` (campos aditivos, sem mudar `schema_version`); um bundle de K-fold anterior sai com código 2 e diz que basta rodar o K-fold de novo. K-fold de classificação segue recusado (ADR-268).
- `visionforge reproduce` aceita o bundle de um sweep (e o de uma comparação de modelos de uma seed, que o Histórico grava como sweep): retreina a tentativa vencedora (`best_index`), com os `overrides` dela, na semente dela, e relata a diferença nas métricas pelas quais as tentativas foram ordenadas (validação; teste na comparação de modelos). Não há veredito: `verdict` é sempre `no_interval` e o código de saída 0, porque o sweep registra um valor por configuração e nenhuma variação entre sementes, e o valor da vencedora tende a ser otimista (viés de seleção). O JSON diz isso em `no_verdict`. Sweep de classificação segue recusado (ADR-267).
- O `run.json` de um treino que usou um arquivo do pesquisador (a tarefa de `user_tasks/` e o modelo de `user_models/` de `model.custom_model`) grava `user_code`: tipo, nome, caminho relativo à pasta de trabalho e SHA-256 do arquivo com CRLF lido como LF. O campo é opcional e aditivo, sem mudar `schema_version`; o grupo de réplicas ou comparação guarda a união dos filhos. `visionforge reproduce` compara com o código local e traz `user_code` no JSON (`same`, `different`, `no_record`, `unknown`, `none`) e no log, só como informação: não recusa, não muda o veredito nem o código de saída. Um registro sem o campo reproduz como antes (ADR-266).
- A comparação de modelos de uma seed (`POST /api/<tarefa>/compare` e `strategy.kind: model_comparison` no `visionforge run`) grava também `comparison_table.tex`, como as outras estratégias: posição, arquitetura, métrica da ordenação e tempo, só as arquiteturas concluídas. A legenda diz que é uma única seed e a nota, que uma seed não dá intervalo nem teste; o relatório ganha `planned_trials` (ADR-264).
- `visionforge run` roda a comparação de modelos de uma seed de regressão, segmentação, detecção e anomalia com `strategy.kind: model_comparison` (`model_names`, `metric`), a mesma de `POST /api/<tarefa>/compare`: cada arquitetura treina uma vez e o relatório (`comparison_summary.json`, `comparison_ranking.csv`) e o grupo do Histórico saem da mesma função nas duas superfícies. Na anomalia, onde o sweep é recusado (ADR-131), é o único jeito de comparar autoencoder e PatchCore pela linha de comando. A classificação segue com `block: model_comparison`, e o envelope aponta para ele (ADR-262).
- `visionforge reproduce` aceita o bundle de uma comparação pareada: retreina cada variante, com os `overrides` registrados, numa semente que todas terminaram (V treinos) e julga, para cada par (A, B) e métrica, a diferença nova `x_A' − x_B'` pelo intervalo de predição de uma diferença pareada, `d̄ ± t(1 − 0,025/m; n−1) · s_d · √(1 + 1/n)`, com `d̄` e `s_d` refeitos das sementes registradas e Bonferroni entre os m pares. O veredito e o código de saída são os dos pares; o de cada variante contra os próprios agregados vem ao lado, só informativo. Um `mean_difference` registrado que as sementes contradizem sai com código 2. O veredito diz se a diferença se repete numa semente, não se a significância se repete (ADR-260). K-fold e sweep seguem recusados.
- `visionforge reproduce` aceita o bundle de uma tarefa definida pelo pesquisador (`custom:<chave>`), de execução única ou de grupo de réplicas, com o mesmo veredito pelo intervalo de predição de 95% (ADR-210). O bundle não carrega código: a tarefa vem do `user_tasks/` da pasta onde o comando roda, e uma chave que nenhum arquivo dali registra sai com código 2 antes de qualquer treino. O log avisa de qual arquivo veio o código e que a igualdade com o código que treinou o registro não é conferida; um config com `model.custom_model` recebe o mesmo aviso para `user_models/`. K-fold, sweep e comparação pareada seguem recusados (ADR-259).
- Modo servidor: o campo de checkpoint ganha uma lista dos arquivos que a pessoa pode usar (`GET /api/checkpoints/own?task=`): os checkpoints dos treinos feitos no servidor e, para classificação, regressão e segmentação, os `.pth` e `.pt` de um dataset enviado; detecção lista só os de treinos do servidor (ADR-256). Até 200 itens, sem seguir link para fora da pasta (ADR-258).
- Modo servidor: ocultar e restaurar a aba de uma tarefa própria (`POST /api/custom/{key}/hide` e `/unhide`) e a aba **Código** dela (`GET /api/custom/{key}/code-tour`) abrem com `--allow-user-code`. As chaves ocultas ficam em `<perfil>/tasks/.hidden.json`, por pessoa, e saem quando o arquivo é apagado ou deixa de registrar a tarefa; **Minhas tarefas** marca a tarefa oculta e traz **Restaurar aba**. O código da aba **Código** é lido pelo processo filho que inspeciona o arquivo e guardado no índice, conferido e limitado; o servidor não importa nada. `DELETE /api/custom/{key}` segue fechado num servidor, e o botão **Excluir do disco** some ali (ADR-255, atualização).
- Modo servidor: em **Minhas tarefas** cada tarefa aparece sob o arquivo que a registra (`source` em `GET /api/custom-sources`), e o formulário de uma tarefa própria começa com `data.base_dir` na pasta de datasets da própria pessoa quando o default do schema é vazio (ADR-255).
- Modo servidor: sweep, réplicas e comparação replicada de uma tarefa própria (`POST /api/custom/{key}/sweep`, `/replicates` e `/replicated-comparison`) abrem com `--allow-user-code`. O job inteiro roda no processo filho, atrás do sandbox do operador: a configuração validada contra a tarefa, os treinos, o resumo em `<perfil>/own_code/reports` e o grupo no Histórico em `models/own_code`. O servidor confere o relatório que volta (formato, tamanho e pastas da própria pessoa) e recusa antes da fila, com 422, caminhos sob `output`, seeds repetidas e jobs de mais de 100 treinos. A tela passa a oferecer essas estratégias quando o servidor as abre (ADR-255, atualização).
- Modo servidor: primeira etapa das tarefas próprias. Com `--allow-user-code` (recusado sem `VISIONFORGE_JOB_WRAPPER`) cada pessoa guarda arquivos de tarefa no próprio perfil por `GET/PUT/DELETE /api/custom-sources`. O arquivo enviado é importado só num processo filho, atrás do sandbox do operador; o servidor guarda e lê apenas o que esse processo relata (tarefas, métricas, formulário), e `GET /api/tasks` e `GET /api/custom/{key}/schema` passam a mostrar as tarefas de quem está conectado. Arquivo que não importa ou não registra tarefa é recusado com o erro. `POST /api/custom/{key}/run` treina a tarefa no processo do job: o arquivo é importado, a configuração validada e o treino feito lá dentro, e o run vai para `models/own_code` do perfil, a única pasta que o sandbox desse job pode gravar; testar, Grad-CAM, predição em lote, ONNX e rótulos suspeitos não valem para esses runs. A tela ganha **Minhas tarefas** para enviar e apagar arquivos; `GET /api/session` ganha `user_code` (ADR-255).
- Modo servidor, para o operador: `visionforge server people [--json]` lista cada pessoa do servidor (login quando registrado, pasta, disco, runs, datasets, última atividade); `visionforge server export <pessoa> --to arquivo.zip` copia a pasta do perfil e a pasta local do W&B com um `manifest.json` (os tokens salvos ficam de fora; o manifesto diz quais serviços tinham um) e nunca sobrescreve um arquivo; `visionforge server remove <pessoa>` lista o que seria apagado e sai com código 1, e com `--yes --server-stopped` apaga o perfil (com os envios em andamento), a pasta do W&B, os tokens e o login do Colab da pessoa. A pessoa é indicada pelo login ou pela pasta; o perfil padrão, nomes com `..` e pastas que são links são recusados, e links dentro do perfil não são seguidos. A fila do servidor fica só na memória, por isso apagar exige o servidor parado. `docs/gui/servidor.md` ganha "Operar o servidor": backup, o que cresce, os comandos e o que cada pedido de dados ou de exclusão aciona (ADR-257).
- Modo servidor: `VISIONFORGE_JOB_WRAPPER` põe um comando do operador na frente do processo de cada job (um sandbox como o bubblewrap), e o servidor informa a ele as pastas daquele job; `deploy/server/job-sandbox-bwrap.sh` é um exemplo para Linux em que o job não enxerga a pasta de configuração nem as pastas das outras pessoas. Tarefas próprias e checkpoints enviados seguem desligados (ADR-254).
- Modo servidor: cada painel de token (Hub, W&B, Comet, Zenodo, GitHub) mostra se o servidor guarda o token cifrado em disco ou em texto puro, e o `docker-compose.yml` de exemplo aceita `VISIONFORGE_TOKEN_KEY` (ADR-253).
- Tokens cifrados em disco: com a variável `VISIONFORGE_TOKEN_KEY` (uma chave Fernet do operador; várias separadas por vírgula para trocar de chave) os tokens por perfil do Hugging Face Hub, W&B, Comet, Zenodo e GitHub são gravados cifrados, e os que já estavam em texto puro são cifrados na primeira leitura. O pacote `cryptography` vem no extra novo `server` (`pip install "visionforge-studio[server]"`) e na imagem Docker. Sem a variável nada muda; num servidor sem ela o log avisa ao iniciar. Uma chave inválida impede o início. Protege uma cópia da pasta de configuração, não quem roda código como o usuário do servidor (ADR-253).
- Modo servidor: as estratégias de grupo de todas as tarefas (comparação de modelos, sweep, K-fold da regressão e da segmentação, réplicas e comparação replicada) também rodam no processo próprio do ADR-248, o job inteiro num processo; argumentos e resultado cruzam como JSON, sem pickle. Eventos, parada no fim do modelo, tentativa, fold ou semente em curso, relatório, arquivos de resumo e grupo no Histórico chegam como antes; o relatório e o grupo continuam escritos pelo servidor. Um processo que morre falha só aquele job. Com isso nenhum treino embutido de um job do servidor roda na thread do servidor. O uso local não muda (ADR-252).
- Modo servidor: a validação cruzada, as buscas (grid e random) e a comparação de modelos da classificação (campo `block`) também rodam no processo próprio do ADR-248, o job inteiro num processo. Eventos, parada no fim do fold, tentativa ou arquitetura em curso, resultado, `run.json` e Histórico chegam como antes; um processo que morre falha só aquele job. Continuam sem ir ao W&B e ao Comet, como na instalação local. As estratégias de grupo (comparação, sweep, K-fold das outras tarefas, réplicas) seguem na thread. O uso local não muda (ADR-251).
- Modo servidor: **Apagar depois do próximo treino** no envio de `.zip` (`delete_after_run` em `POST /api/uploads`, desmarcado por padrão) apaga o dataset quando termina o próximo treino que o usa, concluído, com falha ou parado; uma estratégia conta como um treino, e outro treino da mesma pessoa que ainda usa o dataset o mantém até terminar. A marca fica fora da pasta do dataset (`<perfil>/delete_after_run/`). A remoção vai para o log e para a chave `dataset_cleanup` do `run.json`, de `GET /api/experiment/status`, `/api/experiment/result/{id}` e `/api/runs/{id}`; uma remoção que falha fica registrada como falha e nunca derruba o treino. **Meus datasets** mostra a etiqueta, e o resultado e o Histórico mostram a linha (ADR-249).
- GitHub: **Conectar com GitHub** no painel de envio ao GitHub, ao lado do token colado. Quando o operador registra um OAuth App do GitHub e define `VISIONFORGE_GITHUB_CLIENT_ID` e `VISIONFORGE_GITHUB_CLIENT_SECRET` no ambiente (e, opcional, `VISIONFORGE_PUBLIC_URL` para o `redirect_uri`), a pessoa autoriza o app no GitHub e o token volta salvo no próprio perfil, no mesmo arquivo do token colado; o envio não muda. Novas rotas `POST /api/github/oauth/start` (devolve o endereço do GitHub) e `GET /api/github/oauth/callback`; `state` aleatório de uso único, válido por 10 minutos e ligado ao perfil, PKCE `S256`, escopo `repo` (o envio exige repositório privado). No modo servidor um `state` de outra conta responde 400. Na volta, um aviso acima da barra de baixo diz "GitHub conectado: publicar um run usa essa conta" ou o motivo da falha (`?github_oauth=connected|denied|failed`, retirado do endereço ao carregar). `GET /api/session` ganha `github_oauth`. Sem as variáveis, o botão some e as rotas respondem 404, no uso local e no servidor (ADR-250).
- Modo servidor atrás de um proxy de login de verdade: `deploy/server/docker-compose.yml` sobe um provedor OpenID Connect de teste, o oauth2-proxy e o VisionForge em `--server`, só com a porta do proxy publicada. O workflow `server-proxy.yml` entra com duas contas pela página de login e confere que sem login nada chega ao VisionForge, que um `X-Forwarded-User` enviado pelo cliente não troca a conta, que uma conta não vê o run nem o dataset da outra e que a porta do VisionForge recusa quem não é o proxy. Exemplo em `docs/gui/servidor.md` (ADR-247).
- Tarefas próprias (`user_tasks/`): a aba **Código** mostra o código do pesquisador, lido com `inspect` da classe já registrada: `build_loaders`, `build_model`, `compute_loss`, `compute_metrics` e, no Nível 2, o `run`, no mesmo formato das tarefas embutidas, cada função com uma nota de quando o motor a chama. Nada é executado além do import que o registro já faz. Uma função sem texto-fonte vira uma nota que explica, não um erro. Nova rota `GET /api/custom/{key}/code-tour`, desligada no modo servidor como o resto das tarefas próprias. O arquivo sai como pasta e nome, nunca o caminho absoluto (ADR-173, ADR-058).
- CLI: `visionforge export` roda exportadores de terceiros declarados no grupo de entry-points `visionforge.exporters` de pacotes instalados. `visionforge export --list` mostra nome e descrição; `visionforge export RUN_DIR --to NOME --option chave=valor` imprime o destino e sai com código 2 para nome desconhecido, opção inválida ou pasta sem `run.json`. Um plugin que falha ao carregar, não segue o protocolo `RunExporter` ou repete um nome é ignorado com aviso. Os exportadores embutidos não mudam. Guia em `docs/custom/EXPORTERS.md` (ADR-244).
- Regressão e segmentação, K-fold: `select_on` (`best` ou `last`, padrão `best`) escolhe a época que avalia cada fold, como na classificação. Entra no corpo de `POST /api/{regression,segmentation}/cv`, nas opções `strategy` do YAML da CLI e no cartão **Cross-validation** da GUI (**Época por fold**). `last` avalia os pesos da última época treinada, sem escolher a época no fold. O relatório do K-fold (`run.json`, `cv_summary.json`) grava `select_on` no topo e `select_on` e `selected_epoch` em cada fold. Sem mudança de `schema_version`: o campo é do pedido, não do config (ADR-242).
- Modo servidor: **Enviar .zip** em **Datasets → Meus datasets** manda um dataset do computador da pessoa para a pasta dela, em partes de 8 MiB que se retomam depois de uma falha (`POST /api/uploads`, `PUT /api/uploads/{id}/parts/{n}`, `GET`/`DELETE /api/uploads/{id}`, `POST /api/uploads/{id}/complete`). O `.zip` é conferido antes de extrair: caminho absoluto ou com `..`, link simbólico, arquivo especial ou com senha, mais de 200.000 entradas, bomba de compressão e tamanho extraído são recusados sem gravar nada; uma pasta que já existe nunca é substituída (409). Nova opção `--max-upload-gb` (padrão 5); a cota de `--quota-gb` conta o envio desde o começo e confere o tamanho extraído antes de extrair. Fora do modo servidor as rotas respondem 404 (ADR-246).
- Modo servidor: `--max-queued N` (padrão 3) limita quantos treinos cada pessoa tem esperando ou rodando; o seguinte recebe 429 com a explicação e nada entra na fila. Quando a GPU fica livre, o próximo treino é o mais antigo da pessoa que rodou há mais tempo, não o mais antigo da fila: A1, A2, A3 e depois B1 rodam como A1, B1, A2, A3. `others_ahead` segue essa ordem e `GET /api/session` ganha `max_queued`. O uso local continua FIFO e sem limite (ADR-245).
- Modo servidor: cada treino simples das cinco tarefas (classificação e transfer learning, detecção, regressão, segmentação, anomalia, inclusive retomado) roda num processo Python próprio (`python -m visionforge.gui.api.job_worker`), com ambiente sem tokens (`HF_TOKEN`, `GITHUB_TOKEN`, `KAGGLE_API_TOKEN` e qualquer nome com `TOKEN`, `KEY`, `SECRET`...), `VISIONFORGE_HOME` vazio e uma pasta de trabalho temporária. Eventos, parada, resultado e `run.json` chegam à página como antes. Parar pede a parada no fim da época; um processo que não para em 600 s é encerrado e o run falha com a explicação. Um processo que morre falha só o próprio run. Ainda não impede um processo do mesmo usuário de ler o disco (isso pede container ou outra conta). K-fold, buscas, comparações e estratégias seguem na thread. O uso local não muda (ADR-248).

### Changed

- Dependências do `uv.lock`: `filelock` 4.2.10 → 4.3.0 e `semver` 3.1.1 → 3.1.3 (31 alertas do Dependabot; o único alto é o ReDoS do `semver` com uma versão maliciosa). As outras versões do lock, inclusive o torch, não mudam.
- `README.md`, `docs/INSTALL.md` e `docs/ROADMAP.md` alinhados à 0.23.0: saem os rótulos "próxima release" do que já foi lançado (YAML `strategy:` com réplicas, comparação replicada, sweep e K-fold, na 0.22.0); o Comet entra na tabela de rede e privacidade; entra a nota de Mac/MPS experimental. Seguem marcados só `strategy.kind: model_comparison` no YAML, `visionforge export` por plugin e o `reproduce` de tarefa própria e de comparação pareada.
- Detecção de anomalia não tem K-fold, por decisão e não por pendência: o treino vê só imagens normais e só o teste tem anomalias rotuladas, então uma parte do treino separada para validar não tem como medir AUROC nem F1. `visionforge run` com `strategy.kind: cv` numa config de anomalia sai com status 2 e uma mensagem que diz isso e aponta `kind: replicates`, no lugar do "não disponível" genérico (ADR-269).
- Modo servidor: declarado experimental, para um grupo conhecido (laboratório, turma) e fora dos critérios da `1.0.0`; `docs/gui/servidor.md` e o `SECURITY.md` dizem o que cada peça garante e o que o modo não faz (sem limite de GPU, memória ou tempo por job, sem retenção por tempo, sem papéis, sem log de auditoria, sem provedor de login real testado), e o ADR-212 passa a "Amended by ADR-274" (ADR-274).
- CI: os jobs que testam o checkout instalam o `uv.lock` (`uv sync --locked --extra dev --extra cpu`) em vez das versões mais novas do PyPI, e falham quando o lock não acompanha o `pyproject.toml`. O workflow semanal `newest-deps.yml` (segunda-feira e por `workflow_dispatch`, nunca em PR) roda a suíte com as versões mais novas. `bump-my-version` passa a reescrever a versão do pacote no `uv.lock` (ADR-261).
- GUI, comparação replicada: o rótulo de efeito `undefined` (tamanho de efeito NaN) aparece como "indefinido" em vez da chave crua; quando o teste usou menos pares que os compartilhados, a coluna de pares mostra "N de M pares testados (K empatados)" (`n_tested`); e um aviso nomeia as seeds de cada variante que saíram das médias, do ranking e dos testes por métrica não finita (`non_finite_seeds`, ou a contagem `n_non_finite` quando só ela existe). Relatórios antigos, sem esses campos, aparecem como antes (ADR-061, ADR-177, ADR-187).
- K-fold, todas as tarefas com a opção: `select_on: last` com `early_stopping_patience` acima de 0 passa a ser recusado com uma mensagem que explica o motivo. Na classificação o erro vem ao carregar o config; na regressão e na segmentação, como 422 no pedido do K-fold, também pela CLI. A parada antecipada lê a validação do próprio fold, então a última época ainda seria escolhida por ela (ADR-242). O mesmo vale para `scheduler.kind: plateau`, que reduz a taxa de aprendizado lendo essa validação: `select_on: last` com ele também é recusado nos mesmos três pontos.

### Fixed

- Modo servidor: a chave dos tokens (`VISIONFORGE_TOKEN_KEY`) e o *client secret* do GitHub podem vir de um arquivo, como a documentação já pedia ("um *secret* do Docker ou do systemd"), e nada lia. `deploy/server/load-secrets.sh` fica na frente do `visionforge gui` e exporta cada variável a partir de `<VARIÁVEL>_FILE`, de uma credencial do systemd (`LoadCredential=`) ou de `/run/secrets`; um segredo pedido que não chegou (arquivo ilegível ou vazio, variável e `_FILE` juntas) impede o início. Novos exemplos: o override `deploy/server/docker-compose.secrets.yml` e a unit `deploy/server/visionforge.service` (ADR-253, emenda).
- Classificação: `classification.mode: infer` é recusado quando a config carrega, com mensagem (PT e EN) que aponta para o bloco `batch_prediction`; antes passava na validação e falhava depois, no `run()`, com um `NotImplementedError` sem tradução (ADR-279).
- Exportar ONNX de uma execução de anomalia (`POST /api/runs/{id}/export_onnx`) falhava com erro de validação, porque a rota a tratava como classificação. Agora autoencoder e PatchCore exportam: o arquivo recebe a imagem pré-processada e devolve o score de anomalia por imagem, conferido com o PyTorch no onnxruntime; o limiar fica nas métricas da execução. Um PatchCore com banco de memória vazio é recusado com 400 e mensagem própria. O botão **Exportar ONNX** da página da execução segue oculto para anomalia ([ADR-283](docs/dev/DECISIONS.md)).
- `Dockerfile`: o torch e o torchvision da imagem vêm do extra do `pyproject.toml` que o `CUDA_TAG` nomeia (`cpu`, `cu126`, `cu128`, `cu130`), em vez de pisos próprios (`torch>=2.3`) abaixo dos do projeto; as imagens do uv (`0.13.15`) e do Node (`24.24.0-slim`, o major da CI) deixam de ser `latest` e `20-slim`; a instalação final troca o pacote `visionforge` provisório da camada de dependências pelo real. A imagem não foi construída neste commit ([ADR-280](docs/dev/DECISIONS.md)).
- `docs/dev/DOCKER.md` volta a bater com o `Dockerfile` e o `docker-compose.yml`: tags CUDA `cpu`/`cu126`/`cu128`/`cu130`, troca do torch pelo `visionforge doctor`, comando do serviço de CPU (`docker compose up visionforge-cpu`), volumes que a imagem cria e o que a CI de fato builda.
- Sweep de grade, sweep aleatório e comparação de modelos de classificação: quando a entrada do grupo no Histórico não pode ser gravada, o relatório traz `history_error` com o motivo e a folha de treino avisa, como nas demais estratégias; antes só o log do servidor registrava ([ADR-278](docs/dev/DECISIONS.md)).
- Réplicas, comparação replicada, sweep, comparação de modelos e K-fold de tarefa: quando a entrada do grupo no Histórico não pode ser gravada (no Windows, um `run.json` além de 260 caracteres), o treino continua concluído, mas o relatório traz `history_error` com o motivo e a folha de treino diz "treino concluído, mas a entrada do Histórico não foi gravada: <motivo>"; antes só o log do servidor registrava e o grupo sumia do Histórico sem aviso. O nome sugerido para uma tarefa cuja pasta base é a pasta `datasets` do perfil começa pela chave da tarefa, não pelo slug do perfil, que já está no caminho ([ADR-278](docs/dev/DECISIONS.md)).
- Modo servidor, etapa Modelo da classificação: a lista "Meus checkpoints" é lida de novo quando a etapa abre e quando um treino termina; antes era lida uma vez, com a página, e o checkpoint de um treino feito na mesma página só aparecia depois de recarregar (ADR-258).
- K-fold de detecção, regressão e segmentação (GUI e `visionforge run`): quando todos os folds falham, o erro do job diz qual foi o primeiro e por quê (tipo e mensagem da exceção, sem traceback), por exemplo `Todos os folds falharam — sem agregado. O primeiro, o fold 1, falhou com ConnectionError: ...`; antes dizia só "All folds failed — no aggregate available" e a causa ficava no log do servidor.
- Tarefa própria de Nível 2: o `run.json` grava em `artifacts.model` o checkpoint que o `run` salvou com `ctx.save_checkpoint` (`best_model.pth` se salvou esse nome, senão o último), no mesmo formato das demais tarefas; antes ficava `null` e as ações sobre o modelo salvo (Grad-CAM, predição em lote, ONNX, teste em outro conjunto) diziam que não havia checkpoint. Sem checkpoint salvo continua `null` ([ADR-276](docs/dev/DECISIONS.md)).
- Painel de detecção: com a fonte `data.yaml`, o cartão de K-Fold fica desabilitado e diz por quê (os folds saem das imagens de treino de uma pasta YOLO), em vez de deixar o treino começar e voltar só como erro 422 do servidor (ADR-270).
- Comparação de modelos de uma seed (`POST /api/<tarefa>/compare` e `strategy.kind: model_comparison` no `visionforge run`): uma config base com `model.custom_model` ou `model.timm_model` (regressão; segmentação, só `custom_model`) fazia todas as tentativas treinarem o mesmo modelo, porque esses campos valem no lugar de `model.name`, e o relatório parecia comparar N arquiteturas. Agora o pedido é recusado antes de treinar, com 422 e código de saída 2, dizendo qual campo remover ou que a comparação replicada ou um sweep sobre o campo é o caminho (ADR-265).
- Comparação de modelos de uma seed (`POST /api/<tarefa>/compare` e `strategy.kind: model_comparison` no `visionforge run`): cada nome de `model_names` é conferido com as arquiteturas da tarefa antes do primeiro treino. Um nome que a tarefa não aceita era descoberto só na vez dele, depois de as arquiteturas anteriores treinarem; agora o pedido é recusado com 422 e o comando sai com código 2, com a lista de todos os nomes inválidos e o motivo do primeiro (ADR-263).
- Modo servidor: `POST /api/custom/{key}/unhide` de uma tarefa que a pessoa não tem responde 404, como `hide`; uma comparação replicada de tarefa própria com uma variante de mais de 64 campos é recusada com 422 antes da fila, em vez de treinar tudo e ter o relatório recusado (ADR-258).
- Modo servidor, tarefas próprias: uma unidade que falha com mensagem longa não derruba mais o relatório (o filho corta cada `error` em 4000 caracteres e grava número não finito como `null`); uma busca com mais de 64 eixos e um `data.base_dir` relativo são recusados com 422 antes da fila (ADR-255, atualização).
- **Segurança, modo servidor:** uma config de detecção não pode mais apontar, na pasta da própria pessoa, para um arquivo que o Ultralytics executa: `model.weights_path` (aberto com pickle) só vale para um checkpoint de um treino feito no servidor, e `data.data_yaml` (a entrada `download` é executada) é recusado; use `data.base_dir`. Um .zip de dataset enviado guarda qualquer arquivo, então os dois campos deixavam uma pessoa rodar código próprio no processo do job sem `--allow-user-code`. Arquivos em pasta compartilhada e a instalação local não mudam (ADR-256).
- Modo servidor com `VISIONFORGE_JOB_WRAPPER`: o servidor passa ao sandbox todas as pastas em que o job grava (`models`, `graphics`, `logs` e `reports` do perfil), não só `models`. Antes, dentro do sandbox de exemplo, um K-fold, uma busca ou uma comparação de modelos terminava como concluído e o arquivo de resumo sumia junto com o sandbox. O script de exemplo também passa a enxergar `/etc/fonts` (ADR-254, emenda).
- Modo servidor: o VisionForge reconhece o proxy de login só pelo endereço que conectou. Antes, o uvicorn trocava esse endereço pelo `X-Forwarded-For` quando o pedido vinha de 127.0.0.1: com o proxy na mesma máquina todo pedido era recusado com 403, e um processo local podia mandar o endereço de um proxy remoto no cabeçalho e entrar com qualquer conta. O uso local não muda (ADR-213).
- Estatística: `comparison_summary.json`, `cv_summary.json`, o resumo dos grupos (réplicas, comparação, varredura) e o `run.json` do grupo gravavam `NaN` quando uma métrica não era finita, o que não é JSON válido e o navegador recusa. Agora saem como `null` (`allow_nan=False` pega qualquer regressão). O `group` do `run.json` de uma comparação replicada passa a copiar `non_finite_seeds`; `n_tested` de cada comparação já vinha na cópia (ADR-061).
- Estatística: `alpha` fora de (0, 1) (0, 1, 5 digitado como 5 %, NaN) é recusado com `ValueError` em `paired_comparison`, `holm_correct`, `comparison_matrix`, `min_untied_pairs`, `build_report` e `run_replicated_comparison`, este último antes de treinar qualquer variante (ADR-187).
- Exportação LaTeX da comparação replicada: a nota da tabela passa a nomear as seeds, por variante, que saíram dos testes e do ranking por métrica não finita, e usa o `alpha` do relatório em vez de 0,05 fixo (ADR-061).
- `visionforge reproduce`: o intervalo de previsão cortava ao domínio inferido só pelo nome da métrica, então uma acurácia gravada em 0–100 (84, 85, 86) dava um intervalo invertido que excluía a média e os valores observados. Agora o corte só acontece quando a média, o mínimo e o máximo gravados estão todos dentro do domínio, e o intervalo nunca sai com `low > high`.
- Dados: a prévia de aumento de dados com um ajuste fora da faixa (por exemplo `rotation_degrees` negativo) respondia 500; agora responde 422 nomeando o campo. A prévia de aumento e a de pré-processamento respondiam 500 quando a primeira imagem da classe estava corrompida ou não era imagem; agora respondem 400 com o nome do arquivo. As estatísticas do dataset de regressão respondiam 500 para um manifest que não é CSV em UTF-8 (Latin-1, binário); agora respondem 400 com o nome do manifest.
- Modo servidor: juntar um dataset da própria pasta com um compartilhado criava hard links para os arquivos do compartilhado dentro da pasta da pessoa, porque só o primeiro dataset decidia. Agora qualquer fonte compartilhada faz o resultado ser cópia (ADR-220). Incorporar imagens já copiava as novas.
- Modo servidor: testar um run de regressão num CSV da pasta da pessoa lia as imagens que as linhas do CSV apontavam, mesmo fora das pastas dela (caminho absoluto ou `..`). Agora uma linha assim é recusada com 400, que cita só o número da linha, antes de qualquer imagem ser aberta (ADR-218).
- Modo servidor: as estatísticas do dataset de regressão (`POST /api/regression/dataset/stats`) testavam no disco o caminho de cada linha do CSV, e `missing_images` revelava se um arquivo fora das pastas da pessoa existia (caminho absoluto ou `..`). Agora uma linha cujo caminho sai do escopo conta como ausente sem tocar o disco, com a mesma resposta exista o arquivo ou não (ADR-214). Fora do modo servidor nada muda.
- Excluir um run no Histórico (`DELETE /api/runs/{run_id}`) apagava a pasta de um run que estava na fila para retomar ou retomando (o job tem outro id, mas escreve na pasta antiga) e a de um run sendo exportado em `/bundle`. Agora responde 409 nos dois casos e segura a exportação enquanto apaga. Uma pasta que o sistema não deixa apagar (arquivo aberto no Windows) responde 409 com o motivo, em vez de 500.
- Modo servidor atrás de um proxy na mesma máquina (`--host 127.0.0.1 --trusted-proxy 127.0.0.1`): as rotas de token diziam `shared: false` e o detalhe do run `can_reveal: true`. Agora, com o modo ligado, o token é sempre compartilhado e a pasta nunca pode ser aberta pelo navegador.
- Modo servidor: `POST /api/model/defaults` amostrava imagens de qualquer pasta do servidor em `base_dir` (a rota era `open`) e varria a pasta dentro do event loop, travando as outras requisições; uma pasta ilegível respondia 500. Agora `base_dir` é um caminho de dataset como nas outras rotas `confined` (fora do escopo, 422), a varredura roda numa thread e uma pasta que não pode ser lida deixa o tamanho sem sugestão (ADR-213).
- Modo servidor: testar um run de anomalia numa pasta calibra o limiar com `train_dir/normal_dir` ao lado da pasta escolhida, e escolher a própria pasta compartilhada fazia esse treino ser lido um nível acima dela, fora do escopo. Agora o treino precisa estar no escopo, e a recusa vem antes de olhar o disco (ADR-218).
- Rótulos suspeitos: num servidor o config guardado do run passa pela mesma conferência do `/resume` (um dataset que saiu das pastas compartilhadas é recusado com 422), e a ação entra na cota de disco (`--quota-gb`) e no limite de ações (`--max-actions`). Um run sem `data.base_dir` ou um `report.json` danificado respondem 400 com a explicação, em vez de 500 (ADR-237).
- Modo servidor: o download de dataset escrevia fora da pasta pedida quando um nome de split do pedido tinha `..` ou era um caminho absoluto, inclusive na pasta de datasets de outra pessoa. Agora `splits` só aceita nomes que descem (422 antes de baixar), e cada split e cada classe precisa ficar dentro da pasta de destino em qualquer modo, também quando o nome vem do Hugging Face (um split ou rótulo com `..` ou `\` para o download com uma mensagem) (ADR-219).
- Comparação pareada: o intervalo da diferença era sempre de 95%, mesmo com outro `alpha`. Com `alpha=0.01` um IC excluía zero ao lado de p=0,035 não significativo. Agora é construído a `1 - alpha` e `ci_confidence` grava essa cobertura; o piso de `underpowered` usa o mesmo `alpha` (ADR-187).
- Réplicas e comparação replicada: uma métrica NaN ou infinita numa seed derrubava o relatório depois de todos os treinos (`statistics.stdev`) e, nas funções de teste, podia liderar o ranking ou interromper a correção de Holm. Agora a seed fica fora dos testes, das médias e do ranking daquela variante; o agregado conta quantas ficaram fora (`n_non_finite`) e o relatório as nomeia (`non_finite_seeds`). Um p-valor NaN não interrompe mais o Holm, e um efeito NaN sai como `undefined`, não `large` (ADR-061).
- Réplicas: o IC t era cortado a [0, 1] pelo nome da métrica mesmo quando os valores observados saíam desse intervalo (acurácia em pontos percentuais, `delta_f1` negativo), o que gerava um IC invertido sem a média, como `[82,52; 1,0]`. Agora não há corte quando algum valor sai do domínio que o nome sugere (ADR-061).
- Réplicas e comparação replicada: seeds repetidas eram aceitas no núcleo, contavam uma mesma amostra duas vezes e deixavam a média do agregado diferente da do teste pareado. `run_replicates` e `run_replicated_comparison` agora recusam seeds repetidas antes de treinar (ADR-056).
- Comparação replicada: a nota de poder citava todas as seeds pareadas, mesmo as empatadas que o Wilcoxon descarta, e sempre pedia "6+ para alpha=0,05". Agora cita os pares usados pelo teste, quantos empataram e o mínimo para o `alpha` configurado (`ceil(1 - log2(alpha))`: 6 a 0,05, 8 a 0,01), em português ou inglês conforme a página (ADR-177).
- Modo servidor: `GET /api/dataset/file`, `GET /api/explorer/thumb` e `POST /api/dataset/audit` respondiam diferente para um caminho fora das pastas da pessoa conforme ele existisse ou não, o que deixava descobrir arquivos de outros perfis. Agora o escopo é conferido antes de ler o disco: fora dele a resposta é sempre 403 (arquivo e miniatura) ou 422 (um split da auditoria que sobe de pasta) (ADR-214).
- Regressão: um alvo `nan` ou `inf` no CSV era aceito, deixava MSE, RMSE e MAE do split em NaN e o R² saía `0.0` com intervalo `[0.0, 1.0]`, inventado pela guarda de alvo constante. Agora o manifest recusa o alvo não finito citando arquivo, linha e coluna, e o R² fica NaN quando a variância do alvo não é finita, no treino e no intervalo bootstrap (ADR-076).
- Classificação binária: sem probabilidades e com só a classe 0 no split, o intervalo bootstrap pontuava precisão, revocação e F1 da classe 0 (`1.0`) em vez da classe positiva 1 (`0.0`, como o Evaluator) (ADR-074).
- Comparação de modelos (classificação): com `model.timm_model`, `model.custom_model` ou `model.weights_path` definidos, ou `classification.mode` diferente de `train`, todas as arquiteturas usavam o mesmo modelo e o ranking publicava os resultados com nomes de arquiteturas diferentes. Agora o config com esses campos é recusado ao carregar, com uma mensagem que nomeia o campo. Uma métrica NaN também deixou de poder ficar em primeiro no ranking e de ser marcada como a melhor no Histórico (ADR-044).
- Classificação, K-fold: o loader de treino do fold não descartava o lote final parcial; com `image_size: 32` e um backbone com BatchNorm (resnet18), os folds com um lote final de 1 imagem falhavam e a média saía só dos folds restantes. Agora o lote final parcial é descartado pela mesma regra do K-fold de regressão e segmentação (`fold_drop_last`), o que muda um pouco os números de folds com sobra (ADR-050).
- K-fold: um fold com métrica NaN ou infinita derrubava o agregado (`statistics.stdev`) ou contaminava a média. Agora a média e o desvio de `cv_summary.json` e do `run.json` saem só dos folds finitos, na classificação e na regressão e segmentação, e `n_non_finite` conta os que ficaram fora; na classificação, também `n_non_finite_accuracy` e `n_non_finite_f1`. As chaves que já existiam não mudam (ADR-061).
- Docker: o build da imagem falhava em todas as variantes (CPU e CUDA), porque o índice do PyTorch, usado como único índice, só espelha o `setuptools` até 78.1.0 e o torch 2.11 ou mais novo pede 84.1 ou mais no Python 3.12+. Agora o índice do PyTorch é consultado primeiro e o resto vem do PyPI, como no `uv.lock`; o torch continua o build `+cpu`/`+cuXXX`.

## [0.23.0] — 2026-11-24

### Added

- Classificação, K-fold: `cross_validation.select_on` escolhe a época que avalia cada fold. `best` (padrão, o comportamento de antes) fica com a de menor `val_loss` no próprio fold de validação, que também a avalia; `last` avalia a última época treinada, sem escolher a época nesse fold, e a média deixa de ter esse viés otimista. Cada fold do `run.json` e do `cv_summary.json` registra `select_on` e `selected_epoch`, a legenda LaTeX do K-fold diz qual regra valeu e o cartão K-fold da GUI ganha o campo **Época por fold**. `schema_version` passa a 3: configs e `run.json` antigos carregam como `best`, e versões anteriores recusam uma config v3 em vez de ignorar o campo (ADR-242, STAT-7).
- Classificação: a etapa Modelo ganha o campo **Modelo próprio**, que lista os modelos registrados com `@register_model` em `user_models/` e preenche `model.custom_model`; **Nenhum** volta à Arquitetura escolhida. Com um modelo próprio escolhido, Pesos pré-treinados sai da etapa, porque não se aplica. Sem nada registrado, o campo diz como adicionar um e aponta `docs/custom/MODELS.md`. Antes o `custom_model` só chegava num YAML importado. Rota nova: `GET /api/model/custom`, que relê a pasta a cada chamada e não responde no modo servidor (ADR-048).
- `visionforge gui --check --smoke` faz o teste completo que o AUDIT pediu: sobe o app de verdade no uvicorn numa porta efêmera de 127.0.0.1 (nunca a de `--port`, nunca o navegador), faz um GET HTTP em `/api/health`, confere o status 200 e a versão, e encerra o servidor, com limite de 15 s. Vira mais uma linha `[OK]`/`[FAIL]`. `--smoke` sem `--check` é erro de uso. A subida roda a mesma varredura de cópias filtradas órfãs (`outputs/models/_filtered`) que o `visionforge gui` faz.
- `visionforge gui --check` confere se a interface consegue subir, sem subir o servidor nem abrir o navegador: imprime uma linha `[OK]`/`[FAIL]` para o import do servidor, o build do SPA (o `index.html` e o bundle que ele cita), o `/api/health` (chamado no próprio processo) e a porta de `--host`/`--port`, e sai com 0 só se todas passarem. Serve de teste rápido da instalação (AUDIT seção 6).
- `visionforge doctor --json` imprime o diagnóstico como um único objeto JSON no stdout (versões, torch e CUDA, driver, wheel recomendado, pastas do workspace, checagens e problemas), com o mesmo código de saída do relatório normal. Não combina com `--fix`. O formulário de bug report passa a pedir essa saída.
- Segmentação, regressão e anomalia: as análises da etapa Dados medem também o brilho, o contraste e a nitidez das imagens e mostram o cartão **Brilho, contraste e nitidez**, com as miniaturas das imagens escuras demais, claras demais, sem contraste ou borradas. Na regressão, a análise de alvos passa a abrir as imagens listadas nos CSVs (ADR-240, issue 396).
- Laboratório de datasets, classificação: **Classes parecidas** descreve até 200 imagens por classe com um resnet18 do ImageNet e aponta os pares de classes em que 10% ou mais das imagens de uma se parecem mais com uma imagem da outra. Mostra, lado a lado, as imagens onde as classes se encontram, o que também acha uma imagem guardada na pasta errada. Roda em segundo plano, no processador, e o último resultado fica guardado. Rotas novas: `POST /api/explorer/classes` e `POST /api/explorer/classes/saved` (ADR-239, issue 351).
- Laboratório de datasets: a varredura de integridade mede o brilho, o contraste e a nitidez de cada imagem e mostra o cartão **Brilho, contraste e nitidez**, com a faixa normal do próprio dataset (regra de Tukey), a mediana por divisão e as miniaturas das imagens escuras demais, claras demais, sem contraste ou borradas. Uma imagem que passa na checagem do cabeçalho mas não decodifica passa a ser apontada como corrompida já na primeira passada (ADR-238, issue 351).
- Classificação: no detalhe do run, **Rótulos suspeitos** roda o modelo do run sobre as divisões do dataset e aponta as imagens cujo rótulo ele contesta com confiança. O método é *confident learning*, com o limite de cada classe sendo a confiança média dela, no máximo 95%. Lista cada suspeita com o rótulo, a classe que o modelo vê e as duas probabilidades, e mostra os pares de classes que o modelo confunde. Os CSVs e o relatório ficam em `<run>/label_suspects/`. Rotas novas: `POST` e `GET /api/runs/{id}/label_suspects` (ADR-237, issue 351).
- Anomalia: na etapa Dados, **Analisar o dataset** mostra as imagens por grupo e os tipos de defeito com poucas imagens, as pastas do treino que o treino ignora e os grupos com tamanho ou modo de cor diferente do treino. Mostra também as imagens do treino parecidas com um defeito, as normais do teste parecidas com o treino e os defeitos sem máscara em `ground_truth`. Roda em segundo plano e o último resultado fica guardado. Rotas novas: `POST /api/explorer/anomaly` e `POST /api/explorer/anomaly/saved` (ADR-236, issue 351).
- Regressão: na etapa Dados, **Analisar alvos** mostra, por alvo e divisão, a distribuição (média, desvio, quartis e histograma com as mesmas faixas em todas as divisões), os outliers pela regra de Tukey sobre o treino e o deslocamento da validação e do teste em desvios-padrão do treino. Mostra também a correlação entre alvos, as células vazias ou que não são número e as imagens listadas que não existem. Roda em segundo plano e o último resultado fica guardado. Rotas novas: `POST /api/explorer/targets` e `POST /api/explorer/targets/saved` (ADR-235, issue 351).
- Segmentação: na etapa Dados, **Analisar máscaras** mostra a fração de pixels de cada classe por divisão, a cobertura de cada máscara, os ids fora das classes, as máscaras coloridas ou de tamanho diferente da imagem, as imagens e máscaras sem par e as regiões menores que 0,01% da imagem. Roda em segundo plano, com progresso e cancelamento, e o último resultado fica guardado. Rotas novas: `POST /api/explorer/masks` e `POST /api/explorer/masks/saved`; o progresso passa por `GET /api/explorer/scan/{job_id}` (ADR-234, issue 351).
- Laboratório de datasets: na detecção, a varredura de integridade mostra as caixas. Ela traz caixas por imagem e imagens sem caixa, e o tamanho pelo critério do COCO (pequena, média e grande sobre a área em pixels, os grupos do mAP pequeno, médio e grande), também por classe. Traz ainda a proporção das caixas, um mapa de calor 10 × 10 dos centros e as classes que aparecem juntas. Lista as linhas que o treino não lê como caixa: malformadas, classe fora do `data.yaml`, área zero ou fora da imagem. O relatório da varredura ganha `boxes` (ADR-233, issue 351).
- Laboratório de datasets: a Visão geral diz se as divisões têm a mesma mistura de classes. Para cada classe, mostra a diferença de proporção entre as divisões, em pontos percentuais, e as divisões onde ela falta; para cada divisão, a razão entre a maior e a menor classe; e o V de Cramér entre divisão e classe. O veredito é estratificada (até 2 pontos), próxima (até 5) ou não, e aponta Refazer divisão. Usa só as contagens, sem abrir imagens; `POST /api/explorer/summary` ganha `balance` (ADR-232, issue 351).
- Laboratório de datasets: a varredura de integridade ganha **Procurar quase-duplicatas entre splits**, uma segunda passada com o mesmo hash visual da auditoria, e a última varredura terminada de cada dataset fica guardada em `outputs/explorer_scans/` (no modo servidor, dentro do perfil da pessoa). Ao reabrir o dataset ela aparece com a data, e com um aviso se o dataset mudou desde então. Rota nova `POST /api/explorer/scan/saved`; `POST /api/explorer/scan` ganha `near_duplicates` (ADR-231, issue 351).
- Auditoria de imagens na detecção, na segmentação, na regressão e na anomalia: o painel da etapa Dados de cada tarefa ganha **Auditar imagens**, com duplicatas exatas e quase-duplicatas entre splits, imagens ilegíveis e splits ausentes ou vazios. A detecção lê `images/<split>` ou `<split>/images`, a segmentação só a pasta de imagens (as máscaras não entram), a regressão as imagens que cada CSV lista e a anomalia o treino e o teste inteiro. Um teste opcional que não existe aparece como "ausente (opcional)" e não reprova o dataset. `POST /api/dataset/audit` ganha `layout` (`folders`, `yolo`, `csv`), `images_dir`, `image_column` e `optional_splits` (ADR-230, issue 351).
- Grad-CAM ao vivo: `training.live_gradcam_per_class` escolhe quantas imagens de cada classe entram na galeria (até 48 no total), e a aba Resultados agrupa a galeria por classe. 0 (padrão) mantém as 6 imagens de antes; o treino não muda (ADR-229, issue 349).
- Auditoria de imagens: busca opcional por **quase-duplicatas entre splits** (`visionforge audit-data --near-duplicates`, ou o botão "Procurar quase-duplicatas entre splits" na auditoria da etapa Dados). Acha a mesma foto reencodada, redimensionada ou com o brilho mudado em splits diferentes, por um hash visual de 64 bits (dHash, até 6 bits diferentes). O relatório ganha `near_duplicate_groups`, e `visual_similarity_checked` fica verdadeiro quando a busca roda (ADR-228, issue 351).
- Treino no Colab: o log do painel mostra uma linha por etapa da máquina (alocar a VM, instalar o VisionForge, preparar o dataset, treinar, empacotar, baixar o pacote, liberar a VM), cada uma com o tempo desde o clique, em vez de ficar parado em "carregando dataset…" até a primeira época. O tempo vem do servidor (`elapsed_s`), então um painel aberto no meio do treino mostra a hora certa de cada etapa (issue 355).
- **Modo servidor (experimental).** `visionforge gui --server --trusted-proxy <endereço>` põe o VisionForge atrás de um proxy que faz o login (oauth2-proxy, Authelia): só o proxy é atendido, a conta que ele informa vira o perfil da pessoa e o perfil que o navegador mandar é ignorado. Respondem o histórico e os tokens de cada pessoa e a rota nova `GET /api/session`; o que ainda não foi revisto responde 404. Cada rota tem uma classe (`open`, `owner`, `confined`, `off`) conferida por teste. Sem `--server` nada muda. Guia em `docs/gui/servidor.md` (ADR-212, ADR-213).
- Modo servidor: cada pessoa lê datasets só da própria pasta (`outputs/profiles/<perfil>/datasets/`) e das pastas que o servidor compartilha com `--datasets-dir`. As rotas que conferem um dataset (divisões, contagem por classe, amostras e miniaturas, nas cinco tarefas) passam a responder; um caminho fora dessas pastas é recusado antes de qualquer leitura. `GET /api/session` informa as pastas em `dataset_dirs` (ADR-214).
- Modo servidor: treina um run por vez nas cinco tarefas. O dataset e os pesos precisam estar na pasta da pessoa ou numa compartilhada, tudo o que o run grava vai para a pasta dela, o nome do modelo não pode ser um caminho e `custom_model` é recusado. A fila mostra os jobs de quem pede e, dos outros, só quantos estão na frente (`others_ahead`); o progresso, o resultado e os arquivos de um run só respondem ao dono (ADR-215).
- Modo servidor: a tela mostra só o que o servidor atende. `GET /api/session` passa a listar as rotas fechadas (`closed`) e os valores de `block` recusados (`closed_blocks`); a página lê isso antes de desenhar e esconde o seletor de pasta, as estratégias, o botão de datasets, as prévias, o Colab, o aviso de atualização e as ações do Histórico que ainda não funcionam. Sob o campo do dataset aparecem as pastas que o servidor aceita, e o menu do nome mostra a conta do login (ADR-216).
- Modo servidor: as estratégias funcionam nas cinco tarefas (validação cruzada, busca, comparação de modelos, réplicas e comparação replicada). O config base segue as regras do treino simples; uma busca, uma comparação ou uma variante só pode alterar campos de número, de escolha e o nome do modelo, e responde 422 se tentar alterar um caminho, um nome dentro do dataset, uma seção inteira ou o `block` (ADR-217).
- Modo servidor: um run pronto pode ser retomado, testado em outro dataset, explicado com Grad-CAM, usado em inferência em lote e exportado para ONNX. As imagens precisam estar na pasta da pessoa ou numa compartilhada, o que é gravado vai sempre para a pasta do run, e o checkpoint carregado é só o do próprio run. No Histórico, os campos de pasta dessas ações mostram as pastas aceitas no lugar do botão "procurar" (ADR-218).
- Modo servidor: cada pessoa pode baixar um dataset (torchvision, Roboflow, Hugging Face) ou criar o dataset de exemplo, sempre numa subpasta da própria pasta de datasets. O download usa só a chave que vai no pedido, nunca a salva na máquina nem a do ambiente do servidor, e o Kaggle fica fechado ali. Na tela, o formulário de download pede o nome da pasta e mostra o destino (ADR-219).
- Modo servidor: o Laboratório de datasets funciona (explorar, conferir, redividir, incorporar imagens, mesclar, exportar e importar COCO). Ele lê as pastas da pessoa e as compartilhadas; o que cria fica ao lado do dataset quando ele é da pessoa e vai para a pasta dela, como cópia, quando o dataset é compartilhado. Cada análise ou gravação em andamento só responde a quem a iniciou (ADR-220).
- Modo servidor: um run pode sair do servidor. O dono baixa o ZIP e o Markdown e publica no Hugging Face Hub, no Zenodo e no GitHub com o token salvo no próprio perfil; para outra pessoa o run não existe. O DVC fica desligado num servidor (ADR-221).
- Modo servidor: as prévias de aumento e de pré-processamento e a auditoria do dataset funcionam. Elas leem as pastas da pessoa e as compartilhadas, e as imagens de uma prévia ficam dentro do perfil de quem a pediu, não numa pasta de cache comum (ADR-222).
- Modo servidor: cada pessoa vê e edita o próprio perfil (nome, saudação e integrações) e manda os próprios treinos ao Weights & Biases e ao Comet, com a própria chave, inclusive o reenvio de um run. A primeira visita pergunta o nome, que fica no servidor. O MLflow local fica desligado num servidor (ADR-223).
- Modo servidor: `--quota-gb` limita o que a pasta de cada pessoa pode ocupar. Com a pasta cheia, novos treinos, datasets e ações que gravam são recusados com o tamanho usado e o limite, até a pessoa apagar runs; o menu do perfil mostra o uso (ADR-225).
- Modo servidor: no máximo `--max-actions` ações pesadas (2 por padrão) rodam ao mesmo tempo fora da fila, somando todas as pessoas: avaliar um run, baixar ou auditar um dataset, publicar e reenviar. A seguinte recebe o aviso de servidor ocupado (ADR-226).
- Modo servidor: em Datasets, a aba "Meus datasets" lista o que há na pasta da pessoa, com o tamanho de cada dataset, e permite apagar um deles depois de uma confirmação; é como uma pasta cheia volta a caber na cota (ADR-227).

### Changed

- O Ultralytics (AGPL-3.0) volta a ser dependência obrigatória: `pip install visionforge-studio` já traz YOLO e RT-DETR, sem a segunda linha `[detection]`. O extra `detection` continua, vazio, para que linhas de instalação salvas sigam funcionando. Sem o Ultralytics (instalação danificada), treinar, testar ou exportar YOLO/RT-DETR e o submit com backend `ultralytics` param com a linha que reinstala o pacote; `/api/system/info` deixa de informar `ultralytics_installed` e `detection_install_command`, e o formulário de detecção deixa de mostrar a linha do extra. O selo "sem AGPL" no backend torchvision continua. `THIRD_PARTY_NOTICES.md`, README e `docs/INSTALL.md` dizem que o Ultralytics vem com o pacote (ADR-243, revertendo o extra do ADR-195).
- `data.pin_memory` só tem efeito quando o treino roda em CUDA; em CPU ou MPS o DataLoader recebe `False`. O padrão `true` continua o mesmo e o schema não muda, mas um treino em CPU não avisa mais "'pin_memory' argument is set as true but no accelerator is found" a cada execução.
- Aba **Resultados** do painel de treino: a folha alarga (como em "Código ao vivo") e os gráficos ficam lado a lado, empilhando numa janela estreita. Na classificação, a matriz de confusão da validação aparece para a última época e também para a melhor (a do checkpoint salvo), e há dois gráficos novos tirados das matrizes de cada época: F1 macro e recall por classe (com mais de 8 classes, as 8 de menor recall). Nada muda no treino nem no `run.json` (ADR-161).
- Treino no Colab: o Colab passa a ser escolhido no seletor de dispositivo da barra de baixo, onde se escolhe a GPU (`T4`, `L4`, `A100`, `H100`, `G4`), e o **Treinar** de sempre manda a classificação para lá. Com ele escolhido, o botão mostra a GPU, o saldo em compute units e os runtimes ativos. A origem do dataset (pasta do "Meu Drive" ou link) é pedida num cartão da etapa **Dados**, que avisa que uma pasta espelhada só como backup não fica no "Meu Drive". O painel do cabeçalho fica com a instalação, o login, a conta e os runtimes; o botão de treino próprio dele saiu (ADR-211). Escolher uma pasta do Drive também preenche a pasta base do formulário, que lê as divisões e as classes dela; a Revisão mostra de onde a VM tira o dataset.
- Anomalia: o AUROC de cada época se chama `test_auroc` (antes `val_auroc`) no `history` do `run.json`, no evento `epoch_end`, no estado de retomada e no que vai para MLflow, W&B e Comet; a tag do TensorBoard passa de `auroc/val` para `auroc/test`. O valor sempre foi medido no split de teste, e o checkpoint continua escolhido pela `train_loss`, sem vazamento. Runs salvos antes continuam abrindo, comparando, exportando e retomando: a leitura troca `val_auroc` por `test_auroc` sem reescrever o arquivo. Tarefas próprias mantêm o seu `val_auroc` (ADR-241).
- Dependências de desenvolvimento: `wcmatch` 10.1 → 11.2 e `bracex` 2.6 → 3.2.1 no `uv.lock` (alerta 261 do Dependabot: ReDoS com padrões de várias estrelas). Só o `bump-my-version` usa o `wcmatch`; o pacote instalado não muda.

### Fixed

- Treinamento → Avançado: numa janela de 800 px a terceira coluna de campos passava da borda do cartão, porque três colunas iguais não encolhem abaixo do campo mais largo. A grade agora usa colunas de 300 px ou mais (duas no cartão, uma no celular), e um rótulo mais comprido que o próprio campo quebra linha em vez de vazar. O botão do Avançado diz a leitores de tela se está aberto (`aria-expanded`).
- Modo servidor: na classificação, um eixo do grid search ou do random search (`data.base_dir`, `model.weights_path`, `output.models_dir`) podia apontar para fora das pastas da pessoa, porque a busca reescreve o config a cada trial, depois da conferência. Agora o que uma busca reescreve também é conferido (ADR-216, ADR-217). O modo servidor ainda não saiu em nenhuma versão.
- Enviar um segundo treino nos primeiros segundos do primeiro, com o servidor recém-aberto, respondia 500: a checagem da GPU lia o `torch` enquanto a thread do primeiro job ainda o importava. Agora um `torch` pela metade conta como "sem contexto de GPU para quebrar" e o segundo treino entra na fila.
- Textos que num servidor diziam o lugar errado: a dica da chave do W&B e do Comet dizia "fica salva neste computador", o botão de dataset de exemplo citava `datasets/exemplo-<tarefa>/` e o download falava em "pasta local". Agora dizem o servidor do VisionForge e a sua pasta de datasets, o que vale nos dois usos. A folha de Datasets passa a se chamar "Dados de treino", já que traz também "Explorar" e "Meus datasets".
- Num servidor a aba do navegador dizia "Treino local de IA" e o cabeçalho "local ai studio". Agora dizem "Treino de IA num servidor compartilhado" e "shared ai studio"; num uso local nada muda.
- `visionforge reproduce` de um grupo de tarefa própria parado antes de qualquer semente gravar o `run.json` caía na classificação, porque o registro do grupo ficava sem `task` e o config de uma tarefa própria não diz a tarefa. Agora sai com código 2 e diz que o bundle não informa a tarefa (issue 343).
- Classificação: a matriz de confusão encolhia quando o conjunto avaliado não tinha todas as classes do modelo (um teste com uma classe só virava 1×1), e as linhas e colunas ficavam com o nome de outra classe no gráfico do run e no teste de um modelo pela GUI. Agora a matriz é sempre N × N, sobre todas as classes do modelo na ordem dos índices, com zeros nas que faltam.

## [0.22.3] — 2026-11-18

### Changed

- Dependências do frontend: vitest 5.1, js-yaml 5.5, lucide-react 1.73 e Playwright 1.65.1. O js-yaml 5 traz os próprios tipos (sai o `@types/js-yaml`) e lê com o schema CORE do YAML 1.2; os configs de `configs/` saem idênticos aos do PyYAML do backend, na leitura e na ida e volta pelo `dump`.

### Fixed

- `visionforge reproduce`: uma métrica que a reprodução devolve como NaN, num grupo com intervalo de predição, conta como fora dele (saída 1), em vez de "sem intervalo" com saída 0; um grupo de réplicas reproduzido sem a divisão de teste sai com 2, porque os agregados do grupo são de teste; o valor gravado e a diferença só aparecem para a execução terminada da mesma semente (`--seed` diferente da gravada, ou réplica parada, dão `recorded: null`); `--output` que é um arquivo, ou `training`/`output` que não são mapas no config, saem com 2 em vez de traceback (ADR-210, emenda).

## [0.22.2] — 2026-11-17

### Added

- `visionforge reproduce BUNDLE.zip [--data PASTA] [--seed N] [--output PASTA]`: retreina uma semente de um pacote de experimento verificado, numa cópia local do dataset, e compara com o que o pacote registrou. Num grupo de réplicas, o veredito usa o intervalo de predição de 95% de uma semente nova (média ± t·s·√(1+1/n)), não o IC95 da média, que é estreito demais para uma semente só; o IC95 gravado aparece ao lado. Imprime um JSON com os valores, a diferença, os dois intervalos e as diferenças de ambiente; sai com 0 dentro do intervalo, 1 fora dele e 2 para um pacote que não pode ser reproduzido (ADR-210).

### Changed

- Dependências do frontend: React 19.3, Base UI 1.9, Tailwind 4.3, Vite 8.3.8, Playwright 1.65, lucide-react 1.72 e mais 13 atualizações minor e patch. O `eslint-plugin-react-hooks` 7.1 passou a ver 15 componentes que mudavam estado de forma síncrona dentro de um effect; eles agora ajustam esse estado durante o render ou no próprio handler, sem desligar a regra.
- `uv.lock`: httpx2 e httpcore2 2.12.0 e idna 3.20, que fecham seis alertas de segurança; o lock também passa a dizer 0.22.1 para o próprio pacote.
- Os minimatch das ferramentas de desenvolvimento do frontend (typescript-eslint e ts-morph) sobem para 11 por `overrides` do npm, fora da faixa do alerta de negação de serviço.

### Removed

- Os extras `cu118`, `cu121` e `cu124`. O torch deles parava na 2.7, com nove alertas de segurança, um crítico no `torch.load`. Qualquer driver CUDA 12 roda o `cu126`; o `visionforge doctor` passa a recomendá-lo para drivers 12.0 a 12.5 e avisa, num driver só com CUDA 11, que a GPU volta com um driver 525.60 ou mais novo (ADR-209).

### Fixed

- Depois das boas-vindas, ou de fechar o guia pelo ✕, o primeiro Tab saía da página em vez de cair no link "Pular para o conteúdo": as duas camadas vinham depois do conteúdo no DOM, e o navegador continua o Tab de onde estava o botão que sumiu. Elas agora vêm antes do link.
- No convite do guia, a 375 px, o botão "Primeiro treino →" passava da borda do cartão; os dois botões agora quebram linha.
- O `visionforge doctor` culpava um `CUDA_VISIBLE_DEVICES` vazio pela GPU escondida mesmo quando o torch rodava nela: no Windows o valor vazio não esconde nada. O aviso agora só aparece quando o torch não vê a GPU. Pelo mesmo motivo, o servidor dos testes de navegador passa a esconder a GPU com `-1`, como a CI já fazia na prática.

## [0.22.1] — 2026-11-15

### Added

- `docs/QUICKSTART.md` ganha a versão em português, depois da versão em inglês, com os mesmos comandos e os nomes que a interface usa em português.
- Dois testes de navegador novos: o primeiro treino de regressão, segmentação, anomalia e detecção com o dataset de exemplo, e um YAML com `custom_model` importado e treinado pela interface.

### Changed

- O Dependabot agrupa só atualizações minor e patch; cada salto de versão maior vem num PR próprio. O primeiro grupo de npm juntou TypeScript 7, ESLint 10 e vitest 5 a 22 atualizações pequenas e nenhuma pôde ser mesclada.
- O extra `hub` aceita `huggingface-hub` 2.x (antes `<2`): as chamadas que o VisionForge faz existem com os mesmos parâmetros na 2.4.0.

### Fixed

- O detalhe de uma execução de regressão, segmentação ou anomalia mostrava as métricas com o nome cru do `run.json` (`TEST_R2`, `BEST_VAL_MIOU`, `IMAGE_F1`). Agora usa os mesmos rótulos da comparação entre execuções: "R² (teste)", "mIoU (val)", "F1 da imagem (teste)" (ADR-208).
- As métricas por época da anomalia apareciam como "(val)" e "Val AUROC", mas a tarefa não tem split de validação: o treino pontua cada época no split de teste. Os rótulos passam a dizer "AUROC (melhor época)" e "AUROC (teste)" (ADR-208).
- O Histórico listava uma execução treinada com `model.custom_model` ou `model.timm_model` pelo nome do modelo embutido que o config ainda carregava e que foi ignorado (um treino de `my_net` aparecia como resnet18). Agora mostra o modelo que treinou (ADR-208).
- Ao importar na interface um YAML com `custom_model` ou `timm_model`, as etapas Modelo e Revisão continuavam mostrando a arquitetura embutida, embora o treino usasse o outro modelo. Elas agora dizem qual modelo vai treinar, e um botão volta à arquitetura do formulário (ADR-208).

## [0.22.0] — 2026-11-15

### Added

- **Começando do zero**, a primeira entrada do menu **guia**: uma página em tela cheia para quem nunca treinou um modelo. Oito capítulos explicam o que é treinar, os dados e suas divisões, épocas e taxa de aprendizado, como ler as curvas e o resultado, com figuras (a rede do painel de treino, curvas de perda em que se troca a taxa de aprendizado, uma matriz de confusão), a gravação de um treino real e os termos novos de cada capítulo em uma linha. Termina com as bibliotecas que rodam por trás e onde estudar a área. O convite da primeira visita também leva a ela (ADR-207).
- Três guias de entrada em `docs/guias/`, um por leitor: **Começando do zero** (o mesmo conteúdo da página da interface), **Já treino modelos** (onde fica no VisionForge o que você já faz, o que o projeto faz de diferente, as cinco tarefas e a linha de comando) e **O que o VisionForge faz** (cada funcionalidade com a tela dela). O índice de `docs/gui/README.md` começa por eles. `scripts/capture_docs_images.py` passa a gerar 15 imagens e a animação de um treino (`vf-training-film.gif`) (ADR-207).
- O detalhe de uma execução ganha o bloco **E agora?**, logo abaixo das métricas: no máximo duas sugestões, uma frase cada, com o botão que o painel já tinha para aquilo. As regras leem só o que a execução registrou: treino que não terminou (Retomar, quando dá), melhor época igual à última (treinar por mais épocas), nenhum resultado no split de teste (Testar) e treino único (repetir com outras seeds). Sem regra aplicável, o bloco não aparece (ADR-206).
- Sob o seletor de estratégia, uma frase **Quando usar** diz em que situação cada estratégia serve (treino simples, K-fold, grid, random, sweep, réplicas, comparação de arquiteturas e comparação replicada), na classificação e nas outras tarefas. O Histórico vazio diz o que vai aparecer ali e oferece o guia do primeiro treino (ADR-206).
- A tela de treino junta as abas "Como funciona" e "Código" em **Código ao vivo**: o treino em passos (dados, modelo, loss, época de treino, validação, teste e relatório), cada um com uma frase simples, e ao lado o código real do passo. Enquanto o treino roda, o passo em execução fica marcado e o código acompanha; clicar em outro passo pausa, e **voltar ao que está rodando** retoma. A posição vem dos eventos do treino, por passo e nunca por linha. As notas abrem com um clique na margem (ADR-204).
- **Ver resultados**, ao fim de um treino, abre a execução no Histórico, que passa a ser a página de resultados: métricas no topo com a principal em destaque, curvas de treino e validação por época, gráficos gravados, ações agrupadas (Reusar, Baixar, Publicar, Usar o modelo) com ícone e a marca de cada serviço, e os blocos de referência recolhidos. Um job que o Histórico não consegue nomear continua abrindo a tela de resultados (ADR-201).
- Os gráficos por época do treino ao vivo, da comparação entre execuções e do detalhe de uma execução usam o mesmo componente: grade, marcas nos eixos e um balão com o valor exato de cada linha na época sob o mouse, também por toque e pelas setas do teclado. As linhas ligam os pontos medidos, sem suavização. Valores abaixo de 5e-4 saem em notação exponencial (ADR-201).
- No painel do Colab, **Escolher pasta no Drive** navega pelas pastas do "Meu Drive" deste computador e mostra o caminho já traduzido para o Colab. O painel ficou em três seções com menos texto, o seletor de GPU usa o controle do projeto, e sem o Drive para desktop aparecem três passos e o campo para digitar a pasta. Rotas novas `GET /api/colab/drive/folders` e `POST /api/colab/drive/open`, só para este computador (ADR-203).
- As integrações de um perfil (MLflow, Weights & Biases, Comet) saem da tela "Quem é você?" e viram interruptores no menu do perfil, no cabeçalho, junto de **Trocar nome** e **Trocar de perfil** (ADR-202).
- As ferramentas de dataset abrem num **laboratório** em tela cheia: a janela fica só com a escolha do dataset e um resumo, e o laboratório mostra uma ferramenta por vez (Visão geral, Refazer divisão, Incorporar imagens, Juntar datasets, COCO), com uma frase do que cada uma faz e o resto em "Saiba mais".
- Mais três guias com prints em `docs/gui/`: **Datasets na interface** (explorar, auditar, refazer divisão, incorporar, juntar, COCO), **Imagem e aumento** (filtros, normalização, augmentation) e **Modelo e transfer learning**. O script de captura gera treze imagens.
- Guias da interface com prints em `docs/gui/`: um índice por tarefa do usuário, **Primeiro treino**, **Estratégias** e **Depois do treino**. O script `scripts/capture_docs_images.py` passa a gerar dez imagens, seis delas novas (estratégias, menu de guias, revisão, painel de treino, resultados e detalhe da execução).
- A aba **Código** mostra o código real, lido do pacote instalado, também para regressão, segmentação, anomalia (autoencoder e PatchCore) e detecção torchvision (Faster R-CNN, SSD, RetinaNet), com o caminho de cada execução marcado. A detecção com Ultralytics explica por que não há código do VisionForge para mostrar (ADR-181).
- Perfis podem ativar o MLflow local para acompanhar treinos de classificação. O Histórico permite repetir uma exportação que falhou (ADR-170).
- O Histórico envia o checkpoint de uma execução, um model card e as métricas para um repositório privado do Hugging Face Hub, com prévia local antes do envio e token salvo por perfil (ADR-171).
- Perfis podem enviar treinos de classificação ao Weights & Biases, num projeto privado da conta: config pública e métricas por época, sem dataset, caminhos, código ou dados da máquina. A chave de API fica salva por perfil e o Histórico repete um envio que falhou (ADR-172).
- A tela de treino ganha a aba **Código**: as funções reais que treinam uma classificação (dados, modelo, loss, treino, validação e teste), lidas do pacote instalado, com notas em português e inglês e o caminho que as configurações do treino seguem marcado (ADR-173).
- O Histórico cria no Zenodo um rascunho com o bundle de uma execução, para publicar com DOI quando a pessoa quiser: prévia dos arquivos antes do envio, `run.json` sem caminhos da máquina, token salvo por perfil e Sandbox de teste separado. Nada é publicado pela GUI (ADR-174).
- O Histórico envia o relatório de uma execução a um repositório privado do GitHub, numa pasta própria e num commit só: README com métricas, tabela por época e gráficos, mais o `run.json` sem caminhos da máquina. Pesos não vão; o repositório precisa existir e ser privado (ADR-175).
- O Histórico versiona uma execução com DVC num repositório git deste computador: a pasta da execução vai para o git com README, `run.json`, gráficos e os arquivos que o DVC compara (`params.yaml`, `metrics.json`, `history.csv`, `dvc.yaml`), e os pesos vão para o DVC, com `dvc push` quando há remoto padrão. "Preparar pasta" roda `git init` e `dvc init`. Só funciona na máquina do servidor (ADR-176).
- As figuras de uma execução podem sair também em PDF e SVG, vetoriais, com `output.figure_formats` (padrão `[png]`) e `output.figure_dpi` (padrão 300, antes 150). Réplicas ganham `replicates_strip` ao lado da tabela `.tex`. A GUI ainda não oferece o seletor (ADR-183, #198).
- Uma página curta por exportador em `docs/gui/` (MLflow, Weights & Biases, Zenodo, GitHub e DVC): o que é enviado e o que não é, token e escopo mínimo, o que acontece se falhar e repetir, e o que não foi verificado com conta real (#213).

- **Converter YOLO e COCO** (ADR-169, fase 4b da issue #117): na aba Explorar,
  "Exportar para COCO" (com um dataset de detecção aberto) e "Importar COCO"
  (sempre visível) escrevem sempre um dataset novo, numa pasta irmã
  (`<nome>-coco`, `<nome>-yolo`). A origem não é alterada.
  - **Exportar:** `images/<divisão>/` e um `annotations/instances_<divisão>.json`
    por divisão, com caixas `[x, y, w, h]` em pixels, `categories` com id = id YOLO + 1
    e `info` com versão, data e impressão digital da origem. Imagem que não abre
    ou com linha de rótulo malformada fica de fora e é listada; imagem sem rótulo
    é mantida sem anotações.
  - **Importar:** detecta os `.json` de anotações, a divisão pelo nome
    (`instances_val2017.json` vira `val`; nome sem divisão pede que você escolha ou
    ignore) e a pasta das imagens. Só as caixas entram (segmentação é ignorada);
    `iscrowd` é pulado, caixas são recortadas na imagem e as sem área saem; ids
    de categoria viram 0..N-1 em ordem crescente e nomes repetidos ganham
    `_<id>`. Tudo que ficou de fora aparece na prévia, por motivo.
  - **Seguro:** pasta temporária e renomeação atômica (cancelar ou falhar não
    deixa nada), 409 se a origem mudou depois da prévia, um trabalho por vez e
    `visionforge_dataset.json` (`kind: "coco_export"` / `"coco_import"`).
    Ida e volta YOLO, COCO, YOLO mantém nomes e caixas dentro de 1e-5.

- **Refazer divisão** (ADR-168, fase 4a da issue #117): na aba Explorar, o botão
  "Refazer divisão" cria um dataset novo, numa pasta irmã do aberto, com as
  imagens de treino e validação redistribuídas. O original não é alterado.
  - **Teste travado:** por padrão o teste fica exatamente como está (mesmos
    caminhos e bytes), para os resultados continuarem comparáveis com runs
    antigas. Desmarcar a opção junta todas as divisões.
  - **Proporção e seed:** a atual das divisões redistribuídas ou a escolhida;
    zero tira a divisão do resultado, e uma divisão que o dataset não tinha só
    nasce se ganhar valor maior que zero. Estratificada por classe (detecção:
    classe mais frequente da imagem, imagens sem caixas à parte) e semeada: o mesmo
    resultado para qualquer ordem de arquivos.
  - **Sem vazamento:** cópias exatas (SHA-256) ficam sempre na mesma divisão;
    cópias de imagens do teste travado e grupos que tocam o teste são
    descartados e listados com o motivo.
  - **Grupos (opcional):** CSV `path,group` (formato da ADR-150, não precisa
    cobrir todas as imagens); cada grupo vai inteiro para uma divisão.
  - **Prévia:** tabela antes e depois por classe e divisão, proporção pedida e
    obtida, quantas imagens mudam, avisos (divisão nova, vazia, que some,
    classe ausente de uma divisão). Mudar proporção, seed ou opções recalcula na
    hora, sem reler as imagens.
  - **Escrita segura e registro:** como nas fases 2 e 3, pasta temporária e um
    único rename; `visionforge_dataset.json` com `kind: "resplit"`. O apply é
    recusado (409) se o dataset ou o arquivo de grupos mudou desde a prévia.
- As rotas de incorporar, juntar e refazer divisão declaram `responses=` com
  chaves literais (Sonar S8415). O painel de junção passou a usar o singular
  correto em "Uma delas estava em divisões diferentes".

- **Juntar com outro dataset** (ADR-167, fase 3 da issue #117): na aba Explorar,
  o botão "Juntar com outro dataset" cria um dataset novo, numa pasta irmã do
  aberto, a partir dele e de outro. Nenhum dos dois é alterado.
  - **Mapeamento de classes:** uma tabela com todas as classes dos dois
    datasets. Cada uma mantém o próprio nome (classes de mesmo nome se juntam
    sozinhas), pode ser renomeada, juntada a outra pelo mesmo destino ou
    descartada. Nomes que só diferem por maiúsculas ou espaços viram uma dica,
    nunca uma junção automática. A ordem final é a das classes de A e depois as
    novas de B, com ids renumerados a partir de 0.
  - **Divisões:** cada imagem fica na divisão em que estava; o resultado tem uma
    divisão se algum dos dois a tem, e a prévia diz quais vêm de um só.
  - **Cópias exatas:** por SHA-256 entre os dois. Fica a cópia de A, a de B sai
    da lista e é contada, com aviso quando as duas estavam em divisões
    diferentes (vazamento evitado).
  - **Detecção:** caixas de classes descartadas somem e os ids são remapeados;
    imagem que perdeu todas as caixas sai, imagem sem caixas desde o início
    fica. Rótulos sem mudança de id seguem byte a byte.
  - **Escrita segura:** como na incorporação, tudo vai para uma pasta temporária
    e termina num único rename; cancelar não deixa nada. O código comum
    (hardlink ou cópia, rename atômico, registro) agora está em
    `core/dataset_derived.py`.
  - **Registro:** `visionforge_dataset.json` com `kind: "merged"`, as duas
    origens e seus fingerprints, o mapeamento, as classes finais e as contagens.
- **Incorporar imagens a um dataset** (ADR-166, fase 2 da issue #117): na aba
  Explorar, o botão "Incorporar imagens" cria um dataset novo, numa pasta irmã,
  com as imagens de uma pasta nova. O original não é alterado.
  - **Prévia antes de aplicar:** quantas imagens entram por classe e divisão e
    quantas ficam de fora, com o motivo (não abre, cópia exata por SHA-256 de uma
    imagem do dataset ou de outra nova, sem `.txt`, `.txt` inválido, fora de uma
    pasta de classe). Classes novas só entram se forem marcadas e vão para o fim
    da lista, sem renumerar as que existem.
  - **Divisão:** as imagens que já existem ficam onde estão. As novas são
    distribuídas por classe na proporção do dataset ou na que você escolher,
    com seed registrada; um dataset sem test continua sem test.
  - **Escrita segura:** hardlink quando a pasta está no mesmo volume, cópia
    quando não está; tudo vai para uma pasta temporária e termina num único
    rename. Cancelar não deixa nada no destino.
  - **Registro:** o dataset novo leva `visionforge_dataset.json` com a origem,
    o fingerprint do dataset base, a pasta incorporada, a seed, a proporção e as
    contagens.
- **Dataset do Google Drive no Colab** (ADR-164): um treino no Colab usa a
  pasta do dataset do formulário quando ela está no Google Drive para desktop,
  sem upload.
  - **Caminho:** a pasta local vira `/content/drive/MyDrive/...` na VM. A
    pasta "Meu Drive"/"My Drive" é achada sozinha (numa letra de unidade, no
    perfil do usuário ou pelo `DefaultMountPoint`), ou informada no formulário.
  - **Permissão pela tela:** o Google pede permissão a cada runtime. A folha de
    treino mostra "Permitir acesso ao Drive", que abre a página numa aba nova,
    e o treino segue quando a janela volta ao foco. "Já permiti" é o reserva.
    Sem a permissão, a tela pede de novo, até 3 vezes.
  - **Cópia conferida:** a VM copia o dataset para o disco dela e confere a
    contagem de arquivos com a deste computador antes de treinar.
  - **Export opcional:** o run também pode ser gravado em
    `MyDrive/VisionForge/runs/`, além do download.
- **Explorador de datasets** (fase 1 da issue #117, ADR-165): uma aba
  "Explorar" no botão **Datasets**, só leitura, para classificação (pastas por
  classe) e detecção (YOLO).
  - **Distribuição:** imagens por classe e split; na detecção, caixas por
    classe e imagens sem caixas.
  - **Galeria:** paginada, com filtro por split e classe, e miniaturas
    reduzidas no servidor (com as caixas desenhadas na detecção).
  - **Varredura de integridade:** em segundo plano, com progresso e botão de
    cancelar. Acha imagens que não abrem, cópias exatas (SHA-256), a mesma
    imagem em splits diferentes e mede tamanhos e proporções. O limite padrão
    é de 20.000 imagens; acima dele a varredura lê uma amostra e o relatório
    diz isso.
  - **API:** `/api/explorer/summary`, `/images`, `/thumb` e `/scan`.
- Teste de paridade de `transforms.augment`: classificação, K-fold, regressão, segmentação, anomalia e detecção leem a mesma amostra sob seeds diferentes e devem dar tensores idênticos com `augment=false` e variar com `augment=true` (#163).
- Novo guia `docs/gui/tokens.md`: onde ficam as chaves de datasets e os tokens por perfil, texto puro e permissões no Windows, variáveis de ambiente, como remover e revogar, escopo mínimo por serviço e o aviso de servidor exposto (#187).
- Novos guias `docs/gui/codigo.md` (as funções reais de cada roteiro da aba Código, uma lista por tarefa) e `docs/gui/colab.md` (treino no Colab: rotas, login por perfil, Drive e o que não foi verificado com conta real), com teste que exige cada função de `TOURS` e cada rota `/api/colab` citadas (#195).
- `paper/check_submission.py` lista placeholders (`<...>`, `TODO`) e `\todo{}` pendentes no paper; com `--strict` falha apontando arquivo:linha. O workflow Draft PDF o roda só em branches `submission/**`; o desenvolvimento normal não é bloqueado (#228).
- A SPA sai dividida em chunks: Histórico (com detalhe e exportações), conteúdo de Datasets, aba **Código** e "Como funciona" carregam na primeira abertura, e React e js-yaml ficam em chunks próprios; o entry cai de 1 074 390 para 378 062 bytes e nenhum chunk passa de 500 kB (#203)
- `visionforge run` aceita um YAML com `strategy:` + `config:` e roda réplicas, comparação pareada, sweep e K-fold como a GUI, gravando o relatório com a tabela `.tex` e a entrada no Histórico; sem `strategy` nada muda (ADR-184) (#199).
- A aba **Classificação** ganha **Réplicas** na estratégia: a mesma config com N seeds pela rota de réplicas que já existia, média ± IC 95% com acurácia como métrica destaque e `block` mantido em `classification`. Transfer learning fica travado enquanto Réplicas está escolhida, e o botão do Colab fica desligado com o motivo (ADR-056) (#190).
- No **Histórico**, o detalhe de um run e o de um grupo ganham **Carregar no formulário** e **Repetir com 3 seeds**: a config do `run.json` vai para a aba da tarefa pelo mesmo import do botão de YAML, com os mesmos avisos, e Repetir abre **Réplicas** com três seeds que o run não usou. Tarefa própria removida deixa as duas ações desligadas com o motivo escrito ao lado (ADR-156) (#200).
- `THIRD_PARTY_NOTICES.md` lista as dependências copyleft (Ultralytics AGPL-3.0, pi-heif, text-unidecode, certifi, tqdm) e as fontes OFL da interface, e vai no wheel; README e `docs/INSTALL.md` ganham as seções de licenças de terceiros e de rede e privacidade, com cada conexão de saída e `VISIONFORGE_NO_UPDATE_CHECK` (#176).
- O Ultralytics (AGPL-3.0) sai da instalação padrão e vira o extra `detection` (`pip install "visionforge-studio[detection]"`): sem ele, treinar, testar ou exportar YOLO/RT-DETR e o submit com backend `ultralytics` param com a linha de instalação, o formulário de detecção mostra essa linha e o backend torchvision ganha o selo "sem AGPL"; o install-smoke instala as duas variantes (ADR-195) (#223).
- `scripts/check_licenses.py` e o job `licenses` do CI falham quando uma dependência de runtime declara licença copyleft fora de `scripts/license_allowlist.toml`, quando a licença de uma delas ganha outra família, ou quando a tabela de `THIRD_PARTY_NOTICES.md` não bate com a lista (`--write` a refaz) (#225).
- A aba **Código** da detecção com Ultralytics deixa de dizer só que o laço é da biblioteca: mostra a camada do VisionForge (parâmetros do `YOLO.train`, augmentation, o callback por época) com notas testadas e, em seguida, o `BaseTrainer._do_train` do Ultralytics instalado, com versão, aviso de licença AGPL-3.0 e notas tolerantes (`notes_resolved`/`notes_total`); sem o extra `detection`, só a camada do VisionForge (ADR-194) (#224).
- GPU da Apple (MPS), **experimental** enquanto não for validada num Mac de verdade: `device.kind: mps`, o padrão `cuda` cai para o MPS antes da CPU numa máquina sem CUDA (o rótulo do dispositivo no `run.json` diz que foi fallback, também na detecção), `run.json` ganha um aviso quando `deterministic` está ligado no MPS, `/api/device/info` informa `mps_available`, o seletor de dispositivo oferece **GPU da Apple (MPS)** e o `visionforge doctor` reconhece a GPU do Mac em vez de recomendar o torch de CPU (ADR-192) (#227).
- Todas as abas de tarefa ganham **Comparação replicada** na estratégia: o formulário é a baseline, um campo recebe de 1 a 3 outros valores e cada variante treina nas mesmas seeds (até 20), com teste pareado e correção de Holm. O card mostra o custo (variantes × seeds) e avisa quando, com menos de 6 seeds, o Wilcoxon não pode dar p abaixo de 0,05 (ADR-193) (#201).
- Arquivos de comunidade do repositório: `SECURITY.md` (denúncia privada pelo GitHub), `CODE_OF_CONDUCT.md` (Contributor Covenant 2.1), `.github/CODEOWNERS`, modelo de pull request com a checklist e `ISSUE_TEMPLATE/config.yml` apontando para Discussions; o CONTRIBUTING linka a política e o código de conduta (#183).
- CONTRIBUTING sem afirmações falsas e com a seção Branch
- `.github/dependabot.yml`: atualizações mensais e agrupadas de github-actions, npm (`/frontend`) e pip, no máximo 3 PRs por ecossistema, contra `development`, com prefixo `chore(deps)` e torch/torchvision ignorados (#175).
- `docs/dev/DECISIONS.md` abre com o processo de ADR (quando é obrigatória, campos e os status válidos), com `docs/dev/ADR-TEMPLATE.md` e um teste que confere o título e o prefixo do status de cada entrada; o CONTRIBUTING linka o template (#214).
- `frontend/README.md` descreve pré-requisitos, `visionforge gui --no-browser` + `npm run dev`, e2e e o rebuild do SPA; `package.json` declara `engines.node`, e o proxy do Vite lê `VF_API_URL` (#215).
- `scripts/sync_site_release.py --dry-run` consulta PyPI, GitHub Release e Zenodo e imprime a versão que falta no site, no `CITATION.cff` e no `docs/INSTALL.md`, sem escrever nada; o RELEASING.md ganha a checklist pós-release com um comando por item e o `cd.yml` o passo não bloqueante `site-version-check`, que só emite `::warning::` (#189).
- Os guias `docs/custom/TASKS.md` e `MODELS.md` ganham a seção **Stability**: os hooks de `TaskSpec`, `register_task`, `register_model` e o `ctx` do Nível 2 só mudam numa versão minor, com entrada no CHANGELOG. `tests/tasks/test_task_api_contract.py` trava as assinaturas (ADR-190) (#216).
- O hook `pytest` do pre-commit passa para o estágio `pre-push` (a suíte leva de 5 a 8 min por commit); o CONTRIBUTING documenta `pre-commit install --hook-type pre-commit --hook-type pre-push` e a tabela de hooks mostra o estágio de cada um (ADR-186) (#173).
- Modo offline garantido: `--offline` em `visionforge gui` e `visionforge run`, ou `VISIONFORGE_OFFLINE=1`, liga `HF_HUB_OFFLINE`, `YOLO_OFFLINE` e `VISIONFORGE_NO_UPDATE_CHECK` e recusa no processo toda conexão e consulta de nome para fora do loopback; um teste treina 1 época de classificação em CPU com a trava ligada (ADR-189) (#226)
- MLflow local e Weights & Biases recebem também regressão, segmentação, anomalia, detecção e tarefas próprias: ao fim do treino, o `run.json` vai com a config pública, o histórico de cada época e as métricas finais com os nomes do `run.json`; o **repetir** do Histórico vale para qualquer tarefa (ADR-197) (#286)
- As imagens do README saem de `scripts/capture_docs_images.py`: a GUI deste checkout num workspace isolado, `--offline` e sem GPU, com a versão do cabeçalho oculta (checado no DOM), capturando classificação, Réplicas, a aba **Código** e o canto do Colab; `docs/images/README.md` registra commit, versão, data e dimensões, e `--check` falha se faltar imagem (#221).
- Perfis podem enviar treinos ao Comet, num projeto privado da conta, no mesmo contrato do Weights & Biases: config pública e métricas por época (classificação ao vivo, as outras tarefas ao fim do treino), sem dataset, caminhos, código, git, console, pacotes ou dados da máquina; o auto-log, o Sentry e os relatórios do SDK ficam desligados. A chave de API fica salva por perfil e o Histórico repete um envio que falhou. Extra `visionforge-studio[comet]` (ADR-200) (#287)

### Security

- O torch sai das faixas com alerta: o lock resolve um torch por extra de hardware (antes era um só, 2.7.1+cu118, para todas), com piso 2.13 em `cpu`, `cu126` e na nova `cu130`, e 2.10 em `cu128`. As extras `cu118`, `cu121` e `cu124` ficam como legado, porque seus índices pararam antes das correções. O `doctor` recomenda `cu130` a drivers com CUDA 13 (ADR-198, #302).
- Dependências sem as faixas vulneráveis apontadas pelo Dependabot: anyio, datasets, filelock, fsspec, idna, mako, multidict, pydantic-settings, pygments, pytest, setuptools, virtualenv e werkzeug no `uv.lock`; brace-expansion no `package-lock.json` (#300). O torch fica para uma issue própria, porque trocar a versão exige validar a build CUDA na GPU.

### Changed

- `POST /api/sample-dataset` responde 200 com `existed: true` quando `datasets/exemplo-<tarefa>/` já existe e 201 quando cria a pasta. Antes respondia 409, que o navegador registrava como erro no console a cada clique em **usar dataset de exemplo** numa pasta já criada (ADR-206).
- O último batch de cada época é sempre emitido no stream de eventos do treino, também em épocas mais curtas que o intervalo de progresso. Com isso a aba **Código ao vivo** marca a validação sozinha depois dele; antes mostrava treino e validação juntos, ou seguia em "treino" durante a validação (ADR-205).
- Preprint do estudo de variância por seed: o trabalho relacionado ganha a literatura 2023-2026 (11 referências, cada uma conferida na fonte, com a URL e a data no `refs.bib` e em `LITERATURE_2023_2026.md`). Seguem pendentes a data e o DOI do depósito no Zenodo (#230).
- Protocolo de usabilidade, antes do primeiro participante: o facilitador cronometra em segundos; "concluiu com ajuda" passa a ser 1 ou mais intervenções contadas, com a mesma definição no PROTOCOL, no RUNBOOK e no formulário; efeito de prática do quiz e facilitador-autor entram como limitações; as decisões que dependem do orientador ficam listadas (#229).

### Fixed

- Em telas estreitas o cabeçalho quebra linha em vez de cortar idioma, tema, guia e perfil, que ficavam fora da tela. Abaixo de 1100 px o relógio some e o chip do perfil mostra só o nome, o que mantém o cabeçalho em uma linha até 1024 px. Na etapa Dados, o campo de pasta, **Escolher pasta** e as três subpastas cabem em 375 px, e no celular a dica de um campo ocupa a própria linha em vez de terminar em reticências.
- No tema escuro, as miniaturas dos gráficos gravados (PNG de fundo branco) ficam atenuadas e voltam ao normal sob o mouse ou o foco. O arquivo e as cores não mudam.
- A barra de progresso do treino não chega mais a 100% antes da validação da última época: o último batch fica meio batch antes do fim da época.
- As explicações de K-fold, grid search e random search, na etapa Estratégia da classificação, passam de 10 px para 12 px.
- A interface não mostra mais um perfil "padrão": o primeiro perfil aparece só pelo nome. A primeira entrada pede nome e pronome e nada mais; com um perfil só, entra direto; com mais de um, a escolha aparece em toda carga da página, com o último usado marcado (antes, uma vez por aba) (ADR-202).
- Os valores extras de um campo no grid search têm a altura e a largura do campo original, e **+ valor** ocupa a linha inteira.
- No Histórico em português, o estado da execução aparece como "concluído", "em andamento" ou "falhou", e as métricas como "Melhor época" e "Épocas treinadas".
- Com **Transfer learning** ligado na etapa Modelo, os campos de modo, camada a descongelar e LR do backbone não apareciam: o schema do campo é opcional (`anyOf` com `null`) e o painel só seguia `$ref` direto. Fine-tuning só podia ser escolhido por YAML.
- Os resultados de um treino ficam na aba da tarefa que o rodou: abrir outra aba mostra o formulário dela, e voltar mostra os resultados de novo. No detalhe de uma execução, os quatro painéis de publicação (Hub, Zenodo, GitHub, DVC) têm aparência de botão; a porcentagem do treino não sai mais do cartão quando o nome é longo; e o botão "···" da barra de tarefas, que não fazia nada, foi removido.
- Com `deterministic=True`, duas execuções na GPU com a mesma seed dão os mesmos números também na segmentação: além do cuDNN, o PyTorch passa a usar seus kernels determinísticos (`use_deterministic_algorithms(True, warn_only=True)`). Antes, o backward da interpolação bilinear variava na 4ª casa decimal do mIoU. Duas operações sem versão determinística (`nll_loss2d` e o `roi_align` da detecção) seguem com aviso (ADR-199, #305).
- A tabela de testes pareados de uma comparação mostra o IC 95% da diferença a−b, que o backend já calculava (ADR-187), com o método (t de Student ou Hodges-Lehmann), o ponto central e a cobertura real na dica. Um extremo que os dados não limitam aparece como "aberto".
- `docs/custom/TASKS.md` descrevia um `ctx.write_run_json` que não existe; o `CONTRIBUTING.md` mandava pôr as rotas de uma tarefa nova em `routes.py`, que hoje só junta os routers por domínio.
- `POST /api/credentials` deixa de devolver a chave no corpo do 422 quando o pedido vem malformado; a resposta é uma mensagem fixa em português e inglês (#155).
- A GUI recusa pedidos cujo `Host` não é um nome deste servidor (400, contra DNS rebinding) e pedidos que mudam estado vindos de página de outro site (`Origin` estrangeiro, 403), em todas as rotas. `visionforge gui --allowed-host NOME` acrescenta um nome; com `--host 0.0.0.0` o nome e os IPs da máquina continuam aceitos (ADR-178).
- A GUI manda Content-Security-Policy, X-Frame-Options, X-Content-Type-Options e Referrer-Policy em toda resposta e não faz mais preconnect ao Google Fonts. `/docs` e `/redoc` ficam desligados, a menos que `VISIONFORGE_DOCS=1`; `/openapi.json` continua (ADR-179).
- A telemetria de terceiros fica desligada: ultralytics (só dentro do processo, sem gravar nas configurações globais dele), Hugging Face, MLflow e DVC. Um valor que a pessoa já definiu é mantido (ADR-180).
- Exportar ONNX de detecção não deixa mais o ultralytics instalar pacotes no ambiente da pessoa: o export roda com `simplify=False` (#159).
- O `npm audit --omit=dev` do frontend passa de 25 vulnerabilidades (1 crítica) para 0: as ferramentas de build vão para `devDependencies` e três fontes sem uso saem (#161).
- Segmentação respeita `transforms.augment: false`: o treino ficava com flip, rotação e jitter mesmo desligado, e o `run.json` dizia o contrário (ADR-177).
- O K-fold de classificação usa as mesmas transformações de um treino simples: respeita `augment` e roda o pré-processamento configurado, que antes era ignorado nos folds. As estatísticas de cada fold são medidas na imagem redimensionada que o modelo vê, e datasets com imagens de tamanhos diferentes deixam de quebrar o K-fold (ADR-177).
- Fine-tuning põe em taxa cheia só a última camada linear: em VGG e AlexNet o classificador inteiro de 119M e 54M parâmetros recebia a taxa da cabeça, e no ViT o token de classe ficava fora do otimizador (ADR-177).
- A comparação pareada com Wilcoxon calcula o menor p possível sem os pares empatados, que o teste descarta: seis seeds com três empates agora aparecem como sem poder para α = 0,05 (ADR-177).
- O download de dataset do Hugging Face fixa a revisão: resolve o SHA do commit, passa `revision` ao `load_dataset`, devolve `revision` na resposta e grava `.visionforge-source.json` na pasta; se o SHA não for resolvido, o erro é traduzido e nada é baixado (#165).
- `POST /api/dataset/download` deixa de devolver `api_key` e `token` no corpo do 422 quando o pedido vem malformado; a resposta é uma mensagem fixa em português e inglês (#234).
- Uma métrica de validação NaN ou infinita (loss que diverge) para o treino na própria época, com um erro que cita `non-finite`, a métrica e a época, e deixa um `run.json` com `status: failed` e o aviso `non_finite_metric`; antes o treino seguia até o fim sem checkpoint e falhava com `FileNotFoundError`, e a segmentação salvava pesos NaN como melhores (ADR-182).
- A `val_loss` da detecção com torchvision deixa de atualizar `running_mean` e `running_var` do BatchNorm (SSDLite e detectores `pretrained=False`): só essas camadas ficam em `eval()` durante a passada (#233).
- O gate de cobertura passa de 70% para 93% (medido: 95%) e fica num só lugar, o job `tests` do `ci.yml`; uma rodada parcial do pytest local não é reprovada por ele (#182).
- O benchmark de workflow alterna a ordem nativo/VisionForge por seed (par começa pelo nativo, ímpar pelo VisionForge) em classificação, segmentação e detecção, e registra a ordem de cada par em `execution_order`: o cache quente do segundo caminho deixa de favorecer sempre o mesmo lado (#167).
- `uv.lock` atualizado: pillow 13.0.0, onnx 1.23.2, starlette 1.10.0, aiohttp 3.14.5, filelock 3.32.7 e urllib3 2.8.0, que corrigem avisos de segurança conhecidos, mais as dependências que o lock ainda não tinha (ele estava na 0.12.0). `pyproject.toml` ganha os pisos `onnx>=1.21` e `pillow>=12.2`. torch e torchvision não mudam (#160).
- `execution_order` do benchmark pareado tem uma só definição, em `phase_contract.py`; classificação, segmentação e detecção a importam (#249).
- `visionforge --help` sai em UTF-8 também no console cp1252 (a reconfiguração vinha depois do `parse_args`) e o `doctor` cita `CUDA_VISIBLE_DEVICES` quando ele está vazio ou em `-1` e esconde a GPU (#209).
- A mesma parada por métrica NaN ou infinita vale agora para a detecção com torchvision, o autoencoder de anomalia e as tarefas customizadas: o treino termina na época do problema, o `run.json` sai com `status: failed`, `error` e o aviso `non_finite_metric` (#248).
- Os testes que rodam git partem de uma fixture `clean_git_env` que tira as variáveis locais do git (`GIT_DIR`, `GIT_WORK_TREE`…) herdadas de um hook, e um teste garante que um `GIT_DIR` herdado não leva `git init` ao repositório real (#211).
- A GUI ganha o link "Pular para o conteúdo" (primeiro foco da página), alvos de toque de 44 px no cabeçalho e nas abas em telas pequenas, e as metas `description`, `theme-color` e `color-scheme` no `index.html` (#207)
- Os testes que esperam trabalho em segundo plano usam `wait_until` (`tests/helpers.py`) em vez de `time.sleep` em laço: no timeout falham com `AssertionError` em vez de ler um estado velho (#210)
- Importar o servidor da GUI deixa de carregar torch, torchvision, ultralytics e matplotlib: `import visionforge.gui.server` cai de ~5,1 s para ~1,9 s (4336 → 1351 módulos). `visionforge.core` e `visionforge.blocks` resolvem os nomes públicos sob demanda e cada endpoint importa o bloco ou runner que roda; o servidor continua desligando a telemetria das SDKs ao ser importado (#202).
- Os smells de teste do Sonar (S5778, S9073, S1515, S6353) saem: uma única chamada dentro de `pytest.raises`, um `assert` por condição, o `key` de `max` do reparticionamento sem lambda em laço e a regex do `repo_id` do Hub em `\w` com `re.ASCII`; sem mudança de comportamento (#206).
- O mapa de módulos e a política de extras do `docs/dev/ARCHITECTURE.md` voltam a bater com o código (27 módulos sem menção, `routes.py` com grupos que migraram, extras `mlflow`/`wandb`/`dvc`/`hub` que instalam algo), e `tests/docs/test_architecture_map.py` falha quando um módulo novo fica fora do mapa (#186)
- O primeiro treino de cada processo deixa de travar a GUI por ~3 s: torch, torchvision e o plotter são importados numa thread antes do bloco ou runner (fila e endpoints de comparação, sweep e réplicas), e a checagem do contexto CUDA não importa mais o torch; a maior pausa do event loop no primeiro treino cai de ~2–3 s para <0,1 s. `visionforge gui` deixa de carregar o ultralytics (inicialização 3,0 s → 1,7 s, 2140 → 1354 módulos): só as variáveis de telemetria são definidas na largada, e cada import do ultralytics desliga os eventos antes (ADR-180) (#258).
- O OpenAPI da GUI agrupa as 157 operações em tags por domínio (`openapi_tags` no app) e cada rota declara em `responses=`, com chave literal, todo status de `HTTPException` que ela ou seus helpers levantam: 2 status que faltavam (503 do treino no Colab, 400 de `/api/explorer/images`) entram no contrato; é o que o Sonar python:S8415 lê (#205).
- Os guias `QUICKSTART`, `custom/MODELS`, `custom/TASKS`, `DATASETS` e `INSTALL` voltam a dizer o que o produto faz: `resnet18` e 20 épocas por padrão, as seis etapas da configuração, `custom_model` só pelo YAML, `replicated-comparison` e ocultar/apagar tarefas próprias, os 160/40/200 imagens de `limit=20` no MNIST e a verificação de instalação sem versão fixa; `tests/test_docs_pinned_facts.py` prende esses fatos ao código (#197).
- As rotas de avaliação de uma execução (testar em outro dataset, Grad-CAM, predição em lote e exportar ONNX) saem de `routes.py` para `evaluation_routes.py`, sem mudar o contrato HTTP; `routes.py` cai de 4410 para 3620 linhas e `tests/test_module_size.py` impede que volte a crescer (#204).
- `visionforge run` com `strategy:` recusa, com código 2 e a mensagem da GUI, uma variante da comparação pareada ou um espaço de varredura que altere `output.*`; antes o treino começava e escrevia fora da pasta do perfil (#264).
- A fila de execução e o estado de cada job iniciado (log de eventos, token de parada, resultado) saem de `routes.py` para `execution.py`, seu único dono, junto com `_execute_experiment` (complexidade cognitiva abaixo de 15); as rotas de status, eventos, resultado e fila vão para `execution_routes.py`, sem mudar o contrato HTTP; `routes.py` cai de 3612 para 3202 linhas (ADR-185) (#204).
- Um erro 500 inesperado das ações de uma execução e do download de dataset passa a vir numa frase no idioma da página, com `Tipo: mensagem` da exceção no fim, e o 422 de validação traduz para o português as mensagens dos 14 tipos mais comuns do Pydantic (`greater_than_equal`, `missing`, `literal_error`...) quando `X-VF-Lang` é `pt`; em inglês fica o texto original (ADR-191) (#208).
- O estudo de variância de seeds publica os 270 `run.json` em `research/seed_variance/runs/` (sem caminhos da máquina, 1,7 MB), e `summarize.py` lê dali: num clone limpo o `summary.json` sai idêntico, com o ruído de avaliação que antes vinha vazio (#166).
- As quatro séries do benchmark de fluxo citadas no artigo (linha de comando, navegador, diagnóstico e navegador após a correção) saem do repositório privado para `research/workflow_benchmark/results/`, sem caminhos da máquina, e `make_paper_numbers.py` recalcula dos registros por execução cada número da seção, conferido por teste (#181).
- O artigo relata a H3 rejeitada, define a reversão e cita o único contraste Holm-significativo (160 px contra sem aumento, USK-Coffee/ResNet-18, p = 0,0072) como exploratório; `summarize.py` grava esses contrastes em `summary.json`, `numbers.tex` ganha as macros e a legenda da tabela declara o IC percentil (#179).
- O Software design do artigo restringe o K-fold a classificação, regressão e segmentação, troca "nada sai da máquina" por "local por padrão" com os envios opcionais listados, cita a AGPL-3.0 do Ultralytics e atualiza as contagens de testes (7.937 Python e 1.427 frontend em 2026-11-11) (#178).
- `paper.bib` ganha Holm (pela URL do JSTOR, já que o DOI 10.2307 não resolve; idem em `refs.bib`), USK-Coffee, Beans, ResNet, ConvNeXt, Swin, Ultralytics Platform, FiftyOne e deep-significance, cada entrada conferida na fonte em 2026-11-11; o State of the field cita os três vizinhos e `research/test_paper_bib.py` exige entrada para toda citação dos dois artigos (#180).
- `.mailmap` une as duas identidades de commit em `Marcus Vinícius Reis <marcusvinicius0083@gmail.com>` (`git shortlog -sne` passa a listar uma) e um teste confere o mapa e que `paper.md` e `CITATION.cff` declaram só a UFSCar (#231).
- `_write` (incorporar ao dataset), `scan_integrity` (Explorar) e `_prepare` (exportação ao Hub) ficam com complexidade cognitiva abaixo de 15: os laços de link e de cópia, a contagem de tamanhos e a cópia verificada do checkpoint viram helpers no mesmo arquivo, sem mudar saída, mensagens nem ordem de escrita (#86).
- Seis funções da API da GUI voltam a ter complexidade cognitiva até 15 (Sonar python:S3776): `_drivemount` e `_exec` do Colab (vigias e desfecho em funções próprias), `build_colab_router`, `build_hub_router`, `update_profile` e a tabela de métricas do model card, sem mudar mensagens, ordem dos efeitos nem o contrato OpenAPI; testes novos cobrem os ramos reorganizados (#86).
- A direção (maior ou menor é melhor) e o domínio de uma métrica sem direção declarada saem de um vocabulário único em `core/metric_vocabulary.py`, espelhado pela GUI e comparado por teste: `mape`, `smape`, `msle`, `rmsle`, `nll`, `bce`, `huber`, `perplexity`, `wer`, `cer`, `hd95`, `fid`, `eer`, `fpr`, `ece` e `brier` deixam de ser ranqueadas ao contrário em varredura, comparação e `model_comparison`, e o IC de `mape` volta a ser cortado em zero; tokens curtos casam só por palavra, então `power` e `confidence` continuam "maior é melhor" (#168).
- O intervalo da diferença pareada passa a ser o dual do teste ao lado: IC t de Student da média para o teste t pareado e IC de Hodges-Lehmann pelas médias de Walsh com valor crítico exato para o Wilcoxon, em vez do bootstrap percentil que, com 10 seeds, excluía zero ao lado de p>0,05; o relatório grava `ci_method`, `ci_estimate` e `ci_confidence`, abaixo de 6 pares o IC de Hodges-Lehmann fica `null`, e a legenda LaTeX nomeia o método (ADR-187) (#162).
- A AUROC da anomalia com uma só classe no teste deixa de valer 0,5: `compute_auroc` devolve `None`, `val_auroc`/`best_auroc`/`test_auroc` vão como `null` ao `run.json`, `image_f1` também fica `null` sem imagem anômala, o run ganha o aviso `single_class_test_split`, e réplicas e comparação pareada deixam o valor fora da média e do IC (#170).
- A legenda LaTeX do K-fold (EN e PT), o README e `docs/dev/VALIDATION.md` declaram que a época de cada fold é escolhida no próprio fold de validação que a avalia, um viés otimista sem divisão aninhada (#212).
- O `README.md` e o `docs/INSTALL.md` deixam de prometer "no cloud" / "sem nuvem" e declaram a fronteira real de rede: a plataforma é local-first, roda na máquina da pessoa e nada sai dela sem ela pedir (downloads de dataset, treino no Colab e exportadores são opt-in, com prévia local), com `tests/test_public_claims.py` (#171).
- O `README.md` passa a usar URLs absolutas do GitHub em todos os links (para não quebrar na página do PyPI), mostra o fluxo de `visionforge run` a partir de um YAML exportado ou ajustado, atualiza os limites de fila paralela com o Colab e de download pelo Roboflow, e inclui `configs/baseline.yaml` em `tests/test_example_configs.py`, com `tests/test_readme_pypi.py` (#184).
- O `README.md` (em inglês e português espelhados, com `## Como citar` e o parágrafo para contribuidores em PT) e o `docs/INSTALL.md` passam a descrever o treino no Colab, o exportador para o Hugging Face Hub, as abas Resultados e Código, o explorador e as operações de datasets, os subcomandos `new-task`, `audit-data`, `bundle` e `verify-bundle`, e a execução via Docker, marcando o que está só em `development` como próxima release, com `tests/test_readme_parity.py` (#196).
- Novo `docs/ROADMAP.md` (sem prazos, com o que está em `development`, próximos passos e critérios para a 1.0) linkado no `README.md`, e cabeçalho de `docs/archive/ROADMAP.md` atualizado para apontar para `ROADMAP.md` e `CHANGELOG.md` em vez de `TASKS.md` e `RELEASE_NOTES.md` (#218).
- O bundle público (rascunho do Zenodo) deixa de levar o nome da conta: os checkpoints `weights/*.pt` ficam fora, porque o ultralytics grava neles os `train_args` com caminhos absolutos, e `config.json`/`config.yaml` saem com cada caminho local reduzido ao nome final; o manifesto anota o que ficou fora ou foi reescrito (ADR-188) (#164)
- O `ultralytics-platform` (AGPL-3.0-only), que as versões novas do ultralytics passaram a instalar, entra na allowlist de licenças e no THIRD_PARTY_NOTICES.md; os testes do tour de código contam as notas toleradas do ultralytics contra as declaradas, sem número fixo que mudava com a versão instalada (ADR-194) (#294).
- O início de uma execução sai de `routes.py`: `_submit_job` e a carga da pilha de treino vão para `submission.py`; `POST /api/experiment/run`, o esquema e o `run` de cada tarefa standalone, as checagens do dataset no envio e os executores para `training_routes.py`; a execução no Colab e os objetos do Colab para `colab_run_routes.py`; a lista de tarefas e `/api/custom/{key}` para `custom_task_routes.py`, sem mudar o contrato HTTP nem a ordem das rotas; `routes.py` cai de 3202 para 2066 linhas (ADR-196) (#204).
- As estratégias saem de `routes.py`: compare, sweep, K-fold, réplicas e comparação pareada (também das tarefas customizadas) vão para `strategy_routes.py`, e a validação, a fila e a execução de cada uma para `strategies.py`, sem estado e com o laço de job em comum; `/api/update` vai para `update_routes.py`; a prévia do pré-processamento e o dataset de exemplo para `dataset_tools_routes.py`; sem mudar o contrato HTTP nem a ordem das rotas; `routes.py` cai de 2066 para 609 linhas (#204).

## [0.21.0] — 2026-11-05

### Added

- **Filas paralelas** (fase 4 do ADR-163): um job local e um do
  Colab rodam ao mesmo tempo.
  - **Filas:** a fila local continua com um job por vez, em GPU ou CPU, e cada
    conta Google ganha a sua fila. Dois perfis na mesma conta dividem a mesma.
  - **Estado por job:** o stream, o status, o resultado e o cancelamento são
    de cada job, por `run_id`. Parar um job não toca no outro.
  - **API:** `/api/experiment/events` e `/api/experiment/status` aceitam
    `run_id`, e `GET /api/queue` ganha `lanes`, com a fila de cada job.
  - **Tela:** a folha da fila mostra a fila desta máquina e a do Colab da
    conta conectada, e cada job diz a sua origem. Parar ou acompanhar agem só
    no job escolhido; o badge da barra conta as duas filas.
- **O run treinado no Colab volta para esta máquina** (fase 3 do ADR-163).
  - **Download:** no fim do job, antes de liberar a VM, o run é empacotado
    como bundle de experimento e baixado com `colab download`.
  - **Import:** o run entra em `models/` do perfil como qualquer run local,
    com o `device_used` e o ambiente da VM (GPU, torch, Python) preservados.
    O History mostra a marca "Colab".
  - **Falhas:** se o download ou o import falhar, o job termina com o motivo,
    a VM é liberada e nada fica pela metade entre os runs. O run é montado
    numa pasta temporária e movido com um único rename.
  - **Segurança:** o import recusa membros fora da pasta do run (zip-slip),
    confere os checksums do manifest e limita o tamanho a 2 GB.
  - **Reuso:** a mesma função (`import_experiment_bundle`) importa um bundle
    exportado em outra máquina e baixado à mão.
  - **O que não vem:** os gráficos não fazem parte do formato do bundle. Um
    run importado traz o run.json e o checkpoint.
- **Treino de classificação no Google Colab** (fase 2 do ADR-163): com o
  perfil conectado, o painel "colab" ganha "treinar no Colab".
  - **Dataset:** a VM pega o dataset de onde ele já está: uma URL de zip, um
    `torchvision:<nome>` ou um `hf:<dono/nome>` público. Nada sobe desta
    máquina.
  - **Fila e eventos:** o job entra na mesma fila dos treinos locais. Os
    eventos de cada época chegam ao vivo na aba Resultados.
  - **Stop:** "parar" libera a VM na hora, e a VM é liberada também quando o
    job termina ou falha.
  - **Runtimes que sobraram:** o painel lista os runtimes ativos da conta e
    para os que o VisionForge abriu.
  - **Resultado:** veja a fase 3, acima.
- **Conexão com o Google Colab** (fase 1 do ADR-163): o canto "colab" do
  cabeçalho instala a `google-colab-cli` 0.7.5 num ambiente próprio em
  `~/.visionforge/colab-cli`. Ele também faz o login de copiar e colar com a
  conta Google, um por perfil, e mostra a conta e o saldo de compute units, com
  as horas restantes enquanto um runtime estiver ativo. "Trocar de conta"
  apaga o login daquele perfil. O token fica no servidor; nada é alocado no
  Colab. O treino remoto chega na fase 2.
- **Grad-CAM ao vivo na aba Resultados** (classificação): com
  `training.live_gradcam_every` acima de 0, a cada N épocas, na última e em cada
  nova melhor, a aba mostra onde o modelo olha em 6 imagens fixas da validação.
  Desligado por padrão; ligado, não muda o treino: com a mesma seed o histórico e
  os pesos saem iguais (ADR-162).
- **Learning rate e matriz de confusão na aba Resultados**: o evento de cada
  época passa a trazer a taxa com que ela treinou, em todas as tarefas, e, na
  classificação, a confusão da validação (a matriz até 30 classes; acima disso,
  as 10 confusões mais frequentes). Nada disso entra no `run.json` (ADR-161).
- **Aba Resultados na tela de treino**: curvas de loss e da métrica da tarefa
  época a época, enquanto o treino roda, e um card com a melhor época pela mesma
  regra que escolhe o checkpoint salvo. Em grid, comparação, validação cruzada e
  réplicas, uma tabela lista os treinos já concluídos (ADR-160).

### Fixed

- **Testar o modelo em outra pasta**: a pasta escolhida é avaliada sozinha. Antes,
  o teste procurava `train/` e `val/` ao lado dela e falhava com WinError 3 em
  qualquer pasta fora desse layout. Escolher a pasta de uma classe só agora diz
  qual pasta escolher (ADR-080).
- **Progresso do treino parado**: numa época que passa de 2 s, o stream manda um
  evento `batch` e a barra avança dentro da época, em todas as tarefas. Antes ela
  só andava no fim de cada época e parecia travada em épocas longas.
- **Botão Treinar em tela estreita**: até 640 px a barra inferior quebra linha e
  o Treinar ocupa a linha de baixo inteira. O espaço sob a etapa acompanha a altura
  real da barra, então o fim do formulário não fica escondido atrás dela.
- **Importar YAML na detecção**: os passos de pré-processamento (`data.preprocessing`)
  do arquivo importado chegam ao treino. Antes eram descartados sem aviso e o
  treino saía com `steps: []`.

## [0.20.2] — 2026-11-03

### Changed

- **Ícone da GUI**: a aba do navegador mostra o símbolo do site do VisionForge,
  sem o fundo, no lugar do ícone padrão do Vite.
- **Capturas do README**: as duas imagens mostram a interface da v0.20.1, com o
  assistente de etapas.

## [0.20.1] — 2026-11-02

### Fixed

- **Fila na mesma aba**: com um treino rodando ou esperando, o botão principal vira
  **Colocar na fila** e o envio não mexe no treino acompanhado. Antes, a fila só
  recebia treinos de outra aba, apesar do que o painel prometia (ADR-159).
- **Ver treino na fila**: o treino em execução abre logs e progresso pelo painel da
  fila, também depois de recarregar a página. O botão **abrir treino** saiu da barra.
- **Stream de eventos**: `GET /api/experiment/events` entrega o treino desde o início
  a cada leitor, com `after` e `run_id`. Duas abas não roubam mais épocas uma da outra.

## [0.20.0] — 2026-11-02

### Added

- **Learning rate por modelo na classificação**: `model_comparison.lr_policy: suggested`
  usa o LR sugerido de cada arquitetura, e `grid_search.lr_mode: suggested_multiplier`
  lê o eixo de LR como multiplicador dele. O LR efetivo de cada trial aparece no
  `run.json`, nos relatórios e na Revisão, que também avisa das combinações sinalizadas
  citando só a medição registrada. O padrão não muda, e `schema_version` passa a 2:
  configs antigas carregam iguais. (ADR-158)

### Fixed

- **Barra inferior em tela estreita**: em até 640 px, Histórico e Datasets viram
  ícones, com o nome mantido para leitores de tela, e Treinar deixa de ser cortado.
  O respiro lateral e inferior da página também diminui nessa largura.

## [0.19.0] — 2026-11-01

### Added

- **Pares de paridade com recursos reais**: o benchmark escolhe CPU ou CUDA, aceita
  weight decay e scheduler cosseno na classificação, prepara o Pet para a segmentação
  e ganha o par de detecção com VOC2007.

### Changed

- **Configuração em seis etapas**: todas as tarefas passam a ser configuradas em
  Dados, Estratégia, Modelo, Treinamento, Imagem e aumento, e Revisão. O botão Treinar
  destrava na Revisão, e o nome do experimento vem sugerido a partir da configuração
  ([ADR-156](docs/dev/DECISIONS.md)).

### Fixed

- **Treino com a página aberta**: animações em loop terminam enquanto um job roda,
  porque mantê-las na tela deixava o treino mais lento
  ([ADR-157](docs/dev/DECISIONS.md), [#107](https://github.com/marcus-vreis/VisionForge/pull/107)).
- **Importar YAML**: segmentação, regressão, anomalia e detecção preservam os campos
  sem controle no formulário em vez de descartá-los
  ([#106](https://github.com/marcus-vreis/VisionForge/pull/106),
  [#109](https://github.com/marcus-vreis/VisionForge/pull/109)).
- **SGD das tarefas custom**: o momentum zero fica explícito
  ([#105](https://github.com/marcus-vreis/VisionForge/pull/105)).
- **Preview de filtros**: encontra imagens no layout `images/<split>`
  ([#104](https://github.com/marcus-vreis/VisionForge/pull/104)).
- **Tarefa custom**: o nome sugerido sem dataset usa a chave da tarefa, e Treinar
  destrava na Revisão.

## [0.18.2] — 2026-10-27

### Changed

- **Contextos tipados nos laços de treino e CV**: `run_epochs`, `fit_training`,
  `save_epoch_checkpoint`, `_run_fold` e `run_folds` passam a receber contextos
  tipados em vez de 14 a 19 parâmetros soltos, preservando receitas, checkpoints e
  retomada ([ADR-151](docs/dev/DECISIONS.md), [#94](https://github.com/marcus-vreis/VisionForge/pull/94), #87).
- **API mais modular**: a renderização do model card vira seções puras em
  `gui/api/model_card.py`, com goldens pt/en ([ADR-152](docs/dev/DECISIONS.md),
  [#95](https://github.com/marcus-vreis/VisionForge/pull/95)); as varreduras de
  datasets perdem complexidade sem mudar o contrato OpenAPI
  ([ADR-153](docs/dev/DECISIONS.md), [#96](https://github.com/marcus-vreis/VisionForge/pull/96));
  projeções do histórico de execuções ficam em módulo próprio
  ([#93](https://github.com/marcus-vreis/VisionForge/pull/93)). Continuação da #86.

## [0.18.1] — 2026-10-24

### Changed

- **API separada por domínio**: rotas de datasets e histórico de execuções ficam
  em módulos próprios, preservando o contrato OpenAPI e o estado compartilhado
  ([ADR-132](docs/dev/DECISIONS.md), #80, #82).
- **Laços de treino e validação cruzada compartilhados**: regressão e segmentação
  reutilizam módulos internos de treino e CV, preservando as receitas e os
  contratos de checkpoint ([#78](https://github.com/marcus-vreis/VisionForge/pull/78)).

### Fixed

- **Benchmark sem outputs inválidos**: os pares de classificação e segmentação
  validam as entradas antes de criar diretórios; uma falha de serialização JSON
  não deixa um relatório vazio que bloqueie a tentativa corrigida
  ([ADR-148](docs/dev/DECISIONS.md), #85).
- **Conflito do dataset de exemplo no OpenAPI**: o HTTP 409 já retornado quando
  a pasta existe passa a constar no contrato da API
  ([ADR-117](docs/dev/DECISIONS.md), #88).
- **Testes de despacho da GUI**: o cliente de teste mantém o event loop ativo
  enquanto a fila executa o trabalho; corrigidas estruturas de testes apontadas
  pelo Sonar, sem mudar o comportamento do serviço
  ([ADR-132](docs/dev/DECISIONS.md), #79, #81).

## [0.18.0] — 2026-10-24

### Added

- **Preparação auditável do CIFAR-10**: subconjunto CPU com checksum oficial, índices
  de origem e hashes por imagem; plano de expansão para datasets públicos. O piloto
  verifica paridade numérica e não mede superioridade ([ADR-143](docs/dev/DECISIONS.md)).
- **Fases comparáveis no benchmark de workflow**: os caminhos nativo e VisionForge
  cronometram setup, treino, avaliação e evidências com as mesmas fronteiras e
  registram o trabalho de cada fase, cache, versões, threads, prioridade e carga
  concorrente declarada. Uma falha grava o relatório parcial com a fase, sem
  sobrescrever resultados; relatórios antigos ficam marcados como escopo legado.
  O CLI roda em CPU, com um thread e prioridade baixa ([ADR-148](docs/dev/DECISIONS.md)).
- **Paridade de segmentação no benchmark de workflow**: baseline PyTorch independente
  e harness pareado com o `SegmentationTrainer`, com receita restrita em CPU, pixels
  ignorados fora da loss e das métricas, máscara inteiramente ignorada recusada no
  preflight e conversão fixa do trimap do Oxford-IIIT Pet (sem download). Perdas,
  pesos e predições precisam ser idênticos; métricas aceitam 1e-12. Verificado só
  com fixtures sintéticas ([ADR-149](docs/dev/DECISIONS.md)).
- **Cor das tarefas que você criou.** Com uma tarefa sua aberta, uma bolinha no topo, ao lado de
  PT/EN, escolhe a cor da tela dela entre dez opções ou qualquer outra; "voltar à cor original"
  devolve a do registro. A tela da tarefa já passa a usar a cor que ela registrou, em vez do
  vermelho ([ADR-137](docs/dev/DECISIONS.md)).
- **Evidências pela GUI**: auditoria de imagens e grupos nos splits de classificação,
  CSV de grupos no K-fold e download do bundle no histórico. A exportação recusa runs
  ativos ou na fila e bloqueia a retomada enquanto lê os artefatos
  ([ADR-140](docs/dev/DECISIONS.md)).
- **Validação do pacote instalado**: a CI instala o wheel fora do checkout e executa
  treino CPU, auditoria e verificação do bundle ([ADR-139](docs/dev/DECISIONS.md)).
- **Baseline CPU de classificação**: harness pareado com PyTorch nativo, mesmos pesos
  iniciais e receita restrita, para conferir equivalência numérica. Não é um resultado
  científico nem uma comparação de produtividade ([ADR-141](docs/dev/DECISIONS.md)).
- **Auditoria de splits pela CLI** (`visionforge audit-data`): encontra imagens idênticas
  em splits diferentes, arquivos inválidos e grupos compartilhados. O K-fold de classificação
  aceita um CSV `path,group` para manter amostras relacionadas no mesmo fold
  ([ADR-136](docs/dev/DECISIONS.md)).
- **Registros portáteis do experimento** (`visionforge bundle` e `verify-bundle`): exportam
  metadados e artefatos contidos no run com manifesto SHA-256, sem copiar o dataset e sem
  sobrescrever um arquivo existente. O ambiente registra mais versões de bibliotecas e a
  revisão do código quando disponível ([ADR-135](docs/dev/DECISIONS.md)).
- **Testes de ponta a ponta da interface** (`npm run e2e` em `frontend/`): abrem a GUI de verdade
  numa pasta descartável, treinam o dataset de exemplo na CPU até o histórico, param um treino e
  simulam a queda da conexão; rodam num job novo da CI ([ADR-133](docs/dev/DECISIONS.md), #52).
- **Comparar arquiteturas na anomalia.** O painel de anomalia ganha a estratégia "Comparar
  arquiteturas": escolha os modelos (autoencoder, PatchCore) e a métrica, e o botão Treinar
  roda um de cada com a mesma config e mostra a tabela comparativa. Ela mede no conjunto de
  teste e é um relatório, não uma seleção de modelo; substitui o preset de arquiteturas que
  saiu com o sweep ([ADR-131](docs/dev/DECISIONS.md)).
- **A saudação segue o pronome.** Ao dar o nome na entrada ou criar um perfil, você escolhe
  "Bem-vindo (ele)", "Bem-vinda (ela)" ou "Boas-vindas (neutro)"; o chip do topo e a tela de
  entrada passam a cumprimentar assim (em inglês, sempre "Welcome"). Perfis antigos usam a forma
  neutra até a escolha, que se muda clicando no chip do nome ([ADR-126](docs/dev/DECISIONS.md)).
- **"Quem é você?" a cada aba nova** num servidor com perfis, com o último perfil já marcado:
  Enter ou um clique continua. Recarregar a mesma aba não pergunta de novo
  ([ADR-126](docs/dev/DECISIONS.md)).
- **Guia de instalação passo a passo por sistema**, em [`docs/INSTALL.md`](docs/INSTALL.md):
  Windows, Linux e macOS, com como instalar o próprio Python, o que fazer com o PyTorch em
  cada um e os erros mais comuns. No Mac, só Apple Silicon, com treino na CPU. Um workflow
  novo (`install-smoke.yml`) instala o pacote publicado no PyPI nos três sistemas e roda
  `doctor` e `selftest --quick` depois de cada release.

### Changed

- **Sweeps escolhem os hiperparâmetros pela validação, nunca pelo teste.** Em regressão,
  segmentação e anomalia o sweep ranqueava os trials (e guiava o Optuna) pelas métricas de
  teste, então o "melhor" vinha ajustado ao próprio conjunto que depois o avaliava. Agora
  o ranking usa o valor de validação do checkpoint guardado, o resultado diz isso, e um trial
  sem valor de validação falha em vez de cair no teste. A anomalia não tem split de validação
  rotulado: o sweep dela é recusado antes de treinar e saiu do painel (réplicas continuam)
  ([ADR-131](docs/dev/DECISIONS.md), issue #49).

### Fixed

- **Manifesto de grupos restrito à raiz do dataset**: caminho absoluto, `..` ou symlink
  que saia da raiz agora é recusado (HTTP 400 na API; CLI e CV agrupada seguem a mesma
  regra) ([ADR-150](docs/dev/DECISIONS.md)).
- **O histórico usa a cor da tarefa do pesquisador.** Corridas de `custom:<chave>` apareciam
  em cinza na lista, no detalhe, no ranking e na comparação; agora levam a cor registrada
  pela tarefa ou a escolhida no navegador (ADR-137).
- **O melhor checkpoint de regressão e segmentação guarda os pesos da época certa.** Ele era
  gravado numa thread a partir dos próprios tensores de treino, que a época seguinte continuava
  alterando; quando o melhor não era a última época, `best_model.pth` podia sair com pesos
  misturados. Agora a gravação recebe uma cópia, como a classificação já fazia.
- **Rótulos dos formulários associados aos controles**: clicar no texto foca o campo
  correto; leitores de tela recebem o nome, a ajuda, o erro e os estados dos controles.
  Instâncias com rótulos repetidos usam IDs distintos ([ADR-142](docs/dev/DECISIONS.md), #59).
- **A tela de anomalia é âmbar, como a aba e o histórico já mostravam**; estava vermelha como a
  de classificação ([ADR-137](docs/dev/DECISIONS.md)).
- **Retomada explícita falha antes de preparar o treino** se o checkpoint estiver ausente,
  ilegível ou incompatível. Nenhuma nova execução é iniciada silenciosamente; PatchCore
  recusa a retomada e Ultralytics exige `weights/last.pt`
  ([ADR-138](docs/dev/DECISIONS.md)).
- **K-fold de classificação reaparece na GUI** quando o schema representa a configuração
  opcional com `anyOf`; o CSV de grupos é preservado ao exportar e importar o YAML
  ([ADR-140](docs/dev/DECISIONS.md)).
- **Retomada preserva a sequência aleatória e o estado da época concluída.** Checkpoints
  formato 2 guardam os estados de RNG e os generators dos loaders, além de melhor época e
  patience atualizados. Os testes com zero workers comparam treino contínuo e retomado;
  formatos antigos continuam legíveis com aviso. Mudanças comprovadas no dataset impedem
  a retomada ([ADR-134](docs/dev/DECISIONS.md)).
- **As épocas voltam ao painel quando só o stream de progresso cai.** A consulta de status
  saudável agora reabre um SSE ausente; antes o painel só reconectava depois de uma falha
  também nessa consulta. O teste em navegador cobre essa recuperação e a passagem de um
  segundo treino pela fila ([ADR-133](docs/dev/DECISIONS.md), #52).
- **O painel de treino não declara mais falha quando a conexão cai por alguns segundos.** Uma
  consulta de status sem resposta do servidor agora mostra "reconectando…" e tenta de novo com
  espera crescente; depois de 30 s sem resposta avisa que a conexão caiu, mas continua tentando e
  volta a acompanhar o treino (até "treino concluído") quando o servidor responde. Antes, uma
  única falha encerrava o acompanhamento com "treino falhou", embora o treino seguisse no
  servidor ([ADR-133](docs/dev/DECISIONS.md)).
- **O servidor não entrega mais arquivos fora da pasta da interface.** Um caminho com `..`
  codificado devolvia arquivos de fora; agora responde 404 ([ADR-127](docs/dev/DECISIONS.md),
  issue #47).
- **Classificação: um split sem alguma classe não troca mais o rótulo das outras.** Validação e
  teste usam a numeração do treino; uma classe que o treino não tem, um split sem nenhuma
  imagem ou um número de classes diferente do modelo param antes de treinar
  ([ADR-128](docs/dev/DECISIONS.md), issue #48).
- **Abrir uma segunda GUI na mesma pasta não apaga mais o dataset filtrado de um treino em
  andamento.** Cada cópia tem um lease do sistema operacional; a limpeza da inicialização só
  remove a de um processo que já morreu ([ADR-130](docs/dev/DECISIONS.md), issue #50).
- **A impressão digital do dataset não confunde mais dois manifestos diferentes** (`x1` com 2
  bytes e `x` com 12 bytes davam o mesmo hash). A nova codificação é versionada; comparar com
  um run antigo dá "indeterminado", não "igual" ([ADR-129](docs/dev/DECISIONS.md), issue #51).
- **O nome dado na primeira tela não some mais quando surge outro perfil.** Ele ficava só no
  navegador, e o perfil padrão (onde estão os runs desse primeiro uso) passava a aparecer como
  "Padrão (sem perfil)". Agora o nome fica no servidor e o padrão aparece como "Marcus (padrão)";
  quem já tinha um nome salvo o recupera na próxima visita. Nenhum run muda de pasta
  ([ADR-126](docs/dev/DECISIONS.md)).

## [0.17.0] — 2026-10-19

### Added

- **Tema claro.** Um seletor na barra do topo, ao lado de PT/EN, escolhe entre automático
  (segue o tema do sistema operacional, o padrão), claro e escuro; a escolha fica salva no
  navegador. Os desenhos da aba "Como funciona" e as cores das tarefas no histórico, no
  detalhe do run, no leaderboard e na comparação ganham tons mais escuros no tema claro. O tema
  escuro não mudou ([ADR-125](docs/dev/DECISIONS.md)).

### Changed

- **Sweeps e comparações de modelos também viram um grupo no histórico.** Antes, uma grade de
  quatro learning rates deixava quatro runs soltos, e qual venceu só aparecia no relatório.
  Agora o sweep (grade, aleatório ou Optuna, em qualquer tarefa) e a comparação de modelos são
  uma entrada só, com "x/y trials", o tipo de busca e os hiperparâmetros do melhor trial; ao
  abrir, cada trial aparece numa linha com o que testou, a métrica e o link para o run
  ([ADR-124](docs/dev/DECISIONS.md)).

### Fixed

- **A busca aleatória da classificação treina todos os trials com a mesma seed**, como a
  grade já fazia. Cada trial recebia a seed base + o seu índice, então a diferença entre dois
  trials misturava o efeito dos hiperparâmetros com o da seed ([ADR-124](docs/dev/DECISIONS.md)).

## [0.16.0] — 2026-10-17

### Added

- **Cada painel de tarefa ganhou o botão "usar dataset de exemplo".** Fica embaixo da pasta base (classificação, detecção, regressão, segmentação e anomalia), cria `datasets/exemplo-<tarefa>/` ou reaproveita a que já existe, e preenche a pasta, o número de classes e o image size como o guia "Primeiro treino" faz. Se a criação falhar, o erro aparece embaixo do botão (ADR-117).
- **A aba "Como funciona" ganhou o botão "rever animação".** Com o treino concluído, ele toca de novo, em câmera lenta (cerca de 13 s), os estágios dados, treino e teste com as partículas, e volta ao quadro final; pode ser repetido. É uma animação genérica: os números continuam os finais do run. Com movimento reduzido, só destaca os estágios, sem partículas. Não aparece no PatchCore (ADR-118).
- **O desenho do detector, na aba "Como funciona", termina numa miniatura de imagem.** As três
  cabeças se ligam por linhas à miniatura (um quadro com três formas simples como objetos), e as
  três caixas, pequena, média e grande, aparecem desenhadas sobre esses objetos, na cor de destaque.
  Antes eram três retângulos soltos à direita. As partículas e as setas passam pelas mesmas linhas.
  Os outros desenhos não mudaram (ADR-118).

### Changed

- **Os painéis de detecção, regressão, segmentação e anomalia seguem o layout da
  classificação.** K-fold, sweep e réplicas não têm mais um segundo botão de rodar dentro
  do card: o botão da barra de baixo roda tudo, e o card mostra o que vai rodar ("5 seeds")
  ou, se faltar algo, o motivo, que vira aviso quando o botão é apertado. Os rótulos não
  quebram mais em duas linhas (a dica ao lado é cortada e aparece inteira ao passar o
  mouse), então os campos de uma linha ficam alinhados; o nome do experimento e o seletor de
  modo ocupam a largura do card; o pré-processamento perdeu a moldura dupla; as opções de
  loss cabem numa linha; e a barra de baixo diz "histórico" em português
  ([ADR-059](docs/dev/DECISIONS.md)).
- **Um K-fold aparece no histórico como um grupo, com os folds dentro.** Antes cada fold
  era um run solto e, na regressão e na segmentação, a média ± desvio só existia no relatório
  em `outputs/reports`. Agora o K-fold é uma entrada só, com a média e o desvio de cada métrica,
  e os folds abrem a partir dela, como nas réplicas. Dois K-folds com o mesmo nome não se
  sobrescrevem mais. A média é de validação (cada fold mede no seu pedaço do treino) e aparece
  como "(val)", não mais na coluna de teste ([ADR-123](docs/dev/DECISIONS.md)).

### Fixed

- **O `run.json` grava a versão que o VisionForge informa, também num checkout.** Quem roda do
  código-fonte tinha a versão do `pyproject.toml` na interface e a dos metadados instalados
  (mais antiga até reinstalar) no `run.json` de cada run.
- **O seletor de pasta diz o que aconteceu quando não escolhe nada.** Em Regressão, Segmentação,
  Anomalia e Detecção (pasta e YAML) e no download de dataset, cancelar o diálogo ou falhar ao
  abri-lo não mostrava nada, e o botão parecia quebrado. Agora aparece a mesma frase da
  classificação, no idioma da interface, ou a mensagem de erro do servidor.
- **O título da aba do navegador segue o idioma da interface.** Ficava fixo em inglês, e a volta
  ao título normal depois de uma execução também. Agora vem do dicionário (pt ou en).
- **Um checkout com metadata defasada deixa de anunciar uma atualização que ele já é.** Num
  checkout (`pip install -e .`), `visionforge.__version__` agora vem do `pyproject.toml` do
  próprio checkout, não da metadata gravada na instalação; depois de um pull ou bump a GUI
  comparava a versão antiga com o PyPI e mostrava "atualização disponível — git pull" para sempre.
- **Classificação recusa `num_classes` que não bate com as pastas de classe.** Um `num_classes`
  diferente do número de pastas no treino era aceito e o treino seguia com a saída errada. O
  submit agora responde 422 com o número de pastas e os nomes encontrados. A tarefa `binary`
  (1 saída) é checada contra 2 pastas.
- **Dataset vazio ou com coluna inexistente é recusado no submit.** Detecção e segmentação sem
  split ou sem imagens (ou sem nenhum par imagem↔máscara) no treino, e regressão com CSV de treino
  ausente, sem linhas ou sem a coluna-alvo, entravam na fila e morriam com exceção crua em inglês.
  Agora o submit responde 422 traduzido, e as mensagens de `core/regression_data.py` passam pelo
  catálogo.
- **Apagar uma task custom a tira de verdade.** O arquivo sumia, mas a task seguia registrada
  na sessão: a aba, o schema e `/custom/<chave>/run` continuavam funcionando até reiniciar a
  GUI. Apagar agora remove a task do registro (e o módulo importado), e a chave passa a dar 404.
- **A busca em grade compara só os hiperparâmetros.** Cada trial treinava com `seed + índice`,
  então a diferença entre dois pontos da grade misturava o efeito do hiperparâmetro com o da
  seed. Todos os trials usam a seed base, e o `best_config.yaml` grava essa mesma seed (ADR-045).
  A busca aleatória segue com uma seed por trial.
- **O K-fold de classificação registra o dispositivo, o ambiente e a impressão do dataset.**
  O `run.json` do K-fold saía com `device_used` nulo e `environment` vazio; agora herda
  esses campos do `run.json` de uma fold, e cada fold guarda o `run_dir` do seu run.
- **Réplicas e comparação replicada mostram o progresso por época.** A folha de treino
  ficava em "preparando" do começo ao fim. Cada seed (e, na comparação, cada par
  variante/seed) agora é uma unidade com suas épocas e perdas, como no sweep e na
  comparação de modelos (ADR-118).
- **O IC 95% das réplicas não sai mais do domínio da métrica.** Com poucas seeds o
  intervalo t dava MSE negativo, R² acima de 1 e acurácia acima de 1. Ele é recortado
  ao domínio (erros >= 0, métricas de 0 a 1 dentro de 0 a 1, R² <= 1) e o campo
  `ci95_clipped` do relatório diz quando houve recorte; o bootstrap segue intocado
  (ADR-061).
- **Na segmentação, `miou` deixa de significar duas coisas.** O `run.json` gravava
  a nota de validação como `miou`/`dice`/`pixel_acc` enquanto a listagem chamava de
  `miou` a nota de teste. Agora a validação se chama `val_miou`, `val_dice` e
  `val_pixel_acc`; os runs antigos, que só têm os nomes sem prefixo, continuam
  aparecendo na listagem e na comparação.
- **O model card usa os campos de cada tarefa.** Anomalia e segmentação mostravam o
  `image_size` de classificação (224) em vez do que o treino usou; regressão,
  anomalia e tarefa custom mostravam `?` em campos que não têm (agora a linha some,
  e a tarefa custom usa o próprio rótulo). A situação sai traduzida, valor ausente
  vira `—` e o ID é o mesmo da aba Histórico.
- **O histórico de detecção (Ultralytics) agora traz as perdas de treino.**
  `train_box_loss`, `train_cls_loss` e `train_dfl_loss` saíam vazias e o
  `train_loss` do evento era a perda de validação. Elas vêm de
  `trainer.label_loss_items(trainer.tloss, prefix="train")`, já que
  `trainer.metrics` só guarda o que a validação devolve.
- **Testar um checkpoint de detecção não escreve mais `runs/detect/val` na pasta
  de trabalho.** O `model.val` recebe `project`/`name`/`exist_ok` apontando para
  a pasta `tests/` do próprio run, como o treino faz (ADR-079).
- **O `run.json` agora registra a versão do VisionForge.** O campo
  `environment.visionforge` saía sempre `unknown`, porque a busca usava o nome do
  módulo e não o da distribuição (`visionforge-studio`); sem isso a versão que gerou
  um resultado não ficava gravada.
- **Um endereço `/api/...` que não existe devolve 404 em JSON.** Antes caía no
  fallback da interface e respondia 200 com o HTML do `index.html`, e um erro de
  digitação ou um cliente antigo falhava como "JSON inválido".
- **Execuções de uma tarefa própria não aparecem mais como "classification" no
  Histórico.** O bloco delas é a própria tarefa (`custom:<chave>`), como já era para
  segmentação, regressão, anomalia e detecção.
- **PatchCore não grava mais loss de treino 0.0.** Ele monta um banco de memória, sem
  loss por gradiente; o valor agora é nulo no `run.json` e no evento `epoch_end`, e o
  gráfico e os resumos já ignoram nulos.
- **O Histórico mostra o início e o fim reais de cada execução.** O horário de fim
  (`finished_at`) era sempre igual ao de início, porque o `timestamp` do `run.json` é
  gravado no fim da execução. O início agora vem do nome da pasta quando ele é um
  horário; se não for, nada é inventado e vale o `timestamp` como antes. Uma execução
  retomada conta desde a pasta original, inclusive o tempo parada.
- **O AUC-ROC de um multiclasse com 2 classes deixa de ser nulo.** O scikit-learn
  recusa o modo um-contra-todos com duas colunas, e a curva ROC era entregue ao lado
  de um AUC vazio. Agora o número usa a segunda coluna, como a curva.
- **O detalhe de uma execução informa se ela foi parada.** `/api/runs/{id}` passou a
  trazer `stopped`, que só a listagem trazia. O `total_epochs` menor no evento `end`
  de uma execução parada é intencional e ficou documentado
  ([ADR-111](docs/dev/DECISIONS.md)).
- **O botão "atualizar e reabrir" não mexe mais nas outras bibliotecas.** Num ambiente
  criado pelo `uv`, a atualização usava `uv pip install --upgrade`, que atualiza todas
  as dependências e trocava o torch com CUDA pelo torch só de CPU do PyPI. Agora só o
  VisionForge é atualizado; uma dependência só muda se a versão nova exigir. Além
  disso, um checkout rodando com `src` no caminho não é mais confundido com uma
  instalação do PyPI (o botão não aparece para quem usa `git pull`), um arquivo travado
  por outro processo é tentado de novo também com a mensagem do `uv`, e a instalação
  não abre mais uma janela de terminal vazia ([ADR-120](docs/dev/DECISIONS.md)).
- **Abrir a prévia de augmentation durante um treino não muda mais o resultado dele.**
  A prévia sorteava as variações no mesmo gerador aleatório global que o treino usa
  (em outra thread), e um run com seed fixa deixava de ser reproduzível. A prévia
  agora sorteia com um gerador próprio ([ADR-121](docs/dev/DECISIONS.md)).
- **Uma máscara com id de classe acima de `num_classes` não derruba mais o servidor.**
  Na GPU, esse id disparava um erro de CUDA que inutilizava o processo inteiro: todo
  treino seguinte falhava em um segundo, até os de CPU, sem aviso. Agora a segmentação
  confere os ids antes de mandar o lote para a GPU e falha com uma mensagem que diz o
  id e o que mudar; e, se o CUDA do servidor quebrar por qualquer outro motivo, a GUI
  recusa novos treinos e pede para reabrir o VisionForge
  ([ADR-122](docs/dev/DECISIONS.md)).

## [0.15.0] — 2026-10-16

### Added

- **A GUI avisa quando há uma versão nova e instala com um botão.** Abaixo da
  versão, no canto do cabeçalho, aparece "atualização disponível"; o botão
  "atualizar e reabrir" fecha a GUI, instala exatamente a versão anunciada e a abre
  de novo, e a página recarrega sozinha. O botão não aparece para quem roda do
  código-fonte (`git pull`), num ambiente sem pip nem uv, de outra máquina ou com um
  treino na fila; nesses casos o aviso mostra o comando. Nada atualiza sozinho. Uma
  falha deixa a versão anterior rodando e o motivo em `update.log`.
  `VISIONFORGE_NO_UPDATE_CHECK=1` desliga a consulta ao PyPI, e a nova opção
  `visionforge gui --no-browser` abre o servidor sem abrir o navegador
  ([ADR-120](docs/dev/DECISIONS.md)).
- **A aba "Como funciona" avisa quando as losses mostram overfitting.** Quando a loss
  de validação sobe por três épocas seguidas enquanto a de treino cai, aparece uma
  frase em âmbar dizendo desde qual época, e que o modelo pode estar decorando o
  treino. Lida só dos números que o treino reportou; some numa unidade nova de um
  K-fold, sweep ou comparação, e nunca aparece no PatchCore
  ([ADR-119](docs/dev/DECISIONS.md)).

### Changed

- **Comparar modelos mostra o progresso de cada modelo.** O sweep sobre arquiteturas
  (e a comparação clássica) ficava em "preparando", ou num trial sem números, até o
  fim; agora a tela de treino diz qual modelo está treinando (`modelo 2/3`), com as
  épocas e as losses dele, e o log separa os modelos (`── model 2/3 · resnet34 ──`).
  Todo sweep das tarefas também passa a mostrar as épocas de cada trial
  ([ADR-118](docs/dev/DECISIONS.md)).

### Fixed

- **A mesma config e a mesma seed agora reproduzem o mesmo treino com modelo
  pré-treinado.** A camada final nova (a das classes da tarefa) era criada antes de o
  treino semear os geradores aleatórios, e por isso começava de pesos diferentes a
  cada execução: no piloto do estudo de seeds, a ResNet-18 com seed 0 deu 0,774 e
  0,681 de acurácia em duas execuções seguidas. Agora o modelo é construído já a
  partir da seed, em todas as tarefas. Runs antigos com modelo pré-treinado não são
  reprodutíveis só pela seed ([ADR-121](docs/dev/DECISIONS.md)).

## [0.14.0] — 2026-10-15

### Added

- **Uma aba "Como funciona" na tela de treino: o treino desenhado, ao lado do log.**
  A tela de treino ganha duas abas, "Log" (a de sempre, que continua sendo a que
  abre) e "Como funciona". Nela, a rede que está aprendendo aparece como colunas de
  neurônios ligadas por curvas, num fundo escuro com a cor da tarefa (vermelho,
  verde, azul, violeta; âmbar na anomalia), e três fluxos de pulsos luminosos, bem
  devagar: os dados e a passagem direta na cor da tarefa (bolinhas), o gradiente
  voltando em âmbar (anéis) e a validação em ciano (losangos), que cruza a rede
  uma vez ao fim de cada época. Há um desenho por família de arquitetura, não por
  modelo: rede convolucional (a regressão é a mesma rede com um neurônio de saída),
  transformer (ViT, Swin, MaxViT), codificador-decodificador como a U-Net (todos os
  modelos de segmentação), detector (os YOLOs, o RT-DETR e os da torchvision,
  com as caixas nas saídas), autoencoder e PatchCore, que não tem épocas e mostra
  as fases (extrair features, montar o banco de memória, pontuar) com o banco se
  enchendo conforme o progresso delas; um modelo próprio ou uma tarefa própria usa a
  rede genérica. Só duas coisas ali são reais, e a legenda diz que o resto é
  "animação ilustrativa, em câmera lenta": o estágio do treino (na fila, dados,
  treino, teste, pronto, interrompido ou falhou, lido dos mesmos eventos do log e do
  veredito de parada que a tela já calcula) e os números (época, loss de treino e
  de validação, a métrica da tarefa, e a dobra, o trial ou a réplica de um trabalho
  com várias execuções). Quem pede menos movimento ao sistema
  (`prefers-reduced-motion`) vê o desenho parado, com setas no lugar dos pulsos; a
  animação para quando a aba do navegador fica em segundo plano ou a tela de
  treino é minimizada. É SVG, sem biblioteca nova e sem mudança no servidor, e o
  guia "Primeiro treino" abre essa aba no passo "O que está acontecendo"
  ([ADR-118](docs/dev/DECISIONS.md)).

### Changed

- **Os erros que vêm de baixo das rotas também seguem o idioma da página.** Passam
  pelo catálogo as mensagens que uma rota repassa como `detail` mas que são escritas
  mais fundo: o download de dataset (dataset do torchvision desconhecido, formato do
  Roboflow e do Kaggle, `api_key` e versão que faltam, o antigo par `username:key`
  do Kaggle, credenciais do Kaggle não encontradas, dataset do Hugging Face sem
  colunas de imagem e rótulo, download que terminou sem nenhuma imagem), o run sem
  checkpoint na exportação ONNX, o Grad-CAM numa tarefa que não o tem ou num modelo
  sem camada convolucional, a confirmação e o arquivo que falta ao excluir uma
  tarefa própria, a tarefa própria não registrada e a chave de credencial em
  branco. O 404 de uma tarefa própria desconhecida deixa de vir entre aspas (era o
  `repr` do `KeyError`). Como nas fatias anteriores, quem chama sem `X-VF-Lang`, e
  a linha de comando, agora lê português; os códigos de status não mudam
  ([ADR-116](docs/dev/DECISIONS.md)).
- **As tabelas LaTeX e o model card em Markdown seguem o idioma, como as figuras.**
  Legendas, cabeçalhos e notas das tabelas de réplicas, sweep, validação cruzada e
  comparação pareada (incluindo o aviso de poucas seeds e o de poder insuficiente)
  saem no idioma de quem iniciou o estudo; fora da interface continuam em inglês. O
  model card de um run (`export_md`) sai no idioma da página; uma chamada sem
  `X-VF-Lang` recebe o mesmo card em inglês de antes
  ([ADR-116](docs/dev/DECISIONS.md)).
- **As mensagens de validação das configs e as dicas do formulário de tarefa
  própria também.** O que as configs recusam (caminho que não existe ou não é
  arquivo ou pasta, `batch_size` que não é potência de 2, `gpu_ids`, `schema_version`
  mais nova, `num_classes` incompatível com a tarefa, detector inválido,
  `target_columns`, `ignore_index`, arquivo de config que não é um mapeamento YAML,
  etapa de pré-processamento desconhecida) chega no idioma da página; a linha de
  comando passa a mostrar essas mensagens em português, como as outras. No
  formulário de uma tarefa própria, as dicas de `early_stopping_patience` e
  `deterministic` seguem o idioma; as descrições escritas pelo pesquisador ficam
  como ele escreveu ([ADR-116](docs/dev/DECISIONS.md)).

### Fixed

- **`num_workers` automático num dataset pequeno carrega no processo principal.**
  Com menos de 500 imagens, um número de workers pedido explicitamente já virava
  0 (abrir processos custa mais do que carregar as imagens), mas o automático
  (`-1`) pulava essa regra e recebia todos os workers que a máquina aguentava. Agora
  os dois seguem a mesma regra, em todas as tarefas
  ([ADR-103](docs/dev/DECISIONS.md)).

## [0.13.0] — 2026-10-11

### Added

- **Guias que esperam você: o botão "guia" do cabeçalho abre um menu, e o novo
  "Primeiro treino" leva a um treino de classificação de verdade.** O menu tem o
  tour da interface, igual ao de antes, e o "Primeiro treino", em oito paradas
  curtas: criar o dataset de exemplo (um botão no próprio cartão cria a pasta e
  preenche o campo do dataset; se ela já existe, é reaproveitada), apontar o
  dataset, os poucos parâmetros que importam (épocas em 3), treinar, o que a tela
  de treino mostra, o resultado (loss de treino contra a de validação, o sinal de
  overfitting), o Histórico e o que muda nas outras tarefas. Três passos esperam
  o que você faz: "Continuar" fica desabilitado, e a seta do teclado também,
  até o campo do dataset estar preenchido, o treino ter começado e ter terminado,
  lidos do estado real da tela; os eventos de uma execução que já estava na tela
  quando o guia abriu não contam. "Pular", o ✕ e o Esc saem a qualquer momento.
  Nos dois passos de olhar o treino o cartão não escurece a página e fica ao
  lado da tela de treino, sem cobrir os botões dela. O guia diz com todas as
  letras que dados sintéticos são fáceis de propósito: a acurácia perto de 100%
  ensina a mecânica, não o que esperar com imagens reais, e o último passo
  aponta o cartão de download de Datasets. O convite da primeira visita passa a
  oferecer os dois guias ([ADR-115](docs/dev/DECISIONS.md)).
- **Um dataset de exemplo sintético, gerado sob pedido, para quem ainda não tem
  um.** `POST /api/sample-dataset` com `{"task": "classification"}` monta o
  layout `train/val/test` (duas classes, imagens de 32 px) em
  `datasets/exemplo-classificacao/`, na pasta de onde a interface foi iniciada,
  e devolve `{path, classes, counts}`. É local e determinístico: usa os mesmos
  geradores do `visionforge selftest`, sem baixar nada, e um treino curto nele
  leva segundos na CPU. Nunca sobrescreve: se a pasta já tem arquivos a resposta
  é 409 com o `path` dela, e uma tarefa desconhecida dá 400
  ([ADR-115](docs/dev/DECISIONS.md)).
- **O "Primeiro treino" agora é um roteiro para cada tarefa: ele toca a aba que
  está ativa quando o guia abre.** Detecção, regressão, segmentação e anomalia
  ganham os mesmos oito passos da classificação, com os mesmos portões (dataset
  preenchido, treino começou, treino terminou), e o texto de cada passo é da
  tarefa: o que são os dados (caixas YOLO, um CSV de alvos, pares imagem e
  máscara, só imagens normais no treino), os poucos parâmetros que importam, o
  que olhar durante o treino e a métrica do resultado (mAP50-95, R² e RMSE, mIoU
  e Dice, AUROC e F1 de imagem). O passo de anomalia diz que o PatchCore não tem
  épocas e que a tela mostra fases. O botão do primeiro passo cria o dataset da
  tarefa e preenche o campo do formulário dela, e também ajusta o que o padrão do
  formulário não treinaria sobre o exemplo: o tamanho da imagem (64 px, ou 128
  na detecção) e o número de classes (3 na segmentação, 1 na detecção), porque
  uma máscara com um valor que o modelo não tem como classe derruba a execução. Os
  números que o guia pede para digitar foram medidos na CPU: na regressão, 30
  épocas e batch 4 dão R² de validação perto de 0,9, onde o padrão (20 épocas,
  batch 32, um passo por época) dava R² negativo; na detecção, ao contrário, o
  guia manda deixar as 100 épocas, porque com poucas o mAP fica perto de zero.
  Dados sintéticos continuam fáceis de propósito, e o último passo aponta o cartão
  de download de Datasets. Os painéis das quatro tarefas ganharam as âncoras do
  guia, e a classificação segue como estava ([ADR-117](docs/dev/DECISIONS.md)).
- **O dataset de exemplo existe para as cinco tarefas, cada um no layout que a
  tarefa lê.** `POST /api/sample-dataset` aceita agora `detection`, `regression`,
  `segmentation` e `anomaly`, além de `classification`, e grava em
  `datasets/exemplo-deteccao/` (imagens e etiquetas YOLO em `images/` e
  `labels/`, com um `classes.txt`), `datasets/exemplo-regressao/` (manifestos
  `train/val/test.csv` e `images/`), `datasets/exemplo-segmentacao/` (pares
  imagem e máscara em `<split>/images` e `<split>/masks`) e
  `datasets/exemplo-anomalia/` (só imagens normais em `train/good`; `test/` com
  `good` e `defect`). A resposta ganha `task` e `targets` (as colunas-alvo da
  regressão), e `counts` vem na unidade que a tarefa lê: imagens, linhas do CSV
  ou pares imagem e máscara. A semântica é a mesma de antes: 201, 409 com o
  `path` se a pasta já tem arquivos, nada de pasta pela metade. As mensagens do
  servidor para o dataset de exemplo passam pelo catálogo e saem no idioma da
  página ([ADR-117](docs/dev/DECISIONS.md)).
- **Perfis para um servidor compartilhado: cada pessoa vê só o próprio
  histórico de treinos.** Um perfil é uma pasta, `outputs/profiles/<slug>/`, com
  `models`, `graphics`, `logs`, `reports` e um `profile.json` com o nome de
  exibição; listar os perfis é listar as pastas e criar um é criar a pasta, sem
  banco de usuários. O navegador manda o perfil escolhido em todas as chamadas
  como `X-VF-Profile: <slug>` (sem o cabeçalho vale o perfil padrão). O perfil
  muda só duas coisas: onde uma execução enviada grava suas saídas (as quatro
  pastas de `output`, em qualquer modo: simples, varredura, K-fold, comparação,
  réplicas, tarefas próprias, detecção, regressão, segmentação e anomalia) e a
  raiz que o Histórico lê (lista, detalhe, continuar, excluir, abrir a pasta,
  exportar, testar, Grad-CAM, predição em lote e ONNX). O perfil padrão é o
  `outputs/models` de sempre, então nada muda de lugar e a linha de comando
  segue gravando ali. Um cabeçalho que não é um slug seguro (`../x`) dá 400 e um
  slug sem pasta dá 404. Datasets, credenciais e a fila continuam
  compartilhados, e a fila mostra o perfil de cada execução. Perfis organizam,
  não protegem: não há senha, e quem alcança o servidor pode escolher qualquer
  perfil. Na interface, a abertura passa a perguntar "Quem é você?" com os
  perfis existentes ("Padrão (sem perfil)" e os demais) e "criar novo perfil", e
  um chip no cabeçalho troca de perfil; escolher um perfil também define o nome
  da saudação. A escolha fica no `localStorage`, que todas as abas dividem;
  trocar de perfil numa aba faz as outras acompanharem, com o chip e o
  Histórico, em vez de continuar mostrando o perfil antigo enquanto as chamadas
  já vão para o novo. Numa instalação sem perfis nada muda, além de um "criar
  perfil" opcional sob o campo do nome ([ADR-114](docs/dev/DECISIONS.md)).
- **O Histórico tem uma visão de Ranking: os runs de cada dataset ordenados por
  uma métrica.** Um botão no cabeçalho alterna entre a lista e o ranking, que
  reúne os runs em quadros por (tarefa, dataset) e ordena cada quadro pela
  métrica principal da tarefa, a primeira linha de qualidade da tabela de
  métricas (a acurácia de teste em classificação, o mAP@50-95 em detecção, o R²,
  o mIoU, o AUROC), que um seletor troca por qualquer outra que os runs
  mediram, com a direção que o servidor informa. O dataset se identifica pelo
  fingerprint (ADR-061), e o quadro diz isso; sem fingerprint vale o caminho
  normalizado, marcado como "só pelo caminho" porque o caminho não prova que os
  arquivos não mudaram; um run com nenhum dos dois cai num quadro de "dataset
  desconhecido" que não é ordenado. Um conjunto de réplicas entra pela média e
  mostra média ± IC 95%; um run solto entra pelo valor, marcado "1 seed". A
  primeira linha é "1º por média" ou "1º por valor", nunca "o melhor": o quadro
  avisa, no espírito do ADR-112, quando os dois primeiros são de uma seed só (ou
  um deles é e não tem intervalo), quando um deles não traz intervalo, ou
  quando os intervalos de 95% dos dois se sobrepõem. O frontend só lê esses
  intervalos, não calcula estatística. Runs interrompidos, não concluídos, sem a
  métrica ou comparações replicadas ficam depois dos ordenados, com o motivo.
  Marcar runs de um quadro abre a comparação que já existia. Para isso a lista
  de runs (`GET /api/runs`) passou a trazer, de forma aditiva, `dataset_digest`,
  `dataset_method`, `stopped` e `metric_directions`.
- **A comparação do Histórico desenha as curvas por epoch de cada tarefa.** Os
  dois gráficos fixos (`val_loss` e `val_accuracy`) só existiam em
  classificação: uma comparação de detecção, regressão, segmentação ou anomalia
  não mostrava curva nenhuma, porque cada treinador grava no `history` do
  `run.json` os nomes da sua tarefa. Agora as séries vêm da tarefa dos runs e do
  que o histórico deles de fato mediu (`lib/compare-curves.ts`): detecção
  desenha mAP@50-95 e a box loss de validação (mAP@50 no lugar do primeiro onde
  o backend torchvision não o mede), regressão a val loss e o R², segmentação a
  val loss e o mIoU, anomalia o AUROC, e classificação segue com val loss e val
  accuracy. Um seletor de curvas oferece o resto do que os runs mediram (RMSE,
  MAE, Dice, acurácia de pixel, F1 da imagem, as losses de treino, precisão e
  recall…), uma tarefa própria do pesquisador oferece todas as chaves numéricas
  que reportou, e cada gráfico diz se menor ou maior é melhor. Um conjunto de
  réplicas guarda a média das seeds e não o histórico de cada epoch: ele fica
  fora das curvas, com uma nota que o nomeia e manda abrir uma das seeds. Uma
  série de uma epoch só (o PatchCore treina em uma) aparece como ponto, e o
  eixo x passa a começar na primeira epoch medida.
- **O Histórico mostra um conjunto de réplicas como uma entrada só, com média ±
  IC95.** O grupo vira um cartão com as seeds recolhidas embaixo (continuam
  abríveis, selecionáveis, comparáveis e excluíveis como runs comuns); contagens
  e filtros são por entrada. Uma seed cujo grupo foi excluído continua visível
  como run solto. O detalhe do grupo traz, por métrica, média ± IC95 com n,
  intervalo, desvio amostral (n−1), mín–máx e um aviso abaixo de 5 seeds, mais
  as seeds com status e link para cada run; numa comparação replicada, a tabela
  de variantes, os testes pareados (p bruto e "significativo após Holm" sim ou
  não), as variantes que não rodaram e a melhor média — ou "—" com o motivo
  quando não há; o aviso de poucas seeds também vale para a comparação
  replicada. Na comparação do Histórico, a célula de um grupo mostra a média
  com o IC95; a nota de seed única aparece sempre que uma linha marcada tem um
  run de uma seed só (um run solto ao lado da média de um grupo avisa; só
  grupos, não). Continuar, testar, prever em lote, exportar ONNX e Grad-CAM num
  grupo respondem 400 pedindo para abrir uma das seeds. Nenhuma estatística é
  calculada no frontend ([ADR-113](docs/dev/DECISIONS.md)).
- **Conjuntos de réplicas e comparações replicadas viram uma execução do
  Histórico.** Antes, rodar N seeds deixava N execuções soltas no Histórico e a
  média, o IC95 e os testes pareados só existiam num relatório em
  `outputs/reports`. Agora o trabalho grava um `run.json` próprio na pasta de
  modelos, no mesmo molde do da validação cruzada, com uma seção `group`: as
  seeds pedidas e as concluídas, os runs de cada seed, a agregação por métrica
  (média, IC95, n, desvio com `std_ddof: 1`) e, na comparação, as variantes, os
  testes pareados (`p_value`, `significant` após Holm, tamanho de efeito),
  `ranking_seeds`, `not_run` e `best_by_mean`. Os números são copiados do
  relatório que o trabalho já montou, nada é recalculado; o que o JSON não
  carrega (NaN) vira `null`. Cada seed ganha um `group_id` no seu próprio
  `run.json` e continua sendo um run comum. `GET /api/runs` e
  `GET /api/runs/{id}` ganham `group_id` e `group` (campos novos, nenhum
  removido); um trabalho parado grava `stopped`. Numa tarefa própria
  (`/api/custom/{key}/replicates` e `replicated-comparison`) as seeds também
  entram no grupo, que se identifica como `custom:<key>`; uma seed cujo
  `run.json` está preso (antivírus no Windows) fica solta e o resto do grupo é
  gravado ([ADR-113](docs/dev/DECISIONS.md)).
- **A comparação do Histórico não declara vencedor com uma seed.** Cada run do
  Histórico é um treino com uma seed só, e a variação entre seeds costuma ser
  maior que a diferença entre duas configurações; marcar o maior número de uma
  linha como se respondesse "qual é melhor?" é afirmar o que um run de cada
  lado não prova. A marca diz apenas "maior valor" ou "menor valor", e, sempre
  que a tabela marca alguma célula, uma nota logo abaixo avisa que cada run tem
  uma seed só, que a diferença pode ser variação de seed e que afirmar uma
  diferença exige réplicas com várias seeds. A tabela que não marca nada
  (valores iguais, ou só épocas) não repete o aviso. Os conjuntos de réplicas e
  as comparações replicadas (média ± IC95, teste pareado) ainda não aparecem
  nessa tela: o relatório deles fica em `outputs/reports`, não no Histórico, e
  cada seed é um run comum ([ADR-112](docs/dev/DECISIONS.md)).
- **A comparação do Histórico mostra as métricas certas de cada tarefa.** A
  tabela tinha uma lista fixa de métricas de classificação, então comparar runs
  de detecção, regressão, segmentação ou anomalia mostrava traço em quase todas
  as linhas. Agora cada tarefa lista as suas: detecção (mAP@50-95, mAP@50,
  precisão e recall, todos de validação), regressão (R², RMSE e MAE no teste e
  na validação), segmentação (mIoU, Dice e acurácia de pixel), anomalia (AUROC,
  F1 da imagem e limiar de decisão) e, numa tarefa própria, as métricas
  numéricas que os runs registraram, com a direção que a tarefa declarou — ou,
  sem declaração, a que o nome indica, a mesma regra do ranking das varreduras.
  Só aparecem as linhas que algum run mediu. Cada linha diz para que lado a
  métrica melhora (↑ ou ↓) e marca o maior ou o menor valor entre os runs. Runs
  de tarefas diferentes não entram na mesma tabela: a tela avisa e pede para
  voltar e selecionar runs da mesma tarefa. Os detalhes de um run
  (`GET /api/runs/{id}`) passam a trazer a `task`.
- **O Histórico abre a pasta de um run no explorador de arquivos.** Achar a
  pasta de um run exigia copiar o caminho e colá-lo à mão no explorador. Os
  detalhes do run, na seção "Localização no disco", ganharam o botão "Abrir
  pasta" ao lado de "copiar" (que continua lá, e agora está em português). O
  servidor abre a janela na área de trabalho da máquina em que ele roda, então
  o botão só aparece quando o navegador está nessa mesma máquina
  (`can_reveal` nos detalhes do run); com `visionforge gui --host` aberto para
  a rede, ou dentro do Docker, quem acessa de fora continua vendo o caminho e o
  "copiar", e o pedido direto à API é recusado (403). A pasta é sempre a do run
  localizado no servidor — o pedido (`POST /api/runs/{id}/reveal`) não leva
  caminho nenhum, então não dá para apontá-lo para outro lugar. No Linux, o
  botão depende do `xdg-open` instalado.
- **Dá para parar a execução em andamento pela tela de treino.** Um treino sem
  nada na fila só podia ser parado matando o servidor: o botão de parar existia
  apenas na linha do treino em execução da fila, e o botão da fila só aparecia
  quando algo esperava. A tela de treino ganhou "■ Parar", que pede confirmação
  (um clique errado encerra um treino longo) e diz o que acontece em cada tipo
  de execução, conforme o ponto de parada que a fila informa (`stop_at`): o
  treino termina a época em andamento e mantém o melhor checkpoint e o
  histórico — se parou antes da última época, o Histórico oferece retomar —; uma
  busca, uma validação cruzada, uma comparação ou um conjunto de réplicas não
  começa mais nada depois do trial, da dobra, do modelo ou da réplica em
  andamento, que fica fora da média e do ranking, e não pode ser retomado; o
  PatchCore para entre as etapas. Quando o resultado vem marcado como parado
  (`stopped`), o cabeçalho passa a dizer "Treino interrompido" (e não
  "concluído"), a barra mostra até onde chegou em vez de 100% e o log diz a época
  em que parou, ou quantas dobras, modelos, réplicas ou trials terminaram, ou se
  o banco do PatchCore foi guardado; se a parada não cortou nada, o log diz isso.
  Um erro depois do pedido de parada continua sendo uma falha, em vermelho. Nas
  tabelas de resultado a unidade cortada aparece como "parada", não como falha. O
  botão da fila agora aparece também enquanto um treino roda, mesmo sem nada
  esperando: é o único caminho até o treino depois de recarregar a página
  ([ADR-088](docs/dev/DECISIONS.md), [ADR-111](docs/dev/DECISIONS.md)).
- **Interface bilíngue (pt/en).** Todas as telas da interface existem em
  português e em inglês, com um seletor PT/EN no cabeçalho. A escolha fica
  lembrada no navegador, e a primeira visita segue o idioma do navegador. Os
  textos que o servidor escreve ainda seguem o idioma em que foram escritos, em
  parte em português e em parte em inglês; o que já acompanha a interface está
  na primeira entrada de "Changed" abaixo. Seguem em inglês os detalhes dos
  erros HTTP que ela não lista e as mensagens dos validadores do Pydantic; em
  português, as linhas do log de treino, alguns títulos de gráfico e a
  descrição dos campos de treino no formulário das tarefas próprias
  ([ADR-110](docs/dev/DECISIONS.md)).

### Changed

- **O servidor escreve as próprias mensagens no idioma da interface.** A página
  manda o idioma em todas as chamadas (`X-VF-Lang: pt|en`, ao lado do
  `X-VF-Profile`), o servidor o resolve a cada requisição e as mensagens saem de
  um catálogo único (`utils/messages.py`, cada chave em português e em inglês,
  sem biblioteca de tradução). Com a interface em inglês, passam a vir em inglês
  os avisos de saúde do treino, a cópia deles no `run.json` (que fica no idioma
  de quem apertou Treinar, porque o job guarda o idioma em que foi enviado), as
  mensagens da detecção de splits e das estatísticas, amostras e prévias do
  dataset, os títulos e as falhas dos seletores nativos de arquivo e de pasta, a
  dica do WinError 1455, os erros do teste, da predição em lote e da exportação
  ONNX de um run, o run não encontrado, a fila e a parada, as recusas de "abrir
  pasta" e os erros dos perfis. Uma chamada sem o cabeçalho, ou com um valor que
  o servidor não reconhece, recebe português, como antes; para as mensagens que
  eram em inglês e mudaram de lugar (run não encontrado, perfis, abrir pasta, o
  404 da fila), quem não manda `X-VF-Lang` agora lê português e precisa mandar
  `en` para manter o texto de antes. Os códigos de status não mudam. Seguem como
  estavam as linhas do log de treino, os gráficos, a descrição dos campos no
  esquema da configuração e os erros em inglês que não estão na lista
  ([ADR-116](docs/dev/DECISIONS.md)).
- **Os gráficos salvos e o resto dos `detail` em inglês também seguem o idioma.**
  Título, eixos e legendas das figuras (curvas de perda e de acurácia, matriz de
  confusão, ROC, precisão e revocação, predito contra real, resíduos, barras por
  classe, escores de anomalia, resultados de detecção) saem no idioma de quem
  apertou Treinar, porque o job guarda o idioma em que foi enviado. Fora da
  interface (a linha de comando e o uso como biblioteca) as figuras continuam em
  inglês, como sempre foram ("Training & Validation Loss", "ROC Curve" etc.), por
  serem o que vai para um artigo; a variável de ambiente `VISIONFORGE_LANG=pt|en`
  escolhe o idioma de uma execução pela linha de comando (um valor vazio ou
  desconhecido é ignorado). Também passam pelo catálogo os erros das rotas que ainda
  eram em inglês (caminho que não é absoluto, `run.json` ilegível, tarefa que não
  pode ser retomada, config guardada que deixou de valer, seeds repetidas, as
  recusas do servidor de imagens e de artefatos), o texto de ocultar, restaurar
  e excluir uma tarefa própria e a nota de `/api/model/defaults`. Quem chamava
  essas rotas sem `X-VF-Lang` agora lê português
  ([ADR-116](docs/dev/DECISIONS.md)).

### Fixed

- **O caso de regressão do `visionforge selftest` treinava a 224 px em vez de 32.**
  O payload mandava `data.image_size`, que a configuração de regressão ignora
  sem avisar (ela lê `data.transforms.image_size`); agora o tamanho vai para onde
  é lido, e um teste confere o tamanho efetivo de cada tarefa.

- **A folha de treino dizia "TRAINING COMPLETE" e "$ training complete" na página
  em português.** Eram três textos do dicionário português escritos em inglês
  (`treino concluído`, `treino falhou` e `treinando · <tarefa>`), no cabeçalho e
  na última linha do log. Nenhuma linha da folha vem do servidor: ela é montada
  na página a partir dos eventos de progresso, que levam só números.

- **O aviso "Feature extraction congelou N pesos" trocava toda vírgula da frase
  por ponto.** Para separar os milhares do número em português, o texto inteiro
  passava por `.replace(",", ".")`, e "pré-treinados, ou use fine-tuning" saía
  "pré-treinados. ou use fine-tuning". Agora só o número é agrupado (31.400.000
  em português, 31,400,000 em inglês).

- **O card do Histórico ficava vazio numa execução que nunca avaliou o split de
  teste.** O servidor lia só as chaves `test_*` (`test_r2`, `test_miou`,
  `test_auroc`…); uma execução de regressão, segmentação ou anomalia sem teste
  não tinha nenhuma delas e mostrava o card sem número algum, embora o
  validation score do melhor epoch estivesse no `run.json` sob o nome simples
  (`r2`, `miou`, `auroc`). Agora, por métrica, quando não há valor de teste o
  servidor envia o de validação como `val_<nome>` e o card o rotula "(val)", sem
  nunca chamá-lo de "(teste)". Classificação não grava acurácia de validação no
  `run.json`, só a loss, e segue mostrando a `val_loss`.
- **O card do Histórico não mostrava nenhuma métrica de uma execução de
  regressão, segmentação ou anomalia.** O servidor já enviava os números de
  destaque de cada tarefa (R², MAE e RMSE; mIoU, Dice e acurácia de pixel; AUROC
  e F1), mas o card guardava uma lista própria que só conhecia classificação e
  detecção, então as outras caíam nas chaves de classificação e ficavam sem
  nada (anomalia mostrava só o F1). Agora o card lê o que o servidor enviou e dá
  o nome a cada número a partir da mesma tabela que a comparação usa
  (`lib/compare-metrics.ts`), sem lista própria: o rótulo diz a partição
  ("R² (teste)", "mAP@50 (val)"), vale também para a média de um conjunto de
  réplicas, e uma tarefa própria do pesquisador segue com os nomes que ela
  reportou. Uma execução que nunca avaliou a partição de teste continua sem
  número no card, porque o servidor só projeta as métricas de teste.
- **O Histórico oferecia "continuar" para uma única tentativa cortada de uma
  varredura, comparação, conjunto de réplicas ou validação cruzada parado.** A
  tentativa cortada pelo botão de parar ficava com o estado de retomada como
  qualquer treino parado, e continuá-la treinava só aquela célula até o fim,
  num treino solto que a varredura continuava listando como parado. Agora a
  execução em lote descarta o estado de retomada da tentativa que ela mesma
  marcou como parada (no YOLO, o `weights/last.pt`; o `best.pt` fica), e a
  validação cruzada de regressão e de segmentação faz o mesmo com a dobra
  cortada. O treino único parado segue podendo ser continuado
  ([ADR-111](docs/dev/DECISIONS.md)).
- **A validação cruzada de classificação registrava 0 épocas.** O `run.json` da
  execução somava uma contagem de épocas que nenhuma dobra gravava, então o
  Histórico mostrava "0 épocas" para uma validação cruzada que tinha treinado
  por horas. Agora cada dobra guarda as épocas que de fato rodou
  (`epochs_completed`, 0 se morreu antes de treinar) e o total da execução é a
  soma delas, contando as dobras paradas antes do fim pela parada antecipada ou
  pelo botão de parar.
- **O treino de uma tarefa própria parava na primeira época sem melhora.** Com
  a paciência no padrão (0), o motor das tarefas próprias comparava `1 >= 0` e
  encerrava a execução assim que uma época não superava a melhor, em vez de
  rodar todas as épocas configuradas. Agora 0 desliga a parada antecipada, como
  nos treinadores embutidos, e uma paciência N continua parando depois de N
  épocas seguidas sem melhora.
- **Varredura e comparação de modelos punham a pior tentativa em primeiro
  lugar quando a métrica é "quanto menor, melhor".** A ordenação era sempre
  decrescente: escolhendo `rmse`, `mae` ou `loss`, ou numa tarefa própria que
  declara a métrica como "lower", a melhor tentativa da tela, a posição 1 do CSV
  de ranking, a primeira linha da tabela LaTeX e a busca do Optuna apontavam
  para a pior. Agora a direção vem da declaração da tarefa, quando existe, e
  senão do nome da métrica (a mesma regra da comparação com réplicas), e os
  relatórios dizem qual foi (`metric_direction`). Uma tentativa sem a métrica
  vai para o fim, em vez de contar como 0
  ([ADR-044](docs/dev/DECISIONS.md)).
- **A validação cruzada de classificação pela interface falhava em todas as
  dobras com os workers no automático.** A interface manda `num_workers: -1`
  (automático), e a validação cruzada montava os próprios carregadores com esse
  valor cru, que o PyTorch recusa: toda dobra terminava com "num_workers option
  should be non-negative". Agora ela decide os workers pela mesma regra do
  treino comum (o que a máquina comporta, e nenhum para um conjunto pequeno)
  ([ADR-103](docs/dev/DECISIONS.md)).
- **A nota de colapso só cita o que foi medido.** Ao escolher o `vgg19`, o
  formulário dizia "prevê uma classe só: medimos 0.25 de acurácia em 4 classes"
  como se o `vgg19` tivesse sido medido, e o `vit_b_16` recebia a mesma frase
  embora tenha ficado em 0.41 sem colapsar. Foi medido um modelo por família,
  com Adam a 1e-3 e 4 classes: `vgg16`, `alexnet`, `swin_t` e `convnext_tiny`
  (0.25, uma classe só) e `vit_b_16` (0.41, aprendeu pouco)
  ([ADR-099](docs/dev/DECISIONS.md), [ADR-100](docs/dev/DECISIONS.md)). A nota
  agora nomeia o modelo medido, diz que o `vgg19` é só da mesma família ("este
  modelo não foi medido") e diz "aprendeu pouco" para o `vit_b_16`. No
  formulário de regressão, a nota diz "Em classificação, …" para deixar claro de
  onde vem o número, em vez de apresentá-lo como medido em regressão. O
  servidor devolve o que foi medido em `collapse_evidence` (`measured_on`,
  `accuracy`, `outcome`); uma resposta sem esse campo, de um servidor mais
  antigo, mostra só a sugestão, sem número. Pela API, que casa pelo prefixo da
  família, o mesmo vale para `vgg11` e `vit_l_16`, e o `maxvit_t`, que nunca foi
  medido, não recebe número nenhum.
- **A nota de colapso não promete mais que a sugestão treina.** O trecho "Com
  adamw a 0.0001 treina normal" afirmava uma recuperação medida para todo modelo
  sinalizado. Ela só foi medida, com os mesmos dados de 4 classes, para
  `vit_b_16` (0.85), `swin_t` (0.88) e `convnext_tiny` (0.91) com AdamW a 1e-4
  ([ADR-100](docs/dev/DECISIONS.md)); o `vgg16` a 1e-4 só rodou num problema de
  duas classes (0.50 contra 0.88, [ADR-099](docs/dev/DECISIONS.md)), que é outro
  experimento, e o `alexnet` nunca. A nota agora cita a acurácia da recuperação
  só para o próprio modelo medido (`recovered_accuracy` em `collapse_evidence`)
  e, para os demais, diz apenas "Sugerimos adam a 0.0001" (ou "adamw", conforme
  o modelo); em regressão nunca cita a recuperação. E a nota dos
  modelos que nunca foram sinalizados (`resnet18`, `efficientnet_b1`...) dizia
  "o valor medido é adam a 0.001" para qualquer um; agora diz "sugerimos".
- **Resultados de um run parado não mostram mais "null" nem "NaN".** Um run
  parado antes da primeira época tem métricas nunca medidas (`null` no
  `run.json`, não 0.0); o histórico, o detalhe, a comparação de runs e a tela de
  resultados mostram "—" no lugar, o gráfico de comparação deixa de desenhar uma
  curva sem pontos, e o botão de parar mostra a recusa do servidor (409) em vez
  do texto cru em inglês ou português. Uma validação cruzada parada com uma
  dobra concluída (sem desvio) ou com nenhuma (sem média) abre a mesma tela de
  resultados, com "—" e o `n`, em vez do JSON cru, e o detalhe do run deixa de
  mostrar "± 0.0000" para um desvio que não existe; o grid/random search parado
  sem nenhum trial concluído mostra "—" no lugar do melhor trial. O título da
  tela de resultados de uma execução parada conta as unidades planejadas ("0/5
  folds ok · 1 interrompido · 4 não rodaram"), não só as que rodaram, e bate com
  a linha do log. O detalhe diz
  se o desvio divide por n−1 (runs novos) ou por n (runs antigos), que não se
  comparam.
- **Parar funciona em validação cruzada, comparação, réplicas, varreduras e
  tarefas próprias.** Antes, o botão de parar só chegava aos treinos simples e
  ao grid/random search da classificação; nos demais o servidor respondia que
  tinha parado e o trabalho ia até o fim (uma validação cruzada de 3 dobras
  rodava as 3 inteiras). Agora o treino em andamento para no fim da época atual
  e nada novo começa depois: nenhuma dobra, modelo, réplica ou tentativa a
  mais. A unidade que a parada de fato interrompeu aparece como "parada",
  guarda as métricas que chegou a ter e fica fora da média e do ranking, que
  passam a ser calculados só sobre as que terminaram (com o `n` real); uma
  unidade que terminou mesmo assim (a parada chegou na última época, ou é uma
  tarefa própria que controla o próprio laço) conta normalmente. Um trabalho
  parado antes de concluir a primeira unidade termina com um resultado vazio
  que diz que foi parado, não com erro; todo resultado e todo `run.json` trazem
  `stopped` (verdadeiro quando a parada cortou o treino), e um erro de verdade
  durante a parada (falta de memória, por exemplo) continua aparecendo como
  falha. O grid/random search da classificação passa a contar à parte as
  tentativas paradas e as que falharam. Na comparação com réplicas, só entram
  no ranking as variantes que dá para comparar, e a média de cada uma é tomada
  nas sementes que todas terminaram; as variantes que não chegaram a começar
  aparecem em `not_run`. O PatchCore, que não tem épocas, para entre as
  etapas: parado durante a extração de features não guarda nada; parado
  enquanto monta o banco de memória termina o banco, salva e pula a pontuação,
  que pode ser feita depois em "+ testar" no histórico. A fila agora diz onde
  cada execução para (`stop_at`), e uma tarefa própria que controla o próprio
  laço de treino, que não tem como parar no meio, recebe 409 em vez de um
  "parado" que não aconteceria; na fila de espera ela continua podendo ser
  removida ([ADR-111](docs/dev/DECISIONS.md)).
- **O desvio-padrão da validação cruzada passou a ser o amostral, e some com
  uma dobra só.** Com uma única dobra concluída (o que é comum depois de parar)
  o resultado mostrava "± 0.0", que parece uma medida de variação nula; agora o
  desvio fica vazio e o resultado informa quantas dobras entraram na média
  (`n`). O cálculo passou a usar n-1, como as réplicas e os testes pareados, o
  que deixa o desvio de uma validação cruzada completa um pouco maior que antes;
  todo desvio gravado agora vem com `std_ddof: 1`, para distinguir das
  execuções antigas, que dividiam por n, quando duas são comparadas
  ([ADR-111](docs/dev/DECISIONS.md)).
- **Os arquivos exportados de uma execução parada dizem o que rodou.** A tabela
  LaTeX da validação cruzada mostrava a métrica de uma dobra cortada no meio
  como se fosse uma dobra normal, sob o título "5-fold"; agora a dobra que não
  terminou aparece com o estado ("parada" ou "falhou", em inglês na tabela) e
  traços, e o título conta quantas dobras entraram na média. A tabela das
  réplicas lista só as sementes que terminaram, a da varredura diz quantas
  tentativas de quantas planejadas rodaram, e o desvio aparece como
  "SD ($n-1$)", o amostral. O CSV de ranking das outras tarefas, como o da
  classificação, traz só as unidades que terminaram (com posição, na comparação
  e na varredura): ficam de fora as paradas e também as que falharam de
  verdade, então uma execução sem parada que teve falhas exporta menos linhas
  que antes; o resumo JSON continua listando todas, com o estado de cada uma. O
  cartão do modelo em Markdown diz quando o run foi parado e até onde chegou
  ([ADR-111](docs/dev/DECISIONS.md)).
- **Parar antes da primeira época não quebra mais o run.** Um treino parado
  enquanto ainda carregava os dados terminava com erro, porque o bloco tentava
  carregar um checkpoint que nunca foi gravado; em segmentação e nas tarefas
  próprias os pesos não treinados eram salvos e avaliados como se fossem
  resultado, e na detecção torchvision eram salvos como `best.pt`. Agora o run
  termina normalmente, o `run.json` registra 0 épocas, métricas vazias em vez de
  0.0 e nenhum checkpoint, o "+ testar" diz que não há checkpoint, e o run não
  aparece como retomável, porque não há nada a continuar
  ([ADR-111](docs/dev/DECISIONS.md)).
- **"Testar em outro dataset" não exige mais `train` e `val` ao lado.** Em
  regressão, escolher um `.csv` numa pasta sem `train.csv` e `val.csv` falhava
  com "Regression manifest not found", e em segmentação o mesmo acontecia com
  uma pasta sem `train/` e `val/` ao lado; agora só o que foi escolhido é lido,
  e uma pasta de segmentação com `images/` mas sem `masks/` é apontada pelo
  nome em vez de mostrar o erro do sistema. Em anomalias o conjunto normal de treino continua necessário (o limiar é
  calibrado nele), e o erro agora diz isso e aponta onde ele deveria estar.
- **Importar um YAML com valor do tipo errado não derruba mais a página.** Na
  aba Classificação, um YAML com `name: 5` ou `data.base_dir: 7` deixava a tela
  em branco (`e.trim is not a function`); agora esses valores são ignorados e
  listados no aviso da importação, e um erro inesperado numa tela mostra um
  aviso com o botão "Recarregar página" em vez de uma página vazia. O `null` de
  um campo opcional (o `weights_path: null` que o próprio YAML exportado traz)
  também deixou de ser apontado como erro; nas outras tarefas isso fazia a
  importação recusar o YAML (por exemplo, um de detecção com `auto_augment`
  desligado).
- **YAML de grid ou random search com valor do tipo errado também não quebra
  mais a tela.** Um eixo do grid escrito como valor solto em vez de lista
  (`training.scheduler.kind: cosine`) quebrava a aba Classificação ao abrir os
  campos avançados, e uma entrada nula no espaço do random search
  (`search_space: {x: null}`) quebrava a lista de parâmetros; agora a importação
  confere listas e dicionários e ignora o que não serve. O aviso da importação
  deixou de mandar corrigir tudo antes de treinar: ele diz quantos valores foram
  ignorados (o campo usa o valor padrão) e quantos campos obrigatórios ficaram
  sem valor (esses, sim, precisam ser preenchidos).
- **A importação de YAML lê números entre aspas como o backend lê, e uma lista
  com item inválido sai inteira.** `learning_rate: "0.001"`, `epochs: "10"`,
  `normalize_mean: ['0.485', '0.456', '0.406']` e `gpu_ids: [0, '1']` carregam
  como números (nas abas de detecção, regressão, segmentação e anomalia também,
  que recusavam esses arquivos); `epochs: "10.5"` continua sendo apontado. Se um
  item de uma lista é inválido (`normalize_std: [0.229, oops, 0.225]`), a lista
  toda é ignorada e o campo usa o padrão, em vez de seguir com uma lista menor
  que o backend aceitaria e o treino usaria.

### Security

- **Uma página de outro site não consegue mais abrir o gerenciador de arquivos
  do usuário.** `POST /api/runs/{id}/reveal` só checava que o cliente era a
  própria máquina, o que um POST entre sites disparado pelo navegador local
  também satisfaz; agora uma requisição com `Origin` que não seja a própria
  máquina (inclusive `null`) recebe 403, e uma sem `Origin` segue como antes.
- **Erros do download de dataset não expõem mais a chave do provedor.** O
  cliente do Roboflow põe a chave na URL da requisição, então uma falha de rede
  (sem internet, DNS) produzia "Max retries exceeded with url: /?api_key=…", e
  o servidor repassava esse texto à tela do download e ao log
  (`outputs/logs/visionforge.log`, com o traceback). Isso valia para qualquer
  erro inesperado do download pelo Roboflow, Kaggle ou Hugging Face, em todas as
  versões desde a 0.1.0. Agora a mensagem de erro e o log passam por um filtro
  que troca `api_key=…`, `token=…`, `?key=…` dos links assinados,
  `Authorization: Bearer …` e o valor exato da credencial usada (a digitada, a
  salva e as variáveis `KAGGLE_API_TOKEN` e `HF_TOKEN`) por `***`, mantendo o
  tipo do erro e o resto do texto. Os campos de chave também escondem o que se
  digita (com um botão para mostrar) e não recebem preenchimento automático do
  navegador. Quem teve um download de dataset falhando nas versões afetadas deve
  tratar a chave como exposta: trocá-la no provedor e apagar os logs. O log
  fica em `outputs/logs/`, dentro da pasta de onde a interface foi iniciada,
  então pode haver mais de um (inclusive os `.zip` rotacionados).

## [0.12.0] — 2026-09-24

### Changed

- **Python 3.12 também é suportado.** O pacote só instalava no 3.13, mas nada
  nele dependia do 3.13: a suíte inteira passou no 3.12.12 sem mudança nenhuma,
  e depois da troca a instalação normal, o `visionforge doctor` e o
  `visionforge selftest` (27/27) também passaram. Ubuntu 24.04 e muitas
  máquinas de universidade vêm com 3.12, então este era o motivo mais comum
  para uma instalação parar em `requires-python`
  ([ADR-109](docs/dev/DECISIONS.md)).
- O CI agora roda os testes no Windows além do Linux, nas duas versões do
  Python. O Windows é onde a maior parte de quem usa o VisionForge treina
  ([ADR-109](docs/dev/DECISIONS.md)).

## [0.11.0] — 2026-09-23

### Changed

- **O PatchCore guarda 1% do "normal", não mais 10%.** Medido no dataset de
  anomalia do café (300 imagens de treino, teste inteiro, GPU): 10% levou 374 s e
  1% levou 40 s — e 10% não comprou nada, com AUROC 0,686 contra 0,703. A
  diferença entre as linhas está dentro do que mudar só de CPU para GPU já
  produz, então a leitura é "nenhuma diferença mensurável", a 9× menos tempo. 1%
  é também o ponto de operação do artigo original. Um config que peça 0,1
  explicitamente continua treinando igual; só o padrão mudou. O campo ganhou o
  "i" explicando o que é o coreset ([ADR-108](docs/dev/DECISIONS.md)).

### Fixed

- **O link "Documentation" da página do PyPI dava 404.** Apontava para
  `documentation/`, pasta renomeada para `docs/` há meses. O pacote também não
  tinha nenhum classificador nem palavra-chave, então não aparecia em nenhum
  filtro de tópico ou versão de Python do PyPI; ganhou os dois, e links para o
  CHANGELOG e as issues.
- **O `CITATION.cff` saía com a data de lançamento errada.** O corte de versão
  atualizava o número mas não a data, e a 0.10.0 foi publicada dizendo ter
  saído em 2026-07-02. Agora a data muda junto com a versão.

- **O `doctor --fix` não instalava a versão CUDA do torch.** Desde que tudo passou
  a vir numa instalação só (ADR-106), o `ultralytics` puxa um torch logo na
  primeira instalação — e no Windows o PyPI só tem torch de CPU. O `--fix` então
  pedia `visionforge-studio[cu128]` ao índice do PyTorch, o pip respondia
  "Requirement already satisfied: torch" e parava: quem tinha GPU respondia `y` e
  continuava treinando na CPU. Agora o `--fix` só mexe no torch — desinstala a
  build de CPU e instala a do índice certo —, roda no Python do próprio ambiente
  e não no primeiro `pip` do PATH, e não sugere mais desinstalar nada a quem já
  está com a build certa. A instrução manual do README, que também recomendava o
  extra, foi trocada pelo caminho que funciona: torch primeiro, pelo índice do
  PyTorch, e o pacote depois ([ADR-107](docs/dev/DECISIONS.md)).

## [0.10.0] — 2026-08-29

### Changed

- **Uma instalação só, com tudo dentro.** Os sete extras — `detection`, `timm`,
  `optuna`, `tensorboard`, `roboflow`, `kaggle`, `huggingface` — passaram a ser
  dependências normais. A separação existia para a instalação ficar pequena, mas
  o custo caía no usuário: a aba de detecção aparecia inteira na interface e o
  treino falhava no último passo pedindo um extra. Medido, o conjunto soma
  ~83 MB, contra os 2–3 GB que uma build CUDA do PyTorch já baixa. O PyTorch
  continua à parte, porque a build precisa combinar com o hardware. Os nomes dos
  extras seguem existindo, vazios, para não quebrar uma linha de instalação já
  salva em algum lugar ([ADR-106](docs/dev/DECISIONS.md)).

- **O PatchCore agora mostra em que pé está.** Ele não tem épocas: extrai
  features, monta um banco de memória e pontua — e o banco leva de minutos a
  horas. O único evento saía no fim, então a barra ficava em 0% o caminho todo e
  pulava para 100%, o que é indistinguível de um processo travado. Cada fase
  agora reporta, com nome e contagem ("montando o banco · 4200/8000"), no máximo
  ~100 atualizações por fase para não inundar o stream.

### Fixed

- **O download do Roboflow nunca baixava nada.** O cliente sai na hora, sem
  escrever nada, quando a pasta de destino já existe e `overwrite` é falso — e o
  padrão é falso. Nós criávamos essa pasta duas linhas antes de chamar. Ou seja:
  toda exportação rodava no servidor, o log dizia "Version export complete", a
  extração nunca acontecia, e sobrava uma pasta vazia. O teste que cobria isso
  usava um dublê que escrevia sempre; agora ele reproduz a regra do cliente de
  verdade, e falha sem a correção.

- **Download vazio passava por sucesso.** O Roboflow imprime "export complete" e
  o Kaggle descompacta sem reclamar, então a saída do provedor parecia boa; nós
  contávamos zero imagens e devolvíamos um resultado que também parecia bom. A
  única pista era um `0 images` no log ao lado de um resultado verde — nada
  sobre o que agir. Agora falha dizendo em que pasta procurou e quais extensões
  encontrou, o que separa "a versão está vazia" de "não sabemos ler o formato".

- **A troca de provedor levava o dataset junto.** O campo guardava o `cifar10`
  do torchvision e o exibia como se fosse um `workspace/projeto` do Roboflow.
  Agora ele limpa ao trocar, e o rótulo longo perdeu a dica que quebrava por
  cima do campo da versão.

- **O Roboflow não aceitava o que se cola de verdade.** A coisa mais natural é
  copiar a URL do projeto do navegador, e a segunda é o caminho com a barra na
  frente. As duas passavam pela checagem de "tem barra" e depois quebravam em
  bobagem: a barra na frente dava workspace vazio, a URL inteira dava workspace
  `https:`. O Roboflow então respondia sobre um workspace que ninguém pediu, e o
  erro parecia nosso. Agora as duas formas funcionam, com ou sem barra sobrando,
  e a URL colada já traz a versão junto — um valor digitado no campo continua
  vencendo o dela.

- **O Kaggle autenticava como ninguém.** O código montava `KAGGLE_USERNAME` +
  `KAGGLE_KEY` a partir de um `usuario:chave`, e esse par **não aparece uma
  única vez** no cliente kaggle 2.2.3 — o Kaggle trocou por um token único
  (`KGAT_…`), lido de `KAGGLE_API_TOKEN` ou `~/.kaggle/access_token`. O campo da
  interface pedia um formato que deixou de existir, então a credencial salva
  falhava com um erro que apontava para o lugar errado. Agora o token novo vai
  para a variável certa, o formato antigo é recusado na hora com a instrução de
  gerar o novo, e o rótulo do campo virou *API token*.

- **Dois learning-rate schedulers na mesma tela.** O `scheduler` estava na lista
  de campos genéricos *e* tinha card próprio: o renderizador genérico empilhava
  os seis parâmetros numa coluna estreita no meio do avançado, ao lado do card
  dedicado que mostra só os do tipo escolhido. Ficou só o dedicado, agora dentro
  do avançado e ocupando a linha inteira — e a seção abre sozinha quando já há um
  scheduler escolhido.

## [0.9.1] — 2026-08-28

### Changed

- **"Congelado" agora diz o que congela de verdade.** No `feature_extraction` os
  pesos do backbone realmente não se movem — medido: só `fc.weight` e `fc.bias`
  mudam. Mas as estatísticas do BatchNorm sim. Elas são buffers escritos no
  forward, não parâmetros, e um módulo congelado em `train()` segue atualizando
  os 60 deles (20 módulos × média, variância e contador). O comportamento fica
  como está — é o usual, e trocá-lo invalidaria em silêncio toda execução já
  registrada. O que mudou foi cada texto que dizia o contrário, no código, no
  schema e na interface: num artigo, "o backbone foi congelado" afirma mais do
  que de fato acontece ([ADR-105](docs/dev/DECISIONS.md)).

## [0.9.0] — 2026-08-28

### Added

- **Um guia de primeira execução.** Depois do nome, quem nunca viu recebe um
  convite para uma volta de sete paradas: as abas de tarefa, a pasta do dataset,
  a divisão básico/avançado, GPU ou CPU, o botão de treinar, o histórico e os
  datasets. Cada parada acende o elemento de que está falando e traz um cartão
  ao lado; sai com ✕, "Pular" ou Esc, e o botão "guia" no cabeçalho reabre
  quando quiser ([ADR-104](docs/dev/DECISIONS.md)).
- **Ponto de info no dataset.** O diretório base e as três subpastas ganharam o
  mesmo "i" dos hiperparâmetros, explicando o que o VisionForge procura dentro
  da pasta raiz e para que serve cada divisão — inclusive por que o teste é
  avaliado uma vez só ([ADR-104](docs/dev/DECISIONS.md)).

- **Parâmetros básicos na frente, avançados recolhidos — nas cinco tarefas.** A
  classificação básico/avançado existia desde a reclamação "muita coisa junta" e
  nunca tinha sido usada. Ficam à vista os que mudam entre um experimento e
  outro (épocas, learning rate, batch size, seed, e a loss onde ela existe); o
  resto entra numa seção que abre sozinha se algum valor ali dentro estiver fora
  do padrão. Recolhidos: 6 na classificação e na detecção, 4 na anomalia, 3 na
  regressão e na segmentação ([ADR-102](docs/dev/DECISIONS.md)).


- **Três arquiteturas de atenção: `vit_b_16`, `swin_t` e `convnext_tiny`.** Vêm
  do torchvision, sem dependência nova. Foram medidas antes de entrar, e ainda
  bem: `swin_t` e `convnext_tiny` **colapsam** com Adam a 1e-3 (0.25 em quatro
  classes) exatamente como VGG e AlexNet. Com AdamW a 1e-4 chegam a 0.88 e 0.91 —
  o `convnext_tiny` é hoje o melhor classificador da lista
  ([ADR-100](docs/dev/DECISIONS.md)).
- **O formulário sugere o que foi medido para cada arquitetura.** Escolher
  `swin_t` mostra "prevê uma classe só: medimos 0.25 de acurácia" com um botão
  que aplica AdamW e 1e-4. Sugere e explica; não reescreve o seu campo por conta
  própria ([ADR-100](docs/dev/DECISIONS.md)).
- **`image_size` sugerido a partir do dataset.** O CIFAR-10 tem imagens de
  32×32 e treiná-lo a 224 amplia sete vezes, gastando ~50× mais computação em
  pixels que o redimensionamento inventou. O tamanho é lido da mediana do
  dataset, com piso de 64. Para ViT e Swin fica fixo em 224 — neles outro
  tamanho não é mais lento, é erro ([ADR-100](docs/dev/DECISIONS.md)).


- **O treino avisa quando não aprendeu nada.** Um modelo que prevê a mesma
  classe para todas as imagens ainda reporta uma acurácia — e num problema
  binário balanceado ela é exatamente 0.50, fácil de confundir com "aprendeu
  pouco". Agora o run detecta isso (uma classe só prevista, ou loss que nunca
  caiu) e diz, no log e no `run.json`, com a causa mais provável e o que mudar
  ([ADR-099](docs/dev/DECISIONS.md)).
- **Learning rate sugerido por arquitetura e otimizador.** Medimos a grade
  inteira: VGG16 e AlexNet com Adam a 1e-3 **colapsam** (0.25 em 4 classes),
  enquanto resnet50 e efficientnet com SGD a 1e-3 subtreinam. A separação segue
  o batch normalization. A sugestão é 1e-4 para Adam em VGG/AlexNet, 1e-2 para
  SGD e 1e-3 no resto — oferecida, nunca imposta
  ([ADR-099](docs/dev/DECISIONS.md)).
- **Ponto de info em cada parâmetro.** As explicações saíram de baixo dos campos
  e foram para um `i` ao lado do rótulo. O texto é o mesmo; o que muda é que as
  linhas do formulário voltam a ter a mesma altura — que era o que fazia o painel
  parecer desalinhado. Vale para classificação, detecção, regressão, segmentação,
  anomalia e tarefas próprias.

### Changed

- **O número de workers agora se decide sozinho.** O padrão passou a ser `-1`,
  que na hora de carregar mede a memória livre da máquina e divide pelo custo de
  um worker (no Windows, ~1 GB cada, por pool de loader). O campo continua na
  tela mostrando o que resolveu — "automático ≈ 3 agora" — e o botão "auto"
  entrega o número para quem quiser fixá-lo. O `0` mantém o sentido de sempre
  (carregar no processo principal) e um valor acima do orçamento continua sendo
  cortado com aviso, porque não começar é pior do que começar com menos
  ([ADR-103](docs/dev/DECISIONS.md)).
- **A detecção não manda mais `workers: 2` fixo.** O formulário do YOLO carregava
  esse literal desde o primeiro WinError 1455; agora usa o mesmo campo
  automático das outras tarefas ([ADR-103](docs/dev/DECISIONS.md)).

- **Defaults revistos por tarefa.** Classificação e regressão começam em
  `resnet18` (em vez de `resnet50`) e 20 épocas (em vez de 10); segmentação
  começa em `unet`, porque `deeplabv3_resnet50` a 512px esgota uma GPU modesta.
  **Anomalia (30 épocas) e detecção (100, o padrão do Ultralytics) ficaram como
  estavam** — já são adequados ao que essas tarefas precisam, e mexer neles por
  simetria seria pior que a assimetria ([ADR-100](docs/dev/DECISIONS.md)).


- **`early_stopping_patience = 0` agora desliga o early stopping, e é o
  padrão**, nas cinco tarefas e no SDK de tarefas próprias. Antes o valor era
  recusado (`ge=1`) e a leitura ingênua do laço faria o oposto do esperado: a
  primeira época sem melhora já satisfaz `1 >= 0` e encerraria o treino. O
  padrão virou 0 porque o anterior nunca disparava — com `epochs=10` ele exigia
  dez épocas seguidas sem melhora dentro de dez épocas, ou seja, prometia uma
  proteção que não existia.
- **Campo numérico vazio virou uma intenção, não um engano.** Ele restaurava o
  valor anterior em silêncio; onde zero desliga o parâmetro, esvaziar agora
  significa zero.

### Fixed

- **O formulário tinha os defaults antigos.** Os painéis das tarefas montam o
  estado inicial a partir de literais próprios, então cada default corrigido nos
  últimos dias continuava com o valor velho para quem usa a interface — inclusive
  `deterministic: false`, que **anulava a correção de reprodutibilidade**: todo
  treino iniciado pela GUI continuava não reprodutível. Também `early stop` em 10
  (em vez de 0), regressão em `resnet50`/50 épocas e segmentação em
  `deeplabv3_resnet50` ([ADR-102](docs/dev/DECISIONS.md)).
- **O campo de early stopping recusava 0.** Três painéis tinham `min={1}`, então
  digitar 0 — o valor que desliga — virava 1 em silêncio. Permitir no backend não
  adianta se a entrada arredonda ([ADR-102](docs/dev/DECISIONS.md)).


- **O "feature extraction" não congelava a rede em VGG e AlexNet.** A regra era
  congelar todos os filhos menos o último — e nessas duas o último filho é um
  bloco `classifier` com **três** camadas densas (102M + 16M + 4M). O modo cuja
  promessa inteira é manter o backbone parado deixava **89% e 96%** da rede
  treinável. A cabeça é a última camada Linear, não o último filho; corrigido na
  classificação e na regressão, que tinham a mesma regra e o mesmo defeito. A
  segmentação já estava certa e foi deixada como está: lá o último filho é o
  decoder, e treiná-lo com o backbone congelado é justamente o que se faz
  ([ADR-101](docs/dev/DECISIONS.md)).
- **As checagens de colapso chegaram às outras quatro tarefas.** Antes só a
  classificação detectava; a detecção não tinha nenhuma. Agora cada tarefa é
  perguntada no próprio vocabulário: regressão prevendo sempre o mesmo valor,
  segmentação pintando tudo de uma classe, detecção sem achar nenhuma caixa
  ([ADR-101](docs/dev/DECISIONS.md)).
- **Aviso ao congelar pesos que nunca foram treinados.** Feature extraction sobre
  um modelo sem pesos pré-treinados congela ruído: num `unet` são 31,4 milhões de
  parâmetros aleatórios fixos e 195 treináveis
  ([ADR-101](docs/dev/DECISIONS.md)).


- **A seta dos seletores girava torta.** Era o caractere `▾` girando dentro da
  própria caixa de texto — e o centro da caixa de um glifo não é o centro do
  triângulo, então ele descrevia um arco em vez de girar no lugar. Virou um SVG
  centrado no próprio eixo, nos três lugares onde aparecia.
- **A explicação de um parâmetro não é mais cortada pela borda do painel.** Os
  cards do formulário usam `backdrop-filter`, que cria um contexto de
  empilhamento por card e prendia a caixa dentro dele. Ela agora é renderizada
  num portal, como os menus já eram, e é encaixada dentro da janela — um campo
  colado na margem mostra a explicação inteira.
- **O rótulo e a dica do determinístico deixaram de mentir** — o "(lento)" no
  painel de classificação e o "reprodutível, mais lento" nos quatro painéis de
  tarefa, depois que a medição do
  ADR-098 mostrou que ele é neutro ou mais rápido em treinos curtos.


## [0.8.0] — 2026-08-21

### Added

- **A GUI agora oferece continuar um treino que parou.** No histórico, o run
  ganha um selo `⏸ 2/4` e, no detalhe, um botão `▶ RETOMAR`. A configuração vem
  do `run.json` do próprio run, não do formulário: continuar com outros
  hiperparâmetros criaria uma pasta cujo histórico descreve dois experimentos
  diferentes. Sweeps e K-fold não aparecem — os treinos deles ficam em
  subpastas, e continuar a pasta-mãe não continuaria nada
  ([ADR-095](docs/dev/DECISIONS.md)).
- **Um treino interrompido pode continuar de onde parou, em qualquer tarefa.**
  O estado do otimizador e do scheduler passa a ser gravado a cada época num
  `resume.pt` ao lado do checkpoint — separado de propósito, porque o
  `best_model.pth` é carregado por cinco coisas que só querem os pesos. Retomar
  continua o mesmo run: uma curva contínua, um `run.json`. Vale para
  classificação, regressão, segmentação, o autoencoder de anomalia e o laço
  torchvision de detecção; no YOLO quem retoma é o próprio Ultralytics, que já
  guarda otimizador e EMA no `weights/last.pt` (as épocas já registradas voltam
  do `run.json` para a curva não começar no meio). O PatchCore fica de fora de
  propósito: não tem época para retomar
  ([ADR-092](docs/dev/DECISIONS.md), [ADR-093](docs/dev/DECISIONS.md)).

### Changed

- **Todo treino agora é reprodutível por padrão.** Dois runs da mesma config com
  a mesma seed davam 0.8263 e 0.7481 — `deterministic` era `False` por padrão, e
  o docstring justificava isso com "3-5× mais lento". Medimos: em runs de 2
  épocas numa RTX 5060 Ti, resnet18@224 empatou e resnet50@224 e resnet18@320
  ficaram **mais rápidos** determinísticos (-19% e -16%). O auto-tuning do cuDNN
  cobra adiantado e só se paga em treinos longos. Agora o padrão é `True` em
  todas as tarefas, e dois runs da mesma config saem idênticos até o último
  dígito. Importa porque o ruído entre execuções (0.117 entre seeds, 0.135 entre
  folds) era **do mesmo tamanho** dos efeitos medidos em ablações
  ([ADR-098](docs/dev/DECISIONS.md)).
- **O `num_workers` agora é limitado pela memória que a máquina tem.** Um worker
  não carrega o modelo — ele carrega imagens, enquanto o modelo vive na GPU — então
  o que ele custa é *commit* de memória, ~1 GB por worker por pool de loader. O
  projeto agora lê esse orçamento e reduz o pedido quando não cabe, avisando. Na
  máquina onde o WinError 1455 aconteceu (10.7 GB livres, 3 pools, 8 pedidos) o
  cálculo dá 1 worker, e o treino teria rodado ([ADR-098](docs/dev/DECISIONS.md)).

- **O CI voltou a rodar antes da promoção.** O gatilho de push apontava para um
  branch `develop` que não existe neste repositório, então as verificações só
  rodavam quando a `main` era promovida — depois do ponto em que achar um
  problema é barato. Agora roda em `development` também.
- **O CI agora roda o self-test inteiro.** As seis tarefas × cinco estratégias
  (27 casos, cada um um treino real através de um servidor de verdade) só rodavam
  quando alguém digitava `visionforge selftest`. Agora rodam a cada push — é a
  única verificação que exercita API, SSE, trainers e `run.json` juntos, que é
  onde os últimos defeitos moravam ([ADR-097](docs/dev/DECISIONS.md)).
- **O CI agora treina uma época de YOLO de verdade.** O backend padrão de
  detecção só era exercitado com um `YOLO` simulado — foi assim que uma época
  fantasma passou meses despercebida. Um job `detection` instala o extra e treina
  em cada pull request; sem checkpoint local ele monta o `yolo11n.yaml` do zero,
  então não depende de download ([ADR-097](docs/dev/DECISIONS.md)).
- **O `eslint` virou porta no CI.** Ele estava fora do gate porque seis erros
  antigos deixariam o job vermelho no dia em que entrasse. Os seis foram
  corrigidos — inclusive o histórico, que ficava montado enquanto fechado e
  refazia à mão doze `setState` de reset que uma montagem nova já dá de graça
  ([ADR-096](docs/dev/DECISIONS.md)).

### Fixed

- **O F1 da anomalia era sempre zero no autoencoder.** Um modelo com AUROC 0.79
  reportava F1 0.00 (intervalo bootstrap [0.0, 0.0] em 1000 reamostragens). O
  limiar de decisão vinha do percentil dos scores do **loader de treino**, que
  aplica augmentation: rotação preenche cantos e flip move estrutura, os dois
  aumentam o erro de reconstrução. O percentil ficava acima de qualquer score que
  o modelo produz em imagem limpa, e nada era marcado como anomalia. Agora o
  limiar vem das mesmas imagens de treino lidas como a inferência as lê —
  retreinando nos mesmos dados: limiar 0.0323 → 0.0150 e **F1 0.0000 → 0.3373**
  ([ADR-098](docs/dev/DECISIONS.md)).
- **A curva ROC não desenhava a macro-média** que seu próprio docstring prometia
  — justamente o número que o `test_auc_roc` reporta — e o eixo de épocas da
  curva de loss marcava 1.5 e 2.5, que não existem
  ([ADR-098](docs/dev/DECISIONS.md)).

- **O histórico mostrava as métricas erradas para três das cinco tarefas.**
  Segmentação e anomalia apareciam com a célula de métricas **vazia**, e
  regressão mostrava a loss em vez do R² — o mapa de métricas do histórico só
  tinha entradas para classificação e detecção, e as outras caíam nas chaves da
  classificação, que elas nunca escrevem. Os números sempre estiveram no
  `run.json`; a lista é que não sabia procurá-los. Pelo mesmo motivo, toda
  tarefa standalone aparecia arquivada no bloco "classification", justamente no
  filtro que existe para separá-las.
- **Todo treino YOLO registrava uma época fantasma.** O Ultralytics dispara o
  mesmo callback de fim de época mais uma vez depois do laço, para anotar as
  métricas do `best.pt` — e essa passada era gravada como época. Um treino de 10
  épocas dizia 11, um de 100 dizia 101; e quando os números dessa passada
  empatavam ou superavam os da melhor época, o `best_epoch` passava a apontar
  para uma época que nunca rodou (dois runs aqui dizem `best_epoch=6` num treino
  de 5 épocas). Achado por um teste que treina de verdade, e não com o YOLO
  simulado ([ADR-097](docs/dev/DECISIONS.md)).
- **Um `useContext` chamado depois de um `return` antecipado.** No bloco de
  scheduler do painel de parâmetros, o hook só rodava em parte dos renders — na
  primeira vez que aquele schema viesse sem propriedades, a ordem dos hooks
  saía do lugar. Nunca disparou, mas era questão de tempo
  ([ADR-096](docs/dev/DECISIONS.md)).
- **O botão de parar um treino agora para o treino.** A fila criava o sinal de
  cancelamento e o marcava quando você pedia para parar, mas nada entregava esse
  sinal ao trainer: o endpoint respondia 200, o log dizia "vai parar na próxima
  época" e o treino ia até o fim. O sinal agora percorre o mesmo caminho do
  progresso — a rota entrega ao bloco, o bloco entrega ao trainer — e uma busca
  de hiperparâmetros cancelada para entre os trials em vez de começar o próximo
  ([ADR-094](docs/dev/DECISIONS.md)).
- **Retomar não deixa mais uma pasta de run vazia para trás.** O treino criava a
  pasta nova com data e hora, apontava o TensorBoard para ela e só depois
  descobria que tinha estado para continuar — abandonando a pasta e mandando os
  eventos do run retomado para onde ninguém ia olhar. A pasta agora é decidida
  antes de qualquer coisa ser criada ([ADR-093](docs/dev/DECISIONS.md)).
- **O Grad-CAM voltou a mostrar se o modelo acertou.** Ele recuperava os nomes
  das classes relendo a pasta de treino do run, porque o `run.json` nunca os
  guardava — então renomear um dataset fazia a verdade sumir em silêncio, e a
  sobreposição caía para índices sem dizer por quê. O mapeamento agora é gravado
  no `run.json`, que é onde deveria estar desde o início: ele é propriedade do
  checkpoint treinado, não de onde os dados moram
  ([ADR-091](docs/dev/DECISIONS.md)).

## [0.7.0] — 2026-08-11

### Added

- **Uma introdução na primeira execução.** A tela escurece, "Bem-vindo" entra e
  sai, e a interface pergunta o seu nome. Nas visitas seguintes só o
  cumprimento `Bem-vindo, <nome>` por ~2s — nunca pergunta de novo. O nome fica
  no header e trocar é um clique nele. Guardado localmente, porque é preferência
  de quem está na máquina, não estado do servidor
  ([ADR-090](docs/dev/DECISIONS.md)).

- **O treino avisa quando termina.** O título da aba passa a `✓ <run> —
  VisionForge` (ou `✗` se falhou), e uma notificação do navegador aparece quando
  a página está em segundo plano. A permissão é pedida ao iniciar um treino, não
  ao abrir a página — prompt antes de você ter feito qualquer coisa é o que se
  nega por reflexo, e a negativa gruda ([ADR-089](docs/dev/DECISIONS.md)).

- **Dá para parar um treino em andamento**, e ele mantém o que já conquistou —
  melhor checkpoint, métricas, gráficos e `run.json`, com `total_epochs`
  registrando até onde foi. A parada acontece na virada de época, que é onde o
  checkpoint já está escrito. Antes a única saída era matar o servidor, o que
  derrubava a fila inteira junto ([ADR-088](docs/dev/DECISIONS.md)).

## [0.6.0] — 2026-08-08

### Added

- **Detecção passa a reportar intervalo de confiança no mAP.** Era a única das
  cinco tarefas sem — e por um motivo real: mAP ordena todas as detecções do
  conjunto por confiança e percorre a curva precisão/recall, então é propriedade
  do *conjunto*, não média de números por imagem. Não há acumulador para somar,
  e a métrica é recomputada a cada reamostragem. Um sorteio que perde uma classe
  inteira é descartado em vez de entrar na média, e o `n_resamples` reportado
  conta só os sobreviventes ([ADR-087](docs/dev/DECISIONS.md)).

- **O painel de detecção mostra exemplos das classes e o layout detectado.**
  As caixas anotadas viram miniaturas recortadas, uma por classe — contagem não
  diz se o rótulo está no lugar certo, e a imagem inteira não diz a qual caixa
  ele se refere. Cada split também informa qual das duas convenções YOLO foi
  resolvida (`train/images` ou `images/train`), que é como um dataset convertido
  pela metade aparece antes de ocupar a GPU.

## [0.5.1] — 2026-08-06

## [0.5.0] — 2026-08-05

### Added

- **Cada hiperparâmetro tem uma linha explicando o que ele faz**, e os painéis
  passam a separar o básico (épocas, batch, learning rate, seed) do avançado,
  que começa recolhido. Nenhum parâmetro saiu da tela — o corte é por frequência
  de ajuste, não por importância, e um valor avançado fora do padrão abre a
  seção sozinho ([ADR-085](docs/dev/DECISIONS.md)).

- **Detecção aceita filtros de pré-processamento.** A Ultralytics é dona do
  próprio pipeline de dados, então os filtros são aplicados uma vez numa cópia
  temporária que o `data.yaml` passa a apontar — o que também é ~30x menos CPU
  que filtrar por imagem a cada época. A cópia é chaveada por conteúdo (um sweep
  de 20 trials materializa uma vez), removida ao fim mesmo quando o treino
  falha, e o `run.json` continua registrando o dataset **original**
  ([ADR-084](docs/dev/DECISIONS.md)).

## [0.4.0] — 2026-08-05

### Added

- **`/api/health`** informa a versão e o bundle da SPA com que o processo subiu.
  Serve para diagnosticar o caso em que um `visionforge gui` deixado aberto
  durante uma alteração passa a servir JavaScript novo com backend velho — os
  estáticos são lidos do disco a cada requisição, mas os módulos Python só na
  partida ([ADR-086](docs/dev/DECISIONS.md)).

- **Uma chave liga e desliga a data augmentation**, em todas as cinco tarefas.
  Desligada, os parâmetros somem da tela e o `run.json` registra o estado — em
  vez de você ter que zerar cada campo à mão, que em detecção são 15. Os valores
  ficam guardados, então religar devolve o ajuste. Normalização e tamanho da
  imagem saíram da seção: não são augmentation, valem para treino, validação e
  teste ([ADR-083](docs/dev/DECISIONS.md)).

- **O histórico mostra em qual dataset cada run foi treinado** — selo no card,
  caminho e fingerprint no detalhe do run, e um veredito "mesmos dados?" ao
  comparar runs. Nada novo é medido: os dados já estavam no `run.json`. O nome
  aparece em 69 dos 78 runs existentes porque cai para `config.data.base_dir`;
  a verificação por hash só vale de 26/07/2026 em diante, e o comparador diz
  isso em vez de adivinhar ([ADR-082](docs/dev/DECISIONS.md)).

## [0.3.1] — 2026-08-05

### Fixed

- **`WinError 1455: o arquivo de paginação é muito pequeno` while starting a
  run** now says what it means. Every DataLoader worker is a separate process
  that re-imports torch and its CUDA DLLs — on Windows the start method is
  spawn, not fork — so the cost is roughly a gigabyte per worker, per loader.
  Windows reported the shortfall against whichever DLL happened to be loading,
  which pointed at torch and hid the cause. The GUI now explains it and names
  `data.num_workers` ([ADR-081](docs/dev/DECISIONS.md)).

### Changed

- **Data modules own their loaders and shut the worker pools down.** Each call
  to `train_loader()` built a *new* DataLoader, so a second call meant a second
  set of worker processes for the same split; and nothing ever stopped them
  explicitly. Splits are now built once and every block closes its data module
  in a `finally`, so a run that raises does not leave its workers behind. The
  test split also no longer asks for `persistent_workers` — it is read once —
  which drops the peak worker count for a classification run from 12 to 8
  ([ADR-081](docs/dev/DECISIONS.md)).

## [0.3.0] — 2026-08-04

### Changed

- **"Testar modelo" takes one labelled folder** instead of a dataset root plus
  three split names, and dispatches per task — so regression, segmentation and
  anomaly can be tested at all, where they previously answered with a raw
  `Input should be 'binary' or 'multiclass'` and only classification and
  detection ever worked. The folder is given in the label shape the run was
  trained with; regression points at its `.csv` manifest, since its data model
  has manifests rather than split folders
  ([ADR-080](docs/dev/DECISIONS.md)).

### Fixed

- **`visionforge doctor` recommended the CPU wheel on a CUDA machine.** Driver
  6xx renamed the `nvidia-smi` header field to `CUDA UMD Version`, which the
  parser did not match, so a recent driver looked like no GPU at all — an
  RTX 5060 Ti on driver 610.74 was told to `pip install "visionforge-studio[cpu]"`.
  Both spellings are accepted now.
- **The documented frontend type-check was a no-op.** The root `tsconfig.json`
  is a solution file with `"files": []`, so `npx tsc --noEmit` type-checked
  nothing and always passed — which is how a `base_dir` reference that no longer
  existed survived a green check. The command is now `npm run typecheck`
  (`tsc -b`), and CI gained a `frontend` job running vitest and the SPA build;
  neither had ever run there.
- **Esc in the run history could desynchronise from the backdrop.** Its handler
  read the step-back function from a ref written during render; it is now a
  `useCallback` the effect depends on directly.
- **Detection runs produced no plots and no checkpoint.** Ultralytics resolves a
  relative `project` path under its own `runs_dir`, so every artifact landed in
  `runs/detect/outputs/...` and the real run directory held only `data.yaml` and
  `run.json` — which is why every post-training action on a detection run
  reported a missing `best.pt`. The path is now absolute, and the run collects
  both confusion matrices, all four Box curves and the validation prediction
  sample ([ADR-079](docs/dev/DECISIONS.md)).
- **Custom-task runs showed no plots** although the engine was drawing one:
  `run.json` hardcoded `graphics: []`, orphaning the primary-metric curve on
  disk. It is now declared, alongside a train-loss curve
  ([ADR-079](docs/dev/DECISIONS.md)).

## [0.2.0] — 2026-08-03

> Tagged locally and superseded before it was published; 0.3.0 is the first
> release after 0.1.0 to reach PyPI. The entries below shipped as part of it.

### Added

- **Bootstrap confidence intervals on a single run's test metrics.** Every
  classification run reports `0.8734 [0.8412, 0.9021]` instead of a bare number,
  written to `run.json` as `metric_cis` and shown in the result tiles, the
  run-detail panel and the model card. Always on — the metrics are recomputed
  with vectorized arithmetic (700x faster than one sklearn call per resample,
  pinned against sklearn to 1e-16), so it costs ~0.02 s and needs no knob
  ([ADR-074](docs/dev/DECISIONS.md)).
- **The same intervals for regression, segmentation and anomaly** — MSE/RMSE/MAE/R²,
  mIoU/Dice/pixel-accuracy, AUROC/F1. The image is always the resampling unit,
  never the smaller thing inside it: segmentation sums per-image confusion
  matrices rather than resampling pixels, which would report an interval far
  tighter than the evidence supports ([ADR-076](docs/dev/DECISIONS.md)).
- **A training queue.** A second submission no longer gets a 409 — it lines up and
  starts on its own when the GPU frees, so an evening's experiments can be
  submitted and left. `GET /api/queue` lists what is waiting, a not-yet-started
  job can be dropped, and the bottom bar shows `⧗ fila N` with a panel
  ([ADR-075](docs/dev/DECISIONS.md)).
- **Test-set diagnostics for every task, not just classification**: predicted-vs-actual
  scatter and residual histogram (regression), per-class IoU and confusion matrix
  (segmentation), score histogram with the decision threshold (anomaly)
  ([ADR-077](docs/dev/DECISIONS.md)).
- **Grad-CAM shows the true class next to the predicted one**, with wrong
  predictions outlined in red. Class names are recovered from the training
  folder and ground truth from each image's parent folder — never guessed: a
  count mismatch shows the index, and an unlabeled folder shows nothing
  ([ADR-077](docs/dev/DECISIONS.md)).

### Fixed

- **The markdown model card returned 500 for every task except classification.**
  It hardcoded the classification epoch columns and formatted each cell with
  `:.4f`, so the `"?"` fallback for a missing key always raised. Columns now come
  from the run's own history ([ADR-077](docs/dev/DECISIONS.md)).
- **Per-run actions crashed on a researcher-defined task's run.** `test`,
  `gradcam`, `batch_predict` and `export_onnx` read `config.task`, which a custom
  run does not have, fell through to the classification path and died rebuilding
  a ResNet. They now answer 400 naming the task
  ([ADR-077](docs/dev/DECISIONS.md)).
- **A custom task whose config used `Literal`, `Path` or any non-builtin
  annotation failed to load** with a confusing Pydantic "is not fully defined"
  error pointing at the user's file. Task modules are now registered in
  `sys.modules` before execution, which is where Pydantic resolves the
  stringified annotations the scaffold generates.
- The install docs recommended `cu121` and never listed `cu128`, walking anyone
  with an RTX 50-series card into a build that imports fine and fails at the
  first kernel launch. The `docker build` example also carried a literal `\n`
  instead of a line continuation.
- **A grid axis could not reach a scheduler's dependent parameters.** Putting
  `step` on the axis while the scalar control still said `none` left `step_size`
  and `gamma` unrendered, so the sweep ran them on defaults with no way to see or
  sweep them. The form now shows the union over the scalar kind and every kind on
  the axis ([ADR-078](docs/dev/DECISIONS.md)).
- **The image viewer covered the plot it was showing.** The caption and close
  button floated over the figure, hiding the strip matplotlib uses for the
  x-axis and legend. They now occupy their own rows, so nothing is covered and
  nothing is cut ([ADR-078](docs/dev/DECISIONS.md)).
- **An unknown preprocessing filter returned 500.** Typing `blur` — the natural
  guess for `gaussian_blur` or `median_blur` — produced a server fault with no
  hint. It is now a 422 that lists every registered filter
  ([ADR-078](docs/dev/DECISIONS.md)).
- **`bump-my-version bump` could never complete**, so the documented one-command
  release (ADR-073) had never once worked: the pytest pre-commit hook ran
  `uv run`, which re-locked because the version had just changed, and pre-commit
  aborted on the modified `uv.lock`. The hook now runs `--frozen`.

### Changed

- **Clicking outside a dialog steps back one level** instead of dismissing the
  whole stack: plot → run detail → history list → closed, with Esc mirroring it.
  The header's × still closes everything at once
  ([ADR-078](docs/dev/DECISIONS.md)).
- A busy server **queues** a submission instead of refusing it with 409. The
  per-endpoint validation errors (422 for a bad config, 404 for an unknown custom
  task) are unchanged and still happen before anything is enqueued
  ([ADR-075](docs/dev/DECISIONS.md)).

## [0.1.0] — 2026-07-29

First public release. Everything below already shipped on `main`; this is the
point at which it becomes a version other people can install and cite.

> **Installed from PyPI as `visionforge-studio`.** The bare `visionforge` name
> is an unrelated project by another author. The import name, the `visionforge`
> CLI command and the project itself are unchanged.

### Tasks

- **Classification** — ResNet 18/34/50/101, EfficientNet B1/B7, VGG 16/19,
  AlexNet, plus any `timm` backbone (ADR-051) or a drop-in custom model
  (ADR-048/049). Binary, multiclass and multilabel.
- **Object detection** — Ultralytics YOLOv8/9/10/11/12/26 and RT-DETR, plus a
  torchvision backend (Faster R-CNN, SSD, RetinaNet) with its own loop
  (ADR-035). Full Ultralytics hyperparameter surface (ADR-040).
- **Image regression** — CSV-manifest datasets, CNN backbone + linear head,
  MSE/RMSE/MAE/R².
- **Semantic segmentation** — DeepLabV3, FCN, LR-ASPP and a hand-rolled U-Net;
  mean IoU, Dice, pixel accuracy, with `ignore_index` respected everywhere.
- **Anomaly detection** — convolutional autoencoder and PatchCore, image-level
  AUROC on an MVTec-style layout.
- **Your own task** — define a whole new task family in one documented Python
  file (`visionforge new-task`), with sweeps, replicates and the live monitor
  for free (ADR-058).

### Strategies

- Single run, K-fold cross-validation (classification, regression,
  segmentation), grid / random / Optuna-TPE sweeps (ADR-052), transfer learning
  (ADR-046/047), model comparison, and multi-seed replicates reporting
  `mean ± 95% CI` (ADR-056).
- **Paired significance testing** (ADR-061) — compares N configurations over
  the *same* seeds, picks and justifies a paired t-test or Wilcoxon, reports
  Cohen's `d_z`, a bootstrap CI of the difference and Holm-Bonferroni
  correction. It refuses to compare runs whose seeds do not line up, and flags
  when the seed count makes significance unreachable, so "not significant" is
  never read as "no effect".
- **Paper-ready output** — every advanced report is also written as a
  `booktabs` LaTeX table with notes stating what each interval covers.

### Reproducibility

- Versioned `run.json` for every run (ADR-013) carrying the full config, seed,
  per-epoch history, `environment` (Python, torch, CUDA, cuDNN, GPU model —
  ADR-057) and a `dataset_fingerprint` (ADR-061), so "same data" is checkable
  rather than assumed.
- `training.deterministic` in **every** task and in the custom-task SDK
  (ADR-062). Detection defaults to `True` to mirror `YOLO.train`; the rest
  default to `False` because pinning cuDNN costs throughput.
- Config `schema_version` with migrations (ADR-039); YAML round-trips between
  the GUI and the CLI.

### Interface

- React SPA served by the same Python process — no separate frontend to run.
- Canonical panel layout across all tasks (ADR-059): experiment name, YAML
  export/import, strategy selector, model, training, dataset stats,
  preprocessing filters and augmentation with live preview.
- History grouped by task family with wrapping filters, multi-select delete and
  run comparison (ADR-063/064); every dropdown is drawn by the app, so no
  operating-system popup breaks the dark theme.
- Datasets is its own surface: one-shot download from torchvision, Roboflow,
  Kaggle or Hugging Face (ADR-055).
- Post-training: per-checkpoint testing on new data, batch prediction to CSV,
  Grad-CAM, ONNX export with a PyTorch-vs-runtime latency benchmark, and
  TensorBoard scalars per run (ADR-054).

### Verification

- `visionforge doctor` — detects GPU/CUDA and prints the exact torch install
  line for the machine (ADR-042).
- `visionforge selftest` — trains every task through the real API on synthetic
  data and asserts the run, the report shape and the live-progress contract
  (ADR-060). Offline, ~90 s, CI-ready.
- A full matrix on **real** datasets (ADR-065) is recorded in
  [`docs/dev/VALIDATION.md`](docs/dev/VALIDATION.md): 21 cases across
  five tasks and five strategies, all passing.
- 1274 backend tests, 102 frontend tests, ruff + mypy clean, gated in CI.

### Fixed in the run-up to this release

- Transfer learning trained correctly but streamed no live progress, leaving
  the GUI's progress bar dead for the whole run (ADR-065).
- Multi-trial strategies (K-fold, sweeps, replicates) emitted no progress
  events, so the bar advanced on wall-clock only.
- Opening the history after a K-fold returned a 500: cross-validation wrote
  timezone-aware timestamps while every other writer used naive local time.
- The preprocessing preview served a stale "final" image from the browser
  cache, one pipeline behind.
- The torchvision detection backend never seeded, so `seed: 42` was a claim
  nothing backed (ADR-062).
- Sweeps and replicates silently accepted a metric no trial reported, ranking
  every trial 0.0 and crowning an arbitrary winner (ADR-060).
- Replicated comparison ranked descending regardless of metric direction, so a
  MAE of 4.02 beat a MAE of 0.99 (ADR-061).

[Unreleased]: https://github.com/marcus-vreis/VisionForge/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/marcus-vreis/VisionForge/releases/tag/v0.1.0

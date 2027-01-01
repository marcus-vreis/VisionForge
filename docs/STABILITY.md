# Stability of `run.json`, `user_tasks/` and `user_models/`

What a researcher can rely on across releases: the record every run writes (`run.json`) and the files of their own that VisionForge loads (`user_tasks/`, `user_models/`). The promise covers exactly what the tests hold, no more; the gaps are listed below. It does not cover the configuration schema (versioned by `schema_version`, ADR-039) or the HTTP API. For the configuration, what the tests hold is narrower: the example configs shipped by every tag from `v0.1.0` to `v0.24.0` load in the current schema and keep every value they wrote (`tests/utils/test_config_migration_from_releases.py`); a field the file leaves out takes the current default. Decision record: ADR-275 in [`docs/dev/DECISIONS.md`](dev/DECISIONS.md); field-by-field inventory: [`docs/dev/DOMAIN.md`](dev/DOMAIN.md).

## The rule

- **Within a major release line (1.x, then 2.x):** a field may be **added** in a minor release, with a CHANGELOG entry. Removing a field, renaming it or changing its JSON type happens **only in a major release**.
- **Before `1.0.0`** the guides' rule still applies: such a change can land in a minor `0.x` release, never in a patch, always with a CHANGELOG entry under "Changed" and an ADR. None is planned.
- A reader must tolerate fields it does not know: adding one is not a break.

## `run.json`

### The version of the record

Every `run.json` written from the release after `0.23.0` on starts with `record_version`, an integer. It names the version of this contract, not of the config inside the record (that is `config.schema_version`).

- It goes up **only** with a change that breaks the contract (a field removed, renamed or given another type), so only in a major release. Adding a field does not move it. Today it is `1`.
- A record **without** `record_version` was written before the field existed and is **version 1**: every reader reads it as before.
- A record whose `record_version` is **newer** than the build reading it is **refused** with a message that names both versions and says to upgrade, never read as if it were the older contract. The History leaves it out of the list and logs why; the run page, `visionforge reproduce`, the bundle export and import, the GitHub, DVC, Zenodo and Hugging Face Hub packages, the tracker export and its retry, exporter plugins, resume, testing a saved model, Grad-CAM, batch prediction, ONNX export, the label-suspects check, a group tagging its children and the dataset-cleanup note all refuse it. A value that is not a positive integer is refused the same way.

### What is guaranteed

The fields that `tests/core/test_run_json_contract.py` holds (the list is `tests/core/run_json_spec.py`, repeated in `docs/dev/DOMAIN.md`):

- Each top-level field of a run record and of a group record, with its JSON type. A field marked "every run" is always written; an optional one (`user_code`, `metric_cis`, `group_id`, `group_kind`, `fold`, `origin`, `error`, `transfer_learning`) has that type when present. `dataset_cleanup` is the exception: it is written only by the server mode, which is experimental and outside the `1.0.0` criteria, and its server-only keys are not covered (ADR-274). The tests still hold its type.
- Inside the record, the names the readers look up: `config.schema_version`, `config.task`, `config.model.name`, `config.training.seed` and `config.training.epochs`; per task, the metric names of `metrics` and the per-epoch names of `history` (`METRICS_REQUIRED`, `HISTORY_REQUIRED`); the keys `python`, `platform`, `torch`, `torchvision`, `numpy` and `visionforge` of `environment`; `digest`, `method`, `n_files`, `total_bytes` and `root` of `dataset_fingerprint`; `model`, `graphics` and `report` of `artifacts`; the `user_code` block (ADR-266).
- The `group` section of each group kind (replicates, K-fold, paired comparison, sweep) and the keys of each child, including the K-fold's `select_on`, `shuffle` and `fold_seed` (ADR-268) and each fold's `train_size` and `val_size` (ADR-287; a K-fold written between ADR-268 and ADR-287 has no sizes and is still reproduced).
- `metric_cis`, when a task writes it: one entry per metric (`metric`, `value`, `ci_low`, `ci_high`, `confidence`, `n_resamples`, `n_samples`) for classification, regression, segmentation and anomaly, absent when the test split has fewer than 20 images (`tests/core/test_run_json_rare_fields.py`, `tests/core/test_run_json_gap_fields.py`). Detection has none in the run record; with the torchvision backend its intervals sit inside the `metrics` of a `tests[]` entry, and with Ultralytics there are none.
- Each entry of `tests[]`, as `POST /api/runs/<id>/test` appends it: `test_id`, `label`, `base_dir`, `timestamp`, `metrics` and `artifacts`, with the metric names of each task (`tests/core/test_run_json_gap_fields.py`). For detection those are `map50` with torchvision and `map50` and `map50_95` with Ultralytics.
- The record of the Ultralytics detection backend, trained for one epoch from the architecture file (`tests/core/test_run_json_yolo_and_trackers.py`): the same fields as torchvision, with a number in every detection name of `metrics` and `history` (torchvision leaves `null` in the ones it does not measure).
- `artifacts.onnx`, when present: a string, the absolute path of the file the ONNX export of an Ultralytics run wrote (same test file). A later export replaces it. The ONNX export of the other tasks leaves no field in the record, and torchvision detection has no ONNX export. The run page receives the path; the model card does not show it; the bundle and the GitHub, Zenodo and Hub packages do not carry the file, so an imported run has `artifacts.onnx` as `null`.
- The MLflow, W&B and Comet trackers read `config` and `history` of the records every task writes (same test file). Each finite number of a `history` row is sent under its own name, except `train_loss`, `val_loss`, `train_accuracy` and `val_accuracy`, which go as `loss/train`, `loss/val`, `accuracy/train` and `accuracy/val`. W&B and Comet also get the final `metrics`: only the known names for a built-in task, every finite number under a plain name for a custom one, told apart by `task`. MLflow does not read the final `metrics`; it attaches the whole `run.json`. The parameters leave out the names that suggest a secret or a path, and every text in which a local path is recognized (`tests/core/test_tracking_privacy.py` lists the forms). `status` and `stopped` decide whether the run is closed as finished, stopped or failed (`tests/core/test_run_trackers_tasks.py`). The other side of the call is a stand-in: see the gaps.
- Real records of earlier releases go through every reader: `0.14.0` (classification, public form), `0.17.0` (classification, one finished and one stopped by the user), `0.18.2` (classification, segmentation, detection) and `0.23.0` (classification, public form).

### What is not guaranteed

- The values: numbers, paths, timestamps, the order of keys or of list items.
- Keys of `environment` and of `dataset_fingerprint` beyond the ones above; their content changed over time and is not dated by release.
- Anything the readers do not look up inside `config`: the config follows its own `schema_version`.
- The derived files: the public `run.json` of the GitHub, DVC and Zenodo packages (the record with local paths reduced to names and addresses without user and password, ADR-174) follows this page, but the Hub package's `run.json` is a metrics projection with its own `export_format`.

### Gaps: what the tests do not show

- **Old records.** Git holds real records written by `0.14.0`, `0.17.0`, `0.18.2` and `0.23.0` only. The `0.14.0` ones say `unknown` in `environment.visionforge`; the version comes from the reports of the study that ran them, and they were written after the `v0.14.0` tag and before `v0.15.0`. There is none of regression or anomaly from an earlier release, none of any task from `0.1.0` to `0.13.0`, from `0.15.0`, `0.16.0`, `0.18.0` or `0.18.1`, or from `0.19.0` to `0.22.3`, and no old group record (replicates, K-fold, comparison, sweep). Records of those releases have no `record_version` and are read as version 1, but no fixture proves that each one reads.
- **Not exercised:** `dataset_cleanup` is exercised through its writer and the run page, not through a server-mode job end to end. The real `mlflow`, `wandb` and `comet_ml` clients are not run: they are optional extras that the test environment does not install, and W&B and Comet need an account and the network. The tests put an in-memory stand-in in their place, so they show what VisionForge reads and sends, not that the service accepts it. Ultralytics is trained from its architecture file on `yolo11n` only: a start from pretrained weights needs a download, and no K-fold or other group of Ultralytics runs is recorded here.
- The inventory is checked on the platform the suite runs on.

## `user_tasks/` and `user_models/`

### What is guaranteed

What `tests/tasks/test_task_api_contract.py` and `tests/tasks/test_user_surface_contract.py` hold:

- The four hooks of `TaskSpec` (`build_model(cfg)`, `build_loaders(cfg)`, `compute_loss(model, batch, cfg)`, `compute_metrics(model, loader, cfg)`), the optional Level 2 `run(cfg, ctx)`, the `Config` class variable, the fields of `BaseTaskConfig`, the keyword-only arguments of `register_task`, the fields of `TaskInfo` and the members of `TaskRunContext` (`run_dir`, `device`, `device_label`, `emit`, `save_checkpoint`), with their names, kinds and defaults.
- `@register_model("name")` on a function that takes one `int` and returns an `nn.Module`, and `build_custom_model(name, *, num_outputs, user_models_dir=None)`.
- The names the guides import from the package.
- What `visionforge new-task <key>` writes, flat and with `--package`, loads from `./user_tasks/` and trains. So do the two generations of that file in git (`v0.1.0`, `v0.9.0`), the example task shipped since `v0.1.0` and the example model, which trains classification and regression.
- A Level 2 `run` (`tests/tasks/test_user_surface_gaps.py`) and a `user_models/` model in segmentation (same file) train for one epoch on the CPU and leave a record the History, the run page, the model card and the bundle read; the record names the researcher's file in `user_code`.

### What is not guaranteed

The engine's internals and anything not listed above: they can change in any release. There is no API version number to check; the CHANGELOG is the signal.

### Gaps

No template generates a Level 2 `run`; the test writes one by hand. `artifacts.model` of a Level 2 record names the checkpoint `ctx.save_checkpoint` wrote (`best_model.pth` if the `run` saved that name, else the last one saved), in the same form as every other task, and is `null` when the `run` saved none (ADR-276).

---

# Português (pt-BR)

# Estabilidade do `run.json`, de `user_tasks/` e de `user_models/`

No que o pesquisador pode confiar de uma versão para outra: o registro que toda execução grava (`run.json`) e os arquivos dele que o VisionForge carrega (`user_tasks/`, `user_models/`). A promessa cobre exatamente o que os testes sustentam, nada além; as lacunas estão listadas abaixo. Não cobre o schema de configuração (versionado por `schema_version`, ADR-039) nem a API HTTP. Para a configuração, o que os testes sustentam é mais estreito: as configs de exemplo distribuídas por toda tag de `v0.1.0` a `v0.24.0` carregam no schema atual e mantêm todo valor que escreveram (`tests/utils/test_config_migration_from_releases.py`); um campo que o arquivo omite recebe o padrão atual. Registro da decisão: ADR-275 em [`docs/dev/DECISIONS.md`](dev/DECISIONS.md); inventário campo a campo: [`docs/dev/DOMAIN.md`](dev/DOMAIN.md).

## A regra

- **Dentro de uma linha de versão major (1.x, depois 2.x):** um campo pode ser **acrescentado** numa versão minor, com entrada no CHANGELOG. Remover um campo, renomeá-lo ou trocar o tipo JSON dele acontece **só numa versão major**.
- **Antes da `1.0.0`** vale a regra dos guias: uma mudança dessas pode entrar numa versão minor `0.x`, nunca num patch, sempre com entrada em "Changed" no CHANGELOG e um ADR. Nenhuma está prevista.
- Quem lê precisa tolerar campos que não conhece: acrescentar um não é quebra.

## `run.json`

### A versão do registro

Todo `run.json` gravado a partir da versão seguinte à `0.23.0` começa com `record_version`, um inteiro. Ele dá a versão deste contrato, não da config dentro do registro (essa é a `config.schema_version`).

- Ele sobe **só** com uma mudança que quebra o contrato (campo removido, renomeado ou com outro tipo), portanto só numa versão major. Acrescentar um campo não o muda. Hoje ele vale `1`.
- Um registro **sem** `record_version` foi gravado antes de o campo existir e é **versão 1**: todos os leitores o leem como antes.
- Um registro cujo `record_version` é **mais novo** que a versão do VisionForge que o lê é **recusado** com uma mensagem que diz as duas versões e pede para atualizar; nunca é lido como se fosse o contrato antigo. O Histórico o deixa fora da lista e registra o motivo no log; a página da execução, o `visionforge reproduce`, a exportação e a importação de bundle, os pacotes de GitHub, DVC, Zenodo e Hugging Face Hub, a exportação para os trackers e a nova tentativa dela, os plugins de exportação, a retomada, o teste de um modelo salvo, o Grad-CAM, a predição em lote, a exportação ONNX, a busca de rótulos suspeitos, o grupo ao marcar os filhos e o registro de limpeza de dataset o recusam. Um valor que não é inteiro positivo é recusado do mesmo jeito.

### O que é garantido

Os campos que `tests/core/test_run_json_contract.py` sustenta (a lista está em `tests/core/run_json_spec.py` e repetida em `docs/dev/DOMAIN.md`):

- Cada campo de primeiro nível de um registro de execução e de um registro de grupo, com o tipo JSON. Um campo marcado "toda execução" é sempre gravado; um opcional (`user_code`, `metric_cis`, `group_id`, `group_kind`, `fold`, `origin`, `error`, `transfer_learning`) tem esse tipo quando aparece. A exceção é o `dataset_cleanup`: só o modo servidor o grava, e esse modo é experimental e fica fora dos critérios da `1.0.0`, com as chaves só dele fora da garantia (ADR-274). Os testes seguem segurando o tipo dele.
- Dentro do registro, os nomes que os leitores consultam: `config.schema_version`, `config.task`, `config.model.name`, `config.training.seed` e `config.training.epochs`; por tarefa, os nomes de métrica de `metrics` e os nomes por época de `history` (`METRICS_REQUIRED`, `HISTORY_REQUIRED`); as chaves `python`, `platform`, `torch`, `torchvision`, `numpy` e `visionforge` de `environment`; `digest`, `method`, `n_files`, `total_bytes` e `root` de `dataset_fingerprint`; `model`, `graphics` e `report` de `artifacts`; o bloco `user_code` (ADR-266).
- A seção `group` de cada tipo de grupo (réplicas, K-fold, comparação pareada, sweep) e as chaves de cada filho, inclusive `select_on`, `shuffle` e `fold_seed` do K-fold (ADR-268) e o `train_size` e o `val_size` de cada fold (ADR-287; um K-fold gravado entre o ADR-268 e o ADR-287 não tem os tamanhos e segue reproduzível).
- O `metric_cis`, quando a tarefa o grava: uma entrada por métrica (`metric`, `value`, `ci_low`, `ci_high`, `confidence`, `n_resamples`, `n_samples`) na classificação, regressão, segmentação e anomalia, ausente quando o split de teste tem menos de 20 imagens (`tests/core/test_run_json_rare_fields.py`, `tests/core/test_run_json_gap_fields.py`). A detecção não tem o bloco no registro da execução; com o backend torchvision os intervalos dela ficam dentro de `metrics` de uma entrada de `tests[]`, e com o Ultralytics não há intervalos.
- Cada entrada de `tests[]`, como o `POST /api/runs/<id>/test` a acrescenta: `test_id`, `label`, `base_dir`, `timestamp`, `metrics` e `artifacts`, com os nomes de métrica de cada tarefa (`tests/core/test_run_json_gap_fields.py`). Na detecção eles são `map50` com o torchvision e `map50` e `map50_95` com o Ultralytics.
- O registro do backend Ultralytics da detecção, treinado por uma época a partir do arquivo de arquitetura (`tests/core/test_run_json_yolo_and_trackers.py`): os mesmos campos do torchvision, com um número em cada nome de detecção de `metrics` e `history` (o torchvision deixa `null` nos que não mede).
- O `artifacts.onnx`, quando aparece: uma string, o caminho absoluto do arquivo que a exportação ONNX de uma execução Ultralytics gravou (mesmo arquivo de teste). Uma exportação posterior o substitui. A exportação ONNX das outras tarefas não deixa campo no registro, e a detecção com torchvision não tem exportação ONNX. A página da execução recebe o caminho; o cartão do modelo não o mostra; o bundle e os pacotes de GitHub, Zenodo e Hub não levam o arquivo, então uma execução importada tem `artifacts.onnx` como `null`.
- Os trackers MLflow, W&B e Comet leem `config` e `history` dos registros que cada tarefa grava (mesmo arquivo de teste). Cada número finito de uma linha de `history` é enviado com o próprio nome, exceto `train_loss`, `val_loss`, `train_accuracy` e `val_accuracy`, que vão como `loss/train`, `loss/val`, `accuracy/train` e `accuracy/val`. O W&B e o Comet também recebem as `metrics` finais: só os nomes conhecidos numa tarefa embutida, todo número finito com nome simples numa tarefa própria, e é o `task` que distingue as duas. O MLflow não lê as `metrics` finais; ele anexa o `run.json` inteiro. Ficam fora dos parâmetros os nomes que sugerem segredo ou caminho e todo texto em que um caminho local é reconhecido (`tests/core/test_tracking_privacy.py` lista as formas). `status` e `stopped` decidem se a execução é fechada como concluída, interrompida ou com falha (`tests/core/test_run_trackers_tasks.py`). Do outro lado da chamada há um substituto: veja as lacunas.
- Registros reais de versões anteriores passam por todos os leitores: `0.14.0` (classificação, forma pública), `0.17.0` (classificação, uma concluída e uma parada pelo usuário), `0.18.2` (classificação, segmentação, detecção) e `0.23.0` (classificação, forma pública).

### O que não é garantido

- Os valores: números, caminhos, horários, a ordem das chaves ou dos itens de lista.
- Chaves de `environment` e de `dataset_fingerprint` além das citadas; o conteúdo delas mudou com o tempo e não é datado por versão.
- O que os leitores não consultam dentro de `config`: a config segue a própria `schema_version`.
- Os arquivos derivados: o `run.json` público dos pacotes de GitHub, DVC e Zenodo (o registro com os caminhos locais reduzidos ao nome e os endereços sem usuário nem senha, ADR-174) segue esta página, mas o `run.json` do pacote do Hub é uma projeção de métricas com `export_format` próprio.

### Lacunas: o que os testes não mostram

- **Registros antigos.** O git só tem registros reais gravados pela `0.14.0`, pela `0.17.0`, pela `0.18.2` e pela `0.23.0`. Os da `0.14.0` dizem `unknown` em `environment.visionforge`; a versão vem dos relatórios do estudo que os rodou, e eles foram gravados depois da tag `v0.14.0` e antes da `v0.15.0`. Não há nenhum de regressão ou anomalia de versão anterior, nenhum de tarefa alguma de `0.1.0` a `0.13.0`, da `0.15.0`, da `0.16.0`, da `0.18.0`, da `0.18.1` ou de `0.19.0` a `0.22.3`, e nenhum registro de grupo antigo (réplicas, K-fold, comparação, sweep). Os registros dessas versões não têm `record_version` e são lidos como versão 1, mas nenhuma fixture prova que cada um é lido.
- **Não exercitados:** o `dataset_cleanup` é exercitado pelo gravador e pela página da execução, não por um job do modo servidor de ponta a ponta. Os clientes reais `mlflow`, `wandb` e `comet_ml` não são executados: são extras opcionais que o ambiente de testes não instala, e o W&B e o Comet exigem conta e rede. Os testes põem um substituto em memória no lugar deles, então mostram o que o VisionForge lê e envia, não que o serviço aceita. O Ultralytics é treinado só a partir do arquivo de arquitetura do `yolo11n`: começar de pesos pré-treinados exige download, e nenhum K-fold ou outro grupo de execuções Ultralytics é gravado aqui.
- O inventário é conferido na plataforma em que a suíte roda.

## `user_tasks/` e `user_models/`

### O que é garantido

O que `tests/tasks/test_task_api_contract.py` e `tests/tasks/test_user_surface_contract.py` sustentam:

- Os quatro hooks do `TaskSpec` (`build_model(cfg)`, `build_loaders(cfg)`, `compute_loss(model, batch, cfg)`, `compute_metrics(model, loader, cfg)`), o `run(cfg, ctx)` opcional do Nível 2, a variável de classe `Config`, os campos de `BaseTaskConfig`, os parâmetros nomeados de `register_task`, os campos de `TaskInfo` e os membros de `TaskRunContext` (`run_dir`, `device`, `device_label`, `emit`, `save_checkpoint`), com nomes, tipos e valores padrão.
- `@register_model("nome")` numa função que recebe um `int` e devolve um `nn.Module`, e `build_custom_model(name, *, num_outputs, user_models_dir=None)`.
- Os nomes que os guias importam do pacote.
- O que `visionforge new-task <chave>` grava, plano e com `--package`, carrega de `./user_tasks/` e treina. O mesmo vale para as duas gerações desse arquivo no git (`v0.1.0`, `v0.9.0`), para a tarefa de exemplo entregue desde a `v0.1.0` e para o modelo de exemplo, que treina classificação e regressão.
- Um `run` de Nível 2 (`tests/tasks/test_user_surface_gaps.py`) e um modelo de `user_models/` em segmentação (mesmo arquivo) treinam uma época na CPU e deixam um registro que o Histórico, a página da execução, o cartão do modelo e o bundle leem; o registro nomeia o arquivo do pesquisador em `user_code`.

### O que não é garantido

O interior do motor e tudo o que não está listado acima: pode mudar em qualquer versão. Não há número de versão da API para consultar; o CHANGELOG é o aviso.

### Lacunas

Nenhum template gera um `run` de Nível 2; o teste escreve um à mão. O `artifacts.model` de um registro de Nível 2 nomeia o checkpoint que `ctx.save_checkpoint` gravou (`best_model.pth` se o `run` salvou esse nome, senão o último salvo), na mesma forma das demais tarefas, e é `null` quando o `run` não salvou nenhum (ADR-276).

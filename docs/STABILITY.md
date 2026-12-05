# Stability of `run.json`, `user_tasks/` and `user_models/`

What a researcher can rely on across releases: the record every run writes (`run.json`) and the files of their own that VisionForge loads (`user_tasks/`, `user_models/`). The promise covers exactly what the tests hold, no more; the gaps are listed below. It does not cover the configuration schema (versioned by `schema_version`, ADR-039) or the HTTP API. Decision record: ADR-275 in [`docs/dev/DECISIONS.md`](dev/DECISIONS.md); field-by-field inventory: [`docs/dev/DOMAIN.md`](dev/DOMAIN.md).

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

- Each top-level field of a run record and of a group record, with its JSON type. A field marked "every run" is always written; an optional one (`user_code`, `metric_cis`, `group_id`, `origin`, `error`, `transfer_learning`) has that type when present. `dataset_cleanup` is the exception: it is written only by the server mode, which is experimental and outside the `1.0.0` criteria, and its server-only keys are not covered (ADR-274). The tests still hold its type.
- Inside the record, the names the readers look up: `config.schema_version`, `config.task`, `config.model.name`, `config.training.seed` and `config.training.epochs`; per task, the metric names of `metrics` and the per-epoch names of `history` (`METRICS_REQUIRED`, `HISTORY_REQUIRED`); the keys `python`, `platform`, `torch`, `torchvision`, `numpy` and `visionforge` of `environment`; `digest`, `method`, `n_files`, `total_bytes` and `root` of `dataset_fingerprint`; `model`, `graphics` and `report` of `artifacts`; the `user_code` block (ADR-266).
- The `group` section of each group kind (replicates, K-fold, paired comparison, sweep) and the keys of each child, including the K-fold's `select_on`, `shuffle` and `fold_seed` (ADR-268).
- Real records of earlier releases go through every reader: `0.18.2` (classification, segmentation, detection) and `0.22.0` (classification, public form).

### What is not guaranteed

- The values: numbers, paths, timestamps, the order of keys or of list items.
- Keys of `environment` and of `dataset_fingerprint` beyond the ones above; their content changed over time and is not dated by release.
- Anything the readers do not look up inside `config`: the config follows its own `schema_version`.
- The derived files: the public `run.json` of the GitHub, DVC and Zenodo packages (the record with local paths reduced to names, ADR-174) follows this page, but the Hub package's `run.json` is a metrics projection with its own `export_format`.

### Gaps: what the tests do not show

- **Old records.** Git holds real records only from `0.18.2` and `0.22.0`. There is none of regression or anomaly from an earlier release, none from `0.1.0` to `0.18.1`, and no old group record (replicates, K-fold, comparison, sweep). Records of those releases have no `record_version` and are read as version 1, but no fixture proves that each one reads.
- **Not exercised:** `metric_cis` is written and read only for classification (`tests/core/test_run_json_rare_fields.py`, a 20-image test split); the other tasks' intervals are not. `dataset_cleanup` is exercised through its writer and the run page, not through a server-mode job end to end. The `tests[]` entries that `POST /api/runs/<id>/test` appends, `artifacts.onnx`, the Ultralytics detection backend, the MLflow, W&B and Comet trackers, a Level 2 `run` and a `user_models/` model in segmentation are not trained or run by these tests.
- The inventory is checked on the platform the suite runs on.

## `user_tasks/` and `user_models/`

### What is guaranteed

What `tests/tasks/test_task_api_contract.py` and `tests/tasks/test_user_surface_contract.py` hold:

- The four hooks of `TaskSpec` (`build_model(cfg)`, `build_loaders(cfg)`, `compute_loss(model, batch, cfg)`, `compute_metrics(model, loader, cfg)`), the optional Level 2 `run(cfg, ctx)`, the `Config` class variable, the fields of `BaseTaskConfig`, the keyword-only arguments of `register_task`, the fields of `TaskInfo` and the members of `TaskRunContext` (`run_dir`, `device`, `device_label`, `emit`, `save_checkpoint`), with their names, kinds and defaults.
- `@register_model("name")` on a function that takes one `int` and returns an `nn.Module`, and `build_custom_model(name, *, num_outputs, user_models_dir=None)`.
- The names the guides import from the package.
- What `visionforge new-task <key>` writes, flat and with `--package`, loads from `./user_tasks/` and trains. So do the two generations of that file in git (`v0.1.0`, `v0.9.0`), the example task shipped since `v0.1.0` and the example model, which trains classification and regression.

### What is not guaranteed

The engine's internals and anything not listed above: they can change in any release. There is no API version number to check; the CHANGELOG is the signal.

### Gaps

A `user_models/` model in segmentation and a Level 2 `run` are not trained by these tests, and no template generates a Level 2 `run`.

---

# Português (pt-BR)

# Estabilidade do `run.json`, de `user_tasks/` e de `user_models/`

No que o pesquisador pode confiar de uma versão para outra: o registro que toda execução grava (`run.json`) e os arquivos dele que o VisionForge carrega (`user_tasks/`, `user_models/`). A promessa cobre exatamente o que os testes sustentam, nada além; as lacunas estão listadas abaixo. Não cobre o schema de configuração (versionado por `schema_version`, ADR-039) nem a API HTTP. Registro da decisão: ADR-275 em [`docs/dev/DECISIONS.md`](dev/DECISIONS.md); inventário campo a campo: [`docs/dev/DOMAIN.md`](dev/DOMAIN.md).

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

- Cada campo de primeiro nível de um registro de execução e de um registro de grupo, com o tipo JSON. Um campo marcado "toda execução" é sempre gravado; um opcional (`user_code`, `metric_cis`, `group_id`, `origin`, `error`, `transfer_learning`) tem esse tipo quando aparece. A exceção é o `dataset_cleanup`: só o modo servidor o grava, e esse modo é experimental e fica fora dos critérios da `1.0.0`, com as chaves só dele fora da garantia (ADR-274). Os testes seguem segurando o tipo dele.
- Dentro do registro, os nomes que os leitores consultam: `config.schema_version`, `config.task`, `config.model.name`, `config.training.seed` e `config.training.epochs`; por tarefa, os nomes de métrica de `metrics` e os nomes por época de `history` (`METRICS_REQUIRED`, `HISTORY_REQUIRED`); as chaves `python`, `platform`, `torch`, `torchvision`, `numpy` e `visionforge` de `environment`; `digest`, `method`, `n_files`, `total_bytes` e `root` de `dataset_fingerprint`; `model`, `graphics` e `report` de `artifacts`; o bloco `user_code` (ADR-266).
- A seção `group` de cada tipo de grupo (réplicas, K-fold, comparação pareada, sweep) e as chaves de cada filho, inclusive `select_on`, `shuffle` e `fold_seed` do K-fold (ADR-268).
- Registros reais de versões anteriores passam por todos os leitores: `0.18.2` (classificação, segmentação, detecção) e `0.22.0` (classificação, forma pública).

### O que não é garantido

- Os valores: números, caminhos, horários, a ordem das chaves ou dos itens de lista.
- Chaves de `environment` e de `dataset_fingerprint` além das citadas; o conteúdo delas mudou com o tempo e não é datado por versão.
- O que os leitores não consultam dentro de `config`: a config segue a própria `schema_version`.
- Os arquivos derivados: o `run.json` público dos pacotes de GitHub, DVC e Zenodo (o registro com os caminhos locais reduzidos ao nome, ADR-174) segue esta página, mas o `run.json` do pacote do Hub é uma projeção de métricas com `export_format` próprio.

### Lacunas: o que os testes não mostram

- **Registros antigos.** O git só tem registros reais do `0.18.2` e do `0.22.0`. Não há nenhum de regressão ou anomalia de versão anterior, nenhum de `0.1.0` a `0.18.1`, e nenhum registro de grupo antigo (réplicas, K-fold, comparação, sweep). Os registros dessas versões não têm `record_version` e são lidos como versão 1, mas nenhuma fixture prova que cada um é lido.
- **Não exercitados:** o `metric_cis` é gravado e lido só na classificação (`tests/core/test_run_json_rare_fields.py`, com split de teste de 20 imagens); os intervalos das outras tarefas não. O `dataset_cleanup` é exercitado pelo gravador e pela página da execução, não por um job do modo servidor de ponta a ponta. As entradas de `tests[]` que o `POST /api/runs/<id>/test` acrescenta, o `artifacts.onnx`, o backend Ultralytics da detecção, os trackers MLflow, W&B e Comet, um `run` de Nível 2 e um modelo de `user_models/` em segmentação não são treinados nem executados por esses testes.
- O inventário é conferido na plataforma em que a suíte roda.

## `user_tasks/` e `user_models/`

### O que é garantido

O que `tests/tasks/test_task_api_contract.py` e `tests/tasks/test_user_surface_contract.py` sustentam:

- Os quatro hooks do `TaskSpec` (`build_model(cfg)`, `build_loaders(cfg)`, `compute_loss(model, batch, cfg)`, `compute_metrics(model, loader, cfg)`), o `run(cfg, ctx)` opcional do Nível 2, a variável de classe `Config`, os campos de `BaseTaskConfig`, os parâmetros nomeados de `register_task`, os campos de `TaskInfo` e os membros de `TaskRunContext` (`run_dir`, `device`, `device_label`, `emit`, `save_checkpoint`), com nomes, tipos e valores padrão.
- `@register_model("nome")` numa função que recebe um `int` e devolve um `nn.Module`, e `build_custom_model(name, *, num_outputs, user_models_dir=None)`.
- Os nomes que os guias importam do pacote.
- O que `visionforge new-task <chave>` grava, plano e com `--package`, carrega de `./user_tasks/` e treina. O mesmo vale para as duas gerações desse arquivo no git (`v0.1.0`, `v0.9.0`), para a tarefa de exemplo entregue desde a `v0.1.0` e para o modelo de exemplo, que treina classificação e regressão.

### O que não é garantido

O interior do motor e tudo o que não está listado acima: pode mudar em qualquer versão. Não há número de versão da API para consultar; o CHANGELOG é o aviso.

### Lacunas

Um modelo de `user_models/` em segmentação e um `run` de Nível 2 não são treinados por esses testes, e nenhum template gera um `run` de Nível 2.

# Roadmap

VisionForge is below `1.0.0`: the configuration schema and the HTTP API may still change between minor releases, while `schema_version` migrations keep exported YAML files working. This document summarizes what is already on `development` for the next release, what is planned next, and what defines `1.0.0`, without target dates.

- **What already shipped:** [`CHANGELOG.md`](../CHANGELOG.md)
- **Architectural and statistical decisions (ADRs):** [`docs/dev/DECISIONS.md`](dev/DECISIONS.md)
- **Active backlog and open issues:** [`docs/dev/BACKLOG.md`](dev/BACKLOG.md) and [GitHub Issues](https://github.com/marcus-vreis/VisionForge/issues)
- **Superseded pre-0.2 plan (historical):** [`docs/archive/ROADMAP.md`](archive/ROADMAP.md)

## On `development` (next release)

- **Reproduction of researcher-defined tasks:** `visionforge reproduce` also takes the single run or replicate group of a task from `user_tasks/`, with the same verdict; the task's code comes from the reproducer's own `user_tasks/`, since a bundle carries no code (ADR-259).
- **Reproduction of a paired comparison:** `visionforge reproduce` re-trains every variant of a paired comparison on one seed they all finished and judges each pair's difference against the prediction interval of one paired difference, with a Bonferroni split over the pairs (ADR-260).
- **Reproduction of a sweep:** `visionforge reproduce` re-trains the winner of a sweep on its seed and reports the delta of the metrics the trials were ranked by, with no verdict: a sweep records no spread between seeds to judge it by (ADR-267).
- **Detection K-fold:** in the GUI (`POST /api/detection/cv`) and in `visionforge run` (`strategy.kind: cv`); the folds divide the train images, one YOLO tree per fold, with both backends (ADR-270). Anomaly has no K-fold by decision: its training split holds normal images only (ADR-269).
- **Reproduction of a K-fold:** `visionforge reproduce` re-runs a regression, segmentation or detection K-fold on its recorded folds and judges its mean by a Nadeau–Bengio corrected prediction interval, marked provisional; the K-fold group now records `select_on`, `shuffle` and `fold_seed`, and an older K-fold bundle exits 2 (ADR-268).
- **Reproduction of classification K-folds and sweeps:** `visionforge reproduce` also takes the classification blocks `cross_validation` (by the K-fold rule, ADR-271) and `grid_search`, `random_search` and `model_comparison` (by the sweep rule: the winner re-trained on its seed, the delta of the numbers the search recorded, no verdict; ADR-273).

`0.22.0` shipped everything that was listed here, and four items that were under "Planned next": the paired comparison in the GUI for the five task families, `ultralytics` as the optional `detection` extra, the guaranteed offline mode (`--offline`) and the Apple Silicon GPU (`mps`: `device.kind: mps` is accepted, the default `cuda` falls back to it before the CPU, and it stays experimental because it was never validated on a real Mac). `0.22.2` shipped `visionforge reproduce` for a single run and for a replicate group, judged against the group's 95% prediction interval for one new seed (ADR-210). `0.23.0` reverted the `detection` extra: Ultralytics is a required dependency again and the extra stays, empty, so saved install lines keep working (ADR-243). The full list is in the [`CHANGELOG.md`](../CHANGELOG.md).

## Server mode (experimental)

The multi-user server mode (`visionforge gui --server`, issue 352) is in development and experimental, meant for a known group such as a lab or a class, and outside the criteria for `1.0.0`: the freeze of the HTTP API and of `run.json` does not cover its server-only routes and keys. What it does and does not do is in [`docs/gui/servidor.md`](gui/servidor.md); the decision is ADR-274.

## Planned next

- Nothing listed for now; the active backlog is in [`docs/dev/BACKLOG.md`](dev/BACKLOG.md).

## Criteria for `1.0.0`

1. **Frozen 1.x contracts:** stable configuration schema (with tested forward migration from all `0.x` versions), stable `run.json` provenance schema, and a versioned stability guarantee for `user_tasks/` and `user_models/`. *Partly met on `development`:* the guarantee is written down ([`docs/STABILITY.md`](STABILITY.md), ADR-275) and covers every `run.json` field the contract tests hold and the `user_tasks/`/`user_models/` names and templates their tests hold; `run.json` carries `record_version` (absent means 1, a newer one is refused). *Not met yet:* no real `run.json` of regression, anomaly or any group kind from an earlier release, none from `0.1.0` to `0.18.1`; `artifacts.onnx` (only the Ultralytics detection export writes it), the Ultralytics backend and the MLflow, W&B and Comet trackers are not exercised; the config migration is tested from real configs of `0.19.0` on only (`tests/utils/test_config_migration_from_releases.py`), not from every `0.x`.
2. **Full strategy parity:** single run, multi-seed replicates, paired variant comparison, hyperparameter sweeps and K-fold cross-validation (where statistically valid) available in both the GUI and `visionforge run` across the five task families. *Met on `development`:* every cell holds on both surfaces (`tests/test_strategy_parity.py`); K-fold is outside "statistically valid" for anomaly only (ADR-269), and detection has it (ADR-270).
3. **Verifiable empirical record:** public `run.json` artifacts and reproducible summaries for the multi-seed variance study and the companion software paper.

---

# Português (pt-BR)

O VisionForge está abaixo da `1.0.0`: o schema de configuração e a API HTTP ainda podem mudar entre versões menores, enquanto a migração por `schema_version` mantém funcionando os arquivos YAML já exportados. Este documento resume o que já está na branch `development` para a próxima release, o que vem a seguir e os critérios para a `1.0.0`, sem prazos prometidos.

- **O que já saiu em cada versão:** [`CHANGELOG.md`](../CHANGELOG.md)
- **Decisões de arquitetura e estatística (ADRs):** [`docs/dev/DECISIONS.md`](dev/DECISIONS.md)
- **Backlog ativo e issues abertas:** [`docs/dev/BACKLOG.md`](dev/BACKLOG.md) e [Issues no GitHub](https://github.com/marcus-vreis/VisionForge/issues)
- **Plano inicial pré-0.2 (histórico):** [`docs/archive/ROADMAP.md`](archive/ROADMAP.md)

## Em `development` (próxima release)

- **Reprodução de tarefas definidas pelo pesquisador:** `visionforge reproduce` também aceita a execução única ou o grupo de réplicas de uma tarefa de `user_tasks/`, com o mesmo veredito; o código da tarefa vem do `user_tasks/` de quem reproduz, porque o bundle não carrega código (ADR-259).
- **Reprodução de comparação pareada:** `visionforge reproduce` retreina cada variante de uma comparação pareada numa semente que todas terminaram e julga a diferença de cada par pelo intervalo de predição de uma diferença pareada, com Bonferroni entre os pares (ADR-260).
- **Reprodução de sweep:** `visionforge reproduce` retreina a vencedora de um sweep na semente dela e relata a diferença nas métricas pelas quais as tentativas foram ordenadas, sem veredito: um sweep não registra variação entre sementes para julgá-la (ADR-267).
- **K-fold de detecção:** na GUI (`POST /api/detection/cv`) e em `visionforge run` (`strategy.kind: cv`); os folds dividem as imagens de treino, uma árvore YOLO por fold, com os dois backends (ADR-270). Anomalia não tem K-fold, por decisão: o treino dela só tem imagens normais (ADR-269).
- **Reprodução de K-fold:** `visionforge reproduce` roda de novo um K-fold de regressão, segmentação ou detecção nos folds registrados e julga a média por um intervalo de predição com a correção de Nadeau–Bengio, marcado como provisório; o grupo do K-fold passa a gravar `select_on`, `shuffle` e `fold_seed`, e um bundle de K-fold anterior sai com código 2 (ADR-268).
- **Reprodução de sweep de classificação:** `visionforge reproduce` também aceita os blocos de classificação `grid_search`, `random_search` e `model_comparison`, pela regra do sweep: retreina a vencedora na semente dela e relata a diferença nos números que a busca gravou, sem veredito (ADR-273).

A `0.22.0` levou tudo o que estava listado aqui e quatro itens que estavam em "Próximos passos": a comparação pareada na GUI nas cinco famílias de tarefa, o `ultralytics` como extra opcional `detection`, o modo offline garantido (`--offline`) e a GPU Apple Silicon (`mps`: o `device.kind: mps` é aceito, o `cuda` padrão cai para ela antes da CPU, e ela segue experimental porque nunca foi validada num Mac de verdade). A `0.22.2` levou o `visionforge reproduce` para uma execução única e para um grupo de réplicas, julgado pelo intervalo de predição de 95% do grupo para uma semente nova (ADR-210). A `0.23.0` reverteu o extra `detection`: o Ultralytics volta a ser dependência obrigatória e o extra continua, vazio, para que linhas de instalação salvas sigam funcionando (ADR-243). A lista completa está no [`CHANGELOG.md`](../CHANGELOG.md).

## Modo servidor (experimental)

O modo servidor multiusuário (`visionforge gui --server`, issue 352) está em desenvolvimento e é experimental, para um grupo conhecido como um laboratório ou uma turma, e fica fora dos critérios da `1.0.0`: o congelamento da API HTTP e do `run.json` não cobre as rotas e chaves só do servidor. O que ele faz e não faz está em [`docs/gui/servidor.md`](gui/servidor.md); a decisão é o ADR-274.

## Próximos passos

- Nada listado por enquanto; o backlog ativo está em [`docs/dev/BACKLOG.md`](dev/BACKLOG.md).

## Critérios para a `1.0.0`

1. **Contratos 1.x estáveis:** schema de configuração estável (com migração testada a partir de todas as versões `0.x`), contrato `run.json` estável e garantia explícita de estabilidade para `user_tasks/` e `user_models/`. *Cumprido em parte em `development`:* a garantia está escrita ([`docs/STABILITY.md`](STABILITY.md), ADR-275) e cobre todo campo do `run.json` que os testes de contrato sustentam e os nomes e templates de `user_tasks/`/`user_models/` que os testes deles sustentam; o `run.json` tem `record_version` (ausente vale 1, um mais novo é recusado). *Ainda não cumprido:* nenhum `run.json` real de regressão, anomalia ou de grupo de versão anterior, nenhum de `0.1.0` a `0.18.1`; `artifacts.onnx` (só a exportação da detecção com Ultralytics o grava), o backend Ultralytics e os trackers MLflow, W&B e Comet não são exercitados; a migração da config é testada só a partir de configs reais da `0.19.0` (`tests/utils/test_config_migration_from_releases.py`), não de toda `0.x`.
2. **Paridade completa de estratégias:** treino simples, réplicas multi-semente, comparação pareada entre variantes, buscas de hiperparâmetros e validação cruzada K-fold (onde estatisticamente válida) disponíveis tanto na GUI quanto em `visionforge run` nas cinco tarefas. *Cumprido em `development`:* todas as células valem nas duas superfícies (`tests/test_strategy_parity.py`); o K-fold fica fora de "estatisticamente válida" só na anomalia (ADR-269), e a detecção o tem (ADR-270).
3. **Registro empírico verificável:** artefatos `run.json` públicos e sumários regeneráveis para o estudo de variância entre sementes e o artigo do software.

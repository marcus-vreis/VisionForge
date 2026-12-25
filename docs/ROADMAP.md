# Roadmap

VisionForge is below `1.0.0`: the configuration schema and the HTTP API may still change between minor releases, while `schema_version` migrations keep exported YAML files working. This document summarizes what is already on `development` for the next release, what is planned next, and what defines `1.0.0`, without target dates.

- **What already shipped:** [`CHANGELOG.md`](../CHANGELOG.md)
- **Architectural and statistical decisions (ADRs):** [`docs/dev/DECISIONS.md`](dev/DECISIONS.md)
- **Active backlog and open issues:** [`docs/dev/BACKLOG.md`](dev/BACKLOG.md) and [GitHub Issues](https://github.com/marcus-vreis/VisionForge/issues)
- **Superseded pre-0.2 plan (historical):** [`docs/archive/ROADMAP.md`](archive/ROADMAP.md)

## On `development` (next release)

- **Exact fold sizes in the reproduction of a K-fold:** the K-fold group records `train_size` and `val_size` for each fold, in every task that has K-fold, and `visionforge reproduce` uses them in the prediction interval of the mean instead of the `1/(K−1)` approximation; a bundle without those fields still reproduces with the approximation, and the verdict stays provisional (ADR-287).
- **No local paths in tracker parameters:** the MLflow, W&B and Comet exports leave out `data.data_yaml`, `cross_validation.group_manifest` and any text parameter recognized as a path of this machine; relative paths and URLs are still sent.

`0.22.0` shipped everything that was listed here, and four items that were under "Planned next": the paired comparison in the GUI for the five task families, `ultralytics` as the optional `detection` extra, the guaranteed offline mode (`--offline`) and the Apple Silicon GPU (`mps`: `device.kind: mps` is accepted, the default `cuda` falls back to it before the CPU, and it stays experimental because it was never validated on a real Mac). `0.22.2` shipped `visionforge reproduce` for a single run and for a replicate group, judged against the group's 95% prediction interval for one new seed (ADR-210). `0.23.0` reverted the `detection` extra: Ultralytics is a required dependency again and the extra stays, empty, so saved install lines keep working (ADR-243). `0.24.0` extended `visionforge reproduce` to researcher-defined tasks (ADR-259), paired comparisons (ADR-260), sweeps, whose winner is re-trained with no verdict (ADR-267, ADR-273), and K-folds, judged by a Nadeau–Bengio corrected prediction interval marked provisional (ADR-268, ADR-271); it also shipped detection K-fold in the GUI and in `visionforge run` (ADR-270), the one-seed model comparison in `visionforge run` (ADR-262), third-party exporters through `visionforge export` (ADR-244), and `record_version` in `run.json` with the stability policy (ADR-275). The full list is in the [`CHANGELOG.md`](../CHANGELOG.md).

## Server mode (experimental)

The multi-user server mode (`visionforge gui --server`, issue 352) is in development and experimental, meant for a known group such as a lab or a class, and outside the criteria for `1.0.0`: the freeze of the HTTP API and of `run.json` does not cover its server-only routes and keys. What it does and does not do is in [`docs/gui/servidor.md`](gui/servidor.md); the decision is ADR-274.

## Planned next

- Nothing listed for now; the active backlog is in [`docs/dev/BACKLOG.md`](dev/BACKLOG.md).

## Criteria for `1.0.0`

1. **Frozen 1.x contracts:** stable configuration schema (with tested forward migration from all `0.x` versions), stable `run.json` provenance schema, and a versioned stability guarantee for `user_tasks/` and `user_models/`. *Partly met since `0.24.0`:* the guarantee is written down ([`docs/STABILITY.md`](STABILITY.md), ADR-275) and covers every `run.json` field the contract tests hold and the `user_tasks/`/`user_models/` names and templates their tests hold; `run.json` carries `record_version` (absent means 1, a newer one is refused). The config migration is tested from the example configs that every tag from `v0.1.0` to `v0.24.0` ships, in the five task families (`tests/utils/test_config_migration_from_releases.py`): each loads in the current schema and keeps every value it wrote. That does not cover a field the file leaves out, which takes today's default, nor a real file with a search, K-fold, comparison or transfer-learning section, which no release shipped. *Not met yet:* no real `run.json` of regression, anomaly or any group kind from an earlier release. The real records in git were written by `0.14.0`, `0.17.0` and `0.23.0` (classification only) and by `0.18.2` (classification, segmentation, detection), from development checkouts; no other release has one, so closing this takes running those releases; the real MLflow, W&B and Comet clients are not exercised (the trackers are tested against in-memory stand-ins).
2. **Full strategy parity:** single run, multi-seed replicates, paired variant comparison, hyperparameter sweeps and K-fold cross-validation (where statistically valid) available in both the GUI and `visionforge run` across the five task families. *Met since `0.24.0`:* every cell holds on both surfaces (`tests/test_strategy_parity.py`); K-fold is outside "statistically valid" for anomaly only (ADR-269), and detection has it (ADR-270).
3. **Verifiable empirical record:** public `run.json` artifacts and reproducible summaries for the multi-seed variance study and the companion software paper.

---

# Português (pt-BR)

O VisionForge está abaixo da `1.0.0`: o schema de configuração e a API HTTP ainda podem mudar entre versões menores, enquanto a migração por `schema_version` mantém funcionando os arquivos YAML já exportados. Este documento resume o que já está na branch `development` para a próxima release, o que vem a seguir e os critérios para a `1.0.0`, sem prazos prometidos.

- **O que já saiu em cada versão:** [`CHANGELOG.md`](../CHANGELOG.md)
- **Decisões de arquitetura e estatística (ADRs):** [`docs/dev/DECISIONS.md`](dev/DECISIONS.md)
- **Backlog ativo e issues abertas:** [`docs/dev/BACKLOG.md`](dev/BACKLOG.md) e [Issues no GitHub](https://github.com/marcus-vreis/VisionForge/issues)
- **Plano inicial pré-0.2 (histórico):** [`docs/archive/ROADMAP.md`](archive/ROADMAP.md)

## Em `development` (próxima release)

- **Tamanho exato dos folds na reprodução de K-fold:** o grupo do K-fold grava `train_size` e `val_size` de cada fold, em toda tarefa que tem K-fold, e o `visionforge reproduce` usa esses tamanhos no intervalo de predição da média em vez da aproximação `1/(K−1)`; um bundle sem esses campos segue reproduzível com a aproximação, e o veredito continua provisório (ADR-287).
- **Sem caminhos locais nos parâmetros dos trackers:** a exportação para MLflow, W&B e Comet deixa de fora `data.data_yaml`, `cross_validation.group_manifest` e todo parâmetro de texto reconhecido como caminho desta máquina; caminhos relativos e URLs continuam sendo enviados.

A `0.22.0` levou tudo o que estava listado aqui e quatro itens que estavam em "Próximos passos": a comparação pareada na GUI nas cinco famílias de tarefa, o `ultralytics` como extra opcional `detection`, o modo offline garantido (`--offline`) e a GPU Apple Silicon (`mps`: o `device.kind: mps` é aceito, o `cuda` padrão cai para ela antes da CPU, e ela segue experimental porque nunca foi validada num Mac de verdade). A `0.22.2` levou o `visionforge reproduce` para uma execução única e para um grupo de réplicas, julgado pelo intervalo de predição de 95% do grupo para uma semente nova (ADR-210). A `0.23.0` reverteu o extra `detection`: o Ultralytics volta a ser dependência obrigatória e o extra continua, vazio, para que linhas de instalação salvas sigam funcionando (ADR-243). A `0.24.0` estendeu o `visionforge reproduce` a tarefas definidas pelo pesquisador (ADR-259), a comparações pareadas (ADR-260), a sweeps, em que a vencedora é retreinada sem veredito (ADR-267, ADR-273), e a K-folds, julgados por um intervalo de predição com a correção de Nadeau–Bengio, marcado como provisório (ADR-268, ADR-271); levou também o K-fold de detecção na GUI e em `visionforge run` (ADR-270), a comparação de modelos de uma seed em `visionforge run` (ADR-262), os exportadores de terceiros pelo `visionforge export` (ADR-244) e o `record_version` no `run.json` com a política de estabilidade (ADR-275). A lista completa está no [`CHANGELOG.md`](../CHANGELOG.md).

## Modo servidor (experimental)

O modo servidor multiusuário (`visionforge gui --server`, issue 352) está em desenvolvimento e é experimental, para um grupo conhecido como um laboratório ou uma turma, e fica fora dos critérios da `1.0.0`: o congelamento da API HTTP e do `run.json` não cobre as rotas e chaves só do servidor. O que ele faz e não faz está em [`docs/gui/servidor.md`](gui/servidor.md); a decisão é o ADR-274.

## Próximos passos

- Nada listado por enquanto; o backlog ativo está em [`docs/dev/BACKLOG.md`](dev/BACKLOG.md).

## Critérios para a `1.0.0`

1. **Contratos 1.x estáveis:** schema de configuração estável (com migração testada a partir de todas as versões `0.x`), contrato `run.json` estável e garantia explícita de estabilidade para `user_tasks/` e `user_models/`. *Cumprido em parte desde a `0.24.0`:* a garantia está escrita ([`docs/STABILITY.md`](STABILITY.md), ADR-275) e cobre todo campo do `run.json` que os testes de contrato sustentam e os nomes e templates de `user_tasks/`/`user_models/` que os testes deles sustentam; o `run.json` tem `record_version` (ausente vale 1, um mais novo é recusado). A migração da config é testada a partir das configs de exemplo que toda tag de `v0.1.0` a `v0.24.0` distribui, nas cinco famílias de tarefa (`tests/utils/test_config_migration_from_releases.py`): cada uma carrega no schema atual e mantém todo valor que escreveu. Isso não cobre um campo que o arquivo omite, que recebe o padrão de hoje, nem um arquivo real com seção de busca, K-fold, comparação ou transfer learning, que nenhuma release distribuiu. *Ainda não cumprido:* nenhum `run.json` real de regressão, anomalia ou de grupo de versão anterior. Os registros reais que estão no git foram gravados pela `0.14.0`, pela `0.17.0` e pela `0.23.0` (só classificação) e pela `0.18.2` (classificação, segmentação, detecção), a partir de checkouts de desenvolvimento; nenhuma outra versão tem um, então fechar isso exige rodar aquelas versões; os clientes reais do MLflow, do W&B e do Comet não são exercitados (os trackers são testados contra substitutos em memória).
2. **Paridade completa de estratégias:** treino simples, réplicas multi-semente, comparação pareada entre variantes, buscas de hiperparâmetros e validação cruzada K-fold (onde estatisticamente válida) disponíveis tanto na GUI quanto em `visionforge run` nas cinco tarefas. *Cumprido desde a `0.24.0`:* todas as células valem nas duas superfícies (`tests/test_strategy_parity.py`); o K-fold fica fora de "estatisticamente válida" só na anomalia (ADR-269), e a detecção o tem (ADR-270).
3. **Registro empírico verificável:** artefatos `run.json` públicos e sumários regeneráveis para o estudo de variância entre sementes e o artigo do software.

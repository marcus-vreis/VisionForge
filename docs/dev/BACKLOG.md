# Backlog do VisionForge

Gerado em 2026-11-09 a partir da auditoria geral ([AUDIT-2026-11-09.md](AUDIT-2026-11-09.md)),
dos achados dos revisores, do backlog anterior e das issues #67, #86 e #118. Cada task foi
conferida no código antes de entrar aqui e tem uma issue com problema, evidência, proposta,
critério de aceite, arquivos e dependências. As issues são a fonte da verdade; este arquivo é
o mapa.

**78 tasks** em 78 PRs pequenos. Prioridade: **P0** afeta números
publicáveis, privacidade ou segurança; **P1** próximas semanas; **P2** dívida e polimento.
Esforço: S até meio dia, M um a dois dias, L mais que isso. ✋ = precisa de decisão do mantenedor.

**Estado em 2026-12-24:** 75 tasks feitas, riscadas com o PR que as fez (conferido no PR mergeado
ou no código; `visionforge-site#N` é um PR do repositório do site). Abertas: PAP-1 (#177),
PAP-9 (#229; as regras de coleta entraram no #308, falta a decisão do orientador) e PAP-11 (#230;
a literatura entrou no #309, falta o repositório privado e o destino do preprint).

## Ordem de execução

A ordem põe primeiro o que muda números e o que fecha uma porta de segurança com pouco código,
depois documentação e produto. PRs sem arquivos em comum podem correr em paralelo.

| # | Issue | Task | Prioridade | Esforço | Branch | Título |
|---|---|---|---|---|---|---|
| 1 | [#154](https://github.com/marcus-vreis/VisionForge/issues/154) | STAT-1 | P0 | M | `fix/stats-augment-wilcoxon` | ~~fix(stats): augment, transforms do K-fold, grupo da cabeça no fine-tuning e piso do Wilcoxon com empates (ADR-177)~~ feito: #153 |
| 2 | [#155](https://github.com/marcus-vreis/VisionForge/issues/155) | SEC-3 | P0 | S | `fix/credentials-422-echo` | ~~fix(gui): POST /api/credentials não devolve a chave no 422~~ feito: #235 |
| 3 | [#156](https://github.com/marcus-vreis/VisionForge/issues/156) | SEC-1 ✋ | P0 | M | `fix/gui-host-origin-guard` | ~~fix(gui): rejeitar Host e Origin não-loopback em todas as rotas (DNS rebinding)~~ feito: #236 |
| 4 | [#157](https://github.com/marcus-vreis/VisionForge/issues/157) | SEC-2 ✋ | P0 | M | `fix/gui-security-headers` | ~~fix(gui): CSP e cabeçalhos de segurança no SPA, sem preconnect ao Google Fonts, /docs só sob flag~~ feito: #237 |
| 5 | [#158](https://github.com/marcus-vreis/VisionForge/issues/158) | SEC-6 | P1 | S | `fix/third-party-telemetry-optout` | ~~fix(privacy): desligar telemetria de terceiros (ultralytics, Hugging Face, MLflow) num módulo único~~ feito: #238 |
| 6 | [#159](https://github.com/marcus-vreis/VisionForge/issues/159) | SEC-7 | P1 | S | `fix/detection-onnx-no-install` | ~~fix(detection): exportar ONNX sem deixar o ultralytics instalar pacotes~~ feito: #239 |
| 7 | [#160](https://github.com/marcus-vreis/VisionForge/issues/160) | SEC-4 | P0 | S | `chore/deps-security-bump` | ~~chore(deps): atualizar pillow, onnx, aiohttp, filelock, urllib3 e starlette no uv.lock~~ feito: #250 |
| 8 | [#161](https://github.com/marcus-vreis/VisionForge/issues/161) | SEC-5 | P1 | S | `fix/frontend-devdeps` | ~~fix(frontend): mover shadcn, tailwindcss e tipos para devDependencies e remover fontes não usadas~~ feito: #240 |
| 9 | [#162](https://github.com/marcus-vreis/VisionForge/issues/162) | STAT-3 ✋ | P1 | M | `fix/stats-ci-dual` | ~~fix(significance): intervalo da diferença pareada coerente com o teste (t ou Hodges-Lehmann) em vez do bootstrap percentil~~ feito: #284 |
| 10 | [#163](https://github.com/marcus-vreis/VisionForge/issues/163) | STAT-2 | P1 | S | `chore/augment-parity-tests` | ~~test(data): paridade de augment=False em todos os caminhos de treino~~ feito: #247 |
| 11 | [#164](https://github.com/marcus-vreis/VisionForge/issues/164) | SEC-8 ✋ | P1 | M | `fix/bundle-public-weights` | ~~fix(bundle): bundle público sem caminhos absolutos dentro de weights/*.pt e config.*~~ feito: #283 |
| 12 | [#165](https://github.com/marcus-vreis/VisionForge/issues/165) | SEC-9 | P1 | M | `fix/hf-dataset-revision` | ~~fix(datasets): fixar a revision do load_dataset do Hugging Face e registrá-la~~ feito: #242 |
| 13 | [#166](https://github.com/marcus-vreis/VisionForge/issues/166) | PAP-3 ✋ | P1 | M | `fix/seed-variance-public-runs` | ~~fix(seed-variance): tornar summary.json regenerável com os run.json públicos do estudo~~ feito: #289 |
| 14 | [#167](https://github.com/marcus-vreis/VisionForge/issues/167) | PAP-13 | P2 | S | `fix/benchmark-order` | ~~fix(workflow-benchmark): alternar a ordem nativo/VisionForge entre os pares~~ feito: #246 |
| 15 | [#168](https://github.com/marcus-vreis/VisionForge/issues/168) | STAT-4 | P2 | S | `fix/metric-direction-vocabulary` | ~~fix(significance): direção e domínio das métricas por vocabulário único (mape, msle, nll, bce, huber...)~~ feito: #284 |
| 16 | [#169](https://github.com/marcus-vreis/VisionForge/issues/169) | STAT-5 | P2 | S | `fix/non-finite-metric-stop` | ~~fix(training): métrica de validação não finita interrompe o treino com aviso de saúde claro~~ feito: #244 |
| 17 | [#170](https://github.com/marcus-vreis/VisionForge/issues/170) | STAT-6 ✋ | P2 | M | `fix/anomaly-single-class-auroc` | ~~fix(anomaly): AUROC indefinido com uma só classe no teste vira null e aviso, não 0.5~~ feito: #284 |
| 18 | [#171](https://github.com/marcus-vreis/VisionForge/issues/171) | DOC-1 ✋ | P0 | S | `docs/no-cloud-claims` | ~~docs(readme): tirar "no cloud" e "sem nuvem" das promessas públicas~~ feito: #285 |
| 19 | [#172](https://github.com/marcus-vreis/VisionForge/issues/172) | OPS-3 | P1 | S | `chore/gitignore-codex` | ~~chore(repo): ignorar .codex/ no .gitignore~~ feito: #232 |
| 20 | [#173](https://github.com/marcus-vreis/VisionForge/issues/173) | OPS-4 ✋ | P1 | S | `chore/pytest-pre-push` | ~~chore(dev): mover o hook pytest do pre-commit para pre-push~~ feito: #293 |
| 21 | [#174](https://github.com/marcus-vreis/VisionForge/issues/174) | OPS-1 ✋ | P0 | S | `chore/repo-settings` | ~~chore(repo): ativar proteção de branches e metadados no GitHub~~ feito: #293 |
| 22 | [#175](https://github.com/marcus-vreis/VisionForge/issues/175) | OPS-2 ✋ | P0 | S | `chore/dependabot` | ~~chore(deps): adicionar dependabot.yml e ligar secret scanning e security updates~~ feito: #293 |
| 23 | [#176](https://github.com/marcus-vreis/VisionForge/issues/176) | SEC-10 ✋ | P1 | M | `docs/third-party-notices` | ~~docs(legal): THIRD_PARTY_NOTICES (AGPL, LGPL, OFL) e seção Rede e privacidade~~ feito: #294 |
| 24 | [#177](https://github.com/marcus-vreis/VisionForge/issues/177) | PAP-1 ✋ | P0 | S | `docs/paper-overleaf-sync` | docs(paper): trazer a versão editada no Overleaf de volta para paper/paper.md |
| 25 | [#178](https://github.com/marcus-vreis/VisionForge/issues/178) | PAP-5 | P1 | S | `docs/paper-facts` | ~~docs(paper): corrigir K-fold, saídas da máquina, AGPL e contagem de testes no Software design~~ feito: #289 |
| 26 | [#179](https://github.com/marcus-vreis/VisionForge/issues/179) | PAP-4 | P1 | M | `docs/paper-h3-reversal` | ~~docs(paper): relatar a H3 rejeitada, definir a reversão e o contraste Holm exploratório~~ feito: #289 |
| 27 | [#180](https://github.com/marcus-vreis/VisionForge/issues/180) | PAP-6 ✋ | P1 | S | `docs/paper-references` | ~~docs(paper): completar paper.bib com Holm, datasets, arquiteturas e vizinhos de 2026, com teste de chaves~~ feito: #289 |
| 28 | [#181](https://github.com/marcus-vreis/VisionForge/issues/181) | PAP-2 ✋ | P0 | L | `docs/paper-public-sources` | ~~docs(paper): publicar as fontes da Research impact statement ou retirar os números~~ feito: #289 |
| 29 | [#182](https://github.com/marcus-vreis/VisionForge/issues/182) | OPS-7 | P1 | S | `chore/coverage-gate` | ~~ci(coverage): subir o gate de cobertura de 70 para ~90 com uma fonte única~~ feito: #255 |
| 30 | [#183](https://github.com/marcus-vreis/VisionForge/issues/183) | OPS-5 ✋ | P1 | S | `docs/community-files` | ~~docs(repo): SECURITY.md, CODE_OF_CONDUCT.md, PR template, CODEOWNERS e config de issues~~ feito: #293 |
| 31 | [#184](https://github.com/marcus-vreis/VisionForge/issues/184) | DOC-2 | P1 | S | `docs/readme-pypi-links` | ~~docs(readme): links absolutos para o PyPI, exemplo de run que funciona e limites corretos~~ feito: #285 |
| 32 | [#185](https://github.com/marcus-vreis/VisionForge/issues/185) | OPS-6 | P1 | S | `docs/contributing-facts` | ~~docs(contributing): corrigir afirmações falsas e documentar o modelo de branches~~ feito: #293 |
| 33 | [#186](https://github.com/marcus-vreis/VisionForge/issues/186) | DOC-6 | P1 | M | `docs/architecture-map` | ~~docs(architecture): atualizar mapa de módulos e política de extras, com teste contra nova defasagem~~ feito: #268 |
| 34 | [#187](https://github.com/marcus-vreis/VisionForge/issues/187) | DOC-8 | P1 | S | `docs/tokens-guide` | ~~docs(gui): seção "Tokens e chaves" dizendo onde ficam, como remover e o escopo mínimo~~ feito: #256 |
| 35 | [#188](https://github.com/marcus-vreis/VisionForge/issues/188) | DOC-3 | P1 | M | `docs/site-release-0-21` | ~~docs(site): publicar a 0.21.0 no site e travar a consistência de versão no Playwright~~ feito: marcus-vreis/visionforge-site#7 |
| 36 | [#189](https://github.com/marcus-vreis/VisionForge/issues/189) | OPS-11 ✋ | P1 | M | `docs/release-checklist` | ~~docs(release): checklist pós-release e script que mostra o diff de versão do site, INSTALL e capturas~~ feito: #293 |
| 37 | [#190](https://github.com/marcus-vreis/VisionForge/issues/190) | GUI-1 | P1 | M | `feat/classification-replicates` | ~~feat(gui): Réplicas na aba Classificação~~ feito: #271 |
| 38 | [#191](https://github.com/marcus-vreis/VisionForge/issues/191) | GUI-4 | P1 | M | `feat/code-tour-regression` | ~~feat(code-tour): aba Código por tarefa, começando pela regressão~~ feito: #241 |
| 39 | [#192](https://github.com/marcus-vreis/VisionForge/issues/192) | GUI-5 | P1 | S | `feat/code-tour-segmentation` | ~~feat(code-tour): código real da segmentação na aba Código~~ feito: #241 |
| 40 | [#193](https://github.com/marcus-vreis/VisionForge/issues/193) | GUI-6 | P1 | S | `feat/code-tour-anomaly` | ~~feat(code-tour): código real da anomalia (autoencoder e PatchCore) na aba Código~~ feito: #241 |
| 41 | [#194](https://github.com/marcus-vreis/VisionForge/issues/194) | GUI-7 | P1 | S | `feat/code-tour-detection-torchvision` | ~~feat(code-tour): código real da detecção torchvision (Faster R-CNN, SSD, RetinaNet)~~ feito: #241 |
| 42 | [#195](https://github.com/marcus-vreis/VisionForge/issues/195) | DOC-9 | P1 | M | `docs/code-tab-colab-guides` | ~~docs(gui): guias da aba Código (funções reais de treino) e do treino no Colab~~ feito: #269 |
| 43 | [#196](https://github.com/marcus-vreis/VisionForge/issues/196) | DOC-4 | P1 | M | `docs/readme-features` | ~~docs(readme): descrever Colab, Hub HF, abas Resultados/Código, explorador, audit-data/bundle e Docker; alinhar EN e PT~~ feito: #285 |
| 44 | [#197](https://github.com/marcus-vreis/VisionForge/issues/197) | DOC-5 | P1 | M | `docs/guides-facts` | ~~docs(guides): corrigir QUICKSTART, MODELS, TASKS, DATASETS e INSTALL para o que o produto faz hoje~~ feito: #272 |
| 45 | [#198](https://github.com/marcus-vreis/VisionForge/issues/198) | GUI-9 | P1 | M | `feat/plotter-vector-figures` | ~~feat(plotter): figuras em PDF/SVG e PNG a 300 dpi para artigo~~ feito: #261 |
| 46 | [#199](https://github.com/marcus-vreis/VisionForge/issues/199) | GUI-10 | P1 | M | `feat/cli-strategies` | ~~feat(cli): visionforge run com réplicas, comparação pareada, sweep e K-fold das tarefas standalone~~ feito: #263 |
| 47 | [#200](https://github.com/marcus-vreis/VisionForge/issues/200) | GUI-3 | P1 | M | `feat/history-rerun` | ~~feat(history): carregar a config de um run no formulário e repetir com N seeds~~ feito: #276 |
| 48 | [#201](https://github.com/marcus-vreis/VisionForge/issues/201) | GUI-2 ✋ | P1 | L | `feat/paired-comparison-gui` | ~~feat(gui): Comparação pareada entre variantes (replicated-comparison) em todas as tarefas~~ feito: #292 |
| 49 | [#202](https://github.com/marcus-vreis/VisionForge/issues/202) | GUI-11 | P1 | M | `chore/server-lazy-imports` | ~~perf(server): não importar torch, torchvision, ultralytics e matplotlib ao subir a GUI~~ feito: #260 |
| 50 | [#203](https://github.com/marcus-vreis/VisionForge/issues/203) | GUI-12 | P1 | M | `chore/spa-code-splitting` | ~~perf(frontend): code splitting do bundle de 1 MB por painel e overlay~~ feito: #266 |
| 51 | [#204](https://github.com/marcus-vreis/VisionForge/issues/204) | OPS-8 | P1 | L | `chore/api-split-evaluation` | ~~refactor(api): quebrar routes.py por domínio, começando pela avaliação e pela execução de experimento~~ feito: #274, #277, #291, #295 |
| 52 | [#205](https://github.com/marcus-vreis/VisionForge/issues/205) | OPS-9 | P1 | M | `chore/openapi-tags-responses` | ~~refactor(api): tags por domínio e HTTPException documentadas no OpenAPI (python:S8415)~~ feito: #273 |
| 53 | [#206](https://github.com/marcus-vreis/VisionForge/issues/206) | OPS-10 | P1 | M | `chore/sonar-test-smells` | ~~chore(quality): fechar os smells de teste e o falso positivo S5332 com NOSONAR na linha certa~~ feito: #267 |
| 54 | [#207](https://github.com/marcus-vreis/VisionForge/issues/207) | GUI-13 | P2 | S | `fix/a11y-skip-link` | ~~fix(a11y): skip link, alvos de toque de 44 px e metas do index.html~~ feito: #257 |
| 55 | [#208](https://github.com/marcus-vreis/VisionForge/issues/208) | GUI-15 ✋ | P2 | S | `fix/i18n-unexpected-errors` | ~~fix(i18n): moldura traduzida nos erros 500 e 422 e fechamento do backlog do ADR-116~~ feito: #288 |
| 56 | [#209](https://github.com/marcus-vreis/VisionForge/issues/209) | OPS-19 | P2 | S | `fix/cli-doctor-encoding` | ~~fix(cli): doctor nomeia CUDA_VISIBLE_DEVICES e --help sai em UTF-8 no console cp1252~~ feito: #252 |
| 57 | [#210](https://github.com/marcus-vreis/VisionForge/issues/210) | OPS-13 | P2 | M | `chore/test-wait-until` | ~~test(helpers): trocar time.sleep de polling por wait_until com timeout e falha explícita~~ feito: #259 |
| 58 | [#211](https://github.com/marcus-vreis/VisionForge/issues/211) | OPS-14 | P2 | S | `chore/clean-git-env-fixture` | ~~test(env): fixture clean_git_env compartilhada e teste de que GIT_DIR herdado não vaza~~ feito: #254 |
| 59 | [#212](https://github.com/marcus-vreis/VisionForge/issues/212) | STAT-7 ✋ | P2 | S | `docs/cv-epoch-selection` | ~~docs(cv): declarar que a época de cada fold é escolhida no próprio fold de validação~~ feito: #284 |
| 60 | [#213](https://github.com/marcus-vreis/VisionForge/issues/213) | DOC-14 | P2 | M | `docs/exporter-guides` | ~~docs(gui): páginas curtas para os exportadores MLflow, W&B, Zenodo, GitHub e DVC~~ feito: #265 |
| 61 | [#214](https://github.com/marcus-vreis/VisionForge/issues/214) | OPS-15 | P2 | S | `docs/adr-process` | ~~docs(adr): documentar o processo de ADR e o template em DECISIONS.md~~ feito: #293 |
| 62 | [#215](https://github.com/marcus-vreis/VisionForge/issues/215) | OPS-16 | P2 | S | `docs/frontend-readme` | ~~docs(frontend): README do frontend, engines do Node e proxy do Vite configurável~~ feito: #293 |
| 63 | [#216](https://github.com/marcus-vreis/VisionForge/issues/216) | OPS-18 ✋ | P2 | S | `docs/custom-api-stability` | ~~docs(custom): declarar a estabilidade da API de user_tasks/user_models e travar a assinatura com teste~~ feito: #293 |
| 64 | [#217](https://github.com/marcus-vreis/VisionForge/issues/217) | OPS-12 ✋ | P1 | S | `chore/close-118` | ~~chore(tracking): fechar a issue #118 e abrir as continuações~~ feito: #118 fechada |
| 65 | [#218](https://github.com/marcus-vreis/VisionForge/issues/218) | OPS-17 ✋ | P2 | S | `docs/roadmap` | ~~docs(roadmap): criar docs/ROADMAP.md e consertar links do roadmap arquivado~~ feito: #285 |
| 66 | [#219](https://github.com/marcus-vreis/VisionForge/issues/219) | DOC-10 ✋ | P1 | M | `docs/site-landing` | ~~docs(site): landing com Colab, registro e publicação, Resultados/Código, explorador, auditoria e seis etapas~~ feito: marcus-vreis/visionforge-site#9 |
| 67 | [#220](https://github.com/marcus-vreis/VisionForge/issues/220) | DOC-13 | P2 | S | `feat/site-404-jsonld` | ~~feat(site): página 404 própria e dados estruturados JSON-LD~~ feito: marcus-vreis/visionforge-site#8 |
| 68 | [#221](https://github.com/marcus-vreis/VisionForge/issues/221) | DOC-15 ✋ | P2 | M | `docs/readme-images` | ~~docs(images): recapturar as imagens do README com script reproduzível, sem versão impressa, incluindo a aba Código~~ feito: #297 |
| 69 | [#222](https://github.com/marcus-vreis/VisionForge/issues/222) | DOC-11 ✋ | P2 | L | `docs/site-guides` | ~~docs(site): guias /docs/colab, /docs/publicar e /docs/codigo com trechos de código reais~~ feito: marcus-vreis/visionforge-site#9 |
| 70 | [#223](https://github.com/marcus-vreis/VisionForge/issues/223) | SEC-11 ✋ | P1 | M | `feat/ultralytics-optional` | ~~feat(license): decidir o papel do ultralytics (AGPL) no pacote MIT~~ feito: #294 |
| 71 | [#224](https://github.com/marcus-vreis/VisionForge/issues/224) | GUI-8 ✋ | P2 | M | `feat/code-tour-ultralytics` | ~~feat(code-tour): mostrar o que o VisionForge passa ao Ultralytics e o laço instalado da biblioteca~~ feito: #294 |
| 72 | [#225](https://github.com/marcus-vreis/VisionForge/issues/225) | SEC-13 | P2 | M | `chore/license-gate` | ~~ci(license): gate de licenças copyleft que confere THIRD_PARTY_NOTICES contra o ambiente~~ feito: #294 |
| 73 | [#226](https://github.com/marcus-vreis/VisionForge/issues/226) | SEC-12 ✋ | P2 | L | `feat/offline-guard` | ~~feat(privacy): modo offline garantido com teste que prova que treinar não toca a rede~~ feito: #283 |
| 74 | [#227](https://github.com/marcus-vreis/VisionForge/issues/227) | GUI-16 ✋ | P2 | M | `feat/device-mps` | ~~feat(device): GPU da Apple (MPS) no treino~~ feito: #288 |
| 75 | [#228](https://github.com/marcus-vreis/VisionForge/issues/228) | PAP-10 | P2 | S | `chore/paper-submission-guard` | ~~ci(paper): bloquear placeholders e TODOs no commit de submissão~~ feito: #262 |
| 76 | [#229](https://github.com/marcus-vreis/VisionForge/issues/229) | PAP-9 ✋ | P2 | S | `docs/usability-protocol` | docs(usability): registrar vieses e regras de coleta antes do primeiro participante |
| 77 | [#230](https://github.com/marcus-vreis/VisionForge/issues/230) | PAP-11 ✋ | P2 | M | `docs/preprint-todos` | docs(seed-variance): fechar os TODOs do preprint (literatura 2023-2026, DOI do estudo e data) |
| 78 | [#231](https://github.com/marcus-vreis/VisionForge/issues/231) | PAP-12 ✋ | P2 | S | `docs/paper-affiliation` | ~~docs(paper): confirmar afiliação e apoio e unificar a identidade git~~ feito: #289 |

## Por tema

### Estatística e dados (7)

Afeta números publicáveis: resultados que não seguem a config, intervalos e testes.

- ~~[#154](https://github.com/marcus-vreis/VisionForge/issues/154) **STAT-1** · P0 · M — fix(stats): augment, transforms do K-fold, grupo da cabeça no fine-tuning e piso do Wilcoxon com empates (ADR-177).~~ Feito: #153.
- ~~[#163](https://github.com/marcus-vreis/VisionForge/issues/163) **STAT-2** · P1 · S — test(data): paridade de augment=False em todos os caminhos de treino. Depende de STAT-1.~~ Feito: #247.
- ~~[#162](https://github.com/marcus-vreis/VisionForge/issues/162) **STAT-3** · P1 · M ✋ — fix(significance): intervalo da diferença pareada coerente com o teste (t ou Hodges-Lehmann) em vez do bootstrap percentil. Depende de STAT-1.~~ Feito: #284.
- ~~[#168](https://github.com/marcus-vreis/VisionForge/issues/168) **STAT-4** · P2 · S — fix(significance): direção e domínio das métricas por vocabulário único (mape, msle, nll, bce, huber...). Depende de STAT-3.~~ Feito: #284.
- ~~[#169](https://github.com/marcus-vreis/VisionForge/issues/169) **STAT-5** · P2 · S — fix(training): métrica de validação não finita interrompe o treino com aviso de saúde claro.~~ Feito: #244.
- ~~[#170](https://github.com/marcus-vreis/VisionForge/issues/170) **STAT-6** · P2 · M ✋ — fix(anomaly): AUROC indefinido com uma só classe no teste vira null e aviso, não 0.5.~~ Feito: #284.
- ~~[#212](https://github.com/marcus-vreis/VisionForge/issues/212) **STAT-7** · P2 · S ✋ — docs(cv): declarar que a época de cada fold é escolhida no próprio fold de validação.~~ Feito: #284.

### Segurança, privacidade e licença (13)

Servidor local, dependências vulneráveis, telemetria de terceiros, AGPL.

- ~~[#156](https://github.com/marcus-vreis/VisionForge/issues/156) **SEC-1** · P0 · M ✋ — fix(gui): rejeitar Host e Origin não-loopback em todas as rotas (DNS rebinding).~~ Feito: #236.
- ~~[#157](https://github.com/marcus-vreis/VisionForge/issues/157) **SEC-2** · P0 · M ✋ — fix(gui): CSP e cabeçalhos de segurança no SPA, sem preconnect ao Google Fonts, /docs só sob flag. Depende de SEC-1.~~ Feito: #237.
- ~~[#155](https://github.com/marcus-vreis/VisionForge/issues/155) **SEC-3** · P0 · S — fix(gui): POST /api/credentials não devolve a chave no 422.~~ Feito: #235.
- ~~[#160](https://github.com/marcus-vreis/VisionForge/issues/160) **SEC-4** · P0 · S — chore(deps): atualizar pillow, onnx, aiohttp, filelock, urllib3 e starlette no uv.lock.~~ Feito: #250.
- ~~[#176](https://github.com/marcus-vreis/VisionForge/issues/176) **SEC-10** · P1 · M ✋ — docs(legal): THIRD_PARTY_NOTICES (AGPL, LGPL, OFL) e seção Rede e privacidade. Depende de SEC-6, DOC-1.~~ Feito: #294.
- ~~[#223](https://github.com/marcus-vreis/VisionForge/issues/223) **SEC-11** · P1 · M ✋ — feat(license): decidir o papel do ultralytics (AGPL) no pacote MIT. Depende de SEC-10.~~ Feito: #294.
- ~~[#161](https://github.com/marcus-vreis/VisionForge/issues/161) **SEC-5** · P1 · S — fix(frontend): mover shadcn, tailwindcss e tipos para devDependencies e remover fontes não usadas.~~ Feito: #240.
- ~~[#158](https://github.com/marcus-vreis/VisionForge/issues/158) **SEC-6** · P1 · S — fix(privacy): desligar telemetria de terceiros (ultralytics, Hugging Face, MLflow) num módulo único.~~ Feito: #238.
- ~~[#159](https://github.com/marcus-vreis/VisionForge/issues/159) **SEC-7** · P1 · S — fix(detection): exportar ONNX sem deixar o ultralytics instalar pacotes.~~ Feito: #239.
- ~~[#164](https://github.com/marcus-vreis/VisionForge/issues/164) **SEC-8** · P1 · M ✋ — fix(bundle): bundle público sem caminhos absolutos dentro de weights/*.pt e config.*.~~ Feito: #283.
- ~~[#165](https://github.com/marcus-vreis/VisionForge/issues/165) **SEC-9** · P1 · M — fix(datasets): fixar a revision do load_dataset do Hugging Face e registrá-la.~~ Feito: #242.
- ~~[#226](https://github.com/marcus-vreis/VisionForge/issues/226) **SEC-12** · P2 · L ✋ — feat(privacy): modo offline garantido com teste que prova que treinar não toca a rede. Depende de SEC-6, SEC-10.~~ Feito: #283.
- ~~[#225](https://github.com/marcus-vreis/VisionForge/issues/225) **SEC-13** · P2 · M — ci(license): gate de licenças copyleft que confere THIRD_PARTY_NOTICES contra o ambiente. Depende de SEC-10.~~ Feito: #294.

### Produto e GUI (15)

Réplicas e comparação na GUI, aba Código por tarefa, CLI, desempenho, acessibilidade.

- ~~[#190](https://github.com/marcus-vreis/VisionForge/issues/190) **GUI-1** · P1 · M — feat(gui): Réplicas na aba Classificação.~~ Feito: #271.
- ~~[#199](https://github.com/marcus-vreis/VisionForge/issues/199) **GUI-10** · P1 · M — feat(cli): visionforge run com réplicas, comparação pareada, sweep e K-fold das tarefas standalone.~~ Feito: #263.
- ~~[#202](https://github.com/marcus-vreis/VisionForge/issues/202) **GUI-11** · P1 · M — perf(server): não importar torch, torchvision, ultralytics e matplotlib ao subir a GUI.~~ Feito: #260.
- ~~[#203](https://github.com/marcus-vreis/VisionForge/issues/203) **GUI-12** · P1 · M — perf(frontend): code splitting do bundle de 1 MB por painel e overlay. Depende de SEC-5.~~ Feito: #266.
- ~~[#201](https://github.com/marcus-vreis/VisionForge/issues/201) **GUI-2** · P1 · L ✋ — feat(gui): Comparação pareada entre variantes (replicated-comparison) em todas as tarefas. Depende de GUI-1, STAT-3.~~ Feito: #292.
- ~~[#200](https://github.com/marcus-vreis/VisionForge/issues/200) **GUI-3** · P1 · M — feat(history): carregar a config de um run no formulário e repetir com N seeds. Depende de GUI-1.~~ Feito: #276.
- ~~[#191](https://github.com/marcus-vreis/VisionForge/issues/191) **GUI-4** · P1 · M — feat(code-tour): aba Código por tarefa, começando pela regressão.~~ Feito: #241.
- ~~[#192](https://github.com/marcus-vreis/VisionForge/issues/192) **GUI-5** · P1 · S — feat(code-tour): código real da segmentação na aba Código. Depende de GUI-4.~~ Feito: #241.
- ~~[#193](https://github.com/marcus-vreis/VisionForge/issues/193) **GUI-6** · P1 · S — feat(code-tour): código real da anomalia (autoencoder e PatchCore) na aba Código. Depende de GUI-4.~~ Feito: #241.
- ~~[#194](https://github.com/marcus-vreis/VisionForge/issues/194) **GUI-7** · P1 · S — feat(code-tour): código real da detecção torchvision (Faster R-CNN, SSD, RetinaNet). Depende de GUI-4.~~ Feito: #241.
- ~~[#198](https://github.com/marcus-vreis/VisionForge/issues/198) **GUI-9** · P1 · M — feat(plotter): figuras em PDF/SVG e PNG a 300 dpi para artigo.~~ Feito: #261.
- ~~[#207](https://github.com/marcus-vreis/VisionForge/issues/207) **GUI-13** · P2 · S — fix(a11y): skip link, alvos de toque de 44 px e metas do index.html. Depende de SEC-2.~~ Feito: #257.
- ~~[#208](https://github.com/marcus-vreis/VisionForge/issues/208) **GUI-15** · P2 · S ✋ — fix(i18n): moldura traduzida nos erros 500 e 422 e fechamento do backlog do ADR-116.~~ Feito: #288.
- ~~[#227](https://github.com/marcus-vreis/VisionForge/issues/227) **GUI-16** · P2 · M ✋ — feat(device): GPU da Apple (MPS) no treino.~~ Feito: #288.
- ~~[#224](https://github.com/marcus-vreis/VisionForge/issues/224) **GUI-8** · P2 · M ✋ — feat(code-tour): mostrar o que o VisionForge passa ao Ultralytics e o laço instalado da biblioteca. Depende de GUI-7, SEC-11.~~ Feito: #294.

### Documentação, README e site (13)

O que o README, os guias e o site prometem contra o que o produto faz.

- ~~[#171](https://github.com/marcus-vreis/VisionForge/issues/171) **DOC-1** · P0 · S ✋ — docs(readme): tirar "no cloud" e "sem nuvem" das promessas públicas.~~ Feito: #285.
- ~~[#219](https://github.com/marcus-vreis/VisionForge/issues/219) **DOC-10** · P1 · M ✋ — docs(site): landing com Colab, registro e publicação, Resultados/Código, explorador, auditoria e seis etapas. Depende de DOC-3.~~ Feito: marcus-vreis/visionforge-site#9.
- ~~[#184](https://github.com/marcus-vreis/VisionForge/issues/184) **DOC-2** · P1 · S — docs(readme): links absolutos para o PyPI, exemplo de run que funciona e limites corretos. Depende de DOC-1.~~ Feito: #285.
- ~~[#188](https://github.com/marcus-vreis/VisionForge/issues/188) **DOC-3** · P1 · M — docs(site): publicar a 0.21.0 no site e travar a consistência de versão no Playwright.~~ Feito: marcus-vreis/visionforge-site#7.
- ~~[#196](https://github.com/marcus-vreis/VisionForge/issues/196) **DOC-4** · P1 · M — docs(readme): descrever Colab, Hub HF, abas Resultados/Código, explorador, audit-data/bundle e Docker; alinhar EN e PT. Depende de DOC-1, DOC-2.~~ Feito: #285.
- ~~[#197](https://github.com/marcus-vreis/VisionForge/issues/197) **DOC-5** · P1 · M — docs(guides): corrigir QUICKSTART, MODELS, TASKS, DATASETS e INSTALL para o que o produto faz hoje. Depende de GUI-1.~~ Feito: #272.
- ~~[#186](https://github.com/marcus-vreis/VisionForge/issues/186) **DOC-6** · P1 · M — docs(architecture): atualizar mapa de módulos e política de extras, com teste contra nova defasagem.~~ Feito: #268.
- ~~[#187](https://github.com/marcus-vreis/VisionForge/issues/187) **DOC-8** · P1 · S — docs(gui): seção "Tokens e chaves" dizendo onde ficam, como remover e o escopo mínimo.~~ Feito: #256.
- ~~[#195](https://github.com/marcus-vreis/VisionForge/issues/195) **DOC-9** · P1 · M — docs(gui): guias da aba Código (funções reais de treino) e do treino no Colab.~~ Feito: #269.
- ~~[#222](https://github.com/marcus-vreis/VisionForge/issues/222) **DOC-11** · P2 · L ✋ — docs(site): guias /docs/colab, /docs/publicar e /docs/codigo com trechos de código reais. Depende de DOC-9, DOC-10, DOC-15.~~ Feito: marcus-vreis/visionforge-site#9.
- ~~[#220](https://github.com/marcus-vreis/VisionForge/issues/220) **DOC-13** · P2 · S — feat(site): página 404 própria e dados estruturados JSON-LD. Depende de DOC-3.~~ Feito: marcus-vreis/visionforge-site#8.
- ~~[#213](https://github.com/marcus-vreis/VisionForge/issues/213) **DOC-14** · P2 · M — docs(gui): páginas curtas para os exportadores MLflow, W&B, Zenodo, GitHub e DVC. Depende de DOC-8.~~ Feito: #265.
- ~~[#221](https://github.com/marcus-vreis/VisionForge/issues/221) **DOC-15** · P2 · M ✋ — docs(images): recapturar as imagens do README com script reproduzível, sem versão impressa, incluindo a aba Código. Depende de DOC-4, GUI-4.~~ Feito: #297.

### Paper e pesquisa (11)

JOSS, estudo de seeds e estudo de usabilidade.

- [#177](https://github.com/marcus-vreis/VisionForge/issues/177) **PAP-1** · P0 · S ✋ — docs(paper): trazer a versão editada no Overleaf de volta para paper/paper.md.
- ~~[#181](https://github.com/marcus-vreis/VisionForge/issues/181) **PAP-2** · P0 · L ✋ — docs(paper): publicar as fontes da Research impact statement ou retirar os números. Depende de PAP-1, PAP-13.~~ Feito: #289.
- ~~[#166](https://github.com/marcus-vreis/VisionForge/issues/166) **PAP-3** · P1 · M ✋ — fix(seed-variance): tornar summary.json regenerável com os run.json públicos do estudo.~~ Feito: #289.
- ~~[#179](https://github.com/marcus-vreis/VisionForge/issues/179) **PAP-4** · P1 · M — docs(paper): relatar a H3 rejeitada, definir a reversão e o contraste Holm exploratório. Depende de PAP-1, PAP-3.~~ Feito: #289.
- ~~[#178](https://github.com/marcus-vreis/VisionForge/issues/178) **PAP-5** · P1 · S — docs(paper): corrigir K-fold, saídas da máquina, AGPL e contagem de testes no Software design. Depende de PAP-1.~~ Feito: #289.
- ~~[#180](https://github.com/marcus-vreis/VisionForge/issues/180) **PAP-6** · P1 · S ✋ — docs(paper): completar paper.bib com Holm, datasets, arquiteturas e vizinhos de 2026, com teste de chaves. Depende de PAP-1.~~ Feito: #289.
- ~~[#228](https://github.com/marcus-vreis/VisionForge/issues/228) **PAP-10** · P2 · S — ci(paper): bloquear placeholders e TODOs no commit de submissão.~~ Feito: #262.
- [#230](https://github.com/marcus-vreis/VisionForge/issues/230) **PAP-11** · P2 · M ✋ — docs(seed-variance): fechar os TODOs do preprint (literatura 2023-2026, DOI do estudo e data). Depende de PAP-3, PAP-6, PAP-10.
- ~~[#231](https://github.com/marcus-vreis/VisionForge/issues/231) **PAP-12** · P2 · S ✋ — docs(paper): confirmar afiliação e apoio e unificar a identidade git. Depende de PAP-1.~~ Feito: #289.
- ~~[#167](https://github.com/marcus-vreis/VisionForge/issues/167) **PAP-13** · P2 · S — fix(workflow-benchmark): alternar a ordem nativo/VisionForge entre os pares.~~ Feito: #246.
- [#229](https://github.com/marcus-vreis/VisionForge/issues/229) **PAP-9** · P2 · S ✋ — docs(usability): registrar vieses e regras de coleta antes do primeiro participante.

### Repositório, CI e contribuição (19)

Governança do GitHub, hooks, cobertura, refatoração da API, Sonar.

- ~~[#174](https://github.com/marcus-vreis/VisionForge/issues/174) **OPS-1** · P0 · S ✋ — chore(repo): ativar proteção de branches e metadados no GitHub.~~ Feito: #293.
- ~~[#175](https://github.com/marcus-vreis/VisionForge/issues/175) **OPS-2** · P0 · S ✋ — chore(deps): adicionar dependabot.yml e ligar secret scanning e security updates.~~ Feito: #293.
- ~~[#206](https://github.com/marcus-vreis/VisionForge/issues/206) **OPS-10** · P1 · M — chore(quality): fechar os smells de teste e o falso positivo S5332 com NOSONAR na linha certa.~~ Feito: #267.
- ~~[#189](https://github.com/marcus-vreis/VisionForge/issues/189) **OPS-11** · P1 · M ✋ — docs(release): checklist pós-release e script que mostra o diff de versão do site, INSTALL e capturas.~~ Feito: #293.
- ~~[#217](https://github.com/marcus-vreis/VisionForge/issues/217) **OPS-12** · P1 · S ✋ — chore(tracking): fechar a issue #118 e abrir as continuações.~~ Feito: #118 fechada.
- ~~[#172](https://github.com/marcus-vreis/VisionForge/issues/172) **OPS-3** · P1 · S — chore(repo): ignorar .codex/ no .gitignore.~~ Feito: #232.
- ~~[#173](https://github.com/marcus-vreis/VisionForge/issues/173) **OPS-4** · P1 · S ✋ — chore(dev): mover o hook pytest do pre-commit para pre-push.~~ Feito: #293.
- ~~[#183](https://github.com/marcus-vreis/VisionForge/issues/183) **OPS-5** · P1 · S ✋ — docs(repo): SECURITY.md, CODE_OF_CONDUCT.md, PR template, CODEOWNERS e config de issues.~~ Feito: #293.
- ~~[#185](https://github.com/marcus-vreis/VisionForge/issues/185) **OPS-6** · P1 · S — docs(contributing): corrigir afirmações falsas e documentar o modelo de branches. Depende de OPS-4.~~ Feito: #293.
- ~~[#182](https://github.com/marcus-vreis/VisionForge/issues/182) **OPS-7** · P1 · S — ci(coverage): subir o gate de cobertura de 70 para ~90 com uma fonte única.~~ Feito: #255.
- ~~[#204](https://github.com/marcus-vreis/VisionForge/issues/204) **OPS-8** · P1 · L — refactor(api): quebrar routes.py por domínio, começando pela avaliação e pela execução de experimento. Depende de GUI-11.~~ Feito: #274, #277, #291, #295.
- ~~[#205](https://github.com/marcus-vreis/VisionForge/issues/205) **OPS-9** · P1 · M — refactor(api): tags por domínio e HTTPException documentadas no OpenAPI (python:S8415).~~ Feito: #273.
- ~~[#210](https://github.com/marcus-vreis/VisionForge/issues/210) **OPS-13** · P2 · M — test(helpers): trocar time.sleep de polling por wait_until com timeout e falha explícita.~~ Feito: #259.
- ~~[#211](https://github.com/marcus-vreis/VisionForge/issues/211) **OPS-14** · P2 · S — test(env): fixture clean_git_env compartilhada e teste de que GIT_DIR herdado não vaza.~~ Feito: #254.
- ~~[#214](https://github.com/marcus-vreis/VisionForge/issues/214) **OPS-15** · P2 · S — docs(adr): documentar o processo de ADR e o template em DECISIONS.md. Depende de OPS-6.~~ Feito: #293.
- ~~[#215](https://github.com/marcus-vreis/VisionForge/issues/215) **OPS-16** · P2 · S — docs(frontend): README do frontend, engines do Node e proxy do Vite configurável. Depende de SEC-5, OPS-6.~~ Feito: #293.
- ~~[#218](https://github.com/marcus-vreis/VisionForge/issues/218) **OPS-17** · P2 · S ✋ — docs(roadmap): criar docs/ROADMAP.md e consertar links do roadmap arquivado. Depende de OPS-12.~~ Feito: #285.
- ~~[#216](https://github.com/marcus-vreis/VisionForge/issues/216) **OPS-18** · P2 · S ✋ — docs(custom): declarar a estabilidade da API de user_tasks/user_models e travar a assinatura com teste. Depende de DOC-5.~~ Feito: #293.
- ~~[#209](https://github.com/marcus-vreis/VisionForge/issues/209) **OPS-19** · P2 · S — fix(cli): doctor nomeia CUDA_VISIBLE_DEVICES e --help sai em UTF-8 no console cp1252.~~ Feito: #252.

## Decisões do mantenedor

Ainda abertas, todas do paper e à espera do mantenedor ou do orientador:

- PAP-1 (#177): entregar o texto do Overleaf e dizer se substitui ou mescla o paper.md.
- PAP-9 (#229): facilitador do estudo de usabilidade, pré-registro externo e n-alvo (aguarda orientador).
- PAP-11 (#230): liberar as fichas de literatura do repositório privado e definir onde o preprint será submetido.

Já decididas e implementadas (conferido em 2026-11-24 pelo estado das issues):
STAT-3 (#162), STAT-6 (#170), STAT-7 (#212 e ADR-242), SEC-1 (#156), SEC-2 (#157),
SEC-8 (#164), SEC-10 (#176), SEC-11 (#223, ADR-195, revertido pelo ADR-243: o
ultralytics é dependência obrigatória), SEC-12 (#226), GUI-2 (#201), GUI-8 (#224),
GUI-15 (#208), GUI-16 (#227), DOC-1 (#171), DOC-10 (#219), DOC-11 (#222),
DOC-15 (#221), PAP-2 (#181), PAP-3 (#166), PAP-6 (#180), PAP-12 (#231), OPS-1 (#174),
OPS-2 (#175), OPS-4 (#173), OPS-5 (#183), OPS-11 (#189), OPS-12 (#217),
OPS-17 (#218), OPS-18 (#216).

## Ainda sem task

Itens das fontes que ficaram de fora desta rodada, para a próxima triagem.

- AUDIT achado 19: cobertura fraca em utils/selftest.py (46 %), gui/server.py (69 %), gui/updater.py (77 %), __main__.py (80 %), colab_remote_runner.py (80 %); nenhuma task de testes de CLI (OPS-7 só sobe o gate global).
- ~~AUDIT achado 18 (parte): 74 warnings da suíte e '-W error' para as categorias próprias não viraram task (OPS-13 trata só os sleeps).~~ Feito: #400.
- AUDIT seção 6 ganhos rápidos sem task: ~~'visionforge gui --check'~~ (#401), badge de versão do PyPI no site lido em build time, ~~'visionforge doctor --json' no bug_report.yml~~ (#398), página /docs/changelog no site gerada do CHANGELOG, 'Cite this repository' com DOI de versão.
- AUDIT seção 6 apostas maiores sem task: ~~'visionforge reproduce <bundle>' (re-treina 1 seed e compara com o IC)~~ (#336, ADR-210), catálogo de experimentos em SQLite no lugar de varrer outputs/, figura 'tempo até o primeiro treino' no paper.
- reviews product-competitive medium: risco de diluição por sete integrações externas em uma semana (manutenção contra APIs de terceiros) não virou task; é decisão de produto.
- Entry-point visionforge.exporters para exportadores de terceiros: resolvido no ADR-244 (`visionforge export`, `core/exporter_plugins.py`, `docs/custom/EXPORTERS.md`). Os exportadores embutidos não foram migrados; a GUI não lista plugins.
- Tracking (MLflow/W&B) para as demais tarefas: resolvido na #286 (ADR-197); regressão, segmentação, anomalia, detecção e tarefas próprias exportam o `run.json` ao fim do treino.
- Anomalia: campo do AUROC por época calculado no split de teste com nome de validação: resolvido no ADR-241. O campo passou a `test_auroc` no `history`, no evento `epoch_end`, na retomada e nos trackers; runs antigos são lidos com o nome novo por um normalizador em cada lado (`core/history_keys.py`, `frontend/src/lib/history-keys.ts`). Ficam com `val_` o `val_image_f1` e o `val_threshold`, também medidos no teste.
- Tour da aba Código para tarefas custom: resolvido. `GET /api/custom/{key}/code-tour` lê com `inspect` os hooks da classe registrada (`build_loaders`, `build_model`, `compute_loss`, `compute_metrics` e o `run` do Nível 2); função sem texto-fonte vira nota; `off` no modo servidor (`core/custom_code_tour.py`, `docs/gui/codigo.md`).
- Citação do SUS (Brooke) só quando os resultados de usabilidade entrarem no paper, conferida na fonte.
- Seletor de custom_model na GUI: resolvido. A etapa Modelo da classificação tem o campo **Modelo próprio**, que lista o que `GET /api/model/custom` acha em `user_models/` e preenche `model.custom_model`; sem nada registrado, o campo aponta `user_models/` e `docs/custom/MODELS.md`. No modo servidor a rota é `off` e o campo não aparece. `docs/custom/MODELS.md` descreve o campo.
- Achados 19 e 18 e parte da seção 6 do AUDIT: resolvidos em #398 (`doctor --json` no bug_report.yml), #399 e #402 (cobertura de selftest, updater, `__main__` e colab_remote_runner), #400 (warnings 116 → 0 e `filterwarnings = error` para as categorias próprias) e #401 (`gui --check`).
- ~~`pin_memory=True` sem acelerador~~ Resolvido: o `pin_memory` do config só vale quando o treino roda em CUDA (`core/pin_memory.py`); em CPU ou MPS o DataLoader recebe `False` e o aviso sumiu da suíte.
- Médias macro divergentes: refutado. `_confusion_metrics` em `core/metric_ci.py` já tira a média só das classes presentes, como o sklearn sem `labels` usado em `core/evaluator.py`. O teste `test_macro_point_matches_the_evaluator_when_a_declared_class_is_absent` (`tests/core/test_metric_ci.py`) fixa isso de ponta a ponta, com 4 classes declaradas e 3 presentes.
- `gui --check` (#401) não sobe o servidor: confere import, build da SPA, `/api/health` chamado direto e porta livre. Resolvido por `--smoke`: uvicorn numa porta efêmera de 127.0.0.1, GET em `/api/health` e encerramento limpo.
- ~~`select_on: last` (ADR-242) com `early_stopping_patience > 0` ou com o scheduler `plateau`.~~ Resolvido: as duas combinações são recusadas no config da classificação, no pedido do K-fold de regressão e segmentação e no runner.
- Paridade de estratégias (critério 2 da `1.0.0`, `tests/test_strategy_parity.py`, matriz em `docs/dev/DOMAIN.md`): nenhuma célula diverge entre GUI e `visionforge run`. O K-fold de anomalia fica fora de "onde estatisticamente válida" (ADR-269, decisão D-025) e o de detecção existe nas duas superfícies (ADR-270): critério cumprido.
- ~~Comparação de modelos de uma seed (ADR-044, `/api/<task>/compare`) não tem `kind` no envelope de `visionforge run` para regressão, segmentação, detecção e anomalia.~~ Resolvido no ADR-262: `strategy.kind: model_comparison`, com o relatório e o grupo do Histórico de `core/run_groups.finish_model_comparison`, o mesmo da rota.
- ~~A comparação de modelos de uma seed não gera tabela `.tex` (`report_to_latex` não tem forma para o relatório dela), na GUI e na CLI; as outras estratégias geram.~~ Resolvido no ADR-264: `model_comparison_to_latex`, na forma da tabela do sweep, sem intervalo nem teste.
- ~~A comparação de modelos de uma seed não confere os `model_names` antes de treinar, na GUI e na CLI: um nome inválido falha só a sua tentativa, depois das anteriores.~~ Resolvido no ADR-263: `core.comparison.validate_model_names` confere todos os nomes com a classe de config da tarefa antes do primeiro treino (rota 422, CLI código 2).
- ~~A comparação de modelos de uma seed varia só `model.name`: com `model.custom_model` ou `model.timm_model` na config base (regressão, segmentação), o `name` é ignorado e cada tentativa treina o mesmo modelo, na GUI e na CLI.~~ Resolvido no ADR-265: `validate_model_names` recusa a comparação (rota 422, CLI código 2) quando a config base fixa um desses campos, dizendo qual.
- `visionforge reproduce` de sweep (ADR-267) não compara o teste da vencedora: o grupo do sweep não guarda o `evaluation_metrics` dos filhos (`run_groups._child`). Guardá-lo seria campo aditivo no `run.json`. ~~O sweep de classificação (blocos `grid_search`, `random_search`, `model_comparison`) segue saindo com código 2 no `reproduce`.~~ Resolvido no ADR-273 (e o sweep de classificação compara o teste, que o grupo dele guarda).
- `visionforge reproduce` de K-fold (ADR-268): ~~o K-fold de classificação (bloco `cross_validation`) segue saindo com código 2, embora o grupo dele já grave `select_on`, `shuffle` e `fold_seed`.~~ Resolvido no ADR-271 (#483). ~~O `n_te/n_tr` do intervalo é aproximado por `1/(K−1)`; gravar `train_size`/`val_size` por fold daria o valor exato.~~ Resolvido no ADR-287: cada fold grava `train_size` e `val_size` e o intervalo usa a média das razões por fold; registro sem os campos segue com `1/(K−1)`. Não há modo de reproduzir numa partição nova (o K-C do material do D-012), que perguntaria se a estimativa se repete com outros folds. O fator 2 do intervalo só foi checado numa simulação de brinquedo; falta checar a cobertura com um K-fold real.
- `Dockerfile`: o build da imagem instala `opentelemetry-api<1.46` porque o 1.46.0 quebra o fastapi 0.165.1 (`get_logger` só por nome; toda requisição 500 no container). Tirar o teto quando um fastapi novo chamar do jeito novo; o job `oauth2-proxy + mock OIDC + server mode` confere.
- Proposta: a comparação de modelos de uma seed poderia variar a fonte do modelo (`model.timm_model` ou `model.custom_model` por tentativa); hoje isso é feito com `replicated_comparison` ou sweep (ADR-265).
- ~~`select_on` só existe no K-fold de classificação: regressão e segmentação usam `TaskCvRequest` e não têm a opção.~~ Resolvido: `TaskCvRequest.select_on` (padrão `best`) chega ao K-fold de regressão e de segmentação pela API, pela CLI e pelo cartão Cross-validation da GUI (adendo ao ADR-242).
- Contrato `run.json` e `user_tasks/`/`user_models/` (critério 1 da `1.0.0`): o inventário e os testes de contrato entraram (`docs/dev/DOMAIN.md`, `tests/core/test_run_json_contract.py`, `tests/tasks/test_user_surface_contract.py`); a garantia está escrita em `docs/STABILITY.md` (ADR-275) e o critério segue aberto pelas lacunas abaixo. Nenhum leitor quebrou com um run antigo e nenhum campo lido ficou sem gravador. Lacunas, sem task: ~~(1) o `run.json` não tem versão própria (só `config.schema_version`)~~ resolvido: `record_version` (ADR-275); (2) o git só tem `run.json` real gravado pela 0.14.0, pela 0.17.0 e pela 0.23.0 (classificação) e pela 0.18.2 (classificação, segmentação, detecção), nenhum de regressão ou anomalia nem de grupo antigo; ~~(3) `tests[]`, `artifacts.onnx`, o `metric_cis` fora da classificação, o backend Ultralytics e os trackers MLflow/W&B/Comet não são exercitados~~ resolvido: `tests/core/test_run_json_rare_fields.py`, `test_run_json_gap_fields.py` e `test_run_json_yolo_and_trackers.py` exercitam todos eles; seguem sem exercício os clientes reais de MLflow, W&B e Comet (extras opcionais, com substituto em memória nos testes), o Ultralytics a partir de pesos pré-treinados e o `dataset_cleanup` por um job do modo servidor de ponta a ponta; ~~(4) a docstring de `TaskSpec.run` (`tasks/base.py`) cita `write_run_json` no `ctx`, que `TaskRunContext` não tem~~ corrigida (ADR-275).

## Fusões e ajustes do crítico

- PAP-7 fundida em STAT-3: mesmo problema (IC bootstrap percentil em significance.py:253 incoerente com o teste), mesmos arquivos; sources somadas, decisão de método única.
- PAP-8 fundida em PAP-6: ambas editam paper.bib e o State of the field; um PR de referências com teste de chaves.
- DOC-7 fundida em OPS-6: mesmas linhas do CONTRIBUTING.md (delete-branch, Node, BlockRegistry, codespell); o 'engines' do package.json foi para OPS-16.
- DOC-12 fundida em OPS-11: mesmo checklist pós-release no RELEASING.md; o script sync_site_release.py entrou em OPS-11.
- GUI-14 fundida em OPS-9: tags e responses= tocam os mesmos decorators de todos os routers e o mesmo snapshot openapi_paths.json; S8415 (73) é a mesma dívida do achado 17.
- Parte do preconnect do Google Fonts da GUI-13 movida para SEC-2 (mesmo frontend/index.html, mesmo achado R8); GUI-13 ficou com skip link, toque 44 px e metas, depois de SEC-2.
- Remoção das fontes não usadas (geist, space-grotesk, jetbrains-mono) da GUI-12 movida para SEC-5 (mesmo package.json); GUI-12 depende de SEC-5.
- paper/paper.md:112 saiu de DOC-1 e entrou em PAP-5 (paper depende do retorno do Overleaf, PAP-1); a frase de AGPL no paper saiu de SEC-10 para PAP-5; a tagline 'no cloud' saiu de SEC-10 e fica só em DOC-1.
- Issue de continuação 'aba Código para as demais tarefas' saiu de OPS-12: já coberta por GUI-4..8.
- GUI-1 rebaixada de P0 para P1: é produto (não altera números publicados nem privacidade); continua a primeira do bloco de produto.
- GUI-8 rebaixada de P1 para P2 e agora depende de SEC-11: mostrar código AGPL de terceiros só faz sentido depois da decisão de licença.
- DOC-11 rebaixada de P1 para P2: depende de DOC-9, DOC-10 e DOC-15 e de decisão de publicação.
- OPS-6 perdeu a dependência de OPS-1: delete_branch_on_merge está desligado de propósito (memória do usuário), então o texto é 'apague sua branch' sem esperar configuração; ligar ou não virou decisão em OPS-1.
- STAT-4 passou a depender de STAT-3 (mesmo arquivo significance.py; evita conflito); STAT-3 depende de STAT-1 (diff em stage no mesmo arquivo).
- Conferência por amostragem (crítico, 2026-11-09, worktree em fix/stats-augment-wilcoxon sobre d004a38): STAT-1 frase errada do pos_embedding confirmada em DECISIONS.md:7594 e CHANGELOG.md:145, correção do piso já em significance.py:257; SEC-1 reproduzido (Host evil.example -> 200); SEC-3 reproduzido (422 com o sentinela); SEC-2 confirmado (sem CSP, preconnect em index.html:20-21); SEC-6 confirmado (só DVC_NO_ANALYTICS em src); SEC-8 confirmado (weights/*.pt em _CONVENTIONAL, without_local_paths só no run.json); STAT-3/PAP-4 confirmados (4 células IC excluindo zero com p>0,05; H3 'rejected'); GUI-1/GUI-4/GUI-11/GUI-9/DOC-1/DOC-5/OPS-4/PAP-3 confirmados nas linhas citadas. Nenhuma task conferida estava errada.
- OPS-19 nova (crítico): AUDIT achados 20 e 21 não tinham task; 21 está meio refutado (já existe reconfigure UTF-8 em __main__.py:349-352), sobra só o --help impresso antes dele.
- Refutados pelos especialistas e mantidos fora: AUDIT 15 (PyPI já tem provenance PEP 740; classifiers Windows/Linux já existem, macOS não deve entrar sem CI); Sentry do ultralytics não dispara (exige ARGV[0]=='yolo'); segmentation fine-tuning com children[-1] não é bug (último filho é a cabeça densa); prévia de augmentation ignora augment sem efeito visível; backlog linhas 35/38 sobre LaTeX/Markdown já resolvidas; AUDIT 13 tinha a causa errada (core/__init__ eager, não blocks.anomaly), corrigida em GUI-11; #86 com lista de hotspots desatualizada (lista atual em OPS-8); AUDIT 18 recontado (40 sleeps em 24 arquivos).

## Como manter

- Uma task fechada fecha a issue pelo PR (`Closes #N`). Este arquivo não precisa ser editado a cada PR;
  ele é regenerado na próxima triagem.
- Achado novo vira issue com o mesmo formato: problema com arquivo:linha, evidência, proposta,
  critério de aceite checável, arquivos, dependências e se precisa de ADR.

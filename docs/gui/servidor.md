# Modo servidor — um VisionForge para várias pessoas (experimental)

> **Leia antes de instalar.** O modo servidor é **experimental** e é para um
> **grupo conhecido** (um laboratório, uma turma), não para desconhecidos nem
> para a internet aberta. Ele identifica quem entrou por um proxy de login,
> isola datasets, runs e fila por pessoa, enfileira os treinos das cinco tarefas
> e das estratégias, aceita upload de `.zip`, cota de disco e tokens por perfil.
> O isolamento do **código** que treina depende de um sandbox que **você, o
> operador, configura**: sem ele, o treino roda como o mesmo usuário do sistema
> que o servidor. Veja "O que este modo NÃO faz" antes de decidir. Fica fora
> dos critérios da `1.0.0` (ADR-274).

Esta página sai do código atual (`gui/server_mode.py`) e das decisões ADR-212
a ADR-227, ADR-245 a ADR-258 e ADR-274. O que não foi testado está marcado
como *não verificado*.

## Para quem é

Para um grupo cujos membros o operador conhece e pode chamar: um laboratório,
uma turma. A ameaça considerada é a do colega que olha o que não devia ou
erra o caminho de um arquivo, não a de um desconhecido que quer atacar o
servidor. Quem **não** deve usar este modo: um serviço aberto a quem se
cadastra, ou qualquer instalação em que alguém possa trazer código de uma
pessoa em quem o operador não confia. Se esse for o seu caso, o VisionForge
ainda não oferece isso; abrir esse escopo seria uma decisão nova, com limites
por job, retenção e auditoria (ADR-274).

## O que existe, e o que cada peça garante

| Peça | O que garante | O que não garante |
| --- | --- | --- |
| Identidade pelo proxy (`--trusted-proxy`) | Só o endereço do proxy é atendido (403 para os outros); o nome vem do cabeçalho do proxy e o `X-VF-Profile` do navegador é ignorado; o servidor não sobe sem `--trusted-proxy` | Senha, 2FA, limite de tentativas e HTTPS: são do proxy e da sua configuração |
| Classe de cada rota | Toda rota é aberta, do dono, confinada às pastas da pessoa, de código próprio ou desligada; um teste percorre a tabela de rotas e falha se uma rota nova não tiver classe | Que uma rota nova esteja certa na classe que recebeu |
| Isolamento por dono | Runs, fila, eventos e arquivos só do dono (404 para o alheio); datasets só na pasta da pessoa ou nas compartilhadas pelo operador | Isolamento no sistema operacional: é regra do servidor, não do disco |
| Fila | Cada pessoa vê os seus jobs e, dos outros, só quantos estão na frente; a vez rotaciona entre pessoas; no máximo `--max-queued` por pessoa | Justiça por tempo de GPU: a vez conta treinos |
| Um processo por treino | Ambiente sem tokens, pasta de configuração vazia, pasta temporária, parada por stdin e encerramento depois do prazo | Isolamento de arquivos: é o mesmo usuário do sistema |
| Sandbox do operador (`VISIONFORGE_JOB_WRAPPER`) | O servidor roda o seu comando na frente de cada treino e diz a ele quais pastas o job usa; o exemplo `deploy/server/job-sandbox-bwrap.sh` esconde a configuração e as pastas das outras pessoas | Que o seu comando isole: o servidor não confere |
| Tarefas próprias (`--allow-user-code`) | Desligadas por padrão; ligadas, exigem o sandbox, e o arquivo só é importado no processo filho | Segurança além do que o seu sandbox der |
| Upload de `.zip` | Em partes que se retomam, 3 abertos por pessoa, limite `--max-upload-gb`, confere o tamanho descompactado, expira em 24 h | Limpeza por relógio (veja abaixo) |
| Apagar o dataset depois do treino | Quando a pessoa marca, apaga ao fim do treino e registra no log e no `run.json` (`dataset_cleanup`) | Que apague sem a pessoa marcar |
| Cota de disco (`--quota-gb`) e ações (`--max-actions`) | Recusa (507, 429) antes de começar uma ação que grava ou pesa | Limite durante a escrita; reserva de espaço |
| Tokens por perfil | Cifrados em disco se o operador definir `VISIONFORGE_TOKEN_KEY`; GitHub OAuth e publicação com o token de quem treinou | Cifra sem a variável: ficam em texto puro, com aviso no log |
| Comandos do operador | `visionforge server people`, `export` e `remove` | Conformidade com a LGPD ou outra lei (veja "Operar o servidor") |
| CI | Sobe o oauth2-proxy com um provedor de teste e duas contas; treina na CPU dentro do bubblewrap de exemplo | Um provedor real, a GPU, HTTPS |

## O que este modo NÃO faz

Lacunas conferidas no código e nas decisões em 2026-12-04. O que o servidor
não faz continua sendo seu como operador.

- **Não isola o código por conta própria.** Não cria contêiner nem conta de
  sistema por job. Sem `VISIONFORGE_JOB_WRAPPER`, um treino lê tudo o que o
  usuário do sistema do servidor lê: a pasta de configuração e as pastas das
  outras pessoas. Com o comando, o isolamento é o que o comando fizer, e o
  servidor não consegue conferir (ADR-254).
- **Não limita GPU, memória nem tempo por job.** O único relógio é o da
  parada: 10 minutos depois do pedido de parar, o processo é encerrado. Um
  treino roda enquanto durar e a vez da fila conta treinos, não tempo. As
  ações de avaliação dividem a GPU ou o processador com o treino em andamento.
- **Não fecha a rede do job.** O sandbox de exemplo deixa a rede e a GPU
  abertas; um job pode enviar o que lê para fora. Treinos reais dentro do
  sandbox rodaram na CI, na CPU. *Não verificado:* a GPU dentro do sandbox e
  os caches de pesos pré-treinados baixados lá dentro.
- **Não apaga nada por tempo.** Não há retenção de runs, datasets nem contas;
  o disco só diminui quando alguém apaga. Um `.zip` parado por 24 h só é
  removido quando a mesma pessoa começa outro envio. O dataset só é apagado
  ao fim do treino se a pessoa marcar a opção.
- **Não tem papéis.** Autorizar é "ser o dono do perfil". Não há administrador
  na interface nem compartilhamento entre pessoas, só as pastas
  `--datasets-dir` do operador; quem administra usa a linha de comando no
  servidor.
- **Não registra auditoria por pessoa.** Não há log de quem leu, baixou ou
  apagou o quê. O servidor registra a exclusão do dataset depois do treino; o
  resto do rastro é o do seu proxy.
- **Não foi testado com um provedor de login real.** A CI e o exemplo do
  repositório usam um provedor de teste, em HTTP e com `--cookie-secure=false`.
  GitHub, Google, uma instituição, HTTPS e o Authelia ficam por sua conta.
- **Não mede a cota durante a escrita.** O limite de disco é um só para todos
  e é conferido antes da ação; um treino em andamento pode passar dele.
- **Não oferece o que depende do disco ou da conta do servidor:** Colab, DVC,
  MLflow local, download do Kaggle, o Drive pela API do Google e a criação de
  outro perfil. Uma pasta compartilhada é só de leitura.

## O que muda em relação ao uso local

No seu computador, o VisionForge confia em quem abre a página: o perfil é uma
escolha do navegador. Num servidor isso não basta, porque qualquer pessoa
poderia escolher o perfil de outra. No modo servidor:

- **O login fica num proxy.** O VisionForge não tem tela de senha. Um proxy
  reverso que faz login (oauth2-proxy, Authelia) fica na frente, com a conta do
  GitHub, do Google ou da instituição, e diz ao VisionForge quem entrou.
- **Só o proxy é atendido.** Um pedido que chega direto à porta do VisionForge,
  sem passar pelo proxy, é recusado (403).
- **Cada conta tem a sua pasta.** O nome que o proxy informa vira o perfil da
  pessoa, criado no primeiro acesso em `outputs/profiles/`. O que o navegador
  mandar como perfil é ignorado.
- **O que não está pronto responde 404**, com a mensagem "Esta função não está
  disponível quando o VisionForge roda como servidor".
- **A tela mostra só o que funciona.** Ao abrir, a página pergunta ao servidor
  o que ele oferece e esconde o resto (veja "Como a tela muda").

## Como a tela muda

Num servidor compartilhado a página é a mesma, com menos botões:

- **Sem "procurar pasta".** O seletor abriria uma janela na tela do servidor,
  não na sua. O caminho do dataset é digitado, e logo abaixo do campo a página
  lista as pastas que o servidor aceita: a sua primeiro, depois as
  compartilhadas. Copie uma delas e complete com o nome do dataset.
- **As estratégias aparecem como na instalação local** (validação cruzada,
  busca, comparação, réplicas). Uma busca ou uma variante só pode variar campos
  de número, de escolha e o nome do modelo: o dataset, os pesos e as pastas
  ficam os do formulário (veja "Estratégias num servidor").
- **O botão "datasets" abre "Baixar" e "Explorar".** No download, o
  formulário pede o nome de uma pasta, não um caminho, e mostra para onde o
  dataset vai: uma subpasta da sua pasta de datasets. Não há Kaggle na lista,
  e a chave do Roboflow ou do Hugging Face é digitada a cada download (veja
  "Pôr um dataset no servidor"). No Laboratório, as pastas são digitadas e o
  que ele cria vai para a sua pasta (veja "O Laboratório num servidor").
- **"Criar dataset de exemplo"** grava o exemplo na sua pasta de datasets.
- **As prévias** de aumento e de pré-processamento e a **auditoria** do
  dataset funcionam como no uso local, sobre um dataset das suas pastas ou das
  compartilhadas. As imagens de uma prévia ficam numa pasta do seu perfil
  (`preview_cache`), e cada prévia nova substitui a anterior.
- **Sem Colab**, sem aviso de atualização e sem as abas de tarefas próprias.
- **No Histórico**, um run mostra métricas, gráficos, "Carregar no
  formulário" e o que dá para fazer com o modelo: retomar um run parado,
  testar em outro dataset, Grad-CAM, inferência em lote e exportar ONNX. Onde
  a ação pede uma pasta de imagens, o caminho é digitado e a página lista as
  pastas aceitas, como no campo do dataset. O run também pode ser baixado
  ("Bundle do experimento" e "Markdown") e publicado no Hugging Face Hub, no
  Zenodo e no GitHub; o DVC não aparece (veja "Tirar um run do servidor").
- **Na primeira visita** a página pergunta como chamar você e qual saudação
  prefere. A resposta fica no seu perfil, no servidor: vale em qualquer
  navegador, e "Trocar nome", no menu, muda depois. A conta e a pasta não
  mudam com o nome.
- **O menu do seu nome** mostra a conta com que você entrou e a sua pasta, e
  não há outro perfil para escolher. Em **Integrações** você liga o envio dos
  seus próximos treinos ao Weights & Biases e ao Comet: escolha o projeto e
  salve a sua chave, que fica guardada no servidor, só para o seu perfil, e
  nunca volta para a tela. Se um envio falhar, o run mostra o aviso e o botão
  de reenviar. O MLflow local não aparece: ele grava num arquivo do disco do
  servidor, que você não teria como abrir.
- **Guia:** o tour da interface e o guia do primeiro treino, que usa o
  dataset de exemplo. *Não verificado:* o guia do primeiro treino percorrido
  até o fim num servidor.

## Como ligar

```powershell
visionforge gui --server --trusted-proxy 127.0.0.1 --allowed-host visionforge.meulab.org
```

| Opção | Para que serve |
| --- | --- |
| `--server` | Liga o modo servidor. Sem ela nada muda. |
| `--trusted-proxy <endereço>` | IP (ou bloco CIDR, como `172.18.0.0/16`) do proxy de login. Obrigatória: sem ela o servidor não sobe. Pode repetir. |
| `--user-header <nome>` | Cabeçalho em que o proxy informa a conta. O padrão é `X-Forwarded-User` (oauth2-proxy); no Authelia é `Remote-User`. |
| `--datasets-dir <pasta>` | Pasta de datasets que todos podem **ler**. Pode repetir. A pasta precisa existir. |
| `--max-actions <número>` | Quantas ações pesadas rodam ao mesmo tempo fora da fila, somando todas as pessoas. O padrão é 2. Veja "Ações que rodam na hora". |
| `--max-queued <número>` | Quantos treinos **cada pessoa** pode ter esperando ou rodando na fila. O padrão é 3. Veja "A fila". |
| `--quota-gb <número>` | O máximo que a pasta de **cada pessoa** pode ocupar, em GB (aceita decimais, como `0.5`). Sem ela não há limite. Veja "Cota de disco". |
| `--allow-user-code` | Deixa cada pessoa guardar arquivos de tarefa próprios. Só inicia com `VISIONFORGE_JOB_WRAPPER` definido. Veja "Tarefas próprias num servidor". |
| `--max-upload-gb <número>` | O maior `.zip` que uma pessoa pode enviar de uma vez como dataset, em GB. O padrão é 5. Veja "Enviar um dataset (.zip)". |
| `--allowed-host <nome>` | O nome público pelo qual as pessoas chegam (o do proxy). |

Deixe o VisionForge escutando só em `127.0.0.1` (o padrão) quando o proxy roda
na mesma máquina. Se o proxy roda em outra máquina ou em outro contêiner, use
`--host` com o endereço da rede interna e feche a porta para o resto no
firewall.

### O que o proxy precisa fazer

1. Exigir login em **todas** as rotas, menos `GET /api/health` (que serve para
   o proxy saber se o VisionForge está de pé).
2. Enviar a conta autenticada no cabeçalho combinado e **apagar** esse
   cabeçalho de qualquer pedido que venha do navegador. O oauth2-proxy e o
   Authelia fazem isso por padrão; num proxy montado à mão, confira.
3. Servir por HTTPS.

Com o oauth2-proxy, isso foi conferido numa instalação de verdade: veja
"Exemplo com oauth2-proxy" logo abaixo. O Authelia não foi testado.

### Exemplo com oauth2-proxy

O arquivo [`deploy/server/docker-compose.yml`](../../deploy/server/docker-compose.yml)
sobe três contêineres numa rede só deles: um provedor de login de teste
(`mock-oauth2-server`, que aceita qualquer nome), o oauth2-proxy e o
VisionForge (imagem de CPU do `Dockerfile` do repositório) em
`--server --trusted-proxy 172.30.42.10 --datasets-dir /work/datasets`. A porta
do VisionForge não é publicada: só a do proxy (4180) e a da página de login
(9080), ambas em `127.0.0.1`.

```bash
export OAUTH2_PROXY_COOKIE_SECRET="$(python3 -c 'import base64,secrets; print(base64.urlsafe_b64encode(secrets.token_bytes(32)).decode())')"
export OAUTH2_PROXY_CLIENT_SECRET="$(python3 -c 'import secrets; print(secrets.token_urlsafe(24))')"
docker compose -f deploy/server/docker-compose.yml up --build
```

Abra `http://localhost:4180` e entre com qualquer nome. Os dois segredos vêm
do ambiente e não ficam no repositório; sem eles o compose não sobe. Para usar
de verdade, troque o provedor de teste pelo da instituição (as URLs que o
nomeiam estão no arquivo) e ponha HTTPS na frente do proxy.

O job `server-proxy.yml` da CI sobe esse mesmo arquivo a cada mudança no
servidor, no `Dockerfile` ou nele, entra com duas contas pela página de login
(`scripts/check_server_proxy.py`) e confere:

- sem login, uma página vai para o login do provedor e a API é recusada,
  também quando o pedido traz `X-Forwarded-User`; nada chega ao VisionForge;
- `GET /api/health` passa sem login;
- `/api/session` de cada conta traz o nome com que ela entrou, e um
  `X-Forwarded-User` com o nome da outra conta, enviado pelo cliente, não muda
  isso;
- um treino de 1 época de uma conta aparece no histórico dela; a outra não o
  vê no histórico, recebe 404 ao pedi-lo e não vê o dataset de exemplo dele;
- a porta do VisionForge não responde de fora da rede, e de dentro dela, de um
  endereço que não é o do proxy, responde 403 mesmo com `X-Forwarded-User`.

*Não verificado:* um provedor real (GitHub, Google, institucional), HTTPS, o
Authelia, e o proxy na mesma máquina que o VisionForge (`--trusted-proxy
127.0.0.1`).

### Testar tarefas próprias numa máquina local

Para experimentar **Minhas tarefas** (`--allow-user-code`) com a pilha acima, use o
override [`deploy/server/docker-compose.user-code.yml`](../../deploy/server/docker-compose.user-code.yml).
Ele troca o comando do VisionForge (acrescenta `--allow-user-code`), define
`VISIONFORGE_JOB_WRAPPER` com o `job-sandbox-bwrap.sh` montado no contêiner e
constrói `visionforge:cpu-sandbox`, a imagem de CPU mais o bubblewrap. O
provedor continua o de teste: qualquer nome entra, e os dois segredos são
gerados na hora e só existem no seu terminal. Só para teste: o override
desliga o seccomp, o AppArmor e o mascaramento do `/proc` do contêiner, que o
bubblewrap precisa para montar o sandbox. Não use num servidor compartilhado.

```powershell
$env:OAUTH2_PROXY_COOKIE_SECRET = .venv\Scripts\python.exe -c "import base64,secrets; print(base64.urlsafe_b64encode(secrets.token_bytes(32)).decode())"
$env:OAUTH2_PROXY_CLIENT_SECRET = .venv\Scripts\python.exe -c "import secrets; print(secrets.token_urlsafe(24))"
docker compose -f deploy/server/docker-compose.yml build visionforge
docker compose -f deploy/server/docker-compose.yml -f deploy/server/docker-compose.user-code.yml up --build -d --wait
```

Abra `http://localhost:4180`, entre com qualquer nome e vá a **Datasets >
Minhas tarefas**. A mesma conferência pela API, entrando pelo formulário do
provedor como o navegador:

```powershell
.venv\Scripts\python.exe -c "import sys; sys.path.insert(0, 'scripts'); import check_server_proxy as c; r = c.login('http://localhost:4180', 'http://localhost:9080', 'marcus').get_json('/api/custom-sources'); print(r.status, r.body)"
```

`200` com `{"sources":[],"tasks":[]}` quer dizer que as tarefas próprias estão
ligadas (sem o override a rota responde `404`). Para conferir só o sandbox:

```powershell
docker compose -f deploy/server/docker-compose.yml -f deploy/server/docker-compose.user-code.yml exec -e VISIONFORGE_JOB_WORKDIR=/tmp visionforge bash /opt/vf-deploy/job-sandbox-bwrap.sh --ro /opt/venv --ro /opt/python /opt/venv/bin/python -c "print('dentro do sandbox')"
```

Para encerrar e apagar os runs da pilha (o volume `visionforge-outputs`):

```powershell
docker compose -f deploy/server/docker-compose.yml -f deploy/server/docker-compose.user-code.yml down -v
```

Os dois `-f` valem para todo comando `docker compose` desta pilha, inclusive
o `down`.

*Não verificado:* o override rodando (o `docker compose config` valida; a
pilha não foi subida porque o Docker não estava ativo), o bubblewrap dentro do
contêiner no Docker Desktop com WSL2 e uma tarefa própria treinando nele.
Nenhum cache de pesos é montado no sandbox, então uma tarefa que baixa pesos
pré-treinados não tem onde gravá-los.

## Onde ficam os datasets

No modo servidor uma pessoa só consegue apontar para duas áreas do disco:

- **A pasta dela:** `outputs/profiles/<perfil>/datasets/`, criada no primeiro
  acesso. O que entra ali vem de um `.zip` enviado do seu computador, de um
  download pela tela, do dataset de exemplo, do Laboratório ou de quem
  administra o servidor (veja "Pôr um dataset no servidor").
- **As pastas compartilhadas:** as que o servidor recebeu em `--datasets-dir`.
  Servem para os datasets que o grupo todo usa.

`GET /api/session` devolve essas pastas em `dataset_dirs`, a da pessoa
primeiro. O caminho do dataset precisa ser completo e estar dentro de uma
delas; qualquer outro é recusado com a mensagem "Neste servidor o dataset
precisa estar na sua pasta de datasets ou numa pasta compartilhada". Os nomes
de subpasta (`train`, `images`, `train.csv`) não podem conter `..` nem começar
na raiz do disco.

Um limite conhecido: no manifesto CSV da regressão, uma linha pode citar uma
imagem por caminho completo. O servidor não abre esse arquivo, mas a contagem
de "imagens ausentes" revela se ele existe.

## O que um treino pode usar

Ao enviar um treino, o servidor confere o formulário inteiro antes de pôr o job
na fila:

- **Dataset e pesos** precisam estar na sua pasta (`outputs/profiles/<perfil>/`)
  ou numa pasta compartilhada.
- **Tudo o que o run grava** (modelos, gráficos, logs, relatórios) vai para a
  sua pasta. Uma pasta compartilhada é só de leitura.
- **Nome do modelo** precisa ser um nome (`resnet18`, `yolo11n`,
  `convnext_tiny.fb_in22k`), não um caminho nem um endereço. Sem isso, um nome
  como `../pesos` faria o servidor abrir um arquivo qualquer como checkpoint.
- **Modelo próprio** (`custom_model`) não é aceito: é código trazido por quem
  usa.
- **Detecção com Ultralytics** tem duas regras a mais, porque a biblioteca
  executa o que estes arquivos contêm. Os pesos (`model.weights_path`), se
  estiverem na sua pasta, precisam ser de um treino seu feito neste servidor
  (`outputs/profiles/<perfil>/models/<run>/weights/...`); um `.pt` enviado
  dentro de um dataset é recusado. E um `data.yaml` seu (`data.data_yaml`) não
  é aceito: aponte a pasta do dataset (`data.base_dir`). Um arquivo que o
  operador pôs numa pasta compartilhada vale nos dois casos.

## A fila

Cada pessoa vê os próprios jobs por inteiro. Dos outros aparece só um número:
quantos estão rodando ou esperando na frente do seu primeiro job (ou, se você
não tem job, quantos há na fila). Um run de outra pessoa responde como um run
que não existe: não dá para ler o progresso, o resultado nem parar.

### Limite por pessoa e vez de cada um

- **Limite:** cada pessoa pode ter no máximo `--max-queued` treinos (3, se você
  não disser) esperando ou rodando, somando todas as filas. Uma estratégia
  (sweep, réplicas, K-fold) conta como um treino. O seguinte recebe o aviso
  "Você já tem 3 treino(s) na fila ou rodando" (erro 429) e nada entra na
  fila: espere um terminar ou cancele um na fila e envie de novo. O limite é
  de cada pessoa; os outros continuam enviando.
- **Vez:** quando a GPU fica livre, o próximo treino não é o mais antigo da
  fila, e sim o mais antigo da pessoa que rodou há mais tempo (quem ainda não
  rodou vem primeiro). Se Ana envia A1, A2 e A3 e depois Bia envia B1, a ordem
  é A1, B1, A2, A3. O número de jobs "na frente" que cada pessoa vê já segue
  essa ordem, mas pode mudar: um job de alguém que ainda não rodou passa na
  frente dos de quem já rodou.

A vez conta treinos, não tempo de GPU: um treino de horas e um de minutos valem
uma vez cada. Ela vale enquanto o processo está de pé; ao reiniciar o servidor
a fila e a memória de quem rodou por último somem juntas. No uso local nada
disso existe: a fila segue a ordem de envio e não há limite. `GET /api/session`
informa o limite em `max_queued` (nulo no uso local). Decisão: ADR-245.

### Cada treino num processo próprio

Num servidor, um treino simples das cinco tarefas (inclusive retomado) roda
num processo Python separado do servidor. Na classificação também a validação
cruzada, as buscas (grid e random) e a comparação de modelos escolhidas no
campo `block`, e as estratégias de grupo de todas as tarefas: comparação de
modelos, sweep, o K-fold da regressão, da segmentação e da detecção, réplicas e comparação
replicada. O job inteiro, com todos os folds, tentativas, arquiteturas ou
sementes, roda num só processo; o relatório, os arquivos de resumo e a entrada
de grupo no Histórico são escritos pelo servidor quando ele termina, como
antes. Esse processo não recebe os tokens do ambiente
(`HF_TOKEN`, `GITHUB_TOKEN`, a chave do Kaggle, nada com `TOKEN`, `KEY` ou
`SECRET` no nome), procura a configuração do VisionForge numa pasta
vazia e trabalha numa pasta temporária apagada no fim. Se ele morrer (falta de
memória, erro de driver), só aquele run falha; o servidor e a fila seguem.
Parar continua parando no fim da época, guardando o que o treino já fez; se o
processo não parar em 10 minutos, ele é encerrado e o run aparece como falho.
No W&B e no Comet, um treino de classificação num servidor chega inteiro no
fim, não época por época.

O que isso **não** faz: o processo é do mesmo usuário do sistema que roda o
servidor, então ainda consegue abrir qualquer arquivo que esse usuário abre,
inclusive a pasta de configuração com os tokens. Impedir isso pede um sandbox
na frente do processo (veja [Um sandbox na frente de cada
treino](#um-sandbox-na-frente-de-cada-treino)); sem ele o servidor continua
sendo para um grupo que confia entre si. As tarefas próprias (`user_tasks/`)
seguem desligadas num servidor, com ou sem sandbox.
*Verificado:* as cinco tarefas treinaram de verdade num processo próprio, na
CPU, uma época no dataset de exemplo de cada uma (a detecção com o backend
torchvision, sem pesos pré-treinados); são testes `slow`, rodados à mão no
Windows e fora da CI.
*Não verificado:* a detecção com Ultralytics, a validação cruzada, as buscas,
a comparação de modelos e as estratégias de grupo de verdade, e a GPU.
Decisão: ADR-248, ADR-251 e ADR-252.

### Um sandbox na frente de cada treino

O operador pode pôr um comando seu na frente do processo de cada treino, na
variável `VISIONFORGE_JOB_WRAPPER`. O VisionForge não isola nada sozinho: ele
chama `<seu comando> <python> -m visionforge.gui.api.job_worker` e diz ao seu
comando, em três variáveis, para que pastas aquele treino existe.

| Variável | O que traz |
| --- | --- |
| `VISIONFORGE_JOB_WORKDIR` | A pasta temporária de trabalho do treino (leitura e escrita). |
| `VISIONFORGE_JOB_WRITE` | As pastas em que o job da pessoa grava: `models`, `graphics`, `logs` e `reports` do perfil dela. |
| `VISIONFORGE_JOB_READ` | As pastas de datasets que a pessoa pode ler: a dela e as compartilhadas. |

Nas duas últimas, várias pastas vêm separadas por `:` (no Windows, `;`).

No Linux, `deploy/server/job-sandbox-bwrap.sh` é um exemplo pronto com o
[bubblewrap](https://github.com/containers/bubblewrap) (`apt install
bubblewrap`). Dentro dele o treino enxerga o sistema só para leitura, as três
pastas acima e as que você listar; a pasta de configuração com os tokens, as
pastas das outras pessoas e o resto do disco não existem lá dentro.

```bash
export VISIONFORGE_JOB_WRAPPER="/opt/visionforge/deploy/server/job-sandbox-bwrap.sh --ro /opt/visionforge --rw /srv/vf-cache"
visionforge gui --server --trusted-proxy 172.30.42.10
```

- `--ro PASTA`: só leitura. Liste ao menos onde o VisionForge e o Python dele
  estão instalados (o ambiente virtual).
- `--rw PASTA`: leitura e escrita. Liste as pastas de cache dos pesos
  pré-treinados (`HF_HOME`, `TORCH_HOME`), senão cada treino baixa de novo ou
  falha ao gravar.
- A rede e a GPU continuam disponíveis dentro do sandbox.

Um comando que não existe na máquina impede o servidor de iniciar, e o log de
início diz por qual programa os treinos passam. Se o seu comando trocar de
usuário (`sudo -u`), ele precisa dar a esse usuário a pasta de trabalho e
derrubar o treino quando for encerrado; um sandbox do mesmo usuário, como o do
exemplo, não tem esses dois problemas.

*Verificado:* o script de exemplo no Ubuntu 24.04 (WSL2, bubblewrap 0.9.0),
como root e como usuário sem privilégio. A pasta de configuração e a pasta de
outra pessoa não existiam lá dentro, os datasets e o sistema estavam só para
leitura, e as pastas do perfil e a de trabalho aceitaram escrita. Uma
classificação e um K-fold de verdade treinaram lá dentro na CPU, com o ambiente
Python montado só para leitura, e deixaram o `run.json` e o resumo do K-fold no
disco do servidor. Esses testes rodam na CI a cada mudança.
*Não verificado:* a GPU dentro do sandbox, os caches de pesos (`--rw`) com
pesos pré-treinados baixados lá dentro, um servidor Linux fora do WSL e da CI,
Docker, macOS e `sudo -u`.

No Ubuntu 24.04 o AppArmor nega namespaces de usuário a programas sem perfil,
e o bubblewrap não consegue criar o sandbox. Instale um
perfil do AppArmor para o `bwrap` ou rode
`sudo sysctl -w kernel.apparmor_restrict_unprivileged_userns=0`.
Decisão: ADR-254.

## Tarefas próprias num servidor

Por padrão um servidor não aceita código de ninguém: as tarefas próprias
(`user_tasks/`) ficam desligadas. Com `--allow-user-code` cada pessoa passa a
guardar arquivos de tarefa no próprio perfil, em **Datasets > Minhas tarefas**: a
tarefa ganha uma aba, o formulário dela carrega e **Treinar** roda um treino
simples, um sweep, réplicas ou uma comparação replicada. A aba da tarefa pode
ser ocultada em **⚙ opções** e volta em **Minhas tarefas** (**Restaurar aba**),
e a aba **Código** mostra as funções da tarefa. Apagar uma tarefa é apagar o
arquivo em **Minhas tarefas**: o botão **Excluir do disco** das opções da aba
não aparece num servidor.

Em **Minhas tarefas** cada tarefa aparece sob o arquivo que a registra. No
formulário de uma tarefa própria, o campo `data.base_dir` já começa na sua
pasta de datasets quando a tarefa não define um padrão; troque se quiser.

O que você, operador, precisa saber antes de ligar:

- **Exige o sandbox.** O servidor recusa iniciar com `--allow-user-code` sem
  `VISIONFORGE_JOB_WRAPPER`. O código da pessoa só é importado num processo
  filho, atrás desse comando, e alcança o que o comando deixar. O servidor não
  consegue conferir se o comando isola de fato; o log de início avisa isso.
- **O servidor nunca importa o arquivo.** Quando alguém envia um arquivo, um
  processo filho o importa e relata quais tarefas ele registra, as métricas e o
  formulário. O servidor confere esse relato campo a campo e guarda só ele
  (`<perfil>/tasks/.index.json`). A aba **Código** vem desse mesmo relato: o
  processo filho lê o texto das funções da tarefa (`build_loaders`,
  `build_model`, `compute_loss`, `compute_metrics` e o `run` de quem tem o
  próprio loop), cortado em 2000 linhas de até 1000 caracteres por função, e o
  servidor só o mostra. Uma tarefa guardada antes disso pede o arquivo de novo.
- **Ocultar é por pessoa.** As chaves ocultas ficam em
  `<perfil>/tasks/.hidden.json`, só as que o índice tem; reenviar o arquivo
  mantém a aba oculta, e apagar o arquivo, ou reenviar um que não registra mais
  a tarefa, esquece a chave.
- **O treino também roda no processo filho.** O arquivo é importado de novo, a
  configuração é validada e o treino acontece lá dentro. Uma configuração que
  a tarefa recusa não dá erro no formulário: o treino começa e falha com a
  mensagem do campo.
- **Sweep, réplicas e comparação replicada rodam inteiros no processo filho**:
  a validação, todos os treinos, o resumo em `<perfil>/own_code/reports` e a
  entrada do grupo no Histórico. O servidor só confere o relatório que volta
  (formato, tamanho e que toda pasta citada é da própria pessoa); um relatório
  fora disso faz o job falhar. Antes de pôr na fila, o servidor recusa (erro
  422) um caminho sob `output`, seeds repetidas, um eixo de grade que não é
  lista, o sweep de uma tarefa que tem o próprio loop e qualquer job que
  treinaria mais de 100 vezes (grade, `n_trials`, seeds, ou variantes × seeds).
  Um caminho de busca que a tarefa não tem só aparece no processo filho: o job
  começa e falha com a mensagem.
- **Os runs de tarefa própria ficam à parte**, em `<perfil>/models/own_code`,
  e essa é a única pasta de runs que o sandbox desse job pode gravar. Eles
  aparecem no Histórico, mas **Continuar**, **Testar**, Grad-CAM, predição em lote, exportar
  ONNX e rótulos suspeitos não valem para eles: tudo que está na pasta foi
  escrito pelo código da pessoa.
- **Cada pessoa vê só as suas.** Os arquivos ficam em `<perfil>/tasks/`, até
  32 arquivos de 256 KiB. Contam na cota, e com a pasta cheia o envio é
  recusado (erro 507).

| Rota | O que faz |
|---|---|
| `GET /api/custom-sources` | Lista os arquivos e as tarefas de quem está conectado. |
| `PUT /api/custom-sources/{nome}` | Guarda o arquivo (`{"source": "<texto>"}`) e o inspeciona. Erro 422, com o erro do próprio arquivo, se ele não importar ou não registrar nenhuma tarefa; a versão anterior fica. |
| `DELETE /api/custom-sources/{nome}` | Apaga o arquivo e as tarefas dele. |
| `POST /api/custom/{tarefa}/hide` e `/unhide` | Oculta e restaura a aba da tarefa. `GET /api/custom-sources` diz `hidden` de cada tarefa. |
| `GET /api/custom/{tarefa}/code-tour` | As funções da tarefa para a aba **Código**, lidas pelo processo filho na inspeção. |
| `POST /api/custom/{tarefa}/run` | Põe na fila um treino da tarefa, com a configuração do formulário. |
| `POST /api/custom/{tarefa}/sweep` | Põe na fila um sweep da tarefa. |
| `POST /api/custom/{tarefa}/replicates` | Põe na fila réplicas da tarefa com seeds diferentes. |
| `POST /api/custom/{tarefa}/replicated-comparison` | Põe na fila a comparação replicada de variantes da tarefa. |

*Verificado:* as rotas contra processos filhos de verdade no Windows e no
Linux, com a tarefa de exemplo do `visionforge new-task` treinando (sweep,
réplicas e comparação replicada só no Windows); e a
importação e o treino dessa tarefa dentro do sandbox de exemplo (Ubuntu 24.04
no WSL2 e na CI): a pasta de configuração, a pasta de outra pessoa e os runs
das tarefas embutidas não existiam para ela. *Não verificado:* a GPU dentro do
sandbox, um servidor de verdade com várias pessoas e uma tarefa que precise de
um pacote que o ambiente não tem. Decisão: ADR-255.

## Ações que rodam na hora

Um treino espera a vez na fila. Algumas ações não: elas fazem o trabalho
dentro do próprio pedido e respondem quando terminam. Num servidor
compartilhado, no máximo `--max-actions` delas (2, se você não disser) rodam
ao mesmo tempo, somando todas as pessoas:

- testar um run em outro dataset, Grad-CAM, inferência em lote e exportar ONNX;
- baixar um dataset e auditar um dataset;
- publicar no Hugging Face Hub, no Zenodo e no GitHub, e reenviar ao W&B ou
  ao Comet.

Quando o limite está tomado, a próxima recebe o aviso "O servidor está
ocupado com ações de outras pessoas" (erro 429) e nada fica esperando: é só
tentar de novo em instantes. Um treino nunca é recusado por isso.

O que este limite **não** faz: ele não espera um treino terminar. Uma ação
dessas ainda divide o processador ou a GPU com o treino que estiver rodando,
de qualquer pessoa. As operações do Laboratório não entram na conta; elas já
têm o próprio limite, uma por pessoa e por tipo.

## Meus datasets

Em **Datasets → Meus datasets** (aba que só existe num servidor) cada pessoa vê
o que há na própria pasta de datasets, com o tamanho de cada um, e pode apagar
o que não usa mais.

- Apagar pede confirmação na própria linha ("Apagar de vez? Não dá para
  desfazer.") e remove a pasta inteira. Não há lixeira.
- Só aparecem e só podem ser apagadas as pastas que estão diretamente na
  **sua** pasta. As pastas compartilhadas e as de outras pessoas não entram.
- Enquanto você tiver um treino rodando ou na fila, o servidor recusa apagar:
  o treino pode estar lendo o dataset. Espere terminar ou cancele na fila.
- Um run já treinado continua no Histórico depois que o dataset dele é
  apagado, mas as ações que releem o dataset (como retomar o treino) deixam de
  funcionar para ele.

## Escolher um checkpoint

Num servidor não há o botão **Procurar** do campo de checkpoint, porque o
diálogo de arquivos abriria no servidor. No lugar dele, o campo oferece uma
lista com os checkpoints que você pode usar: os dos treinos que o servidor fez
por você e, para classificação, regressão e segmentação, os `.pth` ou `.pt`
que vieram num dataset que você enviou. Cada item mostra de onde veio
(**treino** ou **dataset**), o tamanho e a data. O campo de texto continua lá.

- Detecção só lista checkpoints de treinos do servidor: o Ultralytics abre o
  arquivo com pickle, então um arquivo enviado por você não vale (ADR-256).
- Anomalia não tem checkpoint para escolher.
- `.safetensors` não aparece: o carregador lê só `.pth` e `.pt`. O arquivo
  `resume.pt` de um treino também não, porque guarda o estado do treino e não
  os pesos.
- A lista traz os 200 mais novos, no máximo, e não segue link para fora da sua
  pasta. Se algo ficou de fora, a lista avisa.
- Sem nada a listar, a tela diz que os checkpoints vêm dos seus próprios
  treinos ou de um dataset enviado. Decisão: ADR-258.

## Enviar um dataset (.zip)

Na mesma aba, **Enviar .zip** manda um dataset do seu computador para a sua
pasta de datasets.

1. Compacte a pasta do dataset num `.zip` (no Windows, "Enviar para → Pasta
   compactada"). Se o `.zip` tiver uma única pasta no topo, ela vira o
   dataset; a pasta `__MACOSX` que o macOS acrescenta é ignorada.
2. Em **Nome da pasta nova**, escreva o nome que o dataset vai ter na sua
   pasta. Vazio, vale o nome do arquivo sem o `.zip`. É um nome só: sem
   barras, sem dois-pontos, sem ponto no começo ou no fim.
3. Clique em **Enviar .zip** e escolha o arquivo. O envio vai em partes de
   8 MB, com uma barra de progresso. No fim o servidor confere e extrai o
   `.zip` ("conferindo e extraindo no servidor…") e o dataset aparece na
   lista. O caminho completo dele é o que vai no campo de dataset da tarefa.

Se a conexão cair no meio, aparece **Retomar envio**: o servidor diz quais
partes já chegaram e só as que faltam vão de novo. Recarregar a página e
escolher o mesmo arquivo com o mesmo nome de pasta também continua de onde
parou. **Cancelar envio** descarta o que já foi.

O que o servidor recusa, sem extrair nada:

- **Pasta que já existe** (erro 409): um dataset seu nunca é substituído.
  Escolha outro nome ou apague o antigo.
- **Arquivo grande demais** (erro 413): acima de `--max-upload-gb` (5 GB se
  quem opera não disser outro valor).
- **Sem espaço** (erro 507), com `--quota-gb`: o tamanho do `.zip` conta desde
  o começo do envio, e antes de extrair o servidor confere se o dataset
  extraído também cabe. Nesse último caso as partes ficam guardadas: libere
  espaço e retome.
- **`.zip` perigoso ou estranho** (erro 422): caminho absoluto ou com `..`,
  link simbólico, arquivo especial, arquivo com senha, nome repetido, mais de
  200.000 arquivos, um arquivo que cresce mais de 100 vezes ao ser extraído
  (bomba de compressão) ou, extraído, mais de 4 vezes `--max-upload-gb`. A
  mensagem diz qual entrada foi recusada, e o envio é descartado.

Cada pessoa tem no máximo 3 envios abertos ao mesmo tempo. Um envio parado por
24 horas é apagado na próxima vez que a mesma pessoa começa outro. Enquanto
dura, o envio fica em `outputs/profiles/<conta>/uploads/`, fora da pasta de
datasets; ninguém mais o vê (para outra conta, a resposta é 404).

Limites que o operador precisa conhecer: a extração roda dentro do pedido que
conclui o envio e não conta em `--max-actions`; um proxy com tempo limite
curto pode cortar a resposta de um `.zip` grande enquanto o servidor termina.
Só `.zip` é aceito.

### Apagar depois do próximo treino

Marque **Apagar depois do próximo treino** antes de escolher o arquivo para
que o servidor apague o dataset quando o próximo treino que o usa terminar,
concluído, com falha ou parado. Vem desmarcado: um dataset costuma servir a
vários treinos, e mandar gigabytes de novo custa mais que o espaço. Na lista de
**Meus datasets** um dataset marcado assim aparece com a etiqueta "apagado após
o próximo treino" (ADR-249).

- Uma estratégia (K-fold, busca, comparação, réplicas) conta como um treino só:
  o dataset sai quando ela inteira termina.
- Se outro treino seu que usa o mesmo dataset ainda estiver rodando ou na
  fila, ele fica até o último desses terminar. Se o último for cancelado antes
  de começar, o dataset é apagado no cancelamento, e o registro vai para o
  treino que já o usou. Cancelar um treino cujo dataset nenhum treino usou ainda
  não apaga nada.
- O treino diz o que foi apagado: uma linha no resultado e no Histórico
  ("O dataset beans (3,0 GB) foi apagado depois deste treino…"), e a chave
  `dataset_cleanup` no `run.json`, com a pasta relativa ao perfil
  (`datasets/beans`), o tamanho, a hora e se deu certo. O log do servidor
  registra o mesmo.
- Se o sistema recusar apagar (um arquivo aberto, no Windows), o treino não
  falha: a linha diz o motivo e o dataset continua na lista, marcado; o próximo
  treino que o usar tenta de novo. Se a remoção parar no meio, sobra uma pasta
  `.<nome>.deleting-…` na lista, que você apaga como qualquer outra.
- A marca fica em `outputs/profiles/<conta>/delete_after_run/`, fora da pasta
  de datasets: nenhum carregador a lê como dado. Apagar o dataset à mão também
  tira a marca.
- Um run treinado com o dataset continua no Histórico, mas as ações que releem
  o dataset (como retomar o treino) deixam de funcionar para ele.
- No painel da fila, a dica do botão **remover** de um treino que espera avisa
  que um dataset marcado, já usado por outro treino e mantido só para este, é
  apagado na hora. O botão remove sem pedir confirmação.

## Cota de disco

Sem `--quota-gb`, cada pessoa pode encher o disco do servidor. Com
`--quota-gb 20`, por exemplo, a pasta de cada conta pode ocupar até 20 GB.

- **O que conta:** tudo que está na pasta da pessoa (`outputs/profiles/<conta>/`):
  os runs com os modelos, os gráficos, os relatórios e os datasets que ela
  baixou ou criou. As pastas compartilhadas não contam.
- **Quando é conferido:** na hora em que a pessoa pede algo que grava dados
  novos: um treino ou uma estratégia, retomar um run, baixar ou criar um
  dataset, aplicar uma operação do Laboratório, e as ações de um run pronto
  (testar em outro dataset, Grad-CAM, inferência em lote, exportar ONNX). O
  envio de um `.zip` confere a cota com o tamanho dele, no começo e antes de
  extrair (veja "Enviar um dataset (.zip)").
- **O que acontece com a pasta cheia:** esses pedidos são recusados (erro 507)
  com o tamanho usado e o limite. Ler, abrir, baixar, publicar e **apagar**
  runs continuam funcionando.
- **Como liberar espaço:** apagando runs no Histórico ou datasets em
  **Datasets → Meus datasets**; o espaço vale logo em seguida.
- **Onde a pessoa vê:** o menu do nome mostra "disco: 1,5 GB de 20,0 GB", e
  um aviso quando a pasta está cheia.

O limite é conferido **antes** de a ação começar, não enquanto ela grava: um
treino que já está rodando termina mesmo que passe do limite, e o próximo
pedido é que será recusado. A cota não reserva espaço: se o disco do servidor
for menor que a soma das cotas, ele ainda pode encher.

## O que responde hoje

| Função | No modo servidor |
| --- | --- |
| Abrir a página, esquemas dos formulários, informações do sistema | sim |
| Histórico: listar, abrir e apagar os **seus** runs | sim |
| Tokens de publicação (Hugging Face, GitHub, Zenodo, W&B, Comet) do **seu** perfil | sim |
| `GET /api/session` (quem entrou, as pastas de dataset e o que está fechado) | sim |
| Ler um dataset para conferir: divisões, contagem por classe, amostras e miniaturas, nas cinco tarefas | sim, só na **sua** pasta de datasets e nas pastas compartilhadas |
| Baixar dataset (torchvision, Roboflow, Hugging Face) e criar o dataset de exemplo | sim, só para uma subpasta da **sua** pasta de datasets |
| Baixar do Kaggle | não num servidor (o cliente lê a chave de uma variável do processo, que seria de todos) |
| Laboratório de datasets: explorar, conferir, redividir, incorporar imagens, mesclar, exportar e importar COCO | sim; lê as **suas** pastas e as compartilhadas e grava só na sua |
| Prévia de aumento e de pré-processamento, auditoria do dataset | sim; leem as **suas** pastas e as compartilhadas, e as imagens da prévia ficam no **seu** perfil |
| Treinar um run simples (classificação, detecção, segmentação, regressão, anomalia) | sim, com dataset e pesos das **suas** pastas ou das compartilhadas |
| Fila | sim: os **seus** jobs e, dos outros, só quantos estão na frente |
| Progresso, resultado e gráficos de um run | sim, só dos **seus** |
| Estratégias: validação cruzada, busca (grid, random, Optuna), comparação de modelos, réplicas e comparação replicada, nas cinco tarefas | sim, com as mesmas regras do treino simples e a regra dos eixos abaixo |
| Retomar um run parado | sim; o config guardado é conferido de novo, como num treino novo |
| Testar em outro dataset, Grad-CAM, inferência em lote | sim, com imagens das **suas** pastas ou das compartilhadas; o resultado vai para a pasta do run |
| Exportar ONNX | sim, sempre para a pasta do run |
| Baixar o ZIP ou o Markdown do run | sim, só dos **seus** runs |
| Publicar no Hugging Face Hub, no Zenodo e no GitHub | sim, com o **seu** token, salvo no seu perfil |
| Publicar num repositório DVC | não num servidor (roda o git e o DVC do servidor numa pasta do disco dele) |
| Ver e editar o **seu** perfil: nome, saudação e integrações | sim; o perfil de outra pessoa não aparece nem pode ser editado |
| Enviar treinos ao Weights & Biases e ao Comet, e reenviar um run | sim, com a **sua** chave, salva no seu perfil |
| MLflow local (ligar e reenviar) | não num servidor (grava num arquivo do disco dele, que ninguém abriria) |
| Criar outro perfil | não num servidor (o perfil é a conta do login) |
| Listar e apagar os datasets da **sua** pasta ("Meus datasets") | sim; só as pastas diretamente na sua pasta, e não enquanto um treino seu roda ou espera |
| Enviar um dataset do seu computador como `.zip` ("Enviar .zip") | sim, em partes que se retomam, para uma pasta nova da **sua** pasta de datasets |
| Seletor de pasta, "abrir pasta", atualizar o VisionForge, Colab, tarefas próprias, credenciais de download | desligados no modo servidor |

## Estratégias num servidor

Uma estratégia treina vários runs a partir de um config base. O config base
segue as regras do treino simples: dataset e pesos nas suas pastas ou nas
compartilhadas, tudo o que é gravado na sua pasta.

Busca, comparação e variantes mudam campos do config a cada treino, depois
dessa conferência. Por isso, num servidor, o que elas podem mudar é limitado:

| O que a estratégia tenta variar | Resposta |
| --- | --- |
| Um número, um liga/desliga ou uma escolha (`training.learning_rate`, `training.batch_size`, `training.optimizer`) | aceito |
| O nome do modelo (`model.name`, `model.timm_model`) | aceito, se cada valor for um nome e não um caminho ou endereço |
| Um caminho (`data.base_dir`, `model.weights_path`, tudo em `output`) | 422 |
| Um nome dentro do dataset (`data.train_dir`, `data.train_csv`) | 422 |
| Uma seção inteira (`data`, `model`), o `block` ou o próprio espaço de busca | 422 |

A recusa vem antes da fila: o pedido responde 422 com o nome do campo e nada
é treinado. Para comparar datasets ou pesos diferentes, envie um job para cada.

Na classificação, a validação cruzada, as buscas, o transfer learning e a
comparação de modelos vão dentro do próprio pedido de treino (o campo
`block`); todos são aceitos. Os dois valores de `block` que não treinam
(`batch_prediction` e `export_onnx`) respondem 422: num servidor a inferência
em lote e a exportação são feitas a partir do run, no Histórico.

## Usar um run pronto num servidor

- **Só o dono age sobre o run.** Para outra pessoa o run não existe (404).
- **As imagens vêm das pastas aceitas.** A pasta do teste, do Grad-CAM e da
  inferência em lote precisa estar na sua pasta de datasets ou numa
  compartilhada, com o caminho completo; fora disso a resposta é 422.
- **O que é gravado fica na pasta do run.** Num servidor não dá para escolher
  outro destino para o CSV das predições nem para o arquivo ONNX: um pedido
  com caminho de saída responde 422.
- **O checkpoint é o do próprio run.** Se o registro do run apontar para um
  arquivo fora da sua pasta, a ação é recusada (409) e nada é carregado.
- **Retomar** confere o config guardado como um treino novo: se o dataset saiu
  das pastas aceitas desde então, a resposta é 422.

Essas ações (menos retomar, que entra na fila) rodam na hora, fora da fila, e
usam a CPU ou a GPU junto com o treino que estiver em andamento. Num servidor
com uma GPU só, um Grad-CAM ou um teste grande durante o treino de outra pessoa
disputa memória com ele.

Uma estratégia é **um job** na fila, do primeiro ao último treino. Uma busca
longa segura a fila para as outras pessoas até terminar ou ser parada; não há
limite de treinos por job.

## O que já foi testado de verdade

Em 18/11/2026, numa pasta temporária, com o servidor real em
`--server --trusted-proxy 127.0.0.1 --datasets-dir <pasta>` e duas pessoas
simuladas pelo cabeçalho que o proxy enviaria:

- Ana treinou uma classificação de 1 época em CPU (ResNet-18, 48 imagens de
  treino de uma pasta compartilhada); o run terminou em 9 s e foi para a pasta
  dela.
- Bia enviou o dela 40 ms depois: entrou na fila, rodou em seguida e foi para a
  pasta dela. Cada uma vê só o próprio run no histórico.
- Bia não conseguiu ler o status, o resultado nem parar o run da Ana (status
  parado, 404 e 404), e um gráfico do run da Ana respondeu 200 para Ana e 403
  para Bia.
- Um treino apontando para uma pasta fora do alcance foi recusado com 422 e não
  entrou na fila.

*Não verificado:* um provedor de login real (a CI cobre um oauth2-proxy com
provedor de teste, veja "Exemplo com oauth2-proxy"), GPU, as outras quatro
tarefas, e mais de duas pessoas ao mesmo tempo.

No mesmo dia, a tela foi aberta num navegador atrás de um proxy de teste que
só acrescenta o cabeçalho da conta: a página abriu sem chamar nenhuma rota
fechada, o campo do dataset listou as duas pastas, o passo Estratégia mostrou
só "Treino simples" nas cinco tarefas, e o detalhe de um run treinado ali
mostrou métricas, gráficos e "Carregar no formulário". *Não verificado:* a
tela em celular e com leitor de tela neste modo.

Em 19/11/2026, no mesmo arranjo (servidor real, proxy de teste, CPU): um grid
search de classificação com dois valores de learning rate rodou os dois
treinos de 1 época, gravou tudo na pasta da pessoa e apareceu no Histórico
como um grupo de 2 runs; o mesmo pedido com um eixo `data.base_dir` e uma
comparação replicada com uma variante `model.weights_path` responderam 422; o
passo Estratégia mostrou as seis opções da classificação. *Não verificado:*
as estratégias das outras quatro tarefas treinando de verdade (só os pedidos
foram testados), Optuna, e uma estratégia parada no meio neste modo.

No mesmo dia e arranjo, sobre um run de classificação treinado ali: o teste em
outra pasta (16 imagens de uma pasta compartilhada) gravou métricas e
gráficos no run; o Grad-CAM gerou 2 mapas; a inferência em lote gravou o CSV
de 16 predições na pasta do run; a exportação ONNX gravou o arquivo na pasta
do run e a validação contra o PyTorch passou. Um teste apontando para
`C:/Windows` e pedidos com caminho de saída para o CSV e para o ONNX
responderam 422. *Não verificado:* retomar um run parado de verdade (só o
pedido foi testado), e essas ações nas outras quatro tarefas neste modo.

Ainda em 19/11/2026: o dataset de exemplo da regressão foi criado na pasta da
pessoa (201, e 200 na segunda vez, sem regravar); um download do torchvision
(MNIST, 2 imagens por classe) gravou 40 imagens numa subpasta dela e a
contagem por classe leu de volta; downloads para a pasta compartilhada e para
a raiz da pasta própria responderam 422, o do Kaggle 400 com a explicação, e
o do Roboflow sem chave 400. *Não verificado:* um download real do Roboflow
ou do Hugging Face neste modo (só com os clientes simulados nos testes).

No Laboratório, no mesmo dia e arranjo: um dataset compartilhado de 80 imagens
foi aberto, conferido e redividido; o resultado foi gravado na pasta da
pessoa com 80 arquivos copiados e nenhum ligado, e a contagem por classe leu
de volta; um dataset fora das pastas aceitas respondeu 422. *Não verificado:*
incorporar, mesclar e as conversões COCO rodando de verdade neste modo (os
pedidos e a regra de destino são os mesmos e estão cobertos por testes; só o
redividir foi executado), e duas pessoas usando o Laboratório ao mesmo tempo
fora dos testes.

Sobre um run de classificação treinado ali, no mesmo dia e arranjo: o ZIP foi
baixado (41,5 MB), o Markdown também, e as prévias do Hugging Face Hub, do
Zenodo e do GitHub listaram os arquivos do run sem contatar nenhum serviço;
um envio ao Hub sem token salvo respondeu 409 e a prévia do DVC 404. *Não
verificado:* um envio real ao Hub, ao Zenodo ou ao GitHub neste modo (nos
testes o envio é simulado e confere de quem é o token usado).

Prévias e auditoria, no mesmo dia e arranjo, sobre um dataset compartilhado
de 80 imagens: a prévia de aumento gravou 2 variantes e a de pré-processamento
o resultado de um filtro, as duas dentro do perfil da pessoa, e as imagens
foram servidas à página (200); a auditoria contou 48, 16 e 16 imagens nas
três divisões; uma auditoria de `C:\Windows` respondeu 422. *Não verificado:*
as prévias vistas nos painéis da tela neste modo (os pedidos foram feitos
direto às rotas).

Perfil e integrações, no mesmo dia e arranjo: a lista de perfis trouxe só o
da conta; a primeira visita perguntou o nome e a saudação, e a resposta ficou
gravada no perfil; o menu mostrou Weights & Biases e Comet, sem MLflow, e
ligar e desligar o W&B foi salvo no perfil. Editar o perfil `default`
respondeu 404, ligar o MLflow 422 e criar um perfil 404. *Não verificado:* um
envio real ao W&B ou ao Comet neste modo, que pede uma chave de verdade (nos
testes o W&B é simulado e confere de quem é a chave usada no reenvio; o do
Comet só confere quem alcança a rota).

**Teste de navegador a cada mudança.** A suíte Playwright do projeto sobe um
servidor de verdade neste modo e repete, com duas contas no mesmo servidor, o
caminho principal: um pedido sem a conta é recusado; a primeira visita
pergunta o nome e ele fica no perfil; o menu traz W&B e Comet e não traz
MLflow nem outro perfil; uma pessoa treina uma época no dataset de exemplo da
própria pasta e acha o run no Histórico; a outra conta vê o Histórico vazio e
recebe 404 ao pedir esse run. Nesses testes o navegador faz o papel do proxy
de login (ele mesmo manda o cabeçalho da conta), então eles **não** provam a
configuração de um proxy real.

Cota de disco, em 2026-11-20, com `--quota-gb 0.1` e uma pasta de 173 MB: o
menu mostrou "disco: 0,2 GB de 0,1 GB" e o aviso de pasta cheia; pedir o
dataset de exemplo mostrou na tela a recusa com os dois tamanhos; um treino
foi recusado com 507; listar os runs e ler um dataset compartilhado
continuaram respondendo. *Não verificado:* liberar espaço apagando um run
pela tela (os testes automáticos cobrem pela rota) e uma pasta com dezenas de
milhares de arquivos, onde medir demora mais.

Limite de ações, em 2026-11-20: nos testes automáticos, com o app real e
`--max-actions 1`, uma auditoria segurada no meio fez a auditoria e o Grad-CAM
de outra conta responderem 429, enquanto listar runs e ler um dataset
seguiram respondendo; ao terminar, a vaga voltou. Num servidor de verdade
com `--max-actions 1`, 8 auditorias disparadas juntas tiveram 1 resposta 200 e
7 respostas 429 com o aviso, e uma auditoria logo depois respondeu 200. *Não
verificado:* o aviso visto na tela de uma ação, e quantas dessas ações uma
máquina aguenta (2 é um chute para uma GPU).

Meus datasets, em 2026-11-20: a suíte Playwright abre a aba num servidor de
verdade, vê o dataset de exemplo criado no treino, cancela na primeira
pergunta (a pasta fica), confirma na segunda e confere que a pasta sumiu. A
aba foi vista também à mão, com três datasets listados. *Não verificado:* a
recusa com um treino na fila vista na tela (os testes automáticos cobrem pela
rota) e apagar um dataset grande, de vários GB.

Enviar um `.zip`, em 2026-11-25: a suíte Playwright, num servidor de verdade no
Windows, escolhe um `.zip` pequeno, derruba a primeira parte no caminho, clica
em **Retomar envio** e confere que o dataset aparece na lista com o tamanho
certo. Os testes da rota, com a aplicação real, cobrem a parte que faltou, a
conta alheia (404), a cota (507), a pasta existente (409), o caminho com `..`,
o link simbólico e a bomba de compressão. *Não verificado:* um envio de vários
GB (tempo de envio e de extração), atrás de um proxy de verdade, e a
checagem de links e de ZIP64 no Linux.

## Tirar um run do servidor

- **Baixar.** "Bundle do experimento" baixa um ZIP com o registro do run, os
  pesos e os gráficos; "Markdown" baixa o cartão do modelo. Os dois saem pelo
  navegador, direto para o seu computador.
- **Publicar.** Hugging Face Hub, Zenodo e GitHub funcionam como no uso local:
  você salva o token no painel de cada um, confere a prévia e envia. O token
  fica guardado no servidor, separado por perfil, e só é usado nos envios do
  seu perfil. Um envio sem token salvo responde 409; ninguém usa o token de
  outra pessoa.
- **Só o dono.** Para outra pessoa o run não existe (404), em todas essas
  ações.
- **O que entra no pacote.** Só arquivos de dentro da pasta do run. Um
  arquivo ligado (link) ou fora dela é recusado, como no uso local.
- **DVC.** Desligado num servidor: ele roda o git e o DVC instalados no
  servidor sobre uma pasta do disco do servidor, com a identidade de quem
  opera a máquina. Baixe o ZIP e versione no seu computador.

O cartão em Markdown e o `run.json` do ZIP trazem os caminhos do servidor
(a pasta do run, a do dataset). Quem publica o arquivo publica esses caminhos;
os pacotes do Hub, do Zenodo e do GitHub levam um registro público, sem
esses caminhos.

### Conectar com GitHub (OAuth App do operador)

Em vez de cada pessoa criar e colar um token do GitHub, o operador pode
registrar um *OAuth App* do GitHub; o painel do GitHub passa a mostrar
**Conectar com GitHub** e o token que volta fica salvo no perfil de quem
entrou, no mesmo arquivo de um token colado (ADR-250).

1. No GitHub: **Settings → Developer settings → OAuth Apps → New OAuth App**
   (ou nas configurações da organização). *Homepage URL*: o endereço público
   do VisionForge. *Authorization callback URL*:
   `https://<nome público>/api/github/oauth/callback`.
2. Gere um *client secret* e passe as credenciais **só pelo ambiente** do
   processo (num contêiner, `environment:` do compose ou um arquivo `.env`
   fora do git; nunca na linha de comando):

   | Variável | Para que serve |
   | --- | --- |
   | `VISIONFORGE_GITHUB_CLIENT_ID` | O *Client ID* do app. |
   | `VISIONFORGE_GITHUB_CLIENT_SECRET` | O *client secret*. Nunca vai para o log nem para a página. |
   | `VISIONFORGE_PUBLIC_URL` | Opcional. O endereço público (`https://visionforge.meulab.org`). Atrás do proxy o VisionForge não sabe o próprio endereço: sem esta variável ele não manda `redirect_uri` e o GitHub usa o callback cadastrado. |

3. A volta do GitHub (`/api/github/oauth/callback`) é uma navegação comum do
   navegador, então passa pelo proxy de login como qualquer página: o cookie
   de sessão do oauth2-proxy ou do Authelia vai junto (`SameSite=Lax` basta).
   Não abra essa rota sem login no proxy.

O pedido vale 10 minutos e uma vez só, e só para a pessoa que o abriu: se
outra conta chegar ao callback com ele, a resposta é 400 e nenhum token é
salvo. O app pede o escopo `repo`, porque o envio exige repositório privado e
`public_repo` não alcança nenhum; isso dá ao token escrita em todos os
repositórios da pessoa. Quem quiser um token restrito a um repositório
continua colando um fine-grained. Sem as duas variáveis do app, o botão não
aparece e as rotas respondem 404.

*Não verificado:* nenhum OAuth App real foi autorizado; o fluxo foi testado
com o GitHub simulado na camada HTTP.

## Pôr um dataset no servidor

Há quatro caminhos:

1. **O operador compartilha uma pasta** com `--datasets-dir`. Todos leem,
   ninguém grava pela tela.
2. **Baixar pela tela** (botão "datasets"). O dataset vai para
   `outputs/profiles/<seu perfil>/datasets/<nome da pasta>`. Só você lê essa
   pasta.
3. **"Criar dataset de exemplo"**, no campo do dataset de cada tarefa: um
   conjunto pequeno e sintético, gravado na mesma pasta, para um primeiro
   treino.
4. **Enviar um `.zip` do seu computador**, em **Datasets → Meus datasets**.
   Vai para a mesma pasta (veja "Enviar um dataset (.zip)").

Regras do download num servidor:

- **Destino.** Sempre uma subpasta da sua pasta de datasets. Um pedido para
  outra pasta (uma compartilhada, a de outra pessoa, a raiz da sua) responde
  422 e nada é baixado.
- **Chaves.** As chaves salvas na máquina e as variáveis de ambiente do
  servidor são do operador e não são usadas. A chave do Roboflow e o token do
  Hugging Face vão no próprio pedido, valem para aquele download e não são
  guardados. Sem token, o Hugging Face baixa só datasets públicos.
- **Kaggle.** Fechado: o cliente do Kaggle só lê a chave de uma variável do
  processo, e pôr a sua ali a entregaria aos downloads das outras pessoas.
  Baixe no seu computador e peça ao operador para compartilhar a pasta.

Limites que o operador precisa conhecer: o download roda na hora, fora da
fila, e conta em `--max-actions` (veja "Ações que rodam na hora"); o que ele
grava conta na cota de disco, quando o servidor tem uma (veja "Cota de
disco"). O cache do Hugging Face fica na conta com que o servidor roda.

## O Laboratório num servidor

O Laboratório lê um dataset e, quando cria outro (redividir, incorporar
imagens, mesclar, exportar ou importar COCO), nunca muda o original.

- **O que ele lê.** Um dataset da sua pasta ou de uma pasta compartilhada. O
  mesmo vale para a segunda pasta de cada operação: o outro dataset da mescla,
  as imagens novas, a pasta COCO. Fora disso a resposta é 422.
- **Onde ele grava.** Se o dataset aberto é seu, o resultado fica ao lado
  dele, dentro da sua pasta, como no uso local. Se é compartilhado, o
  resultado vai para a sua pasta de datasets e é uma **cópia**: nenhum arquivo
  seu fica ligado (hard link) a um arquivo da pasta compartilhada, que é do
  operador. Uma cópia ocupa o tamanho do dataset no disco.
- **Os trabalhos são seus.** Uma análise, uma conferência ou uma gravação em
  andamento só responde a quem a iniciou; para outra pessoa ela não existe
  (404). Cada pessoa roda um trabalho de cada tipo por vez, e o de uma não
  bloqueia o de outra.
- **O nome sugerido** é calculado ao lado do dataset original. Para um dataset
  compartilhado, o servidor confere o nome contra a sua pasta na hora de
  gravar e responde 409 se ele já existir ali; troque o nome.

Limite que o operador precisa conhecer: os trabalhos do Laboratório rodam na
hora, fora da fila, um por pessoa e por tipo. O que elas gravam conta na cota
de disco, quando o servidor tem uma (veja "Cota de disco").

## Operar o servidor

Esta seção é para quem opera a máquina: o que guardar num backup, o que cresce
com o tempo e os três comandos que listam, copiam e apagam os dados de uma
pessoa (ADR-257). Ela descreve o que o código faz; não é uma garantia de
conformidade com a LGPD ou outra lei.

### Onde ficam os dados

Tudo de uma pessoa está em quatro lugares. Os dois primeiros ficam na pasta
`outputs/` do diretório em que você roda `visionforge gui --server`; os outros
dois, na pasta de configuração do usuário do sistema que roda o servidor
(`VISIONFORGE_HOME`, ou `~/.visionforge` sem a variável).

| Onde | O que guarda |
| --- | --- |
| `outputs/profiles/<conta>/` | runs (modelos, gráficos, logs, relatórios), os datasets da pessoa, os envios de `.zip` em andamento (`uploads/`), as marcas de "Apagar depois do próximo treino" (`delete_after_run/`) e o `profile.json` com o nome |
| `outputs/wandb/<conta>/` | a pasta local dos treinos mandados ao Weights & Biases |
| `<config>/<serviço>-tokens/<hash>` | um arquivo por token salvo (Hub, W&B, Comet, Zenodo, GitHub), com nome derivado da conta e do caminho absoluto de `outputs/profiles` |
| `<config>/colab/<conta>/` | o login do Colab, só numa instalação local (o Colab fica desligado no servidor) |

### Entregar os segredos por arquivo

A chave dos tokens (`VISIONFORGE_TOKEN_KEY`, ADR-253) e o *client secret* do
GitHub (`VISIONFORGE_GITHUB_CLIENT_SECRET`, ADR-250) são lidos do ambiente.
Para não deixá-los num `.env`, no compose ou no histórico do shell, ponha
[`deploy/server/load-secrets.sh`](../../deploy/server/load-secrets.sh) na
frente do comando: ele lê cada um de um arquivo, exporta e inicia o
VisionForge. Para cada variável que ainda não tem valor, ele procura, nesta
ordem:

1. o arquivo indicado em `<VARIÁVEL>_FILE` (por exemplo `VISIONFORGE_TOKEN_KEY_FILE`);
2. `$CREDENTIALS_DIRECTORY/<variável em minúsculas>`, o `LoadCredential=` do systemd;
3. `/run/secrets/<variável em minúsculas>`, um *secret* do Docker ou do Compose
   (outra pasta com `VISIONFORGE_SECRETS_DIR`).

O valor nunca vai para a linha de comando nem para o log; o log diz só de
qual arquivo leu. A quebra de linha no fim do arquivo é ignorada. A variável
definida junto com o `_FILE`, um `_FILE` que não pode ser lido ou um arquivo
vazio impedem o início (código de saída 78): um segredo que você quis
entregar e não chegou deixaria os tokens em texto puro sem ninguém perceber.

- **systemd:** [`deploy/server/visionforge.service`](../../deploy/server/visionforge.service)
  é uma unit de exemplo com `LoadCredential=`. O arquivo da chave fica só
  para o root (`0600`); o systemd entrega ao serviço uma cópia privada, que
  não aparece em `systemctl show`.
- **Docker Compose:** o override
  [`deploy/server/docker-compose.secrets.yml`](../../deploy/server/docker-compose.secrets.yml)
  monta a chave como *secret* e usa o script como `entrypoint`:

  ```bash
  python3 -c 'from cryptography.fernet import Fernet; print(Fernet.generate_key().decode())' > token.key
  chmod 0440 token.key && sudo chgrp 1000 token.key
  export VISIONFORGE_TOKEN_KEY_FILE="$PWD/token.key"
  docker compose -f deploy/server/docker-compose.yml -f deploy/server/docker-compose.secrets.yml up --build -d --wait
  ```

  Fora do Swarm o Compose monta o arquivo com o dono e o modo que ele tem na
  máquina, por isso o `chgrp 1000`: é o grupo do usuário `forge` da imagem.
  Deixe `VISIONFORGE_TOKEN_KEY` vazia; com valor, ela vale no lugar do arquivo.

O processo de cada treino não recebe nenhuma das duas variáveis (os nomes
levam `KEY` e `SECRET`, que o servidor tira do ambiente do job, ADR-248).
*Verificado:* o script com `sh` (dash) nas três origens, na ordem, e nas três
recusas (`tests/gui/test_load_secrets.py`); `docker compose config` com o
override; `systemd-analyze verify` da unit (só reclama dos caminhos de
exemplo). *Não verificado:* a pilha subindo com o *secret* e a unit num
systemd de verdade.

### Backup

Um backup completo é a pasta `outputs/` inteira mais a pasta de configuração.
Restaure as duas no mesmo caminho absoluto: o nome do arquivo de cada token
depende do caminho de `outputs/profiles`, e o servidor não acha um token
restaurado em outro lugar.

Com `VISIONFORGE_TOKEN_KEY` (ADR-253) os tokens do backup estão cifrados. Sem a
chave, essa cópia não serve para nada: guarde a chave à parte, fora do backup
da pasta de configuração, ou conte com cada pessoa colando o token de novo.
Sem a variável, os tokens do backup estão em texto puro; proteja o backup como
protegeria as senhas.

### O que cresce, e o que limita

Nada é apagado por tempo. O VisionForge não tem rotina que limpe runs,
datasets ou contas antigas; o disco só diminui quando alguém apaga.

- **Runs e datasets** crescem a cada treino, download, envio e operação do
  Laboratório. `--quota-gb` limita o que cada pessoa começa a gravar (veja
  "Cota de disco"); sem ele, não há limite.
- **Envios de `.zip`** ficam em `uploads/` enquanto duram. Um envio parado por
  24 horas só é apagado quando a mesma pessoa começa outro; a marca "Apagar
  depois do próximo treino" apaga o dataset quando o treino que o usa termina
  (ADR-249). Nos dois casos quem dispara é uma ação da pessoa, não um relógio.
- **O log do servidor** (`outputs/logs/visionforge.log`) troca de arquivo a
  cada 10 MB, e os arquivos antigos com mais de 7 dias são removidos.

### Os comandos

Rode os comandos no mesmo diretório e com o mesmo `VISIONFORGE_HOME` do
servidor. Eles leem só o disco e não usam GPU.

**Quem está no servidor e quanto ocupa:**

```bash
visionforge server people
visionforge server people --json
```

Uma linha por pessoa: o login (quando o nome salvo ainda é o login com que ela
entrou; quem renomeou o perfil aparece pelo nome), a pasta, o espaço em disco
(a mesma medida da cota), o número de runs, o número de datasets e a última
atividade (o `run.json` ou o `profile.json` mais recente). O perfil padrão da
instalação local não aparece. Com `--json`, os bytes vêm em `size_bytes` e a
data em ISO 8601.

**Uma cópia de tudo da pessoa:**

```bash
visionforge server export ana@lab.org --to ana.zip
```

A pessoa pode ser indicada pelo login ou pela pasta que `people` mostra. O
`.zip` traz a pasta do perfil em `profile/`, a pasta do W&B em `wandb/` e um
`manifest.json` com a pasta, o nome, o login, a data, a versão do VisionForge,
as contagens, os serviços que tinham token salvo (`tokens_saved`) e os links
que foram pulados. **Os tokens não vão no `.zip`**, nem cifrados. Um arquivo
que já existe nunca é sobrescrito, e o `.zip` não pode ficar dentro da pasta
da própria pessoa. A cópia não precisa do servidor parado, mas um treino que
estiver gravando nessa hora pode sair pela metade.

**Apagar a pessoa:**

```bash
visionforge server remove ana@lab.org
visionforge server remove ana@lab.org --yes --server-stopped
```

Sem `--yes` o comando lista o que seria apagado (caminho, arquivos e tamanho
de cada item), não apaga nada e sai com código 1. Com `--yes` ele apaga os
tokens, o login do Colab, a pasta do W&B e a pasta do perfil, com os envios em
andamento dentro dela.

**Pare o servidor antes.** A fila do servidor fica só na memória dele: com o
servidor rodando, nada no disco diz se a pessoa tem um treino esperando ou
rodando, e apagar a pasta de um treino em curso o quebra. Por isso `--yes` só
apaga junto com `--server-stopped`, que é a sua confirmação de que o servidor
está parado; o comando não tem como conferir isso.

O perfil padrão (`default`) nunca é apagado nem exportado. Um nome com `..`,
barra ou que não seja uma pessoa do servidor é recusado (código 2), e uma
pasta de perfil que seja um link também. Um link dentro do perfil nunca é
seguido: a cópia não leva o que ele aponta, e a remoção apaga o link sem
tocar no destino.

Se a pessoa entrar de novo depois, o servidor cria uma pasta nova e vazia
para ela, com o mesmo nome.

### Um pedido de dados ou de exclusão

| A pessoa pede | O que você roda |
| --- | --- |
| saber se o servidor tem dados dela e quanto | `visionforge server people` |
| uma cópia dos dados dela | `visionforge server export <login> --to <arquivo>.zip` |
| que os dados dela sejam apagados | pare o servidor e rode `visionforge server remove <login> --yes --server-stopped` |

O que os comandos **não** alcançam, e fica com você:

- cópias em backups já feitos;
- o log do servidor em `outputs/logs/`, que pode citar a pasta da pessoa até
  ser removido pela rotação;
- linhas que um perfil trazido de uma instalação local tenha deixado em
  `outputs/mlflow/mlflow.db` (o MLflow fica desligado no servidor);
- o que a pessoa publicou no Hugging Face Hub, no Zenodo, no GitHub, no W&B ou
  no Comet: isso está na conta dela nesses serviços;
- o que o proxy de login guarda sobre ela.

*Não verificado:* os comandos num servidor Linux de verdade; os testes rodaram
no Windows.

## Perguntas comuns

**Os runs antigos do perfil "default" aparecem?** Não. No modo servidor
ninguém usa o perfil padrão; cada conta tem a própria pasta. Os runs antigos
continuam no disco, em `outputs/models/`.

**Duas contas parecidas podem cair na mesma pasta?** Não. O nome da pasta
termina com um resumo (hash) do nome completo da conta, então `a.b@lab.org` e
`a-b@lab.org` ficam separadas. Maiúsculas não contam: `Ana@lab.org` e
`ana@lab.org` são a mesma conta.

**Os tokens ficam cifrados?** Só se o operador definir `VISIONFORGE_TOKEN_KEY`
(veja [Cifrar os tokens por perfil](tokens.md#cifrar-os-tokens-por-perfil));
sem ela são arquivos de texto na pasta de configuração do usuário do sistema
que roda o servidor, e o servidor avisa disso no log ao iniciar. Com a chave,
uma cópia dessa pasta não entrega os tokens, e cada painel de token mostra em
qual dos dois casos o servidor está. Quem administra a máquina, ou
roda código como o usuário do servidor, alcança a chave e consegue lê-los.
*Não verificado:* a chave entregue por um secret do Docker num servidor de
verdade; os testes definem a variável no próprio processo.

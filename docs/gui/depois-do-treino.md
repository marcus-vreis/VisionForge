# Depois do treino

Tudo o que se faz com uma execução pronta parte do **Histórico**, na barra de
baixo. Clique numa execução para abrir o detalhe; **Ver resultados**, ao fim
de um treino, abre o mesmo detalhe.

![Detalhe de uma execução no Histórico](../images/vf-run-detail.png)

## Reabrir e repetir

As ações ficam em grupos. **Reusar** e **Baixar**:

| Botão | O que faz |
| --- | --- |
| **Carregar no formulário** | devolve a configuração da execução às etapas, para ajustar e treinar de novo |
| **Repetir com 3 seeds** | monta [réplicas](estrategias.md#réplicas) da mesma configuração |
| **Bundle do experimento** | baixa um ZIP verificável com `run.json` e os artefatos ([`../REPRODUCIBILITY.md`](../REPRODUCIBILITY.md)) |
| **Markdown** | baixa o relatório da execução |

No Histórico, **Selecionar** marca execuções para comparar ou excluir, e
**Ranking** ordena as execuções de cada dataset por uma métrica.

## O que está registrado

O detalhe abre pelas métricas e pelas curvas por época, seguidas dos gráficos
gravados, das ações e dos testes do modelo. Logo abaixo das métricas, o bloco
**E agora?** sugere no máximo dois próximos passos a partir do que a execução
registrou (retomar um treino que não terminou, treinar por mais épocas quando a
melhor foi a última, avaliar no split de teste, repetir com outras seeds); sem
nada a sugerir, ele não aparece. Abaixo ficam os blocos de
referência. Dataset (caminho, conteúdo e fingerprint) e configuração de treino
começam abertos; a pasta da execução e o checkpoint, o ambiente (versões de
Python, torch e das demais bibliotecas, GPU, commit do git) e o pipeline de
imagem abrem com um clique.

Numa execução que falhou, a **Causa da falha** aparece no topo, junto do
estado: o tipo do erro e a mensagem gravados no `run.json` (`error`), sem o
traceback e com os caminhos locais reconhecidos reduzidos ao nome final. São
reconhecidos os do Windows, os de rede e, no Linux e no macOS, os que começam em
pastas como `/home`, `/Users`, `/mnt` e `/tmp`. Um caminho de outra pasta, como
`/data/...`, aparece inteiro, e um com espaço no nome pode aparecer em parte:
confira a mensagem antes de compartilhar a tela. O arquivo guarda a mensagem como
ela veio. Uma execução que falhou e não gravou a causa mostra só o estado.

Quando a execução registrou algum aviso, o bloco **Avisos** aparece logo acima
das métricas: por exemplo, modelo que previu a mesma classe para tudo, loss que
quase não caiu, métrica não finita que parou o treino ou lote de uma imagem só
que foi descartado. Cada aviso traz um título no idioma da interface e a
mensagem gravada no `run.json` (`warnings`), com os números daquela execução, no
idioma em que ela rodou. Um aviso que a interface não conhece mostra só a
mensagem. Sem aviso, o bloco não aparece.

## Usar o modelo

**Exportar ONNX** converte o checkpoint, compara a saída numérica com a do
PyTorch e mede a latência de inferência. O arquivo fica ao lado do
checkpoint, como `best_model.onnx`. Na anomalia, autoencoder e PatchCore, o
ONNX recebe a imagem já pré-processada e devolve o score de anomalia de cada
imagem; o limiar que separa normal de anômalo fica nas métricas da execução,
não no arquivo.

**Inferência em lote** roda o checkpoint sobre uma pasta de imagens e grava
um CSV com uma linha por imagem: classe e probabilidades na classificação,
valores previstos na regressão, score e decisão na anomalia.

**Grad-CAM** gera mapas de calor sobre imagens de exemplo, mostrando as
regiões que mais pesaram na saída: a classe predita na classificação, o
primeiro alvo na regressão e a classe 0 na segmentação.

## Publicar

Os quatro botões do grupo **Publicar**, cada um com a marca do serviço, abrem
um painel cada.

| Botão | O que faz | Página |
| --- | --- | --- |
| **Hugging Face Hub** | revisa e envia checkpoint, model card e métricas | [Hugging Face Hub](hugging-face-hub.md) |
| **Zenodo** | cria um rascunho com o bundle | [Zenodo](zenodo.md) |
| **GitHub** | envia o relatório a um repositório | [GitHub](github.md) |
| **DVC** | versiona a execução num repositório git deste computador | [DVC](dvc.md) |

Cada página diz o que é enviado e o que fica de fora. Os tokens que esses
painéis pedem ficam salvos por perfil ([Tokens](tokens.md)).

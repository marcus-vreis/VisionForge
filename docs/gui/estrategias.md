# Estratégias: quantos treinos rodar e como compará-los

A etapa **Estratégia** decide se o botão da barra roda um treino ou vários.
Todas partem da mesma configuração das outras etapas. Sob o seletor, a linha
**Quando usar** resume em uma frase a situação em que a estratégia marcada
serve.

![Etapa Estratégia da classificação](../images/vf-strategy.png)

## Qual usar

| Pergunta | Estratégia | O que sai |
| --- | --- | --- |
| Isso treina? Qual é a ordem de grandeza da métrica? | Treino simples | um modelo e suas métricas |
| Tenho poucos dados e um split só de validação não é confiável | K-fold (CV) | média e desvio-padrão entre os folds |
| Qual combinação de hiperparâmetros é a melhor? | Grid search, Random search ou Sweep | ranking das combinações |
| Qual é o meu resultado, com incerteza? | Réplicas | média ± IC 95% entre seeds |
| A mudança X é melhor que a minha configuração? | Comparação replicada | teste pareado entre variantes |

As estratégias disponíveis mudam com a tarefa. A classificação tem **Grid
search** e **Random search**; as outras tarefas têm **Sweep** no lugar deles.
A tabela vale igual para a interface e para `visionforge run` (seção
[Pela linha de comando](#pela-linha-de-comando)):

| Tarefa | Treino simples | Réplicas | Comparação replicada | Busca de hiperparâmetros | K-fold |
| --- | --- | --- | --- | --- | --- |
| Classificação | sim | sim | sim | Grid search e Random search | sim |
| Regressão | sim | sim | sim | Sweep | sim |
| Segmentação | sim | sim | sim | Sweep | sim |
| Detecção | sim | sim | sim | Sweep | sim |
| Anomalia | sim | sim | sim | não (recusado) | não |

O sweep de anomalia é recusado porque a tarefa não tem split de validação
rotulado: as combinações seriam ordenadas pela métrica do teste, o mesmo teste
que depois avalia o modelo escolhido. O K-fold de anomalia não se aplica
(ADR-269): o treino só vê imagens normais e só o teste tem anomalias
rotuladas, então uma parte do treino separada para validar não tem como
medir AUROC nem F1; a variação entre treinos vem das **Réplicas**.

## Treino simples

Um treino, uma seed. É o ponto de partida e o que o
[Primeiro treino](primeiro-treino.md) usa.

## K-fold (CV)

Divide os dados em K partes e treina K vezes, cada vez validando em uma parte
diferente. O relatório dá a média e o desvio-padrão amostral entre os folds,
sem intervalo de confiança.

Se várias imagens vêm da mesma origem (mesmo paciente, mesma lâmina, mesmo
vídeo), informe um **CSV de grupos** na etapa Dados, com as colunas
`path,group`. Grupos inteiros ficam no mesmo fold, e a validação não vê
imagens parentes das de treino.

Na detecção, cada imagem da pasta de treino de `data.base_dir` (layout YOLO)
cai num fold sorteado pelo seed dos folds; as pastas de validação e de teste
do dataset não entram. A divisão não
é estratificada, porque uma imagem tem caixas de várias classes: um fold sem
nenhuma caixa de uma classe aparece como aviso no log. Uma configuração que
lê os splits de um `data.yaml` é recusada; aponte `data.base_dir` para a pasta
do dataset. Com o Ultralytics, **Época por fold: last** pede
`training.patience: 0`, porque a parada antecipada lê a validação do próprio
fold (ADR-270).

## Grid search e Random search (classificação)

**Grid search** treina uma vez por combinação. Com ele ligado, os
hiperparâmetros das etapas Modelo e Treinamento ganham **+ valor ao grid**;
cada valor a mais multiplica o total, e 3 × 3 × 2 já são 18 treinos.

**Random search** sorteia `n_trials` configurações de um espaço que você
define. Cada parâmetro tem um tipo: `uniform`, `log_uniform` (indicado para
learning rate e weight decay) ou `choice` (lista de valores).

## Sweep

Varre hiperparâmetros pelo caminho na configuração, como
`training.learning_rate`, e ordena pela métrica na validação. Três modos:
grade (todas as combinações), aleatória (amostras) e Optuna (busca adaptativa).

## Réplicas

Treina a mesma configuração com N seeds e agrega cada métrica em média ± IC
95% (t de Student), com a tabela por seed. É a versão citável do resultado:
um treino só é uma amostra de uma distribuição.

![Réplicas ligadas na regressão](../images/vf-replicates.png)

As seeds podem ser **automáticas** (consecutivas a partir da seed da etapa
Treinamento) ou **explícitas**. Réplicas rodam só neste computador: o botão
do Colab fica desligado, com o motivo, enquanto a estratégia está escolhida.

Atalho: no detalhe de uma execução do Histórico, **Repetir com 3 seeds**
monta as réplicas daquela configuração.

Na interface, transfer learning fica travado enquanto Réplicas está
escolhida. Num YAML com `strategy` ou pela API, uma config de classificação
com `block: transfer_learning` congela em cada seed o que ela pede, também na
comparação replicada. Os outros blocos (`grid_search`, `cross_validation`...)
não são um treino só, e o pedido é recusado antes de treinar.

## Comparação replicada

Responde se uma mudança é melhor que a sua configuração. O formulário é a
linha de base; você indica um campo (`training.learning_rate`, `model.name`,
...) e de 1 a 3 outros valores. Cada variante treina nas mesmas seeds (de 2 a
20), então o custo é variantes × seeds, mostrado antes de começar.

Cada par recebe um teste pareado (t ou Wilcoxon) com correção de Holm, e o
Histórico mostra a matriz. Use 6 seeds ou mais: com 5 ou menos, o Wilcoxon
não consegue devolver p abaixo de 0,05, e o cartão avisa.

## Pela linha de comando

As estratégias rodam sem a interface. Réplicas de uma configuração exportada:

```yaml
strategy:
  kind: replicates
  seeds: [0, 1, 2, 3, 4]
config:
  task: regression
  name: reg_resnet18
  # ... o resto da configuração exportada na etapa Revisão
```

```bash
visionforge run replicas.yaml
```

Os outros formatos (`replicated_comparison`, `sweep`, `cv`, `model_comparison`)
e as tarefas que cada um aceita estão em [`../QUICKSTART.md`](../QUICKSTART.md), seção 5.

A comparação de modelos de uma seed (`model_comparison`) só troca `model.name` a cada tentativa. Se a config base tiver `model.custom_model` ou `model.timm_model`, esses campos valem no lugar do nome e todas as tentativas treinariam o mesmo modelo; por isso o pedido é recusado antes de treinar (422 na API, código de saída 2 na CLI). Tire o campo da config base, ou compare com a comparação replicada, com uma variante por modelo (ADR-265).

A mesma regra vale para um sweep, um grid ou random search e uma comparação replicada que variem `model.name`: com `model.custom_model` ou `model.timm_model` preenchido na tentativa, o nome não é lido, e o pedido é recusado antes de treinar. Deixe o campo vazio, ou varie o próprio campo em vez de `model.name`. Uma variante pode esvaziá-lo (`model.timm_model: null`) para usar o nome.

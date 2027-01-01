// Help texts shared by two field names (the same knob under two spellings, one
// per task family). One constant each, so the copies cannot drift apart.
const workersHelp =
  "Processos que carregam as imagens em paralelo. No automático o VisionForge divide a memória livre da máquina pelo custo de um worker — no Windows cada um recarrega o torch e as DLLs da CUDA, ~1 GB, e um número alto demais não deixa o treino lento: impede o treino de começar (WinError 1455).";
const lrFinalHelp = "Fração do learning rate inicial ao término do treino.";

// What the collapse note says about the suggested setting (components/ModelAdvice). "Treina normal"
// is a claim, so it is only ever a number, and only for the model whose recovery was run on the
// same setup; everywhere else the setting is just suggested.
const suggestedRemedy = (
  recoveredAccuracy: number | null,
  optimizer: string,
  learningRate: number,
): string =>
  recoveredAccuracy === null
    ? `Sugerimos ${optimizer} a ${learningRate}.`
    : `Com ${optimizer} a ${learningRate}, a acurácia foi ${recoveredAccuracy.toFixed(2)} nas mesmas condições.`;

// The measured part of the collapse note. Every number was measured on classification, so on any
// other form the note says "Em classificação" and nothing more about the task (a VGG regressor was
// run too, ADR-101, so "esta tarefa não foi medida" would be false), and it never carries the
// recovery over: "nas mesmas condições" would not be true there.
const measuredNote = (facts: CollapseFacts, whatHappened: string): string => {
  const { architecture, measuredOn, accuracy, recoveredAccuracy, optimizer, learningRate } = facts;
  const result = `(acurácia ${accuracy.toFixed(2)} em 4 classes)`;
  const measuredItself = architecture.toLowerCase() === measuredOn;
  if (facts.task !== "classification") {
    const finding = measuredItself
      ? `Em classificação, o ${measuredOn} ${whatHappened} com Adam a 1e-3 ${result}.`
      : `Em classificação, o ${measuredOn}, da mesma família do ${architecture}, ${whatHappened} com Adam a 1e-3 ${result}; o ${architecture} não foi medido.`;
    return `${finding} ${suggestedRemedy(null, optimizer, learningRate)}`;
  }
  const finding = measuredItself
    ? `${architecture} ${whatHappened} com Adam a 1e-3 ${result}.`
    : `${architecture}: o ${measuredOn}, da mesma família, ${whatHappened} com Adam a 1e-3 ${result}; este modelo não foi medido.`;
  return `${finding} ${suggestedRemedy(measuredItself ? recoveredAccuracy : null, optimizer, learningRate)}`;
};

/**
 * Portuguese — the source dictionary. Its shape *is* the type every other
 * language must match, so a key added here and forgotten in en.ts fails the
 * build rather than showing up blank.
 *
 * Texts that carry values are functions: plurals and interpolation are then
 * ordinary TypeScript, checked like any other call.
 *
 * Organised by where the text appears (one section per component or area),
 * with `common` for the words every screen repeats.
 */
/** What `collapse_evidence` says, for the Review's warning (lib/lr-plan.ts). */
export interface LrPlanEvidence {
  measuredOn: string;
  accuracy: number;
  outcome: "collapse" | "fails_to_learn";
}

export const pt = {
  classSimilarity: {
    title: "Classes parecidas",
    help: "Antes de treinar, descreve cada imagem com um modelo já treinado no ImageNet e compara as classes: quais têm imagens que se parecem mais com outra classe do que com a própria. São os pares que o treino vai ter mais dificuldade de separar, e às vezes uma imagem guardada na pasta errada. Roda no processador e lê até 200 imagens por classe.",
    start: "Comparar as classes",
    progress: (done: number, total: number) => `${done} de ${total} imagens descritas`,
    described: (n: number, perClass: number, model: string) =>
      `${n} imagens descritas, até ${perClass} por classe, com ${model}.`,
    sampled: "Nas classes maiores entrou uma amostra espaçada.",
    unreadable: (n: number) => `${n} não abriram.`,
    found: (n: number, share: string) =>
      `${n} ${n === 1 ? "par de classes parecidas" : "pares de classes parecidas"}: ${n === 1 ? "nele" : "em cada um"}, pelo menos ${share} das imagens de uma classe se parecem mais com uma imagem da outra.`,
    none: (share: string) => `Nenhum par passa de ${share}: as classes se separam bem nessa descrição.`,
    pairColumn: "Par",
    aLooksLikeB: "1ª parece a 2ª",
    bLooksLikeA: "2ª parece a 1ª",
    centroid: "Semelhança dos centros",
    morePairs: (n: number) => `Mais ${n} pares com pouca mistura não mostrados.`,
    examplesTitle: (a: string, b: string) => `Ver onde ${a} e ${b} se encontram`,
    examplesHelp:
      "À esquerda, a imagem; à direita, a imagem mais parecida com ela, que é da outra classe. Confira se o rótulo da esquerda está certo: mesmo num par com pouca mistura, uma imagem só pode estar na pasta errada.",
    nearest: (cls: string, sim: number) => `mais parecida: ${cls} (${sim.toFixed(3)})`,
    purityTitle: "Ver a separação de cada classe",
    purityHelp: "Parte das imagens cuja imagem mais parecida é da mesma classe (entre parênteses, quantas foram descritas).",
    howTitle: "Como é medido",
    how: "Cada imagem passa por um resnet18 treinado no ImageNet, sem a última camada: 512 números que deixam perto imagens do mesmo tipo de coisa. Para cada imagem acha-se a mais parecida (similaridade de cosseno, em qualquer divisão). Um par é apontado quando 10% ou mais das imagens de uma das classes têm a mais parecida na outra. A semelhança dos centros compara a média de cada classe (1 é igual). A descrição vem do ImageNet, não do seu dataset: classes que diferem num detalhe que o ImageNet ignora podem parecer iguais aqui e ainda assim ser separadas pelo treino.",
  },
  imageQuality: {
    title: "Brilho, contraste e nitidez",
    intro: (n: number) =>
      `Medidos em ${n} imagens. Uma imagem fora da faixa normal do próprio dataset costuma ser um erro de captura (subexposta, estourada, fora de foco) ou vir de outra fonte; confira antes de treinar.`,
    metric: "Medida",
    median: "Mediana",
    middleHalf: "Metade central",
    normalRange: "Faixa normal",
    medianIn: (split: string) => `Mediana em ${split}`,
    metrics: { brightness: "Brilho (0–255)", contrast: "Contraste", sharpness: "Nitidez" },
    range: (metric: "brightness" | "contrast" | "sharpness", lo: number, hi: number) =>
      metric === "brightness" ? `${lo.toFixed(0)}–${hi.toFixed(0)}` : `≥ ${lo >= 100 ? lo.toFixed(0) : lo.toFixed(1)}`,
    none: "Nenhuma imagem fora da faixa normal.",
    found: (kinds: string) =>
      `Fora da faixa normal: ${kinds}. Uma imagem escura ou estourada costuma sair também sem contraste e borrada, porque perde os tons.`,
    kinds: { dark: "Escuras demais", bright: "Claras demais", flat: "Sem contraste", blurry: "Borradas" },
    kindHelp: {
      dark: "Brilho abaixo da faixa normal. O número é o brilho médio, de 0 (preto) a 255 (branco).",
      bright: "Brilho acima da faixa normal: imagens estouradas ou quase brancas.",
      flat: "Desvio dos tons de cinza abaixo da faixa normal: imagens quase de uma cor só, às vezes vazias.",
      blurry: "Bordas mais fracas que as do resto do dataset: fora de foco, tremidas ou ampliadas de uma imagem pequena.",
    },
    more: (n: number) => `Mais ${n} não mostradas.`,
    howTitle: "Como é medido",
    how: (side: number, k: number) =>
      `Cada imagem é lida em tons de cinza e reduzida a no máximo ${side} px no lado maior. Brilho é a média dos tons; contraste, o desvio padrão; nitidez, a variância do Laplaciano, a medida usual de foco. A faixa normal vem dos quartis do próprio dataset (Tukey, ${k} vezes a distância entre o primeiro e o terceiro quartil), então um dataset escuro por natureza não tem todas as imagens apontadas. Contraste e nitidez altos não são defeito e não são apontados.`,
  },
  labelSuspects: {
    open: "Rótulos suspeitos",
    short: "Imagens cujo rótulo o modelo contesta com confiança",
    hint: "Roda o modelo deste run sobre as divisões do dataset e aponta as imagens em que ele tem certeza de outra classe (confident learning).",
    help:
      "Para cada classe, o limite é a confiança média do modelo nas imagens daquela classe, no máximo 95%. Uma imagem é suspeita quando outra classe passa do próprio limite e ganha da classe do rótulo. Confira cada uma: pode ser rótulo errado, imagem ambígua ou erro do modelo. Os CSVs completos ficam na pasta do run, em label_suspects/.",
    start: "Procurar rótulos suspeitos",
    running: "Rodando o modelo…",
    runningHint: "O modelo está passando por todas as imagens das divisões escolhidas; em datasets grandes leva alguns minutos.",
    error: (e: string) => `Falhou: ${e}`,
    computedAt: (when: string) => `Calculado em ${when}.`,
    missing: (splits: string) => `Sem pasta no dataset: ${splits}.`,
    found: (n: number, images: number) =>
      n === 0
        ? `Nenhuma suspeita em ${images} imagens.`
        : `${n} ${n === 1 ? "suspeita" : "suspeitas"} em ${images} imagens.`,
    failed: (n: number) => `${n} imagens não abriram.`,
    inSample:
      "O modelo treinou nestas imagens e tende a concordar com os rótulos que decorou; validação e teste dizem mais.",
    image: "Imagem",
    given: "Rótulo",
    suspected: "O modelo diz",
    pGiven: "p(rótulo)",
    pSuspected: "p(modelo)",
    more: (n: number, split: string) => `mais ${n} no CSV label_suspects/${split}.csv`,
    pairsTitle: "Ver as classes que o modelo confunde",
    pair: (given: string, taken: string, n: number) => `${given} tomada por ${taken}: ${n} ${n === 1 ? "imagem" : "imagens"}`,
    splitNames: { train: "Treino", val: "Validação", test: "Teste" },
  },
  anomalyAnalysis: {
    title: "O que o dataset de anomalia contém",
    help:
      "Abre cada imagem e mostra quantas há em cada grupo, os tamanhos e modos de cor por grupo, as imagens do treino parecidas com uma imagem de defeito e as normais do teste já vistas no treino, e os defeitos sem máscara de referência. Roda em segundo plano e o último resultado fica guardado.",
    start: "Analisar o dataset",
    progress: (done: number, total: number) => `${done} de ${total} imagens`,
    complete: (n: number) => `${n} imagens analisadas.`,
    sampled: (n: number, total: number) => `Amostra de ${n} das ${total} imagens, espaçada para cobrir todos os grupos.`,
    cancelled: (n: number) => `Cancelada depois de ${n} imagens; o resultado cobre só essas.`,
    totals: (train: number, normal: number, anomalous: number, kinds: number) =>
      `Treino: ${train} normais. Teste: ${normal} normais e ${anomalous} com defeito, em ${kinds} ${kinds === 1 ? "tipo" : "tipos"}.`,
    noProblems: "Nenhuma pasta ignorada, imagem suspeita, tamanho ou modo diferente do treino, ou máscara faltando.",
    noTrain: "Falta a pasta de normais do treino: o modelo não tem do que aprender.",
    noDefects: "O teste não tem nenhuma pasta de defeito: sem anomalias, as métricas não têm o que medir.",
    extraTrain: (folders: string) =>
      `O treino tem outras pastas além da de normais (${folders}). O treino só lê a de normais; essas imagens ficam de fora.`,
    few: (list: string, min: number) =>
      `Tipos de defeito com menos de ${min} imagens: ${list}. Com tão poucas, uma imagem muda a métrica desse tipo em vários pontos.`,
    trainLikeDefect: (n: number) =>
      `${n} imagens do treino parecem uma imagem de defeito. Se forem defeitos, o modelo aprende que eles são normais.`,
    testLikeTrain: (n: number) =>
      `${n} imagens normais do teste parecem uma imagem do treino. O teste mede memória nelas, não generalização.`,
    sizeMismatch: (groups: string) =>
      `Tamanho mais comum diferente do treino em: ${groups}. O modelo é medido em imagens num formato que não viu.`,
    modeMismatch: (groups: string) => `Modo de cor diferente do treino em: ${groups} (por exemplo, cinza contra RGB).`,
    missingMasks: (n: number) =>
      `${n} imagens de defeito sem máscara em ground_truth. As métricas por pixel não podem usá-las.`,
    unreadable: (n: number) => `${n} imagens não abriram.`,
    lookHelp: (d: number) =>
      `"Parecida" é uma imagem cujo dHash difere em até ${d} de 64 bits: a mesma foto reencodada, redimensionada ou em cinza. Confira cada par; não é um veredito.`,
    groupsTitle: "Grupos",
    groupColumn: "Grupo",
    imagesColumn: "Imagens",
    sizeColumn: "Tamanhos mais comuns",
    modeColumn: "Modo de cor",
    train: "Treino (normais)",
    testNormal: "Teste (normais)",
    defect: (kind: string) => `Defeito: ${kind}`,
    trainLikeDefectList: "Ver as imagens do treino parecidas com defeitos",
    testLikeTrainList: "Ver as imagens do teste parecidas com o treino",
    missingMasksList: "Ver os defeitos sem máscara",
  },
  targetAnalysis: {
    title: "Como estão os alvos",
    help:
      "Lê os CSVs inteiros e mostra, por alvo e divisão, a distribuição, os outliers e o quanto validação e teste se afastam do treino; a correlação entre alvos; e as linhas com imagem faltando ou célula que não é número. Roda em segundo plano e o último resultado fica guardado.",
    tukeyHelp: (k: number) =>
      `Outlier: valor abaixo de Q1 − ${k}×IQR ou acima de Q3 + ${k}×IQR do treino (regra de Tukey). Deslocamento: quanto a média da divisão se afasta da do treino, em desvios-padrão do treino.`,
    start: "Analisar alvos",
    progress: (done: number, total: number) => `${done} de ${total} CSVs`,
    complete: (rows: string) => `Linhas lidas: ${rows}.`,
    cancelled: "Cancelada; o resultado cobre só os CSVs lidos até ali.",
    noProblems: "Todas as colunas existem, todas as imagens listadas existem e todas as células dos alvos são números.",
    missingColumns: (split: string, cols: string) => `${split}: faltam as colunas ${cols} no CSV.`,
    missingImages: (split: string, n: number, rows: number) =>
      `${split}: ${n} de ${rows} linhas apontam para uma imagem que não existe. O treino para nelas.`,
    badCells: (n: number) =>
      `${n} células de alvo vazias ou que não são número. O treino para nelas; a lista com a linha está abaixo.`,
    splitColumn: "Divisão",
    n: "n",
    bad: "inválidas",
    mean: "média",
    std: "desvio",
    min: "mín",
    median: "mediana",
    max: "máx",
    outliers: "outliers",
    shift: "desloc. (dp)",
    histogramLabel: (name: string) => `Histograma de ${name} por divisão`,
    range: (lo: string, hi: string) => `de ${lo} a ${hi}`,
    strokes: { train: "linha cheia", val: "tracejada", test: "pontilhada" } as Record<string, string>,
    shifted: (split: string, sd: string) =>
      `${split}: a média fica ${sd} desvios-padrão do treino. A divisão mede o modelo numa faixa diferente da que ele aprendeu.`,
    outliersList: (n: number, lo: string, hi: string) => `Ver os ${n} outliers (fora de ${lo} a ${hi})`,
    line: (n: number) => `linha ${n}`,
    noImage: (image: string) => (image ? `${image} não existe` : "sem imagem"),
    correlationTitle: "Correlação entre alvos",
    correlation: (a: string, b: string, r: string) => `${a} × ${b}: r = ${r}`,
    correlationHelp:
      "r de Pearson sobre as linhas em que os dois são número, todas as divisões juntas. Perto de ±1, um alvo quase determina o outro.",
    rowsTitle: "Ver as linhas com problema",
  },
  analysisJob: {
    splitNames: { train: "Treino", val: "Validação", test: "Teste" } as Record<string, string>,
    cancel: "Cancelar",
    cancelling: "Cancelando…",
    failed: (error: string) => `A análise falhou: ${error}`,
    savedAt: (when: string) => `Última análise guardada: ${when}.`,
    savedStale: "Os arquivos mudaram desde então: o resultado pode estar desatualizado.",
  },
  maskAnalysis: {
    title: "O que as máscaras contêm",
    help:
      "Abre cada par imagem/máscara e mede a fração de pixels de cada classe, por divisão; a cobertura de cada máscara; ids fora das classes; máscaras de tamanho diferente da imagem ou coloridas; e regiões minúsculas, que o redimensionamento do treino pode apagar. Roda em segundo plano e o último resultado fica guardado.",
    start: "Analisar máscaras",
    progress: (done: number, total: number) => `${done} de ${total} pares`,
    complete: (n: number) => `${n} pares analisados.`,
    sampled: (n: number, total: number) =>
      `Amostra de ${n} dos ${total} pares, espaçada para cobrir todas as divisões.`,
    cancelled: (n: number) => `Cancelada depois de ${n} pares; o resultado cobre só esses.`,
    unpaired: (split: string, noMask: number, noImage: number) =>
      `${split}: ${noMask} imagens sem máscara e ${noImage} máscaras sem imagem (o par é pelo nome do arquivo, sem extensão). O treino recusa imagem sem máscara.`,
    noProblems: "Nenhum id fora das classes, máscara colorida, tamanho diferente ou arquivo ilegível.",
    outOfRange: (ids: string, pixels: number, last: number) =>
      `Ids fora das classes: ${ids} (${pixels} pixels). As classes vão de 0 a ${last}; confira o número de classes ou o ignore_index.`,
    color: (n: number) =>
      `${n} máscaras coloridas (RGB). O treino espera uma máscara de um canal, com o id da classe em cada pixel.`,
    sizeMismatch: (n: number) =>
      `${n} máscaras de tamanho diferente da imagem. O treino redimensiona as duas, e a máscara deixa de cair sobre o objeto.`,
    unreadable: (n: number) => `${n} pares não abriram.`,
    absent: (ids: string) => `Classes sem nenhum pixel: ${ids}. O modelo não tem como aprendê-las.`,
    classesTitle: "Fração de pixels por classe",
    classColumn: "Classe (id)",
    allColumn: "Todas",
    ignoreId: (id: number) => `${id} (ignorado)`,
    badId: (id: number) => `${id} (fora das classes)`,
    classesHelp:
      "Em porcentagem dos pixels de cada divisão. Uma classe com fração muito pequena pesa pouco na perda: pesos por classe ou outra perda podem ajudar.",
    coverageTitle: "Cobertura de cada máscara",
    coverageEmpty: "vazia",
    coverageHelp:
      "Fração de cada máscara que não é fundo (classe 0) nem ignorada. Muitas máscaras vazias ensinam o modelo a prever só fundo.",
    tinyTitle: "Regiões minúsculas",
    tiny: (images: number, list: string, share: number) =>
      `${images} máscaras têm regiões menores que ${share}% da imagem: ${list}. Ao reduzir a imagem para o tamanho do treino, elas podem sumir.`,
    tinyClass: (id: number, n: number) => `classe ${id}: ${n}`,
    noTiny: (share: number) => `Nenhuma região menor que ${share}% da imagem.`,
    examplesTitle: "Ver os arquivos achados",
    kinds: {
      out_of_range: "id fora das classes",
      color: "máscara colorida",
      size_mismatch: "tamanho diferente da imagem",
      unreadable: "não abriu",
      tiny: "região minúscula",
    },
    splitNames: { train: "Treino", val: "Validação", test: "Teste" },
  },
  evidence: {
    audit: "Auditar imagens",
    auditing: "Auditando imagens…",
    title: "Auditoria dos splits",
    scope: "Duplicatas exatas por SHA-256. Similaridade visual não é verificada.",
    clean: "Nenhum achado nos splits auditados.",
    findings: "A auditoria encontrou problemas.",
    failed: "Não foi possível auditar as imagens.",
    groupManifest: "CSV de grupos (opcional)",
    groupHint: "Colunas path,group; caminhos relativos à raiz do dataset. No K-fold, grupos inteiros ficam no mesmo fold.",
    groupPlaceholder: "groups.csv",
    strictGroups: "Exigir grupo para todas as imagens",
    strictHint: "Use com um CSV de grupos para detectar imagens sem grupo.",
    nearDuplicates: "Procurar quase-duplicatas entre splits",
    nearHint:
      "Abre cada imagem e compara um hash visual de 64 bits: acha a mesma foto reencodada, redimensionada ou com o brilho mudado em splits diferentes, o que vaza o teste para o treino. Demora mais que a busca por cópias exatas. Imagens de uma cor só ficam de fora.",
    scopeNear: (bits: number) =>
      `Duplicatas exatas por SHA-256 e quase-duplicatas visuais entre splits (dHash, até ${bits} de 64 bits diferentes).`,
    nearCount: (n: number) => `Grupos de quase-duplicatas entre splits: ${n}`,
    duplicateCount: (n: number) => `Grupos de duplicatas exatas: ${n}`,
    missingCount: (n: number) => `Splits ausentes: ${n}`,
    optionalAbsent: (split: string) => `${split}: ausente (opcional, o treino roda sem ele)`,
    emptyCount: (n: number) => `Splits vazios: ${n}`,
    unreadableCount: (n: number) => `Imagens ilegíveis: ${n}`,
    groupCount: (n: number) => `Grupos entre splits: ${n}`,
    imageCount: (split: string, n: number) => `${split}: ${n} imagens`,
    details: "Detalhes (até 5 achados por categoria, 5 caminhos por grupo)",
    bundle: "Baixar bundle do experimento",
    bundling: "Preparando bundle…",
    bundleFailed: "Não foi possível baixar o bundle.",
    // What each task's audit reads (ADR-230).
    notes: {
      yolo: "Lê images/<split> ou <split>/images; os rótulos não entram.",
      masks: "Lê só a pasta de imagens de cada split; as máscaras não entram.",
      csv: "Lê as imagens que cada CSV lista: a mesma imagem em dois CSVs é uma duplicata entre splits.",
      anomaly: "Compara o treino com o teste inteiro, normais e defeitos: uma imagem do teste copiada no treino aparece aqui.",
    },
  },
  common: {
    back: "Voltar",
    skip: "Pular",
    close: "Fechar",
    cancel: "Cancelar",
    loading: "Carregando…",
  },
  // The five task families by name: the history tabs and the queue rows.
  taskNames: {
    classification: "Classificação",
    detection: "Detecção",
    regression: "Regressão",
    segmentation: "Segmentação",
    anomaly: "Anomalia",
  },
  // The button that downloads a run's model card, in the run detail and in the
  // results view.
  modelCard: {
    button: "↓ markdown",
    title: "Baixar model card (markdown) deste run",
  },
  // The confidence interval a metric's tooltip explains (the run detail and the
  // results view show the same one).
  metrics: {
    // The bootstrap draws 1000 resamples by default and is skipped below 2: plural only.
    ciTooltip: (percent: number, resamples: number, samples: number) =>
      `IC ${percent}% por bootstrap percentil: ` +
      `${resamples} reamostragens ${samples === 1 ? "da única imagem" : `das ${samples} imagens`} de teste. ` +
      `Mede o ruído de amostragem do split com este modelo fixo — não a ` +
      `variação entre treinos, que réplicas com várias seeds medem.`,
  },
  // The Colab corner of the header (ADR-163): CLI install, login per profile, balance.
  colab: {
    dialogLabel: "Google Colab",
    chipRuntimes: (n: number) => (n === 1 ? "1 runtime ativo" : `${n} runtimes ativos`),
    chip: {
      not_installed: "colab · desligado",
      installing: "colab · instalando…",
      install_failed: "colab · falhou",
      logged_out: "colab · entrar",
      login_pending: "colab · aguardando código",
      connected: "colab · conectado",
    },
    intro: "Treine na GPU da sua conta Google.",
    introMore:
      "O VisionForge conversa com o Colab pela CLI oficial, instalada num ambiente só dela. O treino entra na mesma fila dos locais e o run volta para o Histórico ao terminar.",
    howItWorks: "como funciona",
    learnMore: "saiba mais",
    sectionConnect: "Conexão",
    sectionAccount: "Conta e uso",
    install: (version: string) => `instalar a CLI do Colab (v${version})`,
    installing: "Instalando a CLI do Colab… isso leva um ou dois minutos.",
    installFailed: "A instalação falhou:",
    retry: "tentar de novo",
    login: "entrar com o Google",
    loginStep1: "1. Abra esta página, entre com a sua conta e dê a permissão.",
    openPage: "abrir a página do Google",
    loginStep2: "2. O Google mostra um código. Cole aqui:",
    codePlaceholder: "código de autorização",
    badCode: "Cole o código inteiro, sem espaços.",
    confirm: "confirmar",
    cancel: "cancelar",
    account: (email: string) => `Conta: ${email}`,
    accountUnknown: "Conta conectada (o e-mail não veio).",
    perProfile: "O login vale só para este perfil.",
    switchAccount: "trocar de conta",
    balance: (units: string) => `Saldo: ${units} compute units`,
    hoursLeft: (hours: number, rate: string) => `≈ ${hours} h no ritmo atual (${rate}/h)`,
    noRate: "Nenhum runtime ativo agora; as horas restantes dependem da GPU escolhida.",
    usageFailed: "Não foi possível ler o saldo.",
    loadFailed: "Não foi possível falar com o servidor.",
    driveRoot: "Pasta \"Meu Drive\" deste computador",
    driveRootPlaceholder: "G:\\Meu Drive",
    driveRootOther: "usar outra pasta \"Meu Drive\"",
    driveExport: "Salvar o run também no Drive",
    driveChecking: "Procurando o Google Drive para desktop…",
    driveFolder: "Pasta do dataset",
    driveFolderPlaceholder: "vazio = pasta do formulário",
    drivePick: "escolher pasta no Drive",
    driveRemote: (path: string) => `No Colab: ${path}`,
    driveBrowserLabel: "Pastas do Meu Drive",
    driveHome: "Meu Drive",
    driveLoading: "Lendo pastas…",
    driveEmpty: "Nenhuma subpasta aqui.",
    driveTruncated: (n: number) => `Mostrando só as primeiras ${n} pastas.`,
    driveUse: "usar esta pasta",
    driveOpen: "abrir pasta do Drive",
    driveRetry: "procurar de novo",
    driveMissingTitle: "Google Drive para desktop não encontrado",
    driveStep1: "Instale e abra o Google Drive para desktop.",
    driveStep2: "Coloque o dataset dentro de \"Meu Drive\".",
    driveStep3: "Volte aqui e escolha a pasta.",
    sourcePlaceholder: "https://…/dataset.zip",
    badSource: "Use uma URL http(s) de um zip, torchvision:<nome> ou hf:<dono/nome>.",
    // The strategy step has Réplicas on (ADR-056): Colab trains one run.
    replicatesBlocked:
      "Réplicas roda só neste computador: o Colab treina uma execução por vez. Volte a estratégia para Treino simples para treinar no Colab.",
    // The same for the replicated comparison (ADR-193).
    comparisonBlocked:
      "A comparação replicada roda só neste computador: o Colab treina uma execução por vez. Volte a estratégia para Treino simples para treinar no Colab.",
    // Colab as a place to train, in the device selector (ADR-211).
    target: {
      menuTitle: "google colab",
      option: (gpu: string) => `Colab · ${gpu}`,
      optionSubtitle: "GPU da sua conta Google",
      pill: (gpu: string) => `COLAB · ${gpu}`,
      account: (email: string) => `conta ${email}`,
      balance: (units: string) => `${units} CU`,
      balanceTitle: (units: string) => `Saldo: ${units} compute units`,
      runtimes: (n: number) => (n === 1 ? "1 runtime ativo" : `${n} runtimes ativos`),
      allocated: (hardware: string) => `alocado: ${hardware}`,
      notConnected: "Para usar: instale a CLI e entre com o Google no botão colab do cabeçalho.",
      onlyClassification: "O Colab treina só classificação por enquanto.",
      train: "▶ Treinar no Colab",
      lockedData: "Diga de onde o Colab tira o dataset, na etapa Dados, para liberar o Treinar",
      panelHint:
        "Para treinar: escolha Colab no seletor de dispositivo, ao lado do botão Treinar. O dataset é pedido na etapa Dados.",
      dataKicker: "// dataset para o colab",
      dataIntro:
        "O treino vai rodar no Colab, e a máquina de lá não lê as pastas deste computador. Diga de onde ela tira o dataset.",
      kind: "Origem do dataset",
      kindDrive: "Pasta no Meu Drive",
      kindLink: "Link ou catálogo",
      linkLabel: "URL de zip, torchvision:nome ou hf:dono/nome",
      backupNote:
        "Uma pasta do PC que o Drive para desktop só espelha como backup fica em \"Computadores\", não em \"Meu Drive\", e o Colab não a alcança. Copie o dataset para dentro de \"Meu Drive\".",
      linkClasses:
        "O dataset de um link não é lido neste computador: confira o Tipo de tarefa e o Nº de classes logo abaixo.",
      reviewOrigin: "Dataset no Colab",
      noFolder: "Escolha a pasta do dataset no Meu Drive.",
      formFolder: (path: string) => `Sem pasta escolhida, vale a do formulário: ${path}`,
    },
    sessionsTitle: "Runtimes ativos",
    sessionsNone: "Nenhum runtime ativo.",
    stopSession: "parar",
    sessionNotOurs: "aberto fora do VisionForge; pare em colab.research.google.com",
  },
  // The corner of the header that offers a newer release (ADR-120).
  update: {
    available: (version: string) => `atualização disponível · v${version}`,
    apply: "atualizar e reabrir",
    retry: "tentar de novo",
    confirm: (version: string) =>
      `Instalar a v${version}? A GUI fecha, instala e reabre sozinha; esta página recarrega quando ela voltar. Nenhum treino está rodando.`,
    confirmYes: "atualizar agora",
    confirmNo: "agora não",
    skip: "pular esta versão",
    whatsNew: "o que mudou",
    updating: (version: string) => `instalando a v${version}… a página recarrega sozinha`,
    timeout:
      "A GUI ainda não voltou. Ela pode estar instalando dependências; recarregue a página em alguns minutos.",
    failed: (version: string) =>
      `A atualização para a v${version} falhou e a versão anterior continua rodando.`,
    logAt: (path: string) => `Detalhes em ${path}`,
    copy: "copiar",
    copied: "copiado",
    blocked: {
      source: "Você está rodando do código-fonte. Para atualizar:",
      no_installer: "Este ambiente não tem pip nem uv. Para atualizar:",
      remote: "Só quem está na máquina do servidor pode atualizar. Lá, rode:",
      busy: "Há um treino rodando ou na fila. Atualize quando a fila esvaziar, ou rode:",
    },
  },
  header: {
    guide: "guia",
    guideTitle: "Abrir os guias: tour da interface e primeiro treino",
    changeName: "Trocar nome",
  },
  language: {
    label: "Idioma",
    switchTo: "Mudar para inglês",
    // Each language by its own name, whichever is on: they name the switch's two
    // buttons for a screen reader.
    names: { pt: "Português", en: "English" },
  },
  // The theme switch next to the language pair (ADR-125).
  // The color picker of a researcher's own task, in the header (ADR-137).
  taskColor: {
    label: (task: string) => `Cor de ${task}`,
    title: "Cor da tarefa",
    other: "Outra cor",
    reset: "Voltar à cor original",
  },
  a11y: {
    skipToContent: "Pular para o conteúdo",
  },
  theme: {
    label: "Tema",
    names: { system: "Automático (segue o sistema)", light: "Claro", dark: "Escuro" },
  },
  // Messages the API client raises. It is not a component, so it picks the
  // dictionary itself (see api/client.ts).
  errors: {
    cannotConnect:
      "Não foi possível conectar ao servidor. Verifique se o backend está rodando.",
    validation: "Erros de validação no formulário.",
    markdownExport: (status: number) => `HTTP ${status} ao gerar markdown.`,
    deviceInfo: "Falha ao consultar dispositivos.",
    // The preprocessing and augmentation previews fail with the same sentence.
    previewFailed: "Falha ao gerar preview.",
  },
  app: {
    // The browser tab title while no run has just ended (the static one in
    // index.html is only what shows before the page loads).
    pageTitle: "VisionForge — Treino local de IA",
    // The same on a server several people share (`--server`, ADR-212).
    pageTitleServer: "VisionForge — Treino de IA num servidor compartilhado",
    train: {
      simple: "▶ Treinar",
      cv: "▶ Rodar K-fold",
      sweep: "▶ Rodar sweep",
      replicates: "▶ Rodar réplicas",
      compare: "▶ Comparar arquiteturas",
      replicatedComparison: "▶ Rodar comparação",
    },
    error: "Erro",
    // Names a run in the tab title when the server sent no run id.
    unnamedRun: "sem nome",
  },
  // The notice that stands in for the main content when it crashes
  // (components/ErrorBoundary.tsx).
  errorBoundary: {
    title: "Algo deu errado nesta tela",
    body: "Um erro inesperado interrompeu esta parte da interface. Recarregue a página para continuar.",
    reload: "Recarregar página",
  },
  bottomBar: {
    enqueue: "Colocar na fila",
    enqueued: "Na fila: começa quando chegar a vez. Acompanhe pelo botão fila.",
    trainLockedReview: "Abra a etapa Revisão para liberar o Treinar",
    trainLockedData: "Escolha o dataset na etapa Dados para liberar o Treinar",
    history: "histórico",
    datasets: "datasets",
    datasetsTitle: "Baixar um dataset para a sua pasta de datasets",
    queue: "fila",
    queueTitle:
      "Abrir o treino em execução e ver os que esperam a GPU — dá para parar um ou remover outro",
  },
  deviceSelector: {
    using: "usando",
    loadingTitle: "Carregando dispositivos…",
    cudaUnavailableTitle: "CUDA indisponível — somente CPU",
    cudaTitle: (version: string, gpus: number) =>
      `CUDA ${version} · ${gpus} ${gpus === 1 ? "GPU" : "GPUs"}`,
    cudaSummary: (version: string, gpus: number) =>
      `cuda ${version} · ${gpus} ${gpus === 1 ? "gpu" : "gpus"}`,
    gpuName: (index: number, name: string) => `GPU ${index} · ${name}`,
    multiGpu: (gpus: number) => `Multi-GPU (${gpus} GPUs)`,
    loadingShort: "carregando…",
    errorPrefix: (message: string) => `erro: ${message}`,
    cudaNotDetected: "cuda não detectado",
    cpuSubtitle: "Treinar usando processador",
    // Apple's GPU is experimental until it is checked on a real Mac (ADR-192).
    mpsTitle: "GPU da Apple (MPS) · experimental",
    mpsSummary: "gpu da apple (mps)",
    mpsOption: "GPU da Apple (MPS)",
    mpsSubtitle: "Treinar usando a GPU do Mac · experimental",
  },
  welcome: {
    askName: "Qual é o seu nome?",
    placeholder: "digite aqui",
    nameLabel: "Seu nome",
    enter: "Entrar ↵",
    // How the welcome and the header greet, by pronoun (ADR-126).
    greet: { ele: "Bem-vindo", ela: "Bem-vinda", neutro: "Boas-vindas" },
    pronounLabel: "Como você prefere a saudação?",
    pronounNames: { ele: "Bem-vindo (ele)", ela: "Bem-vinda (ela)", neutro: "Boas-vindas (neutro)" },
  },
  mlflow: {
    label: "Exportar treinos para MLflow local",
    hint: "Grava só nesta máquina. Requer o extra mlflow.",
    saveFailed: "Falha ao salvar configuração MLflow.",
    warning: "Exportação MLflow não concluída",
    notInstalled: "O MLflow não está instalado neste computador. Instale o extra mlflow do VisionForge e repita a exportação.",
    schemaMismatch: "O banco do MLflow foi gravado por outra versão do MLflow, e a instalada não o abre. Se a instalada for mais nova, faça uma cópia de outputs/mlflow/mlflow.db, rode na pasta do VisionForge o comando mlflow db upgrade sqlite:///outputs/mlflow/mlflow.db e repita a exportação. Se for mais antiga, atualize o MLflow.",
    retry: "Repetir exportação",
    retrying: "Exportando…",
    retryFailed: "Falha ao repetir exportação.",
  },
  wandb: {
    label: "Enviar treinos ao Weights & Biases",
    hint: "Projeto privado na sua conta: config e métricas. Dataset, caminhos e código ficam aqui.",
    project: "Projeto",
    entity: "Usuário ou equipe (opcional)",
    entityHint: "Vazio usa o usuário dono da chave.",
    saveTarget: "Salvar destino",
    saveFailed: "Falha ao salvar a configuração do W&B.",
    token: "Chave de API do W&B",
    tokenHint: "Crie a chave nas configurações da sua conta W&B. Ela fica salva no servidor do VisionForge, só para este perfil, e nunca volta para a tela.",
    configured: "Chave salva neste perfil.",
    saveToken: "Salvar chave",
    removeToken: "Esquecer chave",
    shared: "Este servidor aceita conexões de outras máquinas: quem escolher este perfil pode enviar com a chave salva.",
    tokenFailed: "Falha ao salvar a chave do W&B.",
    open: "Abrir no W&B",
    warning: "Envio ao W&B não concluído",
    notInstalled: "O W&B não está instalado neste computador. Instale o extra wandb do VisionForge e repita o envio.",
    tokenMissing: "Este perfil não tem chave do W&B. Salve uma na configuração do perfil e repita o envio.",
    notPrivate: "O projeto já existe no W&B e não é privado. Escolha outro nome de projeto ou torne-o privado no W&B.",
    retry: "Repetir envio ao W&B",
    retrying: "Enviando…",
    retryFailed: "Falha ao repetir o envio ao W&B.",
  },
  comet: {
    label: "Enviar treinos ao Comet",
    hint: "Projeto privado na sua conta: config e métricas. Dataset, caminhos e código ficam aqui.",
    project: "Projeto",
    workspace: "Workspace (opcional)",
    workspaceHint: "Vazio usa o workspace padrão da chave.",
    saveTarget: "Salvar destino",
    saveFailed: "Falha ao salvar a configuração do Comet.",
    token: "Chave de API do Comet",
    tokenHint: "Crie a chave nas configurações da sua conta Comet. Ela fica salva no servidor do VisionForge, só para este perfil, e nunca volta para a tela.",
    configured: "Chave salva neste perfil.",
    saveToken: "Salvar chave",
    removeToken: "Esquecer chave",
    shared: "Este servidor aceita conexões de outras máquinas: quem escolher este perfil pode enviar com a chave salva.",
    tokenFailed: "Falha ao salvar a chave do Comet.",
    open: "Abrir no Comet",
    warning: "Envio ao Comet não concluído",
    notInstalled: "O Comet não está instalado neste computador. Instale o extra comet do VisionForge e repita o envio.",
    tokenMissing: "Este perfil não tem chave do Comet. Salve uma na configuração do perfil e repita o envio.",
    notPrivate: "O projeto já existe no Comet e é público. Escolha outro nome de projeto ou torne-o privado no Comet.",
    busy: "Outro envio ao Comet estava aberto neste servidor. Repita quando ele terminar.",
    retry: "Repetir envio ao Comet",
    retrying: "Enviando…",
    retryFailed: "Falha ao repetir o envio ao Comet.",
  },
  // The code of the "Como funciona" tab (components/training-code/, ADR-173):
  // the run as steps, and the real code of the step that is running.
  codeTour: {
    stepsLabel: "Passos do treino",
    // The steps of a run (lib/run-steps.ts), each with one short sentence.
    steps: {
      data: { title: "Dados", text: "Lê as imagens e as prepara para a rede." },
      model: { title: "Modelo", text: "Monta a rede que vai aprender." },
      loss: { title: "Loss", text: "Define como o erro de cada previsão é medido." },
      train: { title: "Época de treino", text: "Passa por todos os lotes e ajusta os pesos." },
      validate: { title: "Validação", text: "Mede o modelo em imagens que ele não treinou." },
      test: { title: "Teste e relatório", text: "Mede o melhor modelo no teste e escreve o relatório." },
    },
    // PatchCore has no epochs and no gradient: its training and validation say so.
    patchcoreSteps: {
      train: { title: "Banco de memória", text: "Extrai características das imagens normais e guarda as típicas." },
      validate: { title: "Pontuação", text: "Mede a distância de cada imagem ao banco." },
    },
    // Over the code of the step the run is in, while the tab follows the run.
    live: "trecho em execução",
    // The stream cannot tell these steps apart (lib/run-steps.ts).
    liveGroup: (steps: string[]) =>
      `em execução: ${steps.length > 1 ? `${steps.slice(0, -1).join(", ")} ou ${steps[steps.length - 1]}` : steps[0]} (o log não diz qual)`,
    resume: "voltar ao que está rodando",
    functionsLabel: "Funções deste passo",
    granularity: "Marca o passo que está rodando, não a linha: o treino informa por época e por lote.",
    noteToggle: (lines: string) => `Nota (${lines})`,
    library: (name: string, version: string, license: string) =>
      `Código do ${name} ${version}, como está instalado no seu ambiente, sob licença ${license}: não é código do VisionForge, só é mostrado aqui.`,
    notesResolved: (resolved: number, total: number) =>
      `${resolved} de ${total} notas acharam a linha nesta versão.`,
    where: (file: string, name: string, line: number) => `${file} · ${name} · linha ${line}`,
    lines: (first: number, last: number) => (first === last ? `linha ${first}` : `linhas ${first}–${last}`),
    active: "o caminho deste treino",
    inactive: "não usado neste treino",
    loading: "Carregando o código…",
    failed: "Não foi possível carregar o código.",
    missing: "Ainda não há código comentado para esta tarefa.",
  },
  // Rascunho do bundle de uma execução no Zenodo (ZenodoExportPanel, ADR-174).
  zenodo: {
    title: "Rascunho no Zenodo",
    open: "Criar rascunho no Zenodo",
    // The service's name on its closed button, beside its mark.
    service: "Zenodo",
    intro: "O Zenodo arquiva o experimento e, quando você publica, gera um DOI para citar no artigo. Daqui sai só um rascunho: título, autores, licença e a publicação ficam com você, no site do Zenodo.",
    site: "Onde criar",
    production: "Zenodo (zenodo.org)",
    sandbox: "Sandbox de teste (sandbox.zenodo.org)",
    sandboxHint: "O Sandbox é um Zenodo de teste, com conta e token próprios: os DOIs dele não valem e os registros podem ser apagados. Serve para conferir antes.",
    token: "Token do Zenodo",
    tokenHint: "Crie em Account → Applications → Personal access tokens, só com o escopo deposit:write. Sem deposit:actions, o token não consegue publicar. Ele fica salvo no servidor para este perfil e não aparece de novo.",
    configured: "Token configurado neste perfil.",
    saveToken: "Salvar token",
    removeToken: "Remover token",
    shared: "Servidor compartilhado: perfis não são controle de acesso. Outras pessoas com acesso ao servidor podem usar o token deste perfil.",
    loading: "Montando o pacote…",
    preview: "O que vai para o rascunho",
    file: (name: string, size: string) => `${name} · ${size}`,
    pathsNote: "No run.json, os caminhos desta máquina ficam só com o nome final (a pasta do dataset vira só o nome dela), sem o seu nome de usuário; os endereços vão sem usuário nem senha.",
    leftOut: (n: number) => (n === 1 ? "1 item ficou de fora" : `${n} itens ficaram de fora`),
    checkpointWarning: "O checkpoint vai como foi gravado e pode conter metadados internos, caminhos e labels. Revise a origem do arquivo antes de enviar.",
    confirm: "Nada é publicado: o rascunho não fica público até você publicá-lo no Zenodo.",
    send: "Criar rascunho",
    busy: "Enviando…",
    failed: "Não foi possível concluir a operação no Zenodo.",
    success: "Abrir o rascunho no Zenodo",
    next: "Lá, preencha título, autores e licença. Publicar gera um DOI permanente, e o registro publicado não pode ser apagado.",
    close: "Fechar",
  },
  // Uma execução, sem pesos, num repositório privado do GitHub (GitHubExportPanel, ADR-175).
  github: {
    title: "Enviar ao GitHub",
    open: "Enviar relatório ao GitHub",
    // The service's name on its closed button, beside its mark.
    service: "GitHub",
    intro: "Guarda esta execução num repositório privado de experimentos, numa pasta própria: um README com as métricas, a tabela por época e os gráficos, mais o run.json. Os pesos não vão: eles ficam no Hugging Face Hub ou no Zenodo.",
    loading: "Montando os arquivos…",
    token: "Token do GitHub",
    tokenHint: "Crie em Settings → Developer settings → Fine-grained tokens, só para o repositório de experimentos, com a permissão Contents: leitura e escrita. O token fica salvo no servidor para este perfil e não aparece de novo.",
    configured: "Token configurado neste perfil.",
    oauthConnect: "Conectar com GitHub",
    oauthHint: "Abre o GitHub para você autorizar este servidor; ao voltar, o token fica salvo neste perfil, como um colado abaixo. O GitHub pede acesso de escrita a todos os seus repositórios (permissão repo); para limitar a um repositório, cole um token fine-grained.",
    oauthConnected: "GitHub conectado: publicar um run usa essa conta.",
    oauthDenied: "GitHub não conectado: a autorização foi recusada no GitHub.",
    oauthFailed: "GitHub não conectado: o GitHub não devolveu um token. Tente de novo ou cole um token.",
    saveToken: "Salvar token",
    removeToken: "Remover token",
    shared: "Servidor compartilhado: perfis não são controle de acesso. Outras pessoas com acesso ao servidor podem usar o token deste perfil.",
    preview: "Arquivos do commit",
    folder: (folder: string) => `Pasta no repositório: ${folder}`,
    noWeights: "Sem pesos. No run.json, os caminhos desta máquina ficam só com o nome final, e os endereços vão sem usuário nem senha.",
    readme: "Prévia do README",
    repo: "Repositório privado (usuário/repositório)",
    repoPlaceholder: "usuario/experimentos",
    confirm: "O repositório precisa existir e ser privado; o envio recusa um público. Tudo entra num commit só, no branch padrão.",
    send: "Enviar ao repositório",
    busy: "Enviando…",
    failed: "Não foi possível concluir a operação no GitHub.",
    success: "Abrir a pasta no GitHub",
    close: "Fechar",
  },
  dvc: {
    title: "Versionar com DVC",
    open: "Versionar com DVC",
    // The service's name on its closed button, beside its mark.
    service: "DVC",
    intro: "Guarda esta execução num repositório git com DVC neste computador, numa pasta própria. README, run.json, gráficos e os arquivos que o DVC compara (params.yaml, metrics.json, history.csv e dvc.yaml) vão para o git; os pesos vão para o DVC. Depois, dvc metrics show, dvc params diff e dvc plots show comparam as execuções.",
    repo: "Pasta do repositório (caminho completo)",
    repoPlaceholder: "C:\\pesquisa\\experimentos",
    check: "Ver prévia",
    loading: "Montando os arquivos…",
    state: {
      missing: "A pasta ainda não existe.",
      not_dir: "Este caminho é um arquivo, não uma pasta.",
      not_git: "A pasta não é um repositório git.",
      no_dvc: "A pasta é um repositório git sem DVC.",
    },
    prepareHint: "Preparar pasta cria a pasta se for preciso, roda git init e dvc init e faz um commit só com os arquivos do DVC.",
    prepare: "Preparar pasta",
    noGit: "O git não foi encontrado neste computador.",
    noDvc: "O DVC não foi encontrado. Instale o extra visionforge-studio[dvc], ou o DVC no PATH, e reabra o VisionForge.",
    preview: "Arquivos",
    folder: (folder: string) => `Pasta no repositório: ${folder}`,
    storageGit: "git",
    storageDvc: "DVC",
    remote: (name: string) => `Os pesos vão para o remoto padrão do DVC, "${name}" (dvc push).`,
    noRemote: "Sem remoto padrão no DVC: os pesos ficam no cache local até você configurar um.",
    readme: "Prévia do README",
    confirm: "O commit leva só esta pasta; o que você já tinha no stage do git fica como estava. Nada vai para o remoto do git (sem git push).",
    send: "Versionar",
    busy: "Versionando…",
    failed: "Não foi possível concluir a operação com o DVC.",
    committed: (commit: string) => `Commit ${commit} feito.`,
    unchanged: "Nada mudou desde o último envio: nenhum commit novo.",
    savedAt: (path: string) => `Arquivos em ${path}`,
    pushed: "Pesos enviados ao remoto do DVC.",
    pushFailed: "O commit foi feito, mas o dvc push falhou. Confira o remoto e versione de novo para tentar outra vez.",
    close: "Fechar",
  },
  hub: {
    checkpointAsSaved: "O checkpoint vai como foi gravado e pode conter metadados internos, caminhos e labels. Revise a origem do arquivo antes de enviar.",
    checkpointWarning: "Os caminhos locais reconhecidos no checkpoint ficam só com o nome final, e os endereços reconhecidos vão sem usuário nem senha; ele ainda pode conter metadados internos e labels. Revise a origem do arquivo antes de enviar.",
    title: "Enviar ao Hugging Face Hub",
    open: "Revisar envio ao Hugging Face Hub",
    // The service's name on its closed button, beside its mark.
    service: "Hugging Face Hub",
    loading: "Carregando prévia…",
    preview: "Arquivos a enviar",
    card: "Prévia do model card",
    token: "Token Hugging Face",
    tokenHint: "O token é salvo no servidor para este perfil e não é exibido novamente.",
    configured: "Token configurado neste perfil.",
    saveToken: "Salvar token",
    removeToken: "Remover token",
    shared: "Servidor compartilhado: perfis não são controle de acesso. Outras pessoas com acesso ao servidor podem usar o token deste perfil.",
    repo: "Repositório de destino (usuário/modelo)",
    confirm: "Revise os arquivos e o destino. O envio publica estes arquivos no repositório informado; a visibilidade segue a configuração do repositório.",
    send: "Enviar arquivos revisados",
    busy: "Processando…",
    failed: "Não foi possível concluir a operação no Hub.",
    success: "Abrir repositório no Hub",
    close: "Fechar prévia",
  },
  // Perfis de um servidor compartilhado (ADR-114): uma pasta de saída por pessoa.
  profile: {
    who: "Quem é você?",
    // Um perfil antigo que nunca recebeu nome, ao lado de perfis com nome.
    unnamed: "Sem nome",
    listLabel: "Perfis",
    create: "criar novo perfil",
    createTitle: "Novo perfil",
    nameLabel: "Nome do perfil",
    namePlaceholder: "ex.: Ana Souza",
    folder: (slug: string) => `pasta: outputs/profiles/${slug}`,
    folderNone: "Use ao menos uma letra (a-z) ou um número.",
    submit: "Criar ↵",
    creating: "Criando…",
    back: "← voltar",
    notice: "Perfis organizam o histórico; não protegem o acesso.",
    menuTitle: "Perfil e integrações",
    integrations: "Integrações",
    integrationsNote: "valem para os próximos treinos",
    switchProfile: "Trocar de perfil",
    exists: "Já existe um perfil com esse nome.",
    invalid:
      "Esse nome não vira uma pasta. Use ao menos uma letra (a-z) ou um número.",
    failed: "Não foi possível criar o perfil.",
    queueOwner: (name: string) => `perfil ${name}`,
  },
  // Um servidor para várias pessoas (`visionforge gui --server`, ADR-216).
  server: {
    account: (user: string) => `conta: ${user}`,
    quota: (used: string, limit: string) => `disco: ${used} de ${limit}`,
    quotaFull:
      "Sua pasta está cheia. Apague treinos no Histórico para treinar ou baixar datasets de novo.",
    menuNote:
      "Servidor compartilhado. O que ainda não funciona em um servidor fica escondido.",
    foldersTitle: "Neste servidor, o dataset precisa estar em uma destas pastas:",
    foldersTitleRun: "Neste servidor, as imagens precisam estar em uma destas pastas:",
    folderOwn: "sua pasta",
    tokensEncrypted: "Este servidor guarda o token cifrado em disco.",
    tokensPlain:
      "Este servidor guarda o token em texto puro na pasta de configuração; quem administra o servidor pode lê-lo.",
    keyOnce: "Usada só neste download; o servidor não guarda a chave.",
    downloadFolder: "Nome da pasta",
    downloadTarget: "Vai para a sua pasta de datasets:",
    destHint:
      "Neste servidor, fica na sua pasta de datasets; se o original for compartilhado, é uma cópia.",
    folderShared: "compartilhada",
    foldersHint: "Cole o caminho completo no campo acima.",
    foldersLabel: "Pastas de dataset do servidor",
  },
  datasetsOverlay: {
    kicker: "// datasets",
    title: "Dados de treino",
    description:
      "Baixe um dataset uma vez e aponte para a pasta dele o campo de dataset de qualquer tarefa.",
    tabGet: "Baixar",
    tabExplore: "Explorar",
    tabMine: "Meus datasets",
    tabTasks: "Minhas tarefas",
    tabsLabel: "Ferramentas de dataset",
  },
  ownTaskFiles: {
    title: "Minhas tarefas neste servidor",
    intro:
      "Envie um arquivo de tarefa (.py) com a sua tarefa própria. O arquivo é importado só num processo isolado do servidor.",
    loading: "carregando…",
    loadFailed: "Não foi possível listar os seus arquivos de tarefa.",
    filesHeading: "Arquivos de tarefa",
    tasksOf: (file: string) => `Tarefas registradas por ${file}`,
    empty: "Você ainda não enviou nenhum arquivo de tarefa.",
    send: "Enviar .py",
    sendLabel: "Arquivo de tarefa (.py)",
    sending: "Inspecionando…",
    sendingNote: "O servidor importa o arquivo num processo isolado. Leva alguns segundos.",
    sent: (name: string) => `O arquivo ${name}.py foi aceito.`,
    invalidExtension: (file: string) => `${file}: o arquivo de tarefa precisa terminar em .py.`,
    invalidName: (name: string) =>
      `O nome "${name}" não serve. Use letras minúsculas, números e _, começando por letra, com até 40 caracteres.`,
    invalidEmpty: (file: string) => `${file} está vazio.`,
    invalidSize: (file: string, limit: string) => `${file} passa de ${limit}.`,
    rejected: "O servidor não aceitou o arquivo:",
    quotaFull: "Sem espaço na sua pasta:",
    busy: "O servidor está ocupado, tente de novo daqui a pouco:",
    failed: "Não foi possível enviar o arquivo:",
    delete: "Apagar",
    deleteLabel: (name: string) => `Apagar o arquivo de tarefa ${name}`,
    confirm: (name: string) => `Apagar ${name}.py e as tarefas dele? Não dá para desfazer.`,
    confirmYes: "Sim, apagar",
    confirmNo: "Cancelar",
    deleting: "apagando…",
    deleted: (name: string) => `O arquivo ${name}.py foi apagado.`,
    deleteFailed: "Não foi possível apagar o arquivo:",
    hiddenTag: "aba oculta",
    restore: "Restaurar aba",
    restoreLabel: (label: string) => `Restaurar a aba da tarefa ${label}`,
    restoring: "restaurando…",
    restored: (label: string) => `A aba de ${label} voltou.`,
    restoreFailed: "Não foi possível restaurar a aba:",
  },
  ownDatasets: {
    title: "Meus datasets neste servidor",
    intro:
      "Os datasets que você baixou ou criou neste servidor ficam na sua pasta e contam no seu espaço em disco. Apague os que não usa mais para liberar espaço.",
    loading: "carregando…",
    loadFailed: "Não foi possível listar os seus datasets.",
    empty: "Sua pasta de datasets está vazia.",
    delete: "Apagar",
    deleteLabel: (name: string) => `Apagar o dataset ${name}`,
    confirm: "Apagar de vez? Não dá para desfazer.",
    confirmYes: "Sim, apagar",
    confirmNo: "Cancelar",
    deleting: "apagando…",
    deleted: (name: string) => `O dataset ${name} foi apagado.`,
    failed: "Não foi possível apagar o dataset.",
    uploadIntro:
      "Envie um dataset do seu computador como .zip: ele vira uma pasta nos seus datasets. Se a conexão cair, retome: só o que falta é enviado de novo.",
    uploadName: "Nome da pasta nova",
    uploadNameHint: "Vazio: o nome do arquivo, sem o .zip.",
    upload: "Enviar .zip",
    uploadProgress: (percent: number, sent: string, total: string) =>
      `enviando… ${percent}% (${sent} de ${total})`,
    uploadFinishing: "conferindo e extraindo no servidor…",
    uploadResume: "Retomar envio",
    uploadCancel: "Cancelar envio",
    uploaded: (name: string) => `O dataset ${name} chegou e está na sua pasta.`,
    uploadFailed: "O envio parou. Retome para mandar só o que falta.",
    deleteAfterRun: "Apagar depois do próximo treino",
    deleteAfterRunHint:
      "Quando o próximo treino que usa este dataset terminar, concluído, com falha ou parado, o servidor o apaga para liberar o seu espaço. Um treino que ainda espera por ele o mantém até terminar também.",
    deleteAfterRunBadge: "apagado após o próximo treino",
  },
  datasetCleanup: {
    deleted: (name: string, size: string) =>
      `O dataset ${name} (${size}) foi apagado depois deste treino, como pedido no envio.`,
    failed: (name: string, reason: string) =>
      `Não foi possível apagar o dataset ${name} depois deste treino: ${reason}. Veja os seus datasets para apagá-lo.`,
  },
  datasetLab: {
    kicker: "// laboratório de datasets",
    dialogLabel: (name: string) => `Laboratório de datasets: ${name}`,
    back: "Voltar",
    backTitle: "Fecha o laboratório e volta à escolha do dataset (Esc)",
    sectionsLabel: "Ferramentas do laboratório",
    sections: {
      overview: "Visão geral",
      resplit: "Refazer divisão",
      incorporate: "Incorporar imagens",
      merge: "Juntar datasets",
      coco: "COCO",
    },
    typeClassification: "Classificação",
    typeDetection: "Detecção (YOLO)",
    noDataset: "Conversão de COCO",
    noDatasetHint: "Nenhum dataset aberto: aqui só dá para converter uma pasta COCO.",
    images: (n: number) => `${n} ${n === 1 ? "imagem" : "imagens"}`,
    classes: (n: number) => `${n} ${n === 1 ? "classe" : "classes"}`,
    boxes: (n: number) => `${n} ${n === 1 ? "caixa" : "caixas"}`,
    openLab: "Abrir laboratório",
    openLabHint: "Abre em tela cheia a visão geral e as ferramentas deste dataset.",
    cocoEntry: "Converter uma pasta COCO",
    cocoEntryHint: "Cria um dataset YOLO a partir de anotações COCO, sem abrir um dataset antes.",
    summaryLabel: "Dataset escolhido",
    noteMissing: (split: string) => `Pasta de ${split} não encontrada.`,
    noteUnlabeled: (n: number) =>
      n === 1 ? "1 imagem sem caixas." : `${n} imagens sem caixas.`,
    // `where` is the count per split, e.g. "Treino: 2, Validação: 1".
    noteSubfolders: (n: number, where: string) =>
      `O treino com Ultralytics lerá ${n} ${n === 1 ? "imagem" : "imagens"} a mais do que as contadas aqui (${where}), em subpastas de images/<divisão>, que o explorador, a união e a exportação COCO não leem. Para que ${n === 1 ? "entre, mova-a, com o rótulo," : "entrem, mova-as, com os rótulos,"} para a pasta da divisão.`,
    cardTotal: "Imagens",
    cardClasses: "Classes",
    cardBoxes: "Caixas",
    cardMissing: "pasta não encontrada",
    cardUnlabeled: (n: number) => `${n} sem caixas`,
    perClassTitle: "Imagens por classe",
    boxesPerClassTitle: "Caixas por classe",
    perClassHelp: "Cada barra soma as divisões; o número no fim é o total da classe.",
    tableToggle: "Ver a tabela por classe e divisão",
    balanceTitle: "As divisões têm a mesma mistura de classes?",
    balanceVerdict: {
      stratified: (gap: number, limit: number) =>
        `Sim: cada classe tem quase a mesma proporção em todas as divisões (diferença máxima de ${gap.toFixed(1)} pontos; até ${limit} conta como estratificada).`,
      close: (gap: number, _limit: number, close: number) =>
        `Quase: a proporção de uma classe muda até ${gap.toFixed(1)} pontos entre as divisões (até ${close} conta como próxima).`,
      uneven: (gap: number) =>
        `Não: a proporção de uma classe muda até ${gap.toFixed(1)} pontos entre as divisões. A validação mede uma mistura diferente da do treino; Refazer divisão redistribui estratificando por classe.`,
      missing_class: () =>
        "Não: há classe ausente em alguma divisão, e o desempenho nela nunca é medido ali. Refazer divisão redistribui estratificando por classe.",
      one_split: () => "",
    },
    balanceMissing: (name: string, splits: string) => `${name} não aparece em: ${splits}.`,
    balanceCramer: (v: number) =>
      `V de Cramér entre divisão e classe: ${v.toFixed(3)} (0 = mesma mistura em todas, 1 = a divisão determina a classe).`,
    balanceImbalance: (split: string, ratio: number | null) =>
      ratio === null ? `${split}: uma classe só` : `${split}: maior classe / menor = ${ratio.toFixed(1)}×`,
    balanceTable: "Ver a proporção de cada classe por divisão",
    balanceGap: "Diferença (pontos)",
    balanceTop: (list: string) => `Maiores diferenças, em pontos: ${list}.`,
    balanceHelp:
      "Conta só os rótulos que o resumo já tem, sem abrir imagens. Na detecção, uma imagem conta uma vez para cada classe que contém.",
    segmentTitle: (split: string, n: number) => `${split}: ${n}`,
    learnMore: "Saiba mais",
    leadResplit:
      "Junta treino e validação e redistribui pela proporção que você escolher; o teste fica como está, por padrão. Grava um dataset novo e o original não muda.",
    leadIncorporate:
      "Acrescenta uma pasta de imagens novas ao dataset e grava o resultado como um dataset novo; o original não muda.",
    leadMerge:
      "Junta o dataset aberto (A) com outro do mesmo tipo (B) num dataset novo; nenhum dos dois muda.",
    leadCocoExport:
      "Grava o dataset aberto no formato COCO, numa pasta nova ao lado dele; o original não muda.",
    leadCocoImport:
      "Converte uma pasta COCO num dataset YOLO de detecção, numa pasta nova ao lado dela. Só as caixas são importadas.",
    cocoMode: "O que fazer",
    cocoExportOnlyDetection: "Exportar para COCO vale só para datasets de detecção.",
    groupLead:
      "Imagens da mesma origem (mesmo paciente, mesma lâmina, mesmo vídeo) devem cair na mesma divisão: informe um CSV com as colunas path,group.",
    groupMore: "Como montar o CSV",
    mappingMore: "Como funciona o mapeamento",
    resultTitle: "Resultado",
  },
  datasetExplorer: {
    intro:
      "Somente leitura: veja o dataset antes de treinar. Nada na pasta é alterado.",
    task: "Tipo de dataset",
    taskClassification: "Classificação (pastas por classe)",
    taskDetection: "Detecção (YOLO)",
    baseDir: "Pasta do dataset",
    baseDirPlaceholder: "ex.: C:/datasets/cafe  ou  /home/user/data",
    browse: "Procurar",
    browseTitle: "Abre o seletor de pastas do sistema",
    pickCancelled: "Seleção cancelada.",
    pickFailed: "Não foi possível abrir o seletor de pastas.",
    open: "Abrir",
    refresh: "Atualizar",
    loading: "Lendo a pasta…",
    loadFailed: (reason: string) => `Não foi possível ler o dataset: ${reason}`,
    empty: "Esta pasta não tem imagens no formato esperado.",
    totalImages: (n: number) => `Imagens: ${n}`,
    splitNames: { train: "Treino", val: "Validação", test: "Teste" },
    splitMissing: "pasta não encontrada",
    unlabeled: (n: number) => `sem caixas: ${n}`,
    distributionTitle: "Distribuição",
    imagesPerClass: "Imagens por classe",
    boxesPerClass: "Caixas por classe",
    classColumn: "Classe",
    totalColumn: "Total",
    galleryTitle: "Galeria",
    filterSplit: "Split",
    filterClass: "Classe",
    all: "Todos",
    range: (from: number, to: number, total: number) =>
      `${from}-${to} de ${total}`,
    previous: "Anterior",
    next: "Próxima",
    noMatch: "Nenhuma imagem corresponde a esses filtros.",
    thumbBroken: "não abre",
    boxesOnImage: (n: number) => `caixas: ${n}`,
    scanTitle: "Varredura de integridade",
    scanHelp:
      "Abre cada imagem uma vez: acha arquivos que não abrem, cópias exatas (mesmo SHA-256) e a mesma imagem em splits diferentes, e mede os tamanhos.",
    scanLimit: "Limite de imagens",
    scanLimitHint: "Acima disso, a varredura lê uma amostra espaçada.",
    scanStart: "Varrer",
    scanCancel: "Cancelar varredura",
    scanCancelling: "Cancelando…",
    scanProgress: (done: number, total: number) =>
      `Varrendo: ${done} de ${total}`,
    scanFailed: (reason: string) => `A varredura falhou: ${reason}`,
    scanBusy: "Já existe outra varredura em andamento.",
    scanComplete: (n: number) => `Todas as imagens varridas: ${n}`,
    scanSampled: (scanned: number, total: number) =>
      `Amostra de ${scanned} entre ${total} imagens. Uma cópia ou vazamento encontrado é real; não encontrar nada não prova nada. Aumente o limite para varrer tudo.`,
    scanCancelled: (scanned: number) =>
      `Cancelada após ${scanned} imagens. Os resultados abaixo são parciais.`,
    noProblems: "Nenhum arquivo corrompido, cópia ou vazamento encontrado.",
    problemsTitle: "Problemas",
    corruptedTitle: "Imagens que não abrem",
    duplicatesTitle: "Cópias exatas (mesmo conteúdo)",
    leakageTitle: "Vazamento entre splits",
    leakageHelp:
      "A mesma imagem em mais de um split faz a métrica de validação parecer melhor do que é.",
    groupFiles: (n: number) => `arquivos: ${n}`,
    labelConflict: "mesma imagem, classes diferentes",
    moreNotShown: (n: number) => `mais ${n} não mostrados`,
    scanNear: "Procurar quase-duplicatas entre splits",
    scanNearHint:
      "Uma segunda passada abre cada imagem e compara um hash visual de 64 bits: acha a mesma foto reencodada, redimensionada ou com o brilho mudado em splits diferentes. A varredura leva mais ou menos o dobro do tempo.",
    nearTitle: "Quase-duplicatas entre splits",
    nearHelp: (bits: number) =>
      `Imagens parecidas (até ${bits} de 64 bits diferentes no hash visual) em splits diferentes. Confira cada grupo: quadros de um vídeo ou fotos de uma câmera fixa também se parecem.`,
    nearNotChecked: "Quase-duplicatas não foram procuradas.",
    savedAt: (when: string) => `Última varredura guardada: ${when}.`,
    savedStale:
      "O dataset mudou desde então (imagens adicionadas, removidas, renomeadas, editadas ou com outra classe): varra de novo para um resultado atual.",
    sizesTitle: "Tamanhos das imagens",
    longestSide: "Maior lado (px)",
    aspectRatio: "Proporção (largura / altura)",
    boxesTitle: "Caixas",
    boxTotals: (boxes: number, images: number, mean: number, max: number) =>
      `${boxes} caixas em ${images} imagens: ${mean.toFixed(2)} por imagem, no máximo ${max} numa só.`,
    boxEmpty: (n: number, noFile: number, emptyFile: number) =>
      `${n} imagens sem caixa (${noFile} sem arquivo de rótulo, ${emptyFile} com o rótulo vazio ou só com linhas inválidas). Para o treino, uma imagem sem caixa diz que ali não há objeto: confira se é intencional.`,
    boxInvalid: (n: number, list: string) =>
      `${n} linhas de rótulo que o treino não lê como caixa: ${list}. A lista com arquivo e linha está abaixo.`,
    boxProblems: {
      malformed: "não são cinco números",
      class_out_of_range: "classe fora do data.yaml",
      zero_area: "largura ou altura zero",
      outside_image: "passa da borda da imagem",
    },
    boxSizesTitle: "Tamanho das caixas (área em pixels)",
    boxSmall: (side: number) => `pequena (< ${side}²)`,
    boxMedium: (lo: number, hi: number) => `média (${lo}²–${hi}²)`,
    boxLarge: (side: number) => `grande (≥ ${side}²)`,
    boxSizesHelp:
      "Critério do COCO, o mesmo do mAP pequeno, médio e grande: com poucas caixas num grupo, a métrica dele oscila muito.",
    boxUnsized: (n: number) => `${n} caixas de imagens que não abriram ficaram fora dos tamanhos.`,
    boxPerImage: "Caixas por imagem",
    boxAspect: "Proporção das caixas (largura / altura, em pixels)",
    boxHeatmapTitle: "Onde ficam os centros das caixas",
    boxHeatmapHelp:
      "A imagem dividida em 10 × 10; quanto mais forte a célula, mais centros de caixa caem nela. Objetos sempre no centro ensinam o modelo a procurar só ali.",
    boxPairsTitle: "Classes que aparecem juntas",
    boxPair: (a: string, b: string, n: number) => `${a} + ${b}: ${n} ${n === 1 ? "imagem" : "imagens"}`,
    boxClassTable: "Ver os tamanhos por classe",
    boxInvalidList: "Ver as linhas inválidas",
    boxLine: (n: number) => `linha ${n} do rótulo`,
    widthStats: (min: number, median: number, max: number) =>
      `largura mín ${min} · mediana ${median} · máx ${max}`,
    heightStats: (min: number, median: number, max: number) =>
      `altura mín ${min} · mediana ${median} · máx ${max}`,
    distinctSizes: (n: number) => `Tamanhos distintos: ${n}`,
    topSizes: "Tamanhos mais comuns",
    sizeCount: (w: number, h: number, n: number) => `${w}×${h}: ${n}`,
  },
  datasetIncorporate: {
    open: "Incorporar imagens",
    close: "Fechar",
    intro:
      "Cria um dataset novo ao lado do original, que não muda. As imagens que já existem ficam onde estão; as novas são distribuídas entre as divisões.",
    sourceTitle: "1. Pasta das imagens novas",
    sourceClassification:
      "Uma subpasta por classe, com as imagens dentro.",
    sourceDetection:
      "Cada imagem com o seu .txt (YOLO). Se a pasta tiver classes.txt ou data.yaml, as classes são casadas pelo nome.",
    sourceDir: "Pasta",
    sourcePlaceholder: "ex.: C:/novas-imagens",
    browse: "Procurar",
    pickCancelled: "Seleção cancelada.",
    pickFailed: "Não foi possível abrir o seletor de pastas.",
    analyze: "Analisar",
    analyzing: (done: number, total: number) =>
      `Lendo e comparando: ${done} de ${total}`,
    cancel: "Cancelar",
    cancelling: "Cancelando…",
    cancelled: "Cancelado. Nenhuma pasta foi criada.",
    failed: (reason: string) => `Não deu certo: ${reason}`,
    previewTitle: "2. Prévia",
    found: (n: number) => `Imagens na pasta: ${n}`,
    willAdd: (n: number) => `Entram: ${n}`,
    willSkip: (n: number) => `Ficam de fora: ${n}`,
    nothingToAdd: "Nenhuma imagem nova passou nas checagens.",
    addedPerClass: "Entram, por classe e divisão",
    newClassesTitle: "Classes novas",
    newClassesHelp:
      "O dataset não tem estas classes. Elas só entram se você marcar. Ficam no fim da lista, sem renumerar as que já existem.",
    newClassItem: (name: string, n: number) => `${name} (${n} imagens)`,
    ratioTitle: "Proporção das imagens novas",
    ratioSame: (label: string) => `A do dataset (${label})`,
    ratioCustom: "Escolher",
    ratioPercent: (split: string) => `${split} (%)`,
    ratioInvalid: "Use números maiores ou iguais a zero, com algum maior que zero.",
    noSplit: (split: string) => `O dataset não tem ${split}; essa divisão não será criada.`,
    seed: "Seed",
    seedHint: "Mesma seed, mesma divisão. Fica registrada no dataset novo.",
    seedInvalid: "Use um inteiro maior ou igual a zero.",
    excludedTitle: (n: number) => `Ficam de fora (${n})`,
    reasons: {
      unreadable: "não abre",
      duplicate_existing: "cópia exata de uma imagem do dataset",
      duplicate_new: "cópia exata de outra imagem nova",
      no_label: "sem arquivo .txt",
      bad_label: "arquivo .txt inválido",
      no_class_folder: "fora de uma pasta de classe",
      unknown_class: "classe nova não marcada",
    } as Record<string, string>,
    reasonCount: (reason: string, n: number) => `${reason}: ${n}`,
    moreNotShown: (n: number) => `mais ${n} não mostrados`,
    destTitle: "3. Pasta de destino",
    destName: "Nome da pasta nova",
    destHint: "Fica ao lado do dataset original.",
    destInvalid: "Nome de pasta inválido.",
    apply: "Criar dataset novo",
    applying: (done: number, total: number) => `Escrevendo: ${done} de ${total}`,
    doneTitle: "Dataset criado",
    done: (n: number, path: string) => `${n} imagens novas em ${path}`,
    linkedCopied: (linked: number, copied: number) =>
      `${linked} arquivos por hardlink, ${copied} copiados`,
    openResult: "Abrir no laboratório",
  },
  datasetMerge: {
    open: "Juntar com outro dataset",
    close: "Fechar",
    intro:
      "Cria um dataset novo ao lado do aberto (A), juntando-o com outro (B). Nenhum dos dois muda. Cada imagem continua na divisão em que estava.",
    sourceTitle: "1. O outro dataset (B)",
    sourceHelp: "Mesmo tipo e mesma organização de pastas do dataset aberto.",
    sourceDir: "Pasta",
    sourcePlaceholder: "ex.: C:/datasets/outro",
    browse: "Procurar",
    pickCancelled: "Seleção cancelada.",
    pickFailed: "Não foi possível abrir o seletor de pastas.",
    analyze: "Analisar",
    analyzing: (done: number, total: number) =>
      `Lendo e comparando: ${done} de ${total}`,
    cancel: "Cancelar",
    cancelling: "Cancelando…",
    cancelled: "Cancelado. Nenhuma pasta foi criada.",
    failed: (reason: string) => `Não deu certo: ${reason}`,
    found: (a: number, b: number) => `Imagens: A ${a} · B ${b}`,
    repeatedWithin: (a: number, b: number) =>
      `Cópias exatas dentro de um mesmo dataset (ficam como estão): A ${a} · B ${b}`,
    mappingTitle: "2. Classes",
    mappingHelp:
      "Cada classe mantém o próprio nome, então classes com o mesmo nome se juntam. Mude o destino para renomear; dois destinos iguais se juntam; marque descartar para tirar a classe.",
    sideA: "A (aberto)",
    sideB: "B (outro)",
    colOrigin: "Origem",
    colClass: "Classe",
    colImages: "Imagens",
    colTarget: "Vira",
    colDiscard: "Descartar",
    targetLabel: (name: string) => `Destino da classe ${name}`,
    discardLabel: (name: string) => `Descartar a classe ${name}`,
    merged: "junta",
    problems: {
      empty: "Dê um nome ou descarte a classe.",
      invalid: "Nome inválido para uma classe.",
      case: "Só difere de outro destino por maiúsculas; use o mesmo nome para juntar.",
    } as Record<string, string>,
    similarHint: (names: string) =>
      `Nomes parecidos, que não foram juntados: ${names}. Se são a mesma classe, dê o mesmo destino às duas.`,
    resultTitle: "3. Resultado",
    classesTitle: "Classes do resultado, na ordem",
    boxesColumn: "Caixas",
    splitsTitle: "Divisões",
    splitCounts: (a: number, b: number) => `A ${a} · B ${b}`,
    splitOnlyIn: (split: string, side: string) =>
      `${split} existe só em ${side}: todas as suas imagens vêm de lá.`,
    totalImages: (n: number) => `Imagens no resultado: ${n}`,
    background: (n: number) => `Imagens sem caixas, mantidas: ${n}`,
    nothingLeft: "Com este mapeamento não sobra nenhuma imagem.",
    droppedTitle: (n: number) => `Ficam de fora (${n})`,
    reasons: {
      discarded_class: "classe descartada",
      all_boxes_discarded: "perdeu todas as caixas",
      bad_label: "rótulo ilegível ou com linha que não é caixa nem polígono",
      in_subfolder: "em subpasta da divisão, que a união não lê",
    } as Record<string, string>,
    reasonCount: (reason: string, n: number) => `${reason}: ${n}`,
    droppedItem: (side: string, path: string, reason: string) =>
      `${side}: ${path} — ${reason}`,
    moreNotShown: (n: number) => `mais ${n} não mostrados`,
    duplicatesTitle: (n: number) => `Cópias exatas de A encontradas em B, tiradas de B (${n})`,
    duplicatesHelp: "Fica a cópia de A. Se A não a guarda, a de B é mantida.",
    leakTitle: (n: number) =>
      n === 1
        ? "Uma delas estava em divisões diferentes nos dois datasets: vazamento evitado."
        : `${n} delas estavam em divisões diferentes nos dois datasets: vazamento evitado.`,
    duplicateItem: (b: string, a: string) => `${b} = ${a}`,
    destTitle: "4. Pasta de destino",
    destName: "Nome da pasta nova",
    destHint: "Fica ao lado do dataset aberto (A).",
    destInvalid: "Nome de pasta inválido.",
    apply: "Criar dataset novo",
    applying: (done: number, total: number) => `Escrevendo: ${done} de ${total}`,
    doneTitle: "Dataset criado",
    done: (n: number, path: string) => `${n} imagens em ${path}`,
    linkedCopied: (linked: number, copied: number) =>
      `${linked} arquivos por hardlink, ${copied} copiados`,
    openResult: "Abrir no laboratório",
  },
  datasetResplit: {
    open: "Refazer divisão",
    close: "Fechar",
    intro:
      "Cria um dataset novo ao lado do original, que não muda. As imagens de treino e validação são juntadas e redistribuídas pela proporção escolhida; o teste fica como está, para os resultados continuarem comparáveis com os de antes.",
    groupTitle: "1. Grupos (opcional)",
    groupHelp:
      "Um CSV com as colunas path,group, com o path relativo à pasta do dataset. Imagens do mesmo grupo vão sempre para a mesma divisão. Imagens que o arquivo não cita formam um grupo cada uma.",
    groupFile: "Arquivo de grupos",
    groupPlaceholder: "ex.: C:/dados/grupos.csv (vazio: sem grupos)",
    analyze: "Analisar",
    analyzing: (done: number, total: number) =>
      `Lendo e calculando: ${done} de ${total}`,
    cancel: "Cancelar",
    cancelling: "Cancelando…",
    cancelled: "Cancelado. Nenhuma pasta foi criada.",
    failed: (reason: string) => `Não deu certo: ${reason}`,
    previewTitle: "2. Opções e prévia",
    found: (n: number) => `Imagens: ${n}`,
    groupsInfo: (groups: number, ungrouped: number) =>
      `${groups} ${groups === 1 ? "grupo" : "grupos"}; ${ungrouped} ${ungrouped === 1 ? "imagem fora do arquivo" : "imagens fora do arquivo"}`,
    unknownEntries: (n: number) =>
      n === 1
        ? "1 linha do arquivo não é uma imagem do dataset (ignorada)"
        : `${n} linhas do arquivo não são imagens do dataset (ignoradas)`,
    lockTest: "Manter o teste como está",
    lockNoTest: "O dataset não tem teste",
    lockOnHelp: "O teste não muda; só treino e validação são redistribuídos.",
    lockOffHelp:
      "Todas as divisões são juntadas e redistribuídas. Os resultados não serão comparáveis com os de runs que usaram o teste atual.",
    byGroup: "Dividir por grupo",
    ratioCustom: "Escolher a proporção",
    ratioSame: "Mantém a proporção atual das divisões que são redistribuídas.",
    ratioPercent: (split: string) => `${split} (%)`,
    ratioHelp:
      "Zero tira a divisão do resultado. Uma divisão que o dataset não tem só é criada se você der a ela um valor maior que zero.",
    ratioInvalid: "Use números maiores ou iguais a zero, com algum maior que zero.",
    seed: "Seed",
    seedHint: "Mesma seed, mesma divisão. Fica registrada no dataset novo.",
    seedInvalid: "Use um inteiro maior ou igual a zero.",
    keptLine: (n: number) => `No resultado: ${n} ${n === 1 ? "imagem" : "imagens"}`,
    movedLine: (n: number) => `Mudam de divisão: ${n}`,
    droppedLine: (n: number) => `Ficam de fora: ${n}`,
    tableTitle: "Imagens por classe e divisão (antes → depois)",
    lockedMark: "(travado)",
    ratiosTitle: "Proporção pedida e obtida",
    ratioLine: (split: string, requested: string, achieved: string) =>
      `${split}: pedido ${requested}%, obtido ${achieved}%`,
    duplicatesLine: (sets: number, extras: number) =>
      `Cópias exatas mantidas juntas: ${sets} ${sets === 1 ? "conjunto" : "conjuntos"} (${extras} ${extras === 1 ? "cópia a mais" : "cópias a mais"}).`,
    duplicatesLeak: (n: number) =>
      n === 1
        ? "Um deles estava em divisões diferentes: vazamento evitado."
        : `${n} deles estavam em divisões diferentes: vazamento evitado.`,
    warnNewSplit: (split: string) => `${split} não existia e será criado.`,
    warnEmptySplit: (split: string) => `${split} ficaria sem nenhuma imagem.`,
    warnSplitRemoved: (split: string) => `${split} deixa de existir no resultado.`,
    warnSplitEmptyResult: (split: string) => `Atenção: ${split} fica sem imagens.`,
    warnClassMissing: (cls: string, split: string) =>
      `A classe ${cls} não tem nenhuma imagem em ${split}.`,
    droppedTitle: (n: number) => `Ficam de fora (${n})`,
    droppedHelp:
      "Vazariam para o treino: são cópias de imagens do teste travado ou estão num grupo que tem imagem no teste.",
    reasons: {
      duplicate_of_test: "cópia exata de uma imagem do teste",
      group_in_test: "grupo com imagem no teste",
    } as Record<string, string>,
    reasonCount: (reason: string, n: number) => `${reason}: ${n}`,
    moreNotShown: (n: number) => `mais ${n} não mostrados`,
    destTitle: "3. Pasta de destino",
    destName: "Nome da pasta nova",
    destHint: "Fica ao lado do dataset original.",
    destInvalid: "Nome de pasta inválido.",
    apply: "Criar dataset novo",
    applying: (done: number, total: number) => `Escrevendo: ${done} de ${total}`,
    doneTitle: "Dataset criado",
    done: (n: number, moved: number, path: string) =>
      `${n} ${n === 1 ? "imagem" : "imagens"} em ${path}; ${moved} ${moved === 1 ? "mudou" : "mudaram"} de divisão`,
    linkedCopied: (linked: number, copied: number) =>
      `${linked} ${linked === 1 ? "arquivo" : "arquivos"} por hardlink, ${copied} ${copied === 1 ? "copiado" : "copiados"}`,
    openResult: "Abrir no laboratório",
  },
  datasetCoco: {
    exportOpen: "Exportar para COCO",
    importOpen: "Importar COCO",
    close: "Fechar",
    exportIntro:
      "Cria um dataset COCO novo ao lado do original, que não muda: imagens em images/<divisão> e um annotations/instances_<divisão>.json por divisão. O explorador não lê COCO, então o resultado não é aberto aqui.",
    importIntro:
      "Lê uma pasta COCO (os .json de anotações e as imagens deles) e cria um dataset YOLO novo ao lado dela. A pasta só é lida. Só as caixas são importadas; polígonos de segmentação são ignorados.",
    analyze: "Analisar",
    analyzingExport: (done: number, total: number) =>
      `Lendo rótulos e tamanhos das imagens: ${done} de ${total}`,
    analyzingImport: (done: number, total: number) =>
      `Lendo imagens e convertendo caixas: ${done} de ${total}`,
    applying: (done: number, total: number) => `Gravando: ${done} de ${total}`,
    cancel: "Cancelar",
    cancelling: "Cancelando…",
    cancelled: "Cancelado. Nenhuma pasta foi criada.",
    failed: (reason: string) => `Não deu certo: ${reason}`,
    folder: "Pasta COCO",
    folderPlaceholder: "ex.: C:/datasets/coco-mini",
    browse: "Procurar",
    browseTitle: "Abre o seletor de pastas nativo do sistema",
    pickCancelled: "Seleção cancelada.",
    pickFailed: "Não foi possível abrir o seletor de pastas.",
    previewTitle: "2. Prévia",
    exportTitle: "1. Analisar o dataset aberto",
    importTitle: "1. Pasta COCO",
    imagesLine: (n: number) => `Imagens: ${n}`,
    boxesLine: (n: number) => `Caixas: ${n}`,
    categoriesLine: (n: number) => `${n} ${n === 1 ? "categoria" : "categorias"}`,
    splitColumn: "Divisão",
    imagesColumn: "Imagens",
    boxesColumn: "Caixas",
    excludedTitle: (n: number) => `Ficam de fora (${n})`,
    excludedHelp:
      "Essas imagens não entram no resultado. Uma imagem nunca é convertida pela metade: ou vai completa ou fica de fora.",
    exportReasons: {
      unreadable_image: "a imagem não abre",
      malformed_label: "linha malformada no arquivo de rótulos",
      in_subfolder: "em subpasta da divisão, que a exportação não lê",
    } as Record<string, string>,
    reasonCount: (reason: string, n: number) => `${reason}: ${n}`,
    moreNotShown: (n: number) => `mais ${n} não mostrados`,
    jsonFile: (name: string) => `Arquivo ${name}`,
    splitFor: (name: string) => `Divisão de ${name}`,
    splitUnset: "Escolha…",
    splitSkip: "Ignorar este arquivo",
    splitNames: { train: "Treino", val: "Validação", test: "Teste" } as Record<string, string>,
    detectedHint: (split: string) => `Detectada pelo nome do arquivo: ${split}`,
    undetectedHint: "O nome do arquivo não diz a divisão: escolha uma ou ignore o arquivo.",
    imagesFolder: (dir: string) => `Imagens em: ${dir === "." ? "a própria pasta" : dir}`,
    imagesFolderMissing: "Nenhuma pasta com as imagens foi encontrada.",
    sourceCounts: (listed: number, kept: number, annotations: number, boxes: number) =>
      `${listed} ${listed === 1 ? "imagem listada" : "imagens listadas"}, ${kept} ${kept === 1 ? "mantida" : "mantidas"}; ${annotations} ${annotations === 1 ? "anotação" : "anotações"}, ${boxes} ${boxes === 1 ? "caixa" : "caixas"}`,
    skippedTitle: "Ficam de fora",
    adjustedTitle: "Mantidas, mas alteradas",
    // Photos shown on their side by EXIF; the counts are in `importReasons`.
    orientationTitle: "Fotos para conferir",
    orientationHelp:
      "Estas fotos estão guardadas deitadas, com uma marca EXIF que manda girá-las. As caixas delas podem estar no quadro errado: antes de treinar, abra algumas com as caixas desenhadas e confira se caem sobre os objetos.",
    importReasons: {
      missing_image: "imagem não encontrada no disco",
      unreadable_image: "a imagem não abre",
      unsafe_path: "file_name aponta para fora da pasta",
      bad_image_entry: "entrada de imagem malformada",
      duplicate_image_id: "id de imagem repetido",
      crowd: "caixa iscrowd (ignorada)",
      bad_bbox: "bbox malformada",
      degenerate_box: "sem área depois de recortar na imagem",
      unknown_image_id: "anotação de imagem que não está listada",
      unknown_category: "anotação de categoria que não está listada",
      bad_category: "entrada de categoria malformada",
      size_mismatch: "o tamanho real da imagem difere do JSON (vale o real)",
      clipped_box: "caixa recortada nos limites da imagem",
      ambiguous_orientation: "o JSON não permite saber em qual orientação da foto as caixas foram desenhadas",
      orientation_mismatch: "as caixas seguem uma orientação e o treino do YOLO abre a foto na outra",
    } as Record<string, string>,
    ignoredTitle: "Arquivos JSON que não são anotações COCO (ignorados)",
    ignoredReasons: {
      unreadable: "não foi possível ler",
      not_json: "JSON inválido",
      not_coco: "sem as listas images, annotations e categories",
    } as Record<string, string>,
    splitConflict: (split: string) =>
      `Mais de um arquivo foi atribuído a ${split}. Mude um deles ou ignore-o.`,
    unassigned: (n: number) =>
      n === 1
        ? "1 arquivo ainda precisa de uma divisão (ou de ser ignorado)."
        : `${n} arquivos ainda precisam de uma divisão (ou de serem ignorados).`,
    planTitle: "3. Resultado",
    planLine: (images: number, boxes: number) =>
      `No resultado: ${images} ${images === 1 ? "imagem" : "imagens"}, ${boxes} ${boxes === 1 ? "caixa" : "caixas"}`,
    mappingTitle: "Classes (id COCO → id YOLO)",
    mappingLine: (cocoId: number, yoloId: number, name: string) =>
      `${cocoId} → ${yoloId}  ${name}`,
    renamedMark: (original: string) => `(era "${original}"; o nome já estava em uso)`,
    destTitle: "Pasta de destino",
    destName: "Nome da pasta nova",
    destHint: "Ela é criada ao lado da pasta original.",
    destInvalid: "Nome de pasta inválido.",
    applyExport: "Criar dataset COCO",
    applyImport: "Criar dataset YOLO",
    doneTitle: "Dataset criado",
    doneExport: (images: number, boxes: number, excluded: number, path: string) =>
      `${images} ${images === 1 ? "imagem" : "imagens"} e ${boxes} ${boxes === 1 ? "caixa" : "caixas"} em ${path}; ${excluded} ${excluded === 1 ? "ficou de fora" : "ficaram de fora"}`,
    doneImport: (images: number, boxes: number, classes: number, path: string) =>
      `${images} ${images === 1 ? "imagem" : "imagens"}, ${boxes} ${boxes === 1 ? "caixa" : "caixas"} e ${classes} ${classes === 1 ? "classe" : "classes"} em ${path}`,
    linkedCopied: (linked: number, copied: number) =>
      `${linked} ${linked === 1 ? "arquivo" : "arquivos"} com hardlink, ${copied} copiados`,
    openResult: "Abrir no laboratório",
  },
  lightbox: {
    closeTitle: "Fechar (Esc)",
  },
  taskHero: {
    kicker: (short: string) => `// task / ${short}`,
    dataset: "Dataset",
    task: "Task",
  },
  experimentRunner: {
    inProgress: "Treino em andamento…",
    runId: "ID da execução:",
  },
  advancedFields: {
    advanced: "avançado",
    changed: "valores alterados",
  },
  modelAdvice: {
    // Not "measured": only a few models were run, and this is shown for any other.
    suggested: (architecture: string, optimizer: string, learningRate: number) =>
      `Para ${architecture}, sugerimos ${optimizer} a ${learningRate}.`,
    apply: (optimizer: string, learningRate: number) =>
      `usar ${optimizer} · ${learningRate}`,
    // What /api/model/defaults finds, worded here from the numbers it returns so
    // the note is in the language of the interface (its own `note` is not shown).
    // `optimizer` and `learningRate` are the suggestion, not the form's values.
    // Only what was measured is said (ADR-099/100): one model per family, on 4
    // classes. `measuredOn` is that model; when it is not `architecture`, the
    // note says so rather than letting a sibling borrow its number. The recovery
    // (`recoveredAccuracy`) is the measured model's alone: a sibling only gets the suggestion.
    collapseMeasured: (facts: CollapseFacts) => measuredNote(facts, "previu uma classe só"),
    // ViT did not collapse: 0.41 on 4 classes is above the 0.25 of a one-class prediction, so it
    // "learned little", not "learned nothing".
    failsToLearnMeasured: (facts: CollapseFacts) => measuredNote(facts, "aprendeu pouco"),
    // The family shares the remedy but was never run: no number at all.
    unmeasured: (architecture: string, optimizer: string, learningRate: number) =>
      `${architecture}: Adam a 1e-3 não foi medido para esta família; sugerimos ${optimizer} a ${learningRate}, o mesmo das famílias de atenção medidas.`,
    upscaling: (medianSide: number) =>
      `As imagens têm cerca de ${medianSide}px de lado; treinar acima disso amplia a imagem sem acrescentar detalhe.`,
  },
  infoDot: {
    label: "Explicação",
  },
  // The reveal toggle inside a credential field (components/controls/TextField.tsx).
  textField: {
    showSecret: "Mostrar o valor digitado",
    hideSecret: "Ocultar o valor digitado",
  },
  workersField: {
    label: "Workers",
    setManually: "Definir o número manualmente",
    backToAuto: "Voltar a decidir pela memória livre da máquina",
    automatic: "automático",
    suggestedNow: (n: number) => `≈ ${n} agora`,
  },
  // What each hyperparameter does, in terms of what changes if you move it. Keys
  // are the backend's field names (plus the dot-path of a field whose meaning
  // depends on where it sits). `satisfies` keeps the literal keys, so en.ts must
  // list exactly the same ones; the lookup widens them back to open strings.
  paramHelp: {
    // ── básico ────────────────────────────────────────────────────────────────
    epochs:
      "Quantas vezes o modelo vê o dataset inteiro. Mais épocas aprendem mais, até começarem a decorar.",
    batch_size:
      "Quantas imagens por passo. Maior estabiliza o gradiente e ocupa mais VRAM; se estourar memória, reduza este primeiro.",
    learning_rate:
      "O tamanho do passo a cada ajuste. Alto demais diverge, baixo demais nunca chega.",
    seed:
      "Fixa o sorteio (pesos iniciais, ordem dos dados). Mesmo seed e mesmos dados devolvem o mesmo resultado.",

    // ── avançado: otimização ──────────────────────────────────────────────────
    optimizer:
      "O algoritmo que aplica o gradiente. adam converge rápido sem ajuste fino; sgd costuma generalizar melhor com tempo.",
    momentum:
      "Quanto o passo anterior influencia o atual. Suaviza a trajetória e ajuda a atravessar platôs.",
    weight_decay:
      "Puxa os pesos para perto de zero. Combate overfitting; alto demais impede o modelo de aprender.",
    learning_rate_final: lrFinalHelp,
    lrf: lrFinalHelp,

    // ── avançado: agendamento ─────────────────────────────────────────────────
    scheduler: "Como o learning rate cai ao longo do treino. Quase sempre ajuda deixar cair.",
    step_size: "De quantas em quantas épocas o learning rate é reduzido.",
    gamma: "Por quanto o learning rate é multiplicado a cada redução.",
    cos_lr: "Faz o learning rate cair numa curva de cosseno em vez de linearmente.",
    warmup_epochs:
      "Épocas iniciais com learning rate crescendo devagar, para o modelo não desestabilizar no começo.",

    // ── avançado: parada e regularização ──────────────────────────────────────
    early_stopping_patience:
      "Épocas seguidas sem melhora antes de encerrar o treino. Deixe 0 (ou vazio) para rodar todas as épocas configuradas.",
    patience: "Épocas sem melhora antes de parar sozinho.",
    // O `patience` do scheduler (reduzir no platô) não é o do early stopping; o
    // ParamPanel procura o dot-path antes do nome da folha.
    "training.scheduler.patience": "Épocas sem melhora antes de reduzir o learning rate.",
    label_smoothing: "Suaviza os rótulos para o modelo não ficar excessivamente confiante.",
    dropout:
      "Desliga neurônios ao acaso durante o treino, forçando o modelo a não depender de poucos.",
    freeze: "Congela as primeiras N camadas. Útil em transfer learning com pouco dado.",

    // ── avançado: mecânica ────────────────────────────────────────────────────
    amp:
      "Precisão mista: usa 16 bits onde dá. Treina mais rápido e ocupa menos VRAM, com risco baixo de instabilidade.",
    mixed_precision:
      "Faz parte das contas em 16 bits. Acelera o treino e ocupa menos VRAM em GPUs recentes; em modelos sensíveis pode custar precisão numérica.",
    live_gradcam_per_class:
      "Quantas imagens de cada classe entram no Grad-CAM ao vivo, até 48 no total (com muitas classes, cada uma aparece ao menos uma vez antes de alguma repetir). 0 mostra 6 imagens, revezando as classes. Cada imagem custa uma passada para a frente e uma para trás nas épocas em que a galeria é gerada; o treino não muda.",
    live_gradcam_every:
      "A cada quantas épocas mostrar, na aba Resultados, onde o modelo olha em algumas imagens fixas da validação (Grad-CAM). Também mostra na última época e em cada nova melhor. 0 desliga. Não muda o treino: com a mesma seed, os números saem iguais.",
    deterministic:
      "Faz o mesmo config com a mesma seed devolver exatamente os mesmos números. Ligado por padrão: medimos o custo e ele é nulo ou negativo em treinos curtos.",
    base_dir:
      "Pasta raiz do dataset. Dentro dela ficam as subpastas de treino, validação e teste — o VisionForge procura os nomes usuais (train/val/test, treino/validacao/teste) e preenche sozinho quando encontra. O conteúdo de cada subpasta depende da tarefa: uma pasta por classe na classificação, imagens e labels na detecção, imagens e máscaras na segmentação.",
    train_dir: "Subpasta usada para ajustar os pesos. É a única com que o modelo aprende.",
    val_dir:
      "Subpasta usada a cada época para medir o progresso e escolher o melhor checkpoint. Não entra no ajuste dos pesos.",
    test_dir:
      "Subpasta avaliada uma única vez, no fim. Serve para reportar o resultado sem que ele tenha influenciado nenhuma escolha.",
    coreset_ratio:
      "Quanto do \"normal\" o PatchCore guarda para comparar depois. Ele corta as imagens de treino em pedaços pequenos e mantém uma amostra deles, a mais variada possível; uma imagem nova é anômala quando algum pedaço dela não se parece com nada guardado. 1% é o valor do artigo original. Aumentar deixa o banco mais completo, mas o tempo de montagem cresce na mesma proporção: 10% leva dez vezes mais.",
    num_workers: workersHelp,
    workers: workersHelp,
    pin_memory: "Acelera a cópia das imagens para a GPU. Deixe ligado, exceto se faltar RAM.",
    image_size: "Resolução de treino. Maior enxerga mais detalhe e custa VRAM e tempo ao quadrado.",
    nbs: "Batch nominal para normalizar o weight decay quando o batch real é menor.",
    single_cls: "Trata todas as classes como uma só. Serve para medir só a localização das caixas.",
    rect:
      "Agrupa imagens de proporção parecida em vez de forçar quadrado. Mais rápido, menos uniforme.",
    multi_scale:
      "Varia a resolução entre passos, para o modelo aguentar objetos de tamanhos diferentes.",
    close_mosaic:
      "Desliga o mosaico nas últimas N épocas, para o modelo terminar treinando em imagens reais.",
    box: "Peso da perda de localização das caixas.",
    cls: "Peso da perda de classificação.",
    dfl: "Peso da perda de distribuição das bordas da caixa.",
    select_on:
      "Qual época avalia cada fold. best fica com a de menor loss de validação no próprio fold, que depois a avalia: estimativa otimista. last avalia a última época, sem escolha feita no fold.",
  } satisfies Record<string, string>,
  // The hyperparameter form (components/ParamPanel.tsx). Sentences with inline
  // emphasis are written whole, with `code`, **strong** and __emphasis__ marks
  // that ParamPanel's <Rich> turns into elements, so a translation can reorder
  // the words around them.
  paramPanel: {
    // `model.custom_model` vem do seletor da etapa Modelo ou de um YAML
    // importado; `model.timm_model`, só do YAML (lib/model-source.ts).
    otherModel: {
      label: { custom_model: "Modelo próprio", timm_model: "Modelo timm" },
      note: {
        custom_model: (name: string) =>
          `Este config usa o seu modelo **${name}**, de user_models/. É ele que vai treinar: a Arquitetura abaixo é ignorada, e os pesos pré-treinados não se aplicam.`,
        timm_model: (name: string) =>
          `O YAML importado usa o modelo timm **${name}**. É ele que vai treinar: a Arquitetura abaixo é ignorada.`,
      },
      useBuiltin: "Usar a arquitetura abaixo",
    },
    // O seletor de `model.custom_model` da etapa Modelo (CustomModelField).
    customModel: {
      builtin: "Nenhum",
      builtinSub: "treina a Arquitetura escolhida",
      missing: "não registrado em user_models/",
      help: "Um modelo seu, registrado com @register_model num arquivo .py em user_models/. Ele substitui a Arquitetura, e os pesos pré-treinados não se aplicam.",
      empty:
        "Nenhum ainda. Registre um com `@register_model` num arquivo `.py` em `user_models/`; o passo a passo está em `docs/custom/MODELS.md`.",
    },
    sectionLabels: {
      model: "Modelo",
      training: "Treinamento",
      data: "Dataset",
      output: "Saída",
      classification: "Classificação",
      transforms: "Transformações",
    },
    // Dot-path keys win over leaf names: `model.name` is the architecture.
    fieldLabels: {
      "model.name": "Arquitetura",
      name: "Nome do experimento",
      task: "Tipo de tarefa",
      block: "Bloco",
      num_classes: "Nº de classes",
      pretrained: "Pesos pré-treinados",
      weights_path: "Checkpoint custom (.pth)",
      learning_rate: "Learning rate",
      epochs: "Épocas",
      batch_size: "Batch size",
      early_stopping_patience: "Early stop (paciência)",
      optimizer: "Otimizador",
      weight_decay: "Weight decay",
      seed: "Seed",
      deterministic: "Determinístico",
      mixed_precision: "Precisão mista (AMP)",
      live_gradcam_every: "Grad-CAM ao vivo (a cada N épocas)",
      live_gradcam_per_class: "Grad-CAM ao vivo: imagens por classe",
      kind: "Tipo",
      step_size: "Step size",
      gamma: "Gamma",
      patience: "Paciência",
      factor: "Fator",
      min_lr: "LR mínimo",
      base_dir: "Pasta base",
      train_dir: "Subpasta treino",
      val_dir: "Subpasta validação",
      test_dir: "Subpasta teste",
      num_workers: "Workers",
      pin_memory: "Pin memory",
      image_size: "Tamanho da imagem",
      horizontal_flip: "Flip horizontal",
      rotation_degrees: "Rotação (graus)",
      color_jitter: "Color jitter",
      normalize_mean: "Normalização (média)",
      normalize_std: "Normalização (std)",
      n_folds: "Nº de folds",
      stratified: "Stratified",
      shuffle: "Shuffle",
      fold_seed: "Fold seed",
      select_on: "Época por fold",
      mode: "Modo",
      unfreeze_from_layer: "Descongelar a partir de",
      backbone_lr_multiplier: "LR do backbone (×)",
      model_names: "Arquiteturas",
      metric: "Métrica de ranking",
      lr_policy: "Learning rate por modelo",
    },
    kickers: {
      strategy: "// estratégia de experimento",
      scheduler: "// learning-rate scheduler",
      crossValidation: "// k-fold cross-validation",
      transferLearning: "// transfer learning",
      model: "// modelo",
      training: "// treinamento",
      dataset: "// dataset",
      classes: "// classes",
      image: "// imagem",
      augmentation: "// data augmentation",
      comingSoon: "// em breve",
    },
    blocks: {
      simple: "Treino simples",
      crossValidation: "K-Fold (CV)",
      transferLearning: "Transfer learning",
      gridSearch: "Grid search",
      randomSearch: "Random search",
    },
    blockHints: {
      crossValidation:
        "Treina N modelos em N folds da pasta de treino. Validação por fold; `normalize_mean/std` são recalculados por fold para evitar data leakage. Não usa o split de teste — agregação em `cv_summary.json`.",
      transferLearning:
        "Feature extraction (só treina o head) ou fine-tuning (head + backbone parcial com LR menor). Útil em datasets pequenos, sem destruir as features pré-treinadas. Em feature extraction os pesos do backbone não se movem, mas as estatísticas de BatchNorm se recalibram no seu dataset — o backbone fica congelado, não idêntico.",
      gridSearch:
        'Treina **uma vez por combinação** do produto cartesiano do espaço definido abaixo. Cada chave é um dot-path (ex: `training.learning_rate`); o valor é uma lista. Cuidado: 3×3×2 já são 18 treinos. Para **comparar arquiteturas**, adicione valores ao campo "Arquitetura" (botão "+ valor ao grid") — um grid de um eixo só; compare os runs no histórico.',
      randomSearch:
        "Amostra `n_trials` configurações independentes do espaço abaixo. Cada parâmetro tem um tipo: `uniform`, `log_uniform` (LR e weight_decay) ou `choice` (listas discretas).",
    },
    weights: {
      label: "Checkpoint custom (.pth)",
      clearTitle: "Remover checkpoint custom (volta a usar pesos pretrained / random)",
      clear: "limpar",
      placeholder: "opcional — sobrescreve ImageNet",
      browse: "Escolher",
      cancelled: "Cancelado.",
      pickFailed: "Falha ao abrir o seletor.",
      own: {
        label: "Meus checkpoints",
        choose: "Escolher um checkpoint…",
        loading: "Carregando…",
        failed: "Não foi possível listar os checkpoints.",
        empty:
          "Nenhum checkpoint por aqui ainda. Eles vêm dos seus próprios treinos ou de um dataset que você enviou.",
        run: "treino",
        dataset: "dataset",
        truncated: "Só os mais recentes aparecem; digite o caminho para usar outro.",
      },
    },
    grid: {
      addValue: "+ valor ao grid",
      addAnother: "+ valor",
      removeValue: "Remover valor",
      axisTag: (values: number) => `grade · ${values} ${values === 1 ? "valor" : "valores"}`,
      banner:
        "**Grid search ativo.** Clique em `+ valor ao grid` nos hiperparâmetros de __Modelo__ e __Treinamento__ para varrer múltiplos valores.",
      lrMultiplier: "Ler o eixo de learning rate como multiplicador do LR sugerido de cada modelo",
      lrMultiplierHint:
        "(os valores do eixo viram fatores, como 0.3, 1 e 3; a Revisão mostra o LR de cada trial)",
      trials: (n: number) =>
        `// ${n} trial${n === 1 ? "" : "s"}${n > 12 ? " ⚠️ alto" : ""}`,
    },
    randomSearch: {
      kicker: (trials: number) =>
        `// random search · ${trials} trial${trials === 1 ? "" : "s"}`,
      add: "+ adicionar",
      trialsLabel: "n_trials",
      seedLabel: "seed",
      empty: 'Espaço de busca vazio — clique em "+ adicionar".',
      example: "Exemplo: `training.learning_rate` = log_uniform(1e-5, 1e-2).",
      keyPlaceholder: "dot-path (ex: training.learning_rate)",
      choicesPlaceholder: "csv: resnet18, resnet50",
      low: "low",
      high: "high",
      removeRow: "Remover linha",
    },
    modelComparison: {
      kicker: (selected: number) =>
        `// comparação de modelos · ${selected} selecionado${selected === 1 ? "" : "s"}`,
      needTwo: "Selecione pelo menos 2 arquiteturas para iniciar a comparação.",
    },
    lockedClasses: {
      title: "Tarefa binária — fixado em 1",
      badge: "🔒 binário",
    },
    normalizePlaceholder: "ex: 0.485, 0.456, 0.406",
    importWarnings: (count: number, summary: string, extra: number) =>
      `YAML importado com ${count} ${count === 1 ? "aviso estrutural" : "avisos estruturais"}:\n${summary}${extra > 0 ? `\n…(+${extra} mais)` : ""}`,
    // The two lines that follow the list, each only when it applies (the counts come from
    // reviewImportedConfig): optional values left out use their defaults; required fields
    // left without a value are what the backend will refuse.
    importDropped: (count: number) =>
      count === 1
        ? "1 valor com tipo inválido foi ignorado; o campo usa o valor padrão."
        : `${count} valores com tipo inválido foram ignorados; os campos usam o valor padrão.`,
    importMissing: (count: number) =>
      count === 1
        ? "1 campo obrigatório está sem valor: preencha-o antes de treinar, senão o backend rejeita a configuração."
        : `${count} campos obrigatórios estão sem valor: preencha-os antes de treinar, senão o backend rejeita a configuração.`,
    unavailable: (task: string) => `${task} ainda não está disponível`,
    unavailableBody: "Esta tarefa será implementada em uma próxima fase do VisionForge.",
    loadingSchema: "carregando schema…",
    hiddenParams: (n: number) =>
      `${n} ${n === 1 ? "parâmetro oculto" : "parâmetros ocultos"} — ligue para ajustar`,
    fieldErrors: (n: number) => `${n} ${n === 1 ? "campo" : "campos"} com erro:`,
  },
  // The panel for one run (components/RunDetailPanel.tsx). Config keys, measure
  // names and file names (opset_version, max_diff, best_model.onnx) read the same
  // in every language; they are repeated in both dictionaries only because every
  // word on screen comes from here. Metric names (F1, AUC-ROC, mAP@50) stay in the
  // component: only the words around them are translated.
  runDetail: {
    back: "← histórico",
    loading: "carregando…",
    loadFailed: "Falha ao carregar detalhes.",
    browse: "📁 Escolher",
    copy: "copiar",
    copyPath: "Copiar caminho",
    // Open the run's folder in the file manager of the machine the server runs on.
    reveal: {
      button: "Abrir pasta",
      title: "Abrir a pasta do run no explorador de arquivos",
      opened: "Pasta aberta no explorador de arquivos.",
      forbidden:
        "A pasta só abre a partir da máquina que roda o servidor. Copie o caminho.",
      notFound: "Este run não existe mais no disco.",
      failed: "Falha ao abrir a pasta. Copie o caminho.",
    },
    imageFolder: "Pasta de imagens",
    resume: {
      button: "▶ retomar",
      title: (done: number, total: number) =>
        `Continuar da época ${done} até ${total}, na mesma pasta`,
      titleNoTotal: "Continuar este run na mesma pasta",
      queuing: "Enfileirando a continuação…",
      running: "Continuando este run — acompanhe no painel de treino.",
      queued: "Na fila: começa quando o treino atual terminar.",
      failed: "Falha ao retomar.",
    },
    // Back to the form from History (#200): the config goes through the same
    // import as the YAML button, so its warnings are the same.
    rerun: {
      load: "Carregar no formulário",
      loadTitle:
        "Abre a aba da tarefa com a configuração deste run, pelo mesmo caminho do Importar YAML",
      replicates: (n: number) => `Repetir com ${n} seeds`,
      replicatesTitle: (seeds: string) =>
        `Abre a estratégia Réplicas com as seeds ${seeds}, diferentes das que este run usou`,
      customRemoved: (key: string) =>
        `A tarefa "${key}" não está mais registrada: registre-a de novo para carregar este run no formulário.`,
      noTab: (task: string) => `Esta versão não tem a aba de ${task}.`,
      noConfig: "O run.json deste run não guardou a configuração.",
    },
    // The native folder picker the three forms below share.
    picker: {
      opening: "Abrindo seletor…",
      cancelled: "Cancelado.",
      picked: (path: string) => `Pasta: ${path}`,
      failed: "Falha ao escolher pasta.",
    },
    dataset: {
      title: "Dataset",
      name: "Nome",
      path: "Caminho",
      contents: "Conteúdo",
      files: (n: number | null | undefined, size: string) => `${n ?? "—"} ${n === 1 ? "arquivo" : "arquivos"} · ${size}`,
      fingerprint: "Fingerprint",
      noFingerprint: "sem fingerprint — run anterior a 26/07/2026",
    },
    // The run detail's action groups and their buttons.
    actions: {
      reuse: "Reusar",
      download: "Baixar",
      publish: "Publicar",
      useModel: "Usar o modelo",
      bundle: "Bundle do experimento",
      markdown: "Markdown",
    },
    environment: {
      title: "Ambiente",
    },
    // Beside the status of a run a user stop cut short (ADR-111).
    stoppedTag: "interrompido",
    runStatus: { completed: "concluído", running: "em andamento", failed: "falhou" } as Record<string, string>,
    location: {
      title: "Localização no disco",
      runFolder: "Pasta do run",
      checkpoint: "Checkpoint",
      deviceUsed: "Dispositivo usado",
      env: (key: string) => `env · ${key}`,
    },
    training: {
      title: "Configuração de treino",
      transferLearning: "transfer learning",
    },
    pipeline: {
      title: "Pipeline aplicado (preprocessing + augmentation)",
      preprocessing: "// pré-processamento (ordem)",
      augmentation: "// augmentation & normalize",
    },
    onnx: {
      title: "Exportar para ONNX",
      open: "Exportar ONNX",
      short: "Converte o checkpoint, compara com o PyTorch e mede a latência.",
      // `file` follows this text, in <code>.
      hint: "Converte o checkpoint para ONNX, valida diff numérico contra PyTorch e mede latência de inferência. O arquivo é salvo ao lado do checkpoint como",
      file: "best_model.onnx",
      opsetVersion: "opset_version",
      benchmarkRuns: "benchmark_runs",
      dynamicAxes: "dynamic_axes",
      validate: "validate",
      benchmark: "benchmark",
      run: "▶ Rodar export",
      running: "Exportando…",
      exporting: "Exportando para ONNX…",
      saved: (path: string) => `ONNX salvo em ${path}`,
      failed: "Falha ao exportar ONNX.",
      stats: {
        fileSize: "file_size",
        maxDiff: "max_diff",
        onnxLatency: "onnx latency μ",
        onnxP95: "onnx p95",
        torchLatency: "torch latency μ",
        speedup: "speedup (torch/onnx)",
        runs: "n_runs",
      },
    },
    batch: {
      title: "Inferência em lote (CSV)",
      open: "Inferência em lote",
      short: "Roda o modelo numa pasta de imagens e grava um CSV.",
      folderPlaceholder: "ex: C:/datasets/inbox",
      recursive: "recursive (subpastas)",
      run: "▶ Rodar inferência",
      running: "Processando…",
      hint: "Roda o checkpoint sobre uma pasta de imagens e escreve um CSV com uma linha por imagem e a saída do modelo para a tarefa (classe e probabilidades, valores previstos ou score e decisão de anomalia). Útil para processar batches de dados novos sem retreinar.",
      needFolder: "Informe a pasta de imagens para inferência.",
      starting: "Rodando inferência em lote…",
      done: (ok: number, csv: string) => `${ok} ${ok === 1 ? "imagem processada" : "imagens processadas"} · CSV em ${csv}`,
      doneWithFailures: (ok: number, failed: number, csv: string) =>
        `${ok} ok · ${failed} ${failed === 1 ? "falhou" : "falharam"} · CSV em ${csv}`,
      failed: "Falha na inferência em lote.",
      processed: "processadas",
      failedCount: "falharam",
      csv: "csv",
      failedFiles: (n: number) =>
        `${n} ${n === 1 ? "arquivo falhou" : "arquivos falharam"} (clique para ver até 5)`,
      more: (n: number) => `…+${n} mais`,
    },
    gradcam: {
      title: "Grad-CAM (explicabilidade)",
      open: "Grad-CAM",
      short: "Mapas de calor das regiões que mais pesaram na saída.",
      folderPlaceholder: "ex: C:/datasets/amostras",
      samples: "Nº de amostras (1–64)",
      run: "▶ Gerar Grad-CAM",
      running: "Gerando…",
      hint: "Gera mapas de calor Grad-CAM sobre imagens de exemplo, destacando as regiões que mais influenciaram a saída do modelo: a classe predita na classificação, o primeiro alvo na regressão e a classe 0 na segmentação. Útil para interpretar o que o modelo aprendeu.",
      needFolder: "Informe a pasta de imagens.",
      starting: "Gerando mapas Grad-CAM…",
      done: (count: number, layer: string) => `${count} ${count === 1 ? "mapa gerado" : "mapas gerados"} · camada ${layer}`,
      failed: "Falha ao gerar Grad-CAM.",
      // Caption under an overlay: the model's answer, and the true class when known.
      classNumber: (n: number) => `classe ${n}`,
      predictedIs: (label: string) => `predito: ${label}`,
      actual: "real",
      predicted: "predito",
    },
    // Above the message a failed run recorded in `error` (components/RunFailure.tsx).
    failureCause: "Causa da falha",
    // What the run recorded in `warnings` (components/RunWarnings.tsx). Keys are
    // the backend's codes (core/training_health.py, core/lone_batch.py); the
    // recorded message, with the run's own numbers, is shown under the heading.
    warnings: {
      title: "Avisos",
      byCode: {
        collapsed_predictions: "O modelo previu a mesma classe para todas as imagens",
        stagnant_loss: "A loss de treino quase não caiu",
        constant_predictions: "O modelo previu quase o mesmo valor para todas as imagens",
        collapsed_segmentation: "A segmentação previu uma única classe em todos os pixels",
        frozen_random_backbone: "Pesos que nunca foram treinados ficaram congelados",
        no_detections: "O detector não acertou nenhuma caixa",
        non_finite_metric: "Uma métrica ficou não finita e o treino parou",
        mps_not_deterministic: "Os números podem não se repetir na GPU da Apple (MPS)",
        single_class_test_split: "O split de teste tem só uma classe, e a AUROC fica indefinida",
        lone_batch_dropped: "Uma imagem por época ficou fora do treino",
      },
    },
    metrics: {
      title: "Métricas",
      none: "Sem métricas registradas.",
      // Keys are the backend's metric names. F1, Recall, AUC-ROC and the mAP
      // family are not here: they read the same everywhere.
      labels: {
        accuracy: "Acurácia",
        precision: "Precisão",
        best_val_loss: "Melhor val loss",
        best_epoch: "Melhor época",
        total_epochs: "Épocas treinadas",
      },
      // `name` is a metric label: "Acurácia (teste)", "F1 (teste)".
      onTestSet: (name: string) => `${name} (teste)`,
    },
    graphs: {
      title: "Gráficos (clique para expandir)",
      curves: "Curvas por época",
      curvesHint: "passe o mouse para ler o valor",
    },
    tests: {
      title: "Testes neste modelo",
      open: "Testar em outro dataset",
      empty: "Nenhum teste executado ainda neste modelo.",
      folder: "Pasta de teste",
      manifest: "Manifesto de teste (.csv)",
      folderPlaceholder: "ex: C:/datasets/coffee_v2/test",
      manifestPlaceholder: "ex: C:/datasets/idade/test.csv",
      // What the folder has to contain, by the task the run was trained on.
      folderHint: {
        detection: "Uma pasta no layout YOLO: imagens e os .txt de rótulo correspondentes.",
        segmentation:
          "Uma pasta com as subpastas de imagens e de máscaras, pareadas pelo nome do arquivo.",
        anomaly: "Uma pasta com a subpasta de imagens normais e as de defeito, como no treino.",
        regression:
          "O .csv com a coluna de imagem e a(s) coluna(s) alvo. Os caminhos das imagens são resolvidos a partir da subpasta de imagens ao lado do .csv, como no treino.",
        classification: "Uma pasta com uma subpasta por classe — a mesma convenção do treino.",
      },
      label: "Nome (opcional)",
      labelPlaceholder: "ex: holdout_2026",
      run: "▶ Rodar teste",
      running: "Avaliando…",
      needFolder: "Informe a pasta de teste ou o manifesto .csv.",
      starting: "Avaliando modelo no novo dataset…",
      recorded: (id: string) => `Teste registrado: ${id}`,
      beforeResume: "antes da retomada",
      beforeResumeTitle:
        "Teste anterior à retomada do treino: o checkpoint pode ter mudado depois.",
      failed: "Falha no teste.",
    },
    cv: {
      title: (ok: number, total: number, failed: number, stopped: number) =>
        `Cross-validation · ${ok}/${total} folds ok${failed > 0 ? ` · ${failed} ${failed === 1 ? "falhou" : "falharam"}` : ""}${stopped > 0 ? ` · ${stopped} interrompido${stopped === 1 ? "" : "s"}` : ""}`,
      // Under the means: which divisor the std used. Runs from before ADR-111 divide by n.
      stdNote: (ddof: 0 | 1): string =>
        ddof === 1
          ? "desvio amostral (divide por n−1)"
          : "desvio populacional (divide por n) — runs antigos; os novos usam n−1, e os dois não se comparam",
      meanAccuracy: "Acurácia média ± std",
      meanF1: "F1 média ± std",
      fold: "Fold",
      train: "train",
      val: "val",
      valLoss: "val_loss",
      accuracy: "accuracy",
      status: "status",
    },
  },
  // "E agora?" under a run's numbers (components/NextSteps.tsx, lib/next-steps.ts).
  nextSteps: {
    title: "E agora?",
    unfinished: "Este treino não terminou; os números acima podem estar incompletos.",
    unfinishedResume: "Este treino não terminou. Retome de onde parou.",
    stillImproving:
      "A melhor época foi a última: o modelo ainda melhorava. Vale treinar por mais épocas.",
    untested: "Ainda não há resultado no split de teste. Avalie nele antes de reportar um número.",
    singleRun:
      "Um treino só não mostra quanto o resultado varia. Rode réplicas com outras seeds antes de comparar.",
    resume: "Retomar",
  },
  // The detection form (components/DetectionPanel.tsx). Ultralytics hyperparameter
  // names and their short labels (lrf, Cosine LR, Mosaic, imgsz…) read the same in
  // every language and are repeated in both dictionaries; the hints beside them and
  // the section titles are what get translated. What each field does comes from
  // `paramHelp`, not from here.
  detectionPanel: {
    namePlaceholder: "detection_001",
    model: {
      title: "Modelo · detecção",
      backend: "Backend",
      backendHint: "origem do modelo",
      noAgplBadge: "sem AGPL",
      architecture: "Arquitetura",
      architectureHint: "detector",
      pretrained: "Pesos pré-treinados",
      pretrainedHint: "COCO",
    },
    training: {
      title: "Treinamento",
      epochs: "Épocas",
      batchSize: "Batch size",
      batchSizeHint: "qualquer inteiro",
      learningRate: "Learning rate",
      learningRateHint: "lr0",
      seed: "Seed",
      patience: "Patience",
      patienceHint: "early stop",
      deterministic: "Determinístico",
      deterministicHint: "reprodutível",
      optimizer: "Optimizer",
      optimizerHint: "auto = Ultralytics escolhe",
      momentum: "Momentum",
      momentumHint: "SGD momentum / Adam β1",
      weightDecay: "Weight decay",
      weightDecayHint: "L2",
    },
    schedule: {
      title: "Schedule de LR & pesos de loss",
      lrf: "lrf",
      lrfHint: "LR final = lr0 × lrf",
      cosLr: "Cosine LR",
      cosLrHint: "schedule cosseno",
      warmupEpochs: "Warmup epochs",
      warmupMomentum: "Warmup momentum",
      warmupBiasLr: "Warmup bias LR",
      boxGain: "Box loss gain",
      boxHint: "box",
      clsGain: "Cls loss gain",
      clsHint: "cls",
      dflGain: "DFL loss gain",
      dflHint: "dfl",
    },
    mechanics: {
      title: "Regularização & mecânica",
      labelSmoothing: "Label smoothing",
      dropout: "Dropout",
      nbs: "Nominal batch (nbs)",
      freeze: "Freeze layers",
      freezeHint: "0 = nenhuma",
      closeMosaic: "Close mosaic",
      closeMosaicHint: "desliga mosaico nas últimas N épocas",
      amp: "AMP",
      ampHint: "precisão mista",
      singleCls: "Single class",
      singleClsHint: "trata tudo como 1 classe",
      rect: "Rect",
      rectHint: "batches retangulares",
      multiScale: "Multi-scale",
      multiScaleHint: "varia imgsz ±50%",
    },
    dataset: {
      title: "Dataset",
      source: "Fonte do dataset",
      folderOption: "Pasta YOLO",
      yamlOption: "data.yaml",
      folderHint: "gera o data.yaml a partir da pasta",
      yamlHint: "usa um data.yaml existente",
      baseDir: "Pasta base",
      baseDirPlaceholder: "…/dataset (images/train, images/val)",
      baseDirHint: "raiz YOLO",
      browseFolder: "📁 Escolher",
      yamlFile: "Arquivo data.yaml",
      yamlPlaceholder: "…/dataset/data.yaml",
      yamlFileHint: "Ultralytics / Roboflow",
      browseYaml: "📄 Escolher",
      imageSize: "Image size",
      imageSizeHint: "imgsz",
      numClasses: "Nº de classes",
      numClassesHint: "preenchido pelo dataset abaixo; editável",
      // `nc` is the data.yaml key that holds the class count.
      yamlNote:
        "O data.yaml define splits e nomes de classe. Confirme que `nc` bate com o nº de classes acima.",
      // Why the K-fold card is disabled with a data.yaml source (ADR-270).
      kfoldNeedsFolder:
        "K-Fold indisponível com data.yaml: os folds saem das imagens de treino de uma pasta YOLO, e um data.yaml pode apontar os splits para outro lugar. Na etapa Dados, escolha Pasta YOLO.",
      // Why the filters are disabled with a data.yaml source (ADR-084).
      filtersNeedFolder:
        "Filtros indisponíveis com data.yaml: eles são aplicados a uma cópia da pasta do dataset, e um data.yaml pode apontar os splits para outro lugar. Para usá-los, na etapa Dados, escolha Pasta YOLO e aponte a pasta do dataset.",
      preprocessingNote:
        "Os filtros são aplicados uma vez e gravados numa cópia temporária do dataset, usada só durante o treino e apagada ao fim. Os rótulos vão junto, inalterados.",
    },
    augmentation: {
      title: "Data augmentation",
      toggle: "Augmentation",
      toggleHint: "desligada, os valores abaixo ficam guardados",
      hsvHue: "HSV — hue",
      hsvSaturation: "HSV — saturation",
      hsvValue: "HSV — value",
      degrees: "Degrees",
      translate: "Translate",
      scale: "Scale",
      shear: "Shear",
      perspective: "Perspective",
      flipUpDown: "Flip up-down",
      flipLeftRight: "Flip left-right",
      bgrSwap: "BGR swap",
      mosaic: "Mosaic",
      mixup: "Mixup",
      copyPaste: "Copy-paste",
      autoAugment: "Auto augment",
      randomErasing: "Random erasing",
      probability: "probabilidade",
      disabled: "Desativado",
    },
  },
  // The plot files the backend writes, by file name. The run panel
  // (RunDetailPanel) and the results sheet (ResultsView) show the same ones under
  // the same names.
  plots: {
    labels: {
      "loss.png": "Loss (train + val)",
      "accuracy.png": "Accuracy (train + val)",
      "confusion_matrix.png": "Matriz de confusão",
      "confusion_matrix_normalized.png": "Matriz de confusão (normalizada)",
      "roc_curve.png": "Curva ROC",
      "precision_recall_curve.png": "Curva Precision-Recall",
      // Detection (Ultralytics / torchvision).
      "results.png": "Curvas de treino (loss + mAP)",
      "BoxPR_curve.png": "Curva Precision-Recall (box)",
      "BoxF1_curve.png": "Curva F1 (box)",
      // Test-set diagnostics per task.
      "auroc.png": "AUROC por época",
      "BoxP_curve.png": "Curva Precision (box)",
      "BoxR_curve.png": "Curva Recall (box)",
      "val_batch0_pred.jpg": "Predições na validação",
      "pred_vs_true.png": "Predito vs real",
      "residuals.png": "Distribuição dos resíduos",
      "iou_per_class.png": "IoU por classe",
      "score_histogram.png": "Escores: normal vs defeito",
    },
  },
  // The results sheet that opens after a run (components/ResultsView.tsx). Metric
  // names, the code-style table columns (train_size, val_loss…) and the `// `
  // section prefix read the same in every language.
  resultsView: {
    title: "// resultados",
    // The replicated comparison's group, opened in History (ADR-193).
    openGroupInHistory: "abrir o grupo no Histórico",
    // Keys are the backend's metric names.
    metricLabels: {
      best_val_loss: "Best Val Loss",
      best_epoch: "Best Epoch",
      total_epochs: "Total Epochs",
      test_accuracy: "Accuracy",
      test_f1: "F1 Score",
      test_precision: "Precision",
      test_recall: "Recall",
      test_auc_roc: "AUC-ROC",
      map50: "mAP@50",
      map50_95: "mAP@50-95",
      precision: "Precision (box)",
      recall: "Recall (box)",
      box_loss: "Box loss (val)",
    },
    graphsTitle: "// gráficos · clique para expandir",
    // A report whose shape the view does not know is shown as JSON under this.
    reportTitle: "// report",
    // Columns the report tables share.
    cols: {
      rank: "Rank",
      architecture: "Arquitetura",
      time: "tempo (s)",
      status: "status",
      seed: "seed",
      overrides: "overrides",
    },
    // A trial's or fold's outcome cell.
    // Appended to a header that counts against the units planned: the ones a stop
    // kept from ever starting.
    notRun: (n: number): string => ` · ${n} ${n === 1 ? "não rodou" : "não rodaram"}`,
    outcome: {
      ok: "ok",
      failed: (error: string) => `falhou · ${error}`,
      // A unit the server cut when a stop arrived: not a failure, and not in the aggregate.
      stopped: "parada · fora da agregação",
    },
    // K-fold on the classification task.
    cv: {
      title: (ok: number, total: number, failed: number, stopped: number) =>
        `// k-fold cross-validation · ${ok}/${total} folds ok${failed > 0 ? ` · ${failed} ${failed === 1 ? "falhou" : "falharam"}` : ""}${stopped > 0 ? ` · ${stopped} interrompido${stopped === 1 ? "" : "s"}` : ""}`,
      accuracyMeanStd: "Acurácia (média ± std)",
      f1MeanStd: "F1 (média ± std)",
      fold: "Fold",
      trainSize: "train_size",
      valSize: "val_size",
      valLoss: "val_loss",
      accuracy: "accuracy",
    },
    // K-fold on the other tasks.
    taskCv: {
      title: (ok: number, total: number, metric: string, stopped: number) =>
        `// k-fold · ${ok}/${total} folds ok${stopped > 0 ? ` · ${stopped} interrompido${stopped === 1 ? "" : "s"}` : ""} · destaque ${metric}`,
      meanStd: "média ± desvio sobre os folds",
      // How many folds finished, beside the figure: a stopped K-fold may have one.
      sample: (n: number) => `n=${n}`,
      fold: "fold",
      trainVal: "treino/val",
    },
    replicates: {
      title: (ok: number, total: number, metric: string, stopped: number) =>
        `// réplicas multi-seed · ${ok}/${total} seeds ok${stopped > 0 ? ` · ${stopped} interrompido${stopped === 1 ? "" : "s"}` : ""} · destaque ${metric}`,
      citable: "🎯 resultado citável",
      // After the headline value: the interval it carries, and the sample size.
      headlineMeta: (hasCi: boolean, n: number) => `${hasCi ? "IC 95% · " : ""}n=${n}`,
      metric: "métrica",
      n: "n",
      mean: "média",
      std: "desvio",
      min: "min",
      max: "max",
      ci: "IC 95%",
    },
    // Model comparison on the other tasks.
    comparison: {
      title: (ok: number, total: number, failed: number, stopped: number, metric: string) =>
        `// comparação de arquiteturas · ${ok}/${total} ok${failed > 0 ? ` · ${failed} ${failed === 1 ? "falhou" : "falharam"}` : ""}${stopped > 0 ? ` · ${stopped} interrompido${stopped === 1 ? "" : "s"}` : ""} · ranking por ${metric}`,
      // Under an anomaly comparison: the ranking read the test set (ADR-131).
      testSetNote:
        "Métricas do conjunto de teste. Relatório comparativo, não seleção de modelo.",
    },
    sweep: {
      title: (mode: string, ok: number, total: number, stopped: number, metric: string) =>
        `// sweep ${mode} · ${ok}/${total} trials ok${stopped > 0 ? ` · ${stopped} interrompido${stopped === 1 ? "" : "s"}` : ""} · ranking por ${metric} na validação`,
      // Followed by the metric's value: the validation one, what the sweep ranked (ADR-131).
      best: (metric: string) => `👑 melhor trial · ${metric} (validação)=`,
    },
    // Model comparison on classification.
    modelComparison: {
      title: (ok: number, total: number, failed: number, stopped: number) =>
        `// comparação de modelos · ${ok}/${total} ok${failed > 0 ? ` · ${failed} ${failed === 1 ? "falhou" : "falharam"}` : ""}${stopped > 0 ? ` · ${stopped} interrompido${stopped === 1 ? "" : "s"}` : ""}`,
      learningRate: "LR efetivo",
      accuracy: "Accuracy",
      aucRoc: "AUC-ROC",
      // The path goes in backticks, for <Rich>.
      footer: "Top-3 acima. O ranking completo está em `outputs/reports/<experiment>/ranking.csv`.",
    },
    gridSearch: {
      title: (ok: number, total: number, index: string) =>
        `// grid search · ${ok}/${total} trials ok · 👑 melhor trial #${index}`,
      overrides: "// overrides do trial vencedor",
      footer:
        "Tabela completa em `outputs/reports/<experiment>/grid_search_summary.csv` · config vencedora em `best_config.yaml`.",
    },
  },
  // The run-history sheet (components/HistoryOverlay.tsx). The status and the task
  // pill on each card are the backend's own values, shown as the server wrote them.
  history: {
    eyebrow: "// histórico de treinos",
    title: "Treinamentos recentes",
    select: "✓ Selecionar",
    cancelSelect: "Cancelar seleção",
    compare: (n: number) => `↔ Comparar ${n}`,
    deleteSelected: (n: number) => `🗑 Excluir ${n}`,
    deleteSelectedTitle: (n: number) =>
      `Excluir ${n} ${n === 1 ? "run" : "runs"} permanentemente`,
    loading: "carregando histórico…",
    errorTitle: "Erro",
    loadFailed: "Erro ao carregar histórico.",
    emptyTitle: "Nenhum treino ainda",
    emptyHint:
      "Cada treino que terminar aparece aqui, com as métricas, as curvas e o modelo para baixar ou reusar.",
    emptyGuide: "Fazer o primeiro treino com o guia",
    selectModeTip: "Modo seleção — marque os runs que quer excluir ou comparar.",
    selectedTip: (n: number) =>
      `${n} ${n === 1 ? "selecionado" : "selecionados"} — 🗑 exclui; ↔ compara a partir de 2.`,
    searchPlaceholder: "🔍 buscar por nome, arquitetura ou run_id…",
    clearSearch: "Limpar busca",
    noMatch: "Nenhum run combina com o filtro atual.",
    // The task tabs; a custom task keeps its own key.
    allTab: "Todos",
    // The refinement rows inside a tab.
    allChip: "todos",
    filterType: "tipo",
    filterBlock: "bloco",
    filterStatus: "status",
    sortLabel: "ordenar",
    sort: {
      recent: "mais recente",
      oldest: "mais antigo",
      epochs: "mais épocas",
    },
    card: {
      deleteTitle: "Excluir este run permanentemente",
      preprocessing: (n: number) => `⚗ ${n} filtro${n === 1 ? "" : "s"}`,
      preprocessingTitle: (n: number) =>
        `${n} ${n === 1 ? "filtro de pré-processamento aplicado" : "filtros de pré-processamento aplicados"} ao treino`,
      resumeTitle: (done: number, total: number) =>
        `Parou na época ${done} de ${total} — dá para continuar`,
      resumeTitleNoTotal: "Parou antes do fim — dá para continuar",
      blockTitle: (block: string) => `Bloco de experimento: ${block}`,
      originColab: "Colab",
      originColabTitle: "Treinado no Google Colab e importado para este perfil",
      epochs: (n: number) => `${n} epoch${n !== 1 ? "s" : ""}`,
      // Where a finished run shows `→ end date`, a running one shows `· this`.
      inProgress: "em andamento",
    },
    // The confirmation modal.
    confirm: {
      title: (n: number) => `// excluir ${n === 1 ? "run" : `${n} runs`} permanentemente`,
      body: (n: number) =>
        `${n === 1 ? "A pasta do run" : "As pastas dos runs"}, checkpoints e todos os plots/relatórios serão removidos do disco. Esta ação é irreversível.`,
      // Runs go one at a time; the ones that failed are listed under this line.
      failed: (failed: number, total: number) =>
        `${failed} de ${total} ${failed === 1 ? "não pôde ser excluído" : "não puderam ser excluídos"}:`,
      unknownError: "erro desconhecido",
      deleting: "Excluindo…",
      submit: (n: number) => `🗑 Excluir${n > 1 ? ` ${n}` : ""}`,
    },
  },
  // The ranking view of the history (components/LeaderboardView.tsx, lib/leaderboard.ts):
  // runs of one task on one dataset, ordered by one metric. It describes an order of numbers
  // and never names a winner (ADR-112).
  leaderboard: {
    viewList: "☰ Lista",
    viewRanking: "⇅ Ranking",
    viewRankingTitle: "Ordenar os runs de cada dataset por uma métrica",
    intro:
      "Cada quadro reúne os runs de uma mesma tarefa no mesmo dataset e os ordena por uma métrica. É a ordem dos números, não um veredito: com uma seed só, a diferença entre dois runs pode ser variação de seed. Marque runs de um quadro para compará-los.",
    runs: (n: number) => `${n} ${n === 1 ? "run" : "runs"}`,
    metricLabel: "métrica",
    // `direction` is the dictionary's "maior é melhor" / "menor é melhor".
    legend: (metric: string, direction: string) =>
      `Ordenado por ${metric} (${direction}). Réplicas entram pela média; um run solto, pelo valor.`,
    unnamedDataset: "dataset sem nome",
    // How the board knows its runs saw the same data.
    basis: {
      fingerprint: "mesmo fingerprint",
      path: "só pelo caminho",
    },
    basisTitle: {
      fingerprint: (method: string, digest: string) =>
        `Fingerprint ${method} ${digest}: os runs viram os mesmos arquivos, nos limites desse método.`,
      path: "Sem fingerprint (run anterior ao recurso, ou pasta inacessível): o caminho é o mesmo, mas nada prova que os arquivos não mudaram entre um run e outro.",
    },
    unknownTitle: "Dataset desconhecido",
    unknownBody:
      "Runs sem fingerprint e sem caminho de dataset: não dá para saber se viram os mesmos dados, então não são ordenados.",
    rank: (n: number) => `${n}º`,
    // The first row, in words: an order of the numbers, not "the best".
    topTag: (mean: boolean) => `1º por ${mean ? "média" : "valor"}`,
    valueNote: {
      mean: (seeds: number) => `média de ${seeds} seeds`,
      value: "valor · 1 seed",
    },
    ciTitle: (low: string, high: string) => `IC 95%: [${low}, ${high}]`,
    tickTitle: "Marcar para comparar",
    openTitle: "Abrir este run",
    unrankedTitle: "Fora do ranking",
    // Why a run is listed but not ordered (lib/leaderboard.ts UnrankedReason).
    reason: {
      "not-finished": "não concluído",
      stopped: "interrompido por uma parada",
      comparison: "comparação replicada: sem valor único (abra o grupo)",
      "no-metric": "não mediu esta métrica",
    },
    // Under the board when its first two rows cannot be told apart (lib/leaderboard.ts Caution).
    caution: {
      "single-seed":
        "Os dois primeiros são runs de uma seed só: a diferença entre eles pode ser variação de seed. Para afirmar uma diferença, rode réplicas com várias seeds.",
      "single-seed-mixed":
        "Um dos dois primeiros é um run de uma seed só, sem intervalo: a diferença entre eles pode ser variação de seed. Para afirmar uma diferença, rode réplicas com várias seeds.",
      "no-interval":
        "Um dos dois primeiros não traz intervalo de confiança: não dá para dizer se a diferença entre eles passa da variação entre seeds.",
      overlap:
        "Os intervalos de 95% dos dois primeiros se sobrepõem: com estes dados, a ordem entre eles pode se inverter.",
    },
  },
  // A replicate set or a replicated comparison, listed in History as one run with
  // its seeds under it (components/RunGroupDetail.tsx, lib/run-groups.ts, ADR-113).
  // Every number is the report's: the interface prints it, it does not compute it.
  runGroup: {
    kind: {
      replicates: "Réplicas",
      replicated_comparison: "Comparação replicada",
      kfold: "K-fold",
      sweep: "Sweep",
    },
    // The History card.
    card: {
      seeds: (finished: number, requested: number) => `${finished}/${requested} seeds`,
      folds: (finished: number, requested: number) => `${finished}/${requested} folds`,
      trials: (finished: number, requested: number) => `${finished}/${requested} trials`,
      trainings: (finished: number, requested: number) =>
        `${finished}/${requested} treinos`,
      variants: (n: number) => `${n} ${n === 1 ? "variante" : "variantes"}`,
      best: (label: string) => `melhor média: ${label}`,
      noBest: "sem melhor média",
      bestTrial: (label: string) => `melhor trial: ${label}`,
      noBestTrial: "nenhum trial concluído",
      stopped: "parado",
      stoppedTitle: "Parado a pedido: a agregação usa só o que terminou.",
      showRuns: (n: number) => `▸ ${n} ${n === 1 ? "run do grupo" : "runs do grupo"}`,
      hideRuns: (n: number) => `▾ ${n} ${n === 1 ? "run do grupo" : "runs do grupo"}`,
      meanTitle: (n: number, low: string | null, high: string | null) =>
        low !== null && high !== null
          ? `média de ${n} seeds · IC 95%: [${low}, ${high}]`
          : `média de ${n} ${n === 1 ? "seed" : "seeds"} · sem IC (uma seed só)`,
      // A K-fold reports mean ± sample std over its folds, no interval.
      foldMeanTitle: (n: number, std: string | null) =>
        std !== null
          ? `média de ${n} folds (validação) · desvio ${std}`
          : `média de ${n} ${n === 1 ? "fold" : "folds"} (validação)`,
      deleteTitle: "Excluir este grupo (as seeds continuam no histórico)",
    },
    // Appended to the confirmation of a delete that includes a group.
    deleteNote:
      "Excluir um grupo apaga só o resumo dele: os runs das seeds continuam no histórico, como runs comuns.",
    // A seed's own detail: where it came from.
    member: {
      title: "Parte de um grupo",
      body: (id: string) => `Esta seed pertence ao grupo ${id}.`,
      open: "abrir o grupo",
    },
    detail: {
      eyebrow: {
        replicates: "// conjunto de réplicas",
        replicated_comparison: "// comparação replicada",
        kfold: "// validação cruzada (K-fold)",
        sweep: "// sweep de hiperparâmetros",
      },
      metric: "métrica",
      seedsAsked: "seeds pedidas",
      foldsAsked: "folds",
      trainingsDone: "treinos concluídos",
      alpha: "alfa",
      direction: {
        higher: "maior é melhor",
        lower: "menor é melhor",
      },
      report: "relatório",
      stopped:
        "Parado a pedido: a agregação usa só os treinos que terminaram; o que foi cortado fica de fora.",
      // The per-metric table of a replicate set.
      aggregateTitle: "Agregado por métrica",
      cols: {
        metric: "métrica",
        n: "n",
        meanCi: "média ± IC 95%",
        interval: "IC 95%",
        std: "desvio",
        range: "min – max",
        seed: "seed",
        fold: "fold",
        trial: "trial",
        params: "hiperparâmetros",
        status: "status",
        run: "run",
        variant: "variante",
        overrides: "overrides",
        seeds: "seeds",
        pair: "par",
        pairs: "pares",
        diff: "Δ média (a−b)",
        ci: "IC 95% da Δ",
        test: "teste",
        p: "p (bruto)",
        holm: "significativo após Holm",
        effect: "efeito (d)",
      },
      noInterval: "—",
      fewSeeds: (n: number) =>
        `Com ${n} ${n === 1 ? "seed" : "seeds"} o IC 95% é largo e frágil: abaixo de 5 seeds ele não mede precisão.`,
      // The seeds and the runs they became.
      seedsTitle: "Seeds",
      foldsTitle: "Folds",
      trialsTitle: "Trials",
      mode: "busca",
      modes: { grid: "grade", random: "aleatória", optuna: "Optuna", models: "comparação de modelos" } as Record<string, string>,
      best: "melhor",
      open: "abrir",
      removed: "removido do histórico",
      noRun: "sem run",
      status: {
        ok: "concluída",
        stopped: "parada · fora da agregação",
        failed: "falhou",
      },
      // The variants of a comparison.
      variantsTitle: "Variantes",
      bestByMean: "melhor média",
      bestNote:
        "Descreve as médias nas seeds em comum; quem diz se a diferença passa da variação de seed são os testes pareados abaixo.",
      noBest: {
        stopped: "a parada deixou variantes sem rodar",
        "too-few-seeds": "menos de 2 seeds concluídas em comum entre as variantes",
      },
      rankingSeeds: (seeds: string) => `ranking nas seeds ${seeds}`,
      notRun: (labels: string) => `Não rodaram (parada): ${labels}`,
      skipped: (labels: string) => `Sem seeds suficientes para testar: ${labels}`,
      // The paired tests.
      testsTitle: "Testes pareados",
      noTests: "Nenhum par de variantes pôde ser testado.",
      yes: "sim",
      no: "não",
      tests: {
        paired_t: "t pareado",
        wilcoxon: "Wilcoxon",
      },
      effects: {
        negligible: "desprezível",
        small: "pequeno",
        medium: "médio",
        large: "grande",
        undefined: "indefinido",
      },
      ciMethods: {
        t: "t de Student",
        hodges_lehmann: "Hodges-Lehmann",
      },
      ciTitle: (method: string, coverage: string, estimate: string) =>
        `Intervalo de ${method} da diferença a−b, centrado em ${estimate}; cobertura real ${coverage}. Um extremo "aberto" é um que os dados não conseguem limitar (com menos de 6 pares, o de Hodges-Lehmann não chega a 95%).`,
      ciOpen: "aberto",
      pairsTested: (tested: number, pairs: number, tied: number) =>
        `${tested} de ${pairs} pares testados (${tied} ${tied === 1 ? "empatado" : "empatados"})`,
      nonFiniteSeeds: (variant: string, seeds: string) =>
        `${variant}: ${seeds.includes(",") ? "seeds" : "seed"} ${seeds}`,
      nonFiniteCount: (variant: string, n: number) =>
        `${variant}: ${n} ${n === 1 ? "seed" : "seeds"}`,
      nonFiniteWarning: (entries: string) =>
        `Fora das médias, do ranking e dos testes por métrica não finita (NaN ou infinita): ${entries}.`,
      underpowered: "poucas seeds",
      underpoweredTitle: (pairs: number, floor: string) =>
        `Com ${pairs} pares o menor p possível é ${floor}, acima de alfa: nenhum resultado, por mais consistente, poderia ser significativo.`,
      testsNote:
        "O p é o valor bruto do teste. A coluna \"significativo após Holm\" já está corrigida para o conjunto de comparações; é ela que vale.",
    },
  },
  // What the segmentation, regression and anomaly forms (components/
  // SegmentationPanel.tsx, RegressionPanel.tsx, AnomalyPanel.tsx) have in common:
  // the training block, the transfer-learning block and the dataset basics. Model
  // names, metric names and config keys (ignore_index, backbone) read the same in
  // every language and are repeated in both dictionaries.
  taskPanel: {
    // The experiment-strategy selector; "Treino simples" and "K-Fold (CV)" are
    // `paramPanel.blocks`.
    sweep: "Sweep",
    replicates: "Réplicas",
    pretrained: "Pesos pré-treinados",
    replicatedComparison: "Comparação replicada",
    backbone: "Backbone",
    imageNet: "ImageNet",
    // The hint under "pretrained weights" in the segmentation and regression forms.
    transferHint: "backbone pré-treinado (torchvision)",
    training: {
      title: "Treinamento",
      epochs: "Épocas",
      batchSize: "Batch size",
      batchSizeHint: "qualquer inteiro",
      learningRate: "Learning rate",
      loss: "Loss",
      seed: "Seed",
      optimizer: "Otimizador",
      earlyStop: "Early stop",
      earlyStopHint: "paciência",
      deterministic: "Determinístico",
      deterministicHint: "reprodutível",
    },
    transfer: {
      title: "Transfer learning",
      mode: "Modo",
      full: "Completo",
      featureExtraction: "Feature extr.",
      fineTuning: "Fine-tuning",
      backboneLr: "Backbone LR ×",
      backboneLrHint: "LR do backbone = LR × isto",
    },
    dataset: {
      baseDir: "Pasta base",
      baseDirHint: "raiz do dataset",
      browse: "📁 Escolher",
      imageSize: "Image size",
      trainSplit: "Split de treino",
      valSplit: "Split de validação",
      testSplit: "Split de teste",
      optional: "opcional",
      imagesSubdir: "Subpasta de imagens",
    },
  },
  // The segmentation form (components/SegmentationPanel.tsx).
  segmentationPanel: {
    namePlaceholder: "segmentation_001",
    // The metric the sweep and the replicates rank by.
    pixelAcc: "Pixel acc.",
    // `ignore_index` is the config key; `maxClass` is the highest real class id.
    ignoreIndexCollision: (index: number, maxClass: number) =>
      `ignore_index (${index}) colide com um id de classe real (0…${maxClass}). Use um valor fora desse intervalo (ex. 255 ou -1).`,
    model: {
      title: "Modelo · segmentação",
      architecture: "Arquitetura",
      architectureHint: "dense head",
      numClasses: "Nº de classes",
      numClassesHint: "inclui fundo",
      pretrainedHint: "backbone ImageNet",
    },
    lossHint: "por pixel (CE) ou sobreposição (Dice)",
    dataset: {
      title: "Dataset (imagens + máscaras)",
      baseDirPlaceholder: "…/dataset (train/{images,masks}, val/…)",
      imagesSubdirHint: "por split",
      masksSubdir: "Subpasta de máscaras",
      masksSubdirHint: "PNG · id por pixel",
      ignoreIndex: "ignore_index",
      ignoreIndexHint: "pixels void",
    },
  },
  // The regression form (components/RegressionPanel.tsx).
  regressionPanel: {
    namePlaceholder: "regression_001",
    model: {
      title: "Modelo · regressão",
      backboneHint: "CNN ou transformer",
      numTargets: "Nº de alvos",
      numTargetsHint: "derivado das colunas-alvo",
    },
    lossHint: "critério",
    dataset: {
      title: "Dataset (CSV manifest)",
      baseDirPlaceholder: "…/dataset (train.csv, val.csv, images/)",
      imagesDirHint: "relativa à base",
      imageColumn: "Coluna da imagem",
      imageColumnHint: "cabeçalho do CSV",
      targetColumns: "Colunas-alvo",
      targetColumnsPlaceholder: "target  ou  x,y,z",
      targetColumnsHint: "separadas por vírgula",
      trainCsv: "CSV de treino",
      valCsv: "CSV de validação",
      testCsv: "CSV de teste",
    },
  },
  // The anomaly-detection form (components/AnomalyPanel.tsx).
  anomalyPanel: {
    namePlaceholder: "anomaly_001",
    // The image-level F1 the comparison and the replicates can rank by.
    imageF1: "F1 (imagem)",
    compareLabel: "Comparar arquiteturas",
    // Anomaly has no labelled validation split, so the comparison reads the
    // test set: it reports, it does not pick a model (ADR-131).
    compareNote:
      "Treina cada arquitetura com a mesma config e mede todas no conjunto de teste. É um relatório comparativo, não uma seleção: a anomalia não tem validação rotulada, e escolher o modelo pelo teste deixaria o número otimista. Para afirmar que uma é melhor, rode réplicas de cada uma.",
    model: {
      title: "Modelo · anomalia",
      method: "Método",
      methodHint: "abordagem",
      backboneHint: "extrator congelado",
      coresetRatio: "Coreset ratio",
      coresetRatioHint: "subamostra do banco",
      pretrainedBackbone: "Backbone pré-treinado",
      latentDim: "Latent dim",
      latentDimHint: "gargalo do autoencoder",
    },
    epochsHint: "ignoradas no PatchCore",
    threshold: "Threshold %ile",
    thresholdHint: "corte sobre scores normais",
    dataset: {
      title: "Dataset (MVTec · normal-only no treino)",
      baseDirPlaceholder: "…/categoria (train/good, test/good, test/<defeito>)",
      normalDir: "Subpasta normal",
      normalDirHint: "label 0 (ex. good)",
    },
  },
  // The one-shot dataset download (components/DatasetDownloadCard.tsx). Provider
  // names, the Kaggle token format and the example dataset ids stay as they are
  // in both languages; the sentences that carry them are whole strings.
  datasetDownload: {
    title: "Baixar dataset (online → sua pasta de datasets)",
    cancel: "cancelar",
    open: "+ baixar dataset",
    provider: "Provedor",
    torchvision: {
      dataset: "Dataset",
      datasetHint: "built-in",
      limit: "Limite por classe",
      limitPlaceholder: "vazio = tudo",
      limitHint: "opcional",
    },
    roboflow: {
      dataset: "Dataset ou URL",
      datasetPlaceholder: "workspace/projeto — ou cole a URL",
      version: "Versão",
      apiKey: "API key",
      apiKeyHint: "app.roboflow.com → Settings → API Keys",
      format: "Formato",
      formatPlaceholder: "folder",
      formatHint: "folder p/ classificação",
    },
    kaggle: {
      dataset: "Dataset (owner/slug)",
      datasetPlaceholder: "zalando-research/fashionmnist",
      token: "API token",
      tokenPlaceholder: "KGAT_…",
      tokenHint: "kaggle.com → Settings → API → Create New Token",
    },
    huggingface: {
      dataset: "Dataset (id do HF Hub)",
      datasetPlaceholder: "owner/dataset",
      token: "Token",
      tokenHint: "opcional — só para datasets privados",
    },
    outDir: "Pasta de saída",
    outDirPlaceholder: "…/datasets/baixado",
    outDirHint: "onde gravar",
    browse: "📁 Escolher",
    download: "▶ Baixar",
    downloading: "Baixando…",
    needDatasetAndFolder: "Informe o dataset e a pasta de saída.",
    downloadingWait: "Baixando… (pode demorar)",
    done: (images: number, dir: string) => `${images} ${images === 1 ? "imagem" : "imagens"} em ${dir}`,
    failed: "Falha no download.",
    classes: (n: number) => ` · ${n} ${n === 1 ? "classe" : "classes"}`,
  },
  // A provider key you type once (components/CredentialField.tsx). The key
  // itself is never shown: a saved one appears masked.
  credentialField: {
    typeFirst: "Digite a chave antes de salvar.",
    saved: "Salva — não precisa digitar de novo.",
    saveFailed: "Falha ao salvar.",
    removed: "Chave removida deste computador.",
    removeFailed: "Falha ao remover.",
    savedPlaceholder: (masked: string) => `salva: ${masked}`,
    savedHint: "deixe em branco para usar a salva",
    replace: "↻ Substituir",
    save: "💾 Salvar",
    forget: "Esquecer",
  },
  // The dataset folder input with the split pickers (components/DatasetPicker.tsx).
  datasetPicker: {
    analyzing: "Analisando subpastas…",
    detectFailed: "Falha ao detectar splits do dataset.",
    opening: "Abrindo seletor nativo do sistema…",
    cancelled: "Seleção cancelada.",
    picked: (path: string) => `Pasta selecionada: ${path}`,
    pickFailed: "Falha ao abrir o seletor de pastas.",
    baseDir: "Pasta base do dataset",
    baseDirPlaceholder: "ex: C:/datasets/coffee  ou  /home/user/data",
    baseDirHint: "Pasta raiz que contém treino, validação e teste.",
    browseTitle: "Abrir seletor nativo do sistema (retorna o caminho absoluto)",
    browse: "📁 Escolher pasta",
    trainSubdir: "Subpasta treino",
    valSubdir: "Subpasta validação",
    testSubdir: "Subpasta teste",
    // A subfolder typed by hand that the auto-detection did not list.
    manual: (value: string) => `${value} (manual)`,
  },
  // The panels' "use the sample dataset" button (ADR-117).
  sampleDataset: {
    button: "usar dataset de exemplo",
    title: "Cria a pasta exemplo-<tarefa> na sua pasta de datasets (ou reaproveita) e preenche a pasta base",
    failed: (reason: string) => `Não foi possível criar o dataset de exemplo: ${reason}`,
  },
  // The pre-training overview of a classification dataset (components/DatasetStats.tsx).
  // Its split names, "missing", the imbalance flag and the sample strip title are
  // also used by the detection and task overviews below.
  datasetStats: {
    splits: {
      train: "treino",
      val: "validação",
      test: "teste",
    },
    missing: "ausente",
    imbalanced: "⚠ desbalanceado",
    samples: (split: string) => `// amostras (split: ${split}) — sanity-check de labels`,
    analyzing: "Analisando dataset…",
    noClasses: "Nenhuma classe encontrada.",
    classMap: "mapeamento (ImageFolder):",
    appliedBinaryTitle: "Detectado e aplicado ao config: task=binary, num_classes=1",
    appliedMulticlassTitle: (classes: number) =>
      `Detectado e aplicado ao config: task=multiclass, num_classes=${classes}`,
    appliedBinary: "binary aplicado",
    appliedMulticlass: (classes: number) => `multiclass · ${classes} aplicado`,
    distribution: "// distribuição do dataset",
    sampleAlt: (className: string) => `${className} sample`,
    noImages: "sem imagens",
  },
  // The YOLO dataset overview (components/DetectionDatasetStats.tsx).
  detectionDatasetStats: {
    noSplits: "Nenhum split YOLO encontrado (images/<split>).",
    classMap: "mapeamento (YOLO):",
    appliedTitle: (classes: number) => `Detectado e aplicado ao config: num_classes=${classes}`,
    applied: (classes: number) => `${classes} ${classes === 1 ? "classe aplicada" : "classes aplicadas"}`,
    exampleAlt: (className: string, n: number) => `${className} — exemplo ${n}`,
    distribution: "// distribuição de anotações (instâncias)",
    layoutTitle: "Layout YOLO detectado neste split",
    images: (n: number) => `${n} img`,
    boxes: (n: number) => `${n} ${n === 1 ? "caixa" : "caixas"}`,
    unlabeled: (n: number) => `${n} sem label`,
  },
  // The segmentation, anomaly and regression dataset overviews
  // (components/TaskDatasetStats.tsx). Counts and column names come from the
  // server; `ignore_index` and NEAREST are identifiers.
  taskDatasetStats: {
    // Shown only above 32 distinct ids, so the count is never 1: plural only.
    interpolated: (ids: number) =>
      `⚠ ${ids} ids distintos na amostra — as máscaras parecem interpoladas (anti-aliasing). Use máscaras com um id de classe por pixel (resample NEAREST).`,
    maskIds: "ids nas máscaras (amostra):",
    voidTitle: "provável ignore_index (void)",
    applyClasses: (n: number) => `🎯 aplicar ${n} ${n === 1 ? "classe" : "classes"}`,
    pairing: "// pareamento imagem ↔ máscara",
    pairs: (n: number) => `${n} ${n === 1 ? "par" : "pares"}`,
    pairCounts: (images: number, masks: number) => `${images} img · ${masks} másc`,
    unpaired: (images: number, masks: number) =>
      `⚠ ${images} img sem máscara · ${masks} másc sem img`,
    anomalyKicker: "// distribuição normal vs. anômalo",
    trainNormal: "treino (normal)",
    testNormal: "teste · normal",
    testAnomalous: "teste · anômalo",
    images: (n: number) => `${n} img`,
    missingTestDir: "pasta de teste ausente",
    regressionKicker: "// manifest & distribuição dos alvos",
    rows: (n: number) => `${n} ${n === 1 ? "linha" : "linhas"}`,
    missingColumns: (columns: string) => `⚠ colunas ausentes: ${columns}`,
    missingImages: (missing: number, checked: number) =>
      `⚠ ${missing}/${checked} ${missing === 1 ? "imagem não encontrada" : "imagens não encontradas"}`,
    // `μ` is the mean, `[min, max]` the range, `n` the number of values.
    target: (column: string, mean: string, min: string, max: string, n: number) =>
      `${column}: μ ${mean} · [${min}, ${max}] · n=${n}`,
  },
  // The preprocessing pipeline builder (components/PreprocessingPanel.tsx). The
  // filter names (Gaussian blur, Unsharp mask…) are the same in every language.
  preprocessing: {
    needBaseDir: "Defina uma pasta base antes de gerar preview.",
    kicker: "// pré-processamento (filtros)",
    active: (n: number) => `${n} filtro${n === 1 ? "" : "s"} ativo${n === 1 ? "" : "s"} no treino`,
    // Shown with the reason the section is disabled.
    kept: (n: number) =>
      n === 1
        ? "O filtro escolhido não se aplica a este treino; ele fica guardado e volta quando a seção estiver disponível."
        : `Os ${n} filtros escolhidos não se aplicam a este treino; eles ficam guardados e voltam quando a seção estiver disponível.`,
    activeTitle:
      "Estes filtros serão aplicados durante o treino, antes de augmentation e normalização",
    clearTitle: "Remover todos os filtros do pipeline",
    clear: "limpar",
    addFilter: "+ adicionar filtro",
    generating: "Gerando…",
    preview: "▶ Ver preview",
    empty: 'Pipeline vazio — clique em "+ adicionar filtro".',
    // Marks: **antes** is emphasised.
    emptyNote:
      "O pipeline configurado aqui roda **antes** de augmentation e normalização, em todos os splits (treino / val / teste).",
    original: "Original",
    final: "Final",
    moveUp: "Mover para cima",
    moveDown: "Mover para baixo",
    remove: "Remover",
  },
  // The augmentation preview strip (components/AugmentPreview.tsx).
  augmentPreview: {
    needBaseDir: "Defina a pasta base do dataset primeiro.",
    generating: "Gerando…",
    button: "🎲 preview de augmentation",
    active: "ativos:",
    noneActive: "nenhum aumento ativo — apenas resize",
    original: "original",
    variant: (n: number) => `variante ${n}`,
  },
  // Normalization and augmentation of the standalone task panels
  // (components/TransformsSection.tsx). The field names are `paramPanel.fieldLabels`.
  transforms: {
    image: "Imagem",
    normalizeHint: "R, G, B — aplicada a treino, validação e teste",
    augmentation: "Data augmentation",
    augmentToggle: "Augmentation",
    augmentHint: "só no treino; desligada, os valores abaixo ficam guardados",
    flipHint: "treino",
    rotationHint: "0 = desliga",
  },
  // The on/off button of every switch (components/controls/Toggle.tsx). The
  // button sets them in capitals.
  toggle: {
    on: "ATIVADO",
    off: "DESATIVADO",
  },
  // The five built-in tasks (types/tasks.ts): the tab name and the sentence under
  // the hero title. A researcher-defined task brings its own from the server.
  tasks: {
    classification: {
      label: "Classificação",
      description: "Categorize imagens em rótulos discretos",
    },
    detection: {
      label: "Detecção de Objeto",
      description: "Localize e classifique objetos com bounding boxes",
    },
    regression: {
      label: "Regressão",
      description: "Estime valores contínuos a partir das entradas",
    },
    segmentation: {
      label: "Segmentação",
      description: "Máscaras a nível de pixel para cada categoria",
    },
    anomaly: {
      label: "Anomalia",
      description: "Detecte defeitos treinando só com imagens normais",
    },
  },
  // The sub-line of each entry in the model dropdowns (lib/regression-models.ts,
  // lib/segmentation-models.ts, lib/anomaly-models.ts), keyed by model value. The
  // model names themselves are identifiers and stay in the code.
  regressionModels: {
    resnet18: "light · 11.7M",
    resnet34: "21.8M",
    resnet50: "imagenet · 25.6M",
    resnet101: "deep · 44.5M",
    efficientnet_b1: "eficiente · 7.8M",
    efficientnet_b7: "grande · 66M",
    vgg16: "clássico · 138M",
    vgg19: "144M",
    alexnet: "baseline · 61M",
    vit_b_16: "transformer · 86M",
    swin_t: "transformer · 28M",
    convnext_tiny: "moderno · 28M",
  },
  segmentationModels: {
    deeplabv3_resnet50: "imagenet · 42M",
    deeplabv3_resnet101: "deep · 61M",
    deeplabv3_mobilenet_v3_large: "leve · 11M",
    fcn_resnet50: "32.9M",
    fcn_resnet101: "51.9M",
    lraspp_mobilenet_v3_large: "mobile · 3.2M",
    unet: "clássico · 31M",
  },
  anomalyModels: {
    autoencoder: "reconstrução · treinável",
    patchcore: "memory bank · backbone",
    // The feature extractor PatchCore reads; ResNet-34 and ResNet-50 carry no note.
    backbones: {
      resnet18: "light",
      wide_resnet50_2: "patchcore padrão",
    },
  },
  // How a queued job is named (lib/queue-format.ts). The server sends the task and
  // the strategy as identifiers; a custom task shows as its own key.
  queueFormat: {
    strategies: {
      simple: "treino simples",
      kfold: "K-fold",
      transferLearning: "transfer learning",
      gridSearch: "grid search",
      randomSearch: "random search",
      sweep: "sweep",
      replicates: "réplicas",
      comparison: "comparação",
      replicatedComparison: "comparação replicada",
    },
  },
  // Why a candidate value of a grid-search axis is refused (lib/grid-axis.ts).
  gridAxis: {
    notAnOption: "fora das opções",
    invalidValue: "valor inválido",
    mustBeInteger: "precisa ser inteiro",
    mustBeAbove: (min: number) => `precisa ser > ${min}`,
    mustBeAtLeast: (min: number) => `precisa ser ≥ ${min}`,
    mustBePowerOfTwo: "precisa ser potência de 2",
  },
  // The tab title and the notification that announce a finished run
  // (lib/run-notify.ts). One line each: OS toasts truncate the rest.
  runNotify: {
    completedTitle: (label: string) => `Treino concluído — ${label}`,
    completedBody: "Abra o VisionForge para ver os resultados.",
    failedTitle: (label: string) => `Treino falhou — ${label}`,
    failedBody: "Abra o VisionForge para ver o erro.",
  },
  // The YAML import (lib/yaml-config.ts). `reason` of cannotRead/invalidFile
  // is either the browser's or the parser's own message (it stays as they
  // wrote it) or `notMapping`.
  yamlConfig: {
    cannotRead: (reason: string) => `Não foi possível ler o arquivo YAML: ${reason}`,
    invalidFile: (reason: string) => `Arquivo YAML inválido: ${reason}`,
    notMapping:
      "o conteúdo deve ser um mapeamento (chave: valor), não um valor solto nem uma lista.",
    expectedObject: "Esperado um objeto.",
    expectedArray: "Esperada uma lista.",
    requiredMissing: "Campo obrigatório ausente.",
    mustBeOneOf: (options: string) => `Deve ser um destes: ${options}.`,
    expectedBoolean: "Esperado um booleano.",
    expectedInteger: "Esperado um inteiro.",
    expectedNumber: "Esperado um número.",
    expectedString: "Esperado um texto.",
  },
  // Whether two runs saw the same data (lib/dataset-identity.ts); only the
  // "cannot tell" answers carry a reason.
  datasetIdentity: {
    noFingerprint: "um dos runs não tem fingerprint (anterior a 26/07/2026)",
    differentMethod: "os dois runs usaram método diferente",
  },
  // The tab description of a researcher-defined task that declared none
  // (lib/custom-tasks.ts).
  customTasks: {
    fallbackDescription: "Tarefa definida pelo pesquisador",
  },
  // Why an explicit seed list is refused (lib/replicates-form.ts).
  replicatesForm: {
    needTwoSeeds: "informe pelo menos 2 seeds",
    duplicateSeeds: "seeds duplicadas",
  },
  // Why the replicated comparison cannot run yet (lib/replicated-comparison-form.ts).
  replicatedComparisonForm: {
    needPath: "informe o campo que as variantes mudam",
    outputPath: "campos de output.* não podem variar: todas as variantes gravariam no mesmo lugar",
    needValue: "informe pelo menos 1 valor além do formulário (2 variantes)",
    tooManyValues: "no máximo 3 valores além do formulário (4 variantes)",
    duplicateValues: "valores repetidos",
    tooManySeeds: (max: number) => `no máximo ${max} seeds`,
  },
  // The run hook's messages and the breadcrumb that names a field in a validation
  // error, "Treinamento › Learning Rate" (hooks/useExperiment.ts). Filter names in
  // the breadcrumb are technical and stay in the code.
  experiment: {
    failedNoDetail: "O experimento falhou sem mensagem detalhada.",
    connectionLost: "Conexão com o servidor perdida durante o polling.",
    validationFailed: (n: number) =>
      n === 1
        ? "1 campo com erro de validação. Confira o destaque no formulário."
        : `${n} campos com erro de validação. Confira os destaques no formulário.`,
    unexpected: (message: string) => `Erro inesperado: ${message}`,
    unknown: "Erro desconhecido ao iniciar o experimento.",
    // Only the path segments the form has no label for: the form's own names
    // (`paramPanel.sectionLabels`/`fieldLabels`) word the rest of a path, so an
    // error calls a field what the field is called.
    sections: {
      preprocessing: "Pré-processamento",
      steps: "Filtro",
      scheduler: "Scheduler",
      device: "Dispositivo",
    },
  },
  // The card every task panel opens with (components/ExperimentHeader.tsx): the
  // experiment name, the YAML round trip and the strategy selector. The strategy
  // names themselves are `paramPanel.blocks.simple`, `taskPanel.sweep` and
  // `taskPanel.replicates`.
  // The six-step configuration (components/StepShell.tsx, ADR-156).
  stepShell: {
    steps: {
      data: "Dados",
      strategy: "Estratégia",
      model: "Modelo",
      training: "Treinamento",
      image: "Imagem e aumento",
      review: "Revisão",
    },
    leads: {
      data: "De onde vêm as imagens e o que foi encontrado nelas.",
      strategy: "Quantos treinos rodar e como compará-los.",
      model: "O que treina e de onde parte.",
      training: "Quanto e como treinar; o resto fica em Avançado.",
      image: "Como cada imagem chega ao modelo, com preview.",
      review: "Confira, dê um nome e treine pela barra abaixo.",
    },
    status: {
      default: "padrão",
      changes: (n: number) => `${n} ${n === 1 ? "ajuste" : "ajustes"}`,
      missing: "falta",
      errors: (n: number) => `${n} ${n === 1 ? "erro" : "erros"}`,
    },
    stepLabel: (i: number, n: number) => `etapa ${i} de ${n}`,
    navLabel: "Etapas da configuração",
    prev: "← Anterior",
    next: "Próximo →",
    goReview: "Revisar →",
    groups: {
      mechanics: "// mecânica",
      schedule: "Schedule de LR",
      loss: "Pesos da loss",
      color: "Cor",
      geometry: "Geometria",
      composition: "Composição",
      other: "Outros",
    },
    transferLocked:
      "Transfer learning é um treino simples: o backend roda um bloco por vez. Volte a estratégia para Treino simples para ligá-lo.",
    review: {
      nameTitle: "Nome do experimento",
      nameHint: "sugerido a partir do dataset, modelo e épocas; edite à vontade",
      useSuggestion: "usar sugestão",
      trialNote: (keys: string) => `cada trial recebe no nome o valor de ${keys}`,
      edit: "editar",
      ready: "Tudo certo. O botão Treinar, na barra abaixo, está liberado.",
      blocked: "Falta escolher o dataset na etapa Dados para liberar o Treinar.",
      errorsTitle: "Problemas na última tentativa",
      noChanges: "valores padrão",
      lrPlan: {
        title: "Learning rate de cada trial",
        model: "modelo",
        optimizer: "otimizador",
        multiplier: "multiplicador",
        effectiveRate: "LR efetivo",
        perModel: "por modelo, veja abaixo",
        unavailable: "Não foi possível calcular o learning rate de cada trial.",
        combination: (architecture: string, optimizer: string, rate: number) =>
          `${architecture} com ${optimizer} a ${rate}: combinação sinalizada.`,
        // The evidence is one run at Adam 1e-3, not a run of this combination.
        measured: (facts: LrPlanEvidence) =>
          `Medido: ${facts.measuredOn} com Adam a 1e-3 ${
            facts.outcome === "collapse" ? "previu uma classe só" : "aprendeu pouco"
          } (accuracy ${facts.accuracy.toFixed(2)} em 4 classes).`,
        siblingNotMeasured: (architecture: string) => `${architecture} não foi medido.`,
        notMeasured: "Esta família não foi medida.",
      },
    },
  },
  experimentHeader: {
    title: "Experimento",
    nameLabel: "Nome do experimento",
    nameHint: "usado na pasta de saída e no histórico",
    exportTitle: "Exportar configuração atual como arquivo .yaml",
    exportYaml: "↓ Exportar YAML",
    importTitle: "Importar configuração a partir de um arquivo .yaml",
    importYaml: "↑ Importar YAML",
    imported: (file: string) => `✓ ${file} importado`,
    strategyTitle: "Estratégia de experimento",
    mode: "Modo",
    // What the selected strategy does, under the selector.
    hints: {
      simple: "um treino com a config abaixo (botão Treinar)",
      cv: "K folds sobre o treino → métricas fold a fold + média ± desvio",
      sweep: "grid / random / optuna sobre a config abaixo",
      replicates: "mesma config, N seeds → média ± IC 95%",
      compare: "uma run por arquitetura, mesma config → tabela comparativa",
      replicatedComparison: "2 a 4 variantes de um campo, mesmas seeds → teste pareado",
    },
  },
  // One sentence under a strategy selector saying when that strategy is the
  // right choice (components/WhenToUse.tsx). The selectors' own hints say what
  // each one does; these are for choosing.
  whenToUse: {
    label: "Quando usar",
    strategies: {
      simple:
        "No primeiro treino de um dataset, ou para acertar a config antes de gastar mais tempo.",
      cv: "Com dataset pequeno, em que uma única divisão de validação daria um número instável.",
      sweep:
        "Quando você ainda não sabe quais hiperparâmetros usar e quer que a busca teste por você.",
      grid: "Quando há poucos valores a testar e você quer ver todas as combinações.",
      random:
        "Quando o espaço é grande demais para testar tudo: sorteia um número fixo de configurações.",
      replicates:
        "Quando o número vai para um relatório ou artigo: dá média e intervalo, não um treino só.",
      compare: "Quando a dúvida é qual arquitetura serve melhor a este dataset.",
      replicatedComparison:
        "Quando você quer afirmar, com um teste estatístico, que uma variante é melhor que outra.",
    },
  },
  // The K-fold launcher (components/CvCard.tsx).
  cvCard: {
    title: "Cross-validation (K-fold)",
    description:
      "Divide as linhas de treino em K folds: cada fold treina um modelo novo em K-1 partes e avalia na parte restante (nunca augmentada). O split de teste não é usado.",
    folds: "Nº de folds",
    shuffle: "Shuffle",
    shuffleHint: "antes do split",
    foldSeed: "Seed do split",
    epochRule: "Época por fold",
    epochRuleHelp:
      "Qual época avalia cada fold. best fica com a de menor loss de validação no próprio fold, que depois a avalia: estimativa otimista. last avalia a última época, sem escolha feita no fold.",
    // K is at least 2 (the field's minimum), so "folds" is plural only.
    summary: (folds: number) => `${folds} folds · roda pelo botão abaixo`,
    unavailable: "K-Fold indisponível",
  },
  // The multi-seed launcher (components/ReplicatesCard.tsx).
  // The architecture comparison launcher (components/CompareModelsCard.tsx).
  compareModelsCard: {
    title: "Comparação de arquiteturas · relatório",
    metric: "Ordenar por",
    summary: (n: number) =>
      `${n} arquitetura${n === 1 ? "" : "s"} · roda pelo botão abaixo`,
    blocked: "Selecione pelo menos 2 arquiteturas para comparar.",
  },
  replicatesCard: {
    title: "Réplicas multi-seed · rigor estatístico",
    description:
      "Treina a mesma config N vezes sob seeds diferentes e agrega cada métrica em média ± IC 95% (t de Student). Um run único é uma amostra de uma distribuição — réplicas tornam o número defensável.",
    seeds: "Seeds",
    automatic: "Automáticas",
    explicit: "Explícitas",
    automaticHint: "consecutivas a partir do training.seed",
    explicitHint: "lista exata, reproduzível",
    count: "Nº de réplicas",
    seedList: "Seeds (vírgula)",
    seedCount: (n: number) => `${n} seeds`,
    headlineMetric: "Métrica destaque",
    summary: (seeds: number) =>
      `${seeds} seed${seeds === 1 ? "" : "s"} · roda pelo botão abaixo`,
    blocked: "Precisa de pelo menos 2 seeds válidas para rodar.",
  },
  // The paired comparison launcher (components/ReplicatedComparisonCard.tsx,
  // ADR-193). Wilcoxon, Holm and alpha are the statistics' own names.
  replicatedComparisonCard: {
    title: "Comparação replicada · teste pareado",
    // `paths` is the task's suggested dot-paths, joined with commas.
    description: (paths: string) =>
      `O formulário é a baseline. Escolha um campo (ex.: ${paths}) e de 1 a 3 outros valores para ele: cada variante treina nas mesmas seeds e cada par passa por um teste pareado (t ou Wilcoxon) com correção de Holm. A mesma seed nas duas variantes separa o efeito da mudança do ruído da seed.`,
    parameter: "Campo (dot-path)",
    values: "Outros valores (vírgula)",
    valuesPlaceholder: "0.0001, 0.01",
    valuesHint: "de 1 a 3",
    count: "Seeds por variante",
    cost: (variants: number, seeds: number, trainings: number) =>
      `Custo: ${variants} variante${variants === 1 ? "" : "s"} × ${seeds} seed${seeds === 1 ? "" : "s"} = ${trainings} treino${trainings === 1 ? "" : "s"}`,
    power: (seeds: number, floor: string, alpha: string) =>
      `Com ${seeds} seeds o Wilcoxon não retorna p abaixo de ${floor}, acima de alfa = ${alpha}: nenhuma diferença, por maior e mais consistente, sairá significativa. Use 6 seeds ou mais.`,
    summary: (trainings: number) =>
      `${trainings} treino${trainings === 1 ? "" : "s"} · roda pelo botão abaixo`,
  },
  // The hyperparameter sweep editor (components/SweepCard.tsx). Grid, Random and
  // Optuna are algorithm names; dot-paths and the model names in the placeholders
  // read the same in every language.
  sweepCard: {
    title: "Sweep de hiperparâmetros · modo avançado",
    // `paths` is the task's suggested dot-paths, joined with commas.
    description: (paths: string) =>
      `Varre hiperparâmetros por dot-path (ex.: ${paths}) e ranqueia pela métrica. Grid = produto cartesiano; Random = amostras; Optuna = busca TPE adaptativa.`,
    strategy: "Estratégia",
    presetTitle: "preset · arquiteturas → eixo model.name",
    compareArchitectures: (n: number) => `⇒ comparar ${n} arquitetura${n === 1 ? "" : "s"}`,
    parameter: "Parâmetro (dot-path)",
    values: "Valores (vírgula)",
    distribution: "Distribuição",
    kinds: {
      uniform: "Uniforme",
      logUniform: "Log-uniforme",
      choice: "Escolha",
    },
    options: "Opções (vírgula)",
    low: "low",
    high: "high",
    removeParameter: "Remover parâmetro",
    addParameter: "+ adicionar parâmetro",
    rankingMetric: "Métrica de ranking",
    trials: "Nº de trials",
    seed: "Seed",
    summary: (trials: number) =>
      `${trials} trial${trials === 1 ? "" : "s"} · roda pelo botão abaixo`,
    blocked: "Adicione um parâmetro com valores para varrer.",
  },
  // The generic form of a researcher-defined task (components/SchemaForm.tsx). The
  // fields' own titles and descriptions come from the task's schema and are shown
  // as written; only the card headings and the list hint are ours.
  schemaForm: {
    // Keys are the names of the blocks every custom task inherits.
    sections: {
      training: "Treinamento",
      data: "Dataset",
      transforms: "Aumentos & normalização",
      preprocessing: "Pré-processamento (filtros)",
      scheduler: "Learning-rate scheduler",
      output: "Saída",
      model: "Modelo",
    },
    taskParameters: "Parâmetros da tarefa",
    listHint: "valores separados por vírgula",
  },
  // The panel a researcher-defined task gets (components/CustomTaskPanel.tsx).
  customTaskPanel: {
    // Followed by the task key in bold, a colon and the server's reason.
    schemaLoadFailed: "Não foi possível carregar o schema de",
    // The path goes in backticks, for <Rich>.
    schemaLoadHint:
      "Verifique o arquivo em `user_tasks/` — um erro de import é registrado no log do servidor e a tarefa fica sem formulário.",
    loadingForm: (task: string) => `Carregando o formulário de ${task}…`,
  },
  // Hide or delete a researcher-defined task (components/CustomTaskManageCard.tsx).
  // Deleting removes the file the researcher wrote, so it asks for the key to be typed.
  customTaskManage: {
    heading: "// gerenciar esta task",
    close: "fechar",
    options: "⚙ opções",
    hideTitle: "Some com a aba; o arquivo continua em user_tasks/",
    hideTitleServer: "Some com a aba; o arquivo continua em Minhas tarefas, onde a aba pode ser restaurada",
    hide: "👁 Ocultar aba",
    hideNote: "reversível — o arquivo fica",
    hideFailed: "Falha ao ocultar.",
    delete: "🗑 Excluir do disco",
    deleteNote: "apaga o .py que você escreveu — sem desfazer",
    // The task's label goes in bold between these two, then its key in bold after them.
    confirmBefore: "Isto remove o arquivo de",
    confirmAfter: "do disco. Para confirmar, digite a chave da task:",
    typeKeyTitle: "Digite a chave exata para habilitar",
    confirmLabel: "Chave da tarefa para confirmar",
    deleting: "Excluindo…",
    deleteForever: "Excluir definitivamente",
    deleteFailed: "Falha ao excluir.",
  },
  // The run queue sheet (components/QueueOverlay.tsx). Task and strategy names are
  // `queueFormat`.
  queueOverlay: {
    readFailed: "Não foi possível ler a fila.",
    cancelFailed: "Não foi possível cancelar esse treino.",
    kicker: "// fila",
    title: "Treinos na fila",
    description:
      "Um treino por vez em cada fila: a desta máquina e a de cada conta do Colab, que rodam ao mesmo tempo. Submeta quantos quiser — eles rodam em ordem de envio, sozinhos.",
    emptyTitle: "A GPU está livre e nada está esperando.",
    emptyHint: "Envie um treino e, se enviar outro em seguida, ele aparece aqui.",
    position: (n: number) => `${n}º`,
    // One section per queue (ADR-163): this machine's and one per Colab account.
    laneLocal: "Local · esta máquina",
    laneColab: (account: string) => `Colab · ${account}`,
    laneEmpty: "nada aqui",
    // A job's origin, in its row.
    originLocal: "local",
    originColab: "Colab",
    running: "em execução",
    waiting: (waited: string) => `esperando ${waited}`,
    watch: "🔬 ver treino",
    removeTitle: "Remover da fila (não afeta treinos já iniciados)",
    // After `removeTitle`, on a shared server only (ADR-249).
    removeDeletesDataset:
      "Um dataset marcado para apagar, já usado por outro treino e mantido só para este, é apagado na hora.",
    stopTitle: "Interromper este treino (o trabalho já feito é mantido)",
    // The running row of a job whose `stop_at` is null (lib/run-control.ts).
    stopUnavailable:
      "Esta execução não aceita pedido de parada (uma tarefa própria que controla o próprio laço, por exemplo): ela segue até o fim.",
    // 409 from the server for a job the row offered to stop anyway.
    stopRefused:
      "O servidor recusou o pedido: esta execução não aceita parada e segue até o fim.",
    stop: "■ parar",
    remove: "🗑 remover",
  },
  // The live training sheet (components/TrainingOverlay.tsx). A failed run's error
  // text comes from the server and is shown as it wrote it; so is a phase label
  // other than the three below; the epoch and trial lines of the log are the
  // trainer's own vocabulary and read the same in every language. Grid and random
  // search are `paramPanel.blocks`.
  trainingOverlay: {
    blocks: {
      modelComparison: "Comparação de modelos",
      crossValidation: "K-Fold CV",
      replicates: "Réplicas multi-seed",
      replicatedComparison: "Comparação replicada",
    },
    // The three phases PatchCore reports, which the server labels in Portuguese
    // (lib/training-phase.ts maps them).
    phases: {
      extractingFeatures: "extraindo features",
      buildingBank: "montando o banco",
      scoring: "pontuando",
    },
    remoteStages: {
      allocated: (gpu: string) => `VM do Colab alocada (${gpu})`,
      kernelReady: "VM pronta para receber o job",
      driveMount: "montando o Google Drive na VM",
      driveConsentSent: "permissão do Drive enviada",
      driveMounted: "Google Drive montado",
      driveCopy: (files: string, seconds: string) =>
        `dataset copiado do Drive: ${files} arquivos em ${seconds} s`,
      retry: "o job não começou na VM; tentando de novo",
      install: (version: string) => `instalando o VisionForge ${version} na VM`,
      dataset: "preparando o dataset na VM",
      numClasses: (old: string, next: string) =>
        `num_classes ajustado de ${old} para ${next} pelas pastas do dataset`,
      train: (device: string) => `treinando (${device})`,
      pack: "empacotando o run",
      driveExport: "run salvo no Drive",
      driveExportFailed: (error: string) => `não foi possível salvar o run no Drive: ${error}`,
      download: "baixando o pacote do run",
      released: "VM do Colab liberada",
    },
    // The first two lines of the log.
    initializing: (runId: string) => `> inicializando runtime · ${runId}`,
    loadingDataset: "> carregando dataset…",
    trainingFailed: "treino falhou",
    trainingComplete: "treino concluído",
    queued: (task: string) => `na fila · ${task}`,
    training: (task: string) => `treinando · ${task}`,
    starting: "iniciando…",
    // `position` is the run's place in line and `queued` how many are waiting; both
    // may be missing.
    queuedNote: (position: number | undefined, queued: number | undefined) =>
      `${position ? `aguardando a GPU — ${position}º na fila` : "aguardando a GPU"}${
        typeof queued === "number" && queued > 1 ? ` · ${queued} submissões esperando` : ""
      }. O treino começa sozinho quando chegar a vez.`,
    // The same for a job in a Colab queue, which waits for its Google account's
    // previous job and not for this machine's GPU (ADR-163).
    queuedColabNote: (account: string, position: number | undefined) =>
      `${position ? `aguardando o Colab de ${account} — ${position}º na fila` : `aguardando o Colab de ${account}`}. O treino começa sozinho quando o anterior dessa conta terminar.`,
    // The Drive consent of a Colab job (ADR-164): each new runtime asks once.
    driveConsentTitle: "O Colab pede acesso ao seu Google Drive",
    driveConsentBody: (attempt: number, attempts: number) =>
      `Permita numa aba nova e volte para esta janela; o treino segue sozinho. Tentativa ${attempt} de ${attempts}.`,
    driveConsentOpen: "Permitir acesso ao Drive",
    driveConsentDone: "Já permiti",
    driveConsentSending: "Conferindo a permissão…",
    driveConsentError: "O servidor não recebeu a resposta. Tente \"Já permiti\" de novo.",
    // The status poll is not reaching the server; the run goes on there (ADR-133).
    reconnecting: "reconectando…",
    reconnectingNote: "O servidor não respondeu. Tentando de novo — o treino continua no servidor.",
    connectionLost: "sem conexão com o servidor",
    connectionLostNote:
      "Sem resposta há mais de 30 s. O treino pode estar seguindo no servidor; o painel volta a acompanhá-lo sozinho quando o servidor responder, e o Histórico mostra o resultado.",
    errorDetail: "Detalhe do erro",
    unknownError: "Erro desconhecido — verifique os logs do servidor.",
    // The same, as it reads in the log line.
    logUnknownError: "erro desconhecido",
    queueBanner: (block: string, runs: number | undefined) =>
      `⛓ bloco de treinos · ${block}${runs && runs > 1 ? ` · ${runs} runs` : ""}`,
    queueBannerBody:
      'Este bloco executa múltiplos treinos sequencialmente. A barra de progresso reflete o trial corrente; o resultado agregado aparece em "Ver resultados" ao final.',
    pipeline: (n: number) => `⚗ pipeline ativo · ${n} filtro${n === 1 ? "" : "s"}`,
    minimize: "Minimizar",
    viewResults: "↗ Ver resultados",
    // The stop control of a running job. The queue says where a job stops (`stop_at`,
    // lib/run-control.ts): the epoch of a run, the trial of a search, the fold of a
    // K-fold, the model of a comparison, the replicate of a set, the phase of PatchCore.
    // What is in flight finishes its epoch, nothing new starts, and the cut unit stays
    // out of the aggregate.
    stop: "■ Parar",
    stopTitle: "Parar a execução ao fim da época em andamento",
    stopTitlePhase:
      "Parar o PatchCore (a montagem do banco de memória não é interrompida no meio)",
    stopUnavailable:
      "Esta execução não aceita pedido de parada (uma tarefa própria que controla o próprio laço, por exemplo): ela segue até o fim.",
    // Asked before the stop is sent, by where the job stops.
    stopConfirm: {
      epoch:
        "Parar este treino? Ele termina a época em andamento e mantém o melhor checkpoint e o histórico até aqui. Se parar antes da última época, dá para retomar pelo Histórico.",
      trial:
        "Parar esta busca? O trial em andamento termina a época atual e nenhum outro começa. Esse trial cortado fica fora do ranking e os já concluídos ficam salvos. Uma busca interrompida não pode ser retomada.",
      fold:
        "Parar a validação cruzada? A dobra em andamento termina a época atual e nenhuma outra começa. A média e o desvio usam só as dobras concluídas; a dobra cortada fica de fora. Uma validação interrompida não pode ser retomada.",
      model:
        "Parar a comparação? O modelo em andamento termina a época atual e nenhum outro começa. O ranking usa só os modelos concluídos; o modelo cortado fica de fora. Uma comparação interrompida não pode ser retomada.",
      replicate:
        "Parar as réplicas? A réplica em andamento termina a época atual e nenhuma outra começa. A média e o intervalo usam só as réplicas concluídas; a réplica cortada fica de fora. Um conjunto interrompido não pode ser retomado.",
      phase:
        "Parar o PatchCore? Se ainda estiver na extração de features, nada é guardado. Se já estiver montando o banco de memória, ele termina, é salvo e a pontuação é pulada — dá para pontuar depois em “Testar em outro dataset” no Histórico.",
      vm: "Parar o treino no Colab? A VM é liberada na hora: a época em andamento se perde, e nada do que foi treinado lá volta para esta máquina por enquanto.",
    },
    // A researcher's own task. Never resumable from the History; and one that owns its
    // training loop (Level 2) has no epoch to stop at, so a trial or replicate in flight
    // runs to the end.
    stopConfirmCustom: {
      epoch:
        "Parar esta tarefa? Ela termina a época em andamento e mantém o que já foi treinado. Uma tarefa própria não pode ser retomada pelo Histórico.",
      trial:
        "Parar esta busca? Nenhum trial novo começa. O trial em andamento termina a época atual — ou vai até o fim, se a tarefa controla o próprio laço de treino. Um trial cortado fica fora do ranking e os já concluídos ficam salvos. Uma busca interrompida não pode ser retomada.",
      replicate:
        "Parar as réplicas? Nenhuma réplica nova começa. A réplica em andamento termina a época atual — ou vai até o fim, se a tarefa controla o próprio laço de treino. Uma réplica cortada fica fora da média e do intervalo, que usam só as concluídas. Um conjunto interrompido não pode ser retomado.",
    },
    stopConfirmYes: "Parar o treino",
    stopConfirmNo: "Continuar treinando",
    stopSending: "Parando…",
    stopRequested:
      "Parada pedida: a execução termina a época em andamento e nada novo começa.",
    stopRequestedPhase:
      "Parada pedida: o PatchCore para entre as etapas (um banco de memória em montagem termina antes).",
    stopFailed: "Não foi possível parar o treino.",
    // The server found no such job: it ended between the click and the request.
    stopAlreadyEnded: "O treino já tinha terminado quando o pedido chegou.",
    // 409: the job is running and its `stop_at` is null, so the server did not stop it.
    stopRefused:
      "O servidor recusou o pedido: esta execução não aceita parada e segue até o fim.",
    // Not offered yet: a custom task whose level only the queue knows, or an anomaly run
    // that has not shown whether it trains by epochs (PatchCore does not).
    stopUnconfirmed:
      "O botão Parar libera quando der para saber onde esta execução pode parar.",
    // Header, once a stopped run has ended; the status the server reports for it is still "completed".
    stopped: "Treino interrompido",
    // Before its first epoch there is no checkpoint to keep, so none is claimed.
    stoppedLog: (epoch: number | null, total: number | null) =>
      epoch === 0
        ? "interrompido antes da primeira época"
        : `interrompido${epoch !== null && total !== null ? ` na época ${epoch}/${total}` : ""} · melhor checkpoint mantido`,
    // A multi-unit job: how many units finished of the planned ones, and the cut one.
    stoppedUnitsLog: (
      unit: "trial" | "fold" | "model" | "replicate",
      finished: number,
      planned: number | null,
      stopped: number | null,
    ) => {
      const label = {
        trial: "trials concluídos",
        fold: "dobras concluídas",
        model: "modelos concluídos",
        replicate: "réplicas concluídas",
      }[unit];
      return `interrompido · ${label}: ${finished}${planned !== null ? `/${planned}` : ""}${stopped !== null && stopped > 0 ? ` · fora da agregação: ${stopped}` : ""}`;
    },
    stoppedPhaseLog: (bankKept: boolean): string =>
      bankKept
        ? "interrompido · banco de memória salvo, sem pontuação (pontue depois em “Testar em outro dataset”)"
        : "interrompido durante a extração · nada foi guardado",
    // The server says the run was not cut (`stopped: false`): the stop arrived too late
    // to change anything, or the run had ended on its own.
    stopTooLate: "> a parada não cortou nada: o treino terminou normalmente",
    // The job finished but its group run.json could not be written (ADR-278):
    // the report's `history_error`, as the server worded it.
    historyNotWritten: (reason: string) =>
      `> treino concluído, mas a entrada do Histórico não foi gravada: ${reason}`,
  },
  // The "Resultados" tab of the training sheet (components/LiveResults.tsx, ADR-160).
  // Shared line chart (components/ui/LineChart).
  chart: {
    epoch: (n: number) => `Época ${n}`,
    noValue: "—",
    best: "melhor",
    keyboardHint:
      "Use as setas esquerda e direita para ver o valor de cada época; Home e End vão ao início e ao fim; Esc limpa.",
  },
  liveResults: {
    tab: "Resultados",
    empty: "As curvas aparecem quando a primeira época terminar.",
    noEpochsPatchcore:
      "O PatchCore não treina por épocas: ele monta o banco de memória numa passada só. O resultado sai no fim.",
    best: (epoch: number, metric: string, value: string) =>
      `Melhor época: ${epoch} (${metric} ${value})`,
    bestShort: (epoch: number, metric: string, value: string) =>
      `época ${epoch} · ${metric} ${value}`,
    bestNote: "o checkpoint salvo é desta época",
    lossChart: "Loss",
    gradcamTitle: (epoch: number, best: boolean) =>
      `Grad-CAM da validação · época ${epoch}${best ? " · melhor até aqui" : ""}`,
    gradcamNote: "onde o modelo olhou para decidir; as mesmas imagens a cada vez",
    gradcamClass: (name: string, n: number) => `${name} · ${n} ${n === 1 ? "imagem" : "imagens"}`,
    gradcamCaption: (actual: string, predicted: string) =>
      actual === predicted ? `${actual} ✓` : `${actual} → lida como ${predicted}`,
    lrChart: "Learning rate",
    confusionTitle: (epoch: number) => `Matriz de confusão da validação · época ${epoch}`,
    confusionBestTitle: (epoch: number) =>
      `Matriz de confusão da validação · melhor época (${epoch})`,
    confusionLatestIsBest: (epoch: number) =>
      `Matriz de confusão da validação · época ${epoch} · a melhor até aqui`,
    f1Chart: "F1 macro da validação",
    recallChart: "Recall por classe na validação",
    recallOmitted: (shown: number, omitted: number) =>
      `As ${shown} classes com o menor recall agora; ${omitted} ${omitted === 1 ? "outra fica" : "outras ficam"} de fora.`,
    confusionAxes: "linhas: classe verdadeira · colunas: classe prevista",
    topTitle: (epoch: number) => `Confusões mais frequentes na validação · época ${epoch}`,
    topRow: (actual: string, predicted: string) => `${actual} lida como ${predicted}`,
    unitsTitle: "Treinos concluídos",
    changesCol: "O que muda",
    epochsCol: "Épocas",
    bestCol: "Melhor",
  },
  // The training sheet's tabs, and the run's figures and drawing on "Como funciona" (ADR-118).
  // Only the stage and the numbers are real; the caption says the motion is not.
  trainingStory: {
    tab: "Código ao vivo",
    logTab: "Log",
    tabsLabel: "Conteúdo da tela de treino",
    caption:
      "animação ilustrativa, em câmera lenta: só o estágio e os números são reais",
    figure: (family: string) => `Desenho ilustrativo de uma rede: ${family}`,
    // Read from the reported losses, never from the motion (ADR-119).
    overfitting: (since: number) =>
      `Sinal de overfitting: desde a época ${since}, a loss de validação sobe a cada época enquanto a de treino cai. O modelo pode estar decorando o treino em vez de aprender o que vale para imagens novas.`,
    // What each drawing is.
    families: {
      cnn: "rede convolucional (CNN)",
      transformer: "transformer: patches que prestam atenção uns nos outros",
      encoderDecoder: "codificador–decodificador, como a U-Net",
      detector: "detector: backbone, neck e cabeças que dão caixas",
      autoencoder: "autoencoder: comprime e reconstrói",
      patchcore: "PatchCore: extrator, banco de memória e pontuação",
    },
    numbers: {
      epoch: "época",
      epochOf: (epoch: number, total: number | null) =>
        total === null ? `${epoch}` : `${epoch}/${total}`,
      trainLoss: "loss de treino",
      valLoss: "loss de validação",
      phase: "fase",
      metrics: {
        accuracy: "acurácia",
        map50: "mAP50",
        r2: "R²",
        miou: "mIoU",
        auroc: "AUROC",
        primary: "métrica principal",
      },
    },
    // The unit of a job made of several trainings.
    units: {
      trial: (index: number, total: number) => `trial ${index}/${total}`,
      fold: (index: number, total: number) => `dobra ${index}/${total}`,
      model: (index: number, total: number) => `modelo ${index}/${total}`,
      replicate: (index: number, total: number) => `réplica ${index}/${total}`,
    },
  },
  // Side-by-side comparison of two or more runs (components/CompareRunsPanel.tsx).
  compareRuns: {
    back: "← histórico",
    // A comparison needs at least two runs, so "runs" is plural only.
    comparing: (n: number) => `Comparando ${n} runs`,
    loading: "carregando runs…",
    loadFailed: "Falha ao carregar runs.",
    // Whether the runs saw the same data; the reason of an unverifiable pair is
    // `datasetIdentity`.
    verdict: {
      same: "mesmos dados",
      different: "dados diferentes",
      unknown: "não verificável",
    },
    metric: "Métrica",
    device: "Dispositivo",
    field: "Campo",
    // Keys are the backend's metric names, of every task (lib/compare-metrics.ts
    // says which task lists which). "(teste)" is the held-out split, "(val)" the
    // validation score at the best epoch — all a detection run has.
    metrics: {
      best_val_loss: "Melhor val loss",
      best_epoch: "Melhor época",
      total_epochs: "Total de epochs",
      test_accuracy: "Acurácia (teste)",
      test_f1: "F1 (teste)",
      test_precision: "Precisão (teste)",
      test_recall: "Recall (teste)",
      test_auc_roc: "AUC-ROC (teste)",
      map50_95: "mAP@50-95 (val)",
      map50: "mAP@50 (val)",
      precision: "Precisão (val)",
      recall: "Recall (val)",
      test_r2: "R² (teste)",
      test_rmse: "RMSE (teste)",
      test_mae: "MAE (teste)",
      r2: "R² (val)",
      rmse: "RMSE (val)",
      mae: "MAE (val)",
      test_miou: "mIoU (teste)",
      test_dice: "Dice (teste)",
      test_pixel_acc: "Acurácia de pixel (teste)",
      val_miou: "mIoU (val)",
      val_dice: "Dice (val)",
      val_pixel_acc: "Acurácia de pixel (val)",
      miou: "mIoU (val)",
      dice: "Dice (val)",
      pixel_acc: "Acurácia de pixel (val)",
      test_auroc: "AUROC (teste)",
      test_image_f1: "F1 da imagem (teste)",
      test_threshold: "Limiar de decisão (teste)",
      // A anomalia não tem split de validação: o treino pontua cada época no
      // split de teste (core/anomaly_trainer.py), então estes três não são "(val)".
      auroc: "AUROC (melhor época)",
      image_f1: "F1 da imagem (melhor época)",
      threshold: "Limiar de decisão (melhor época)",
      best_auroc: "Melhor AUROC",
      // Só o detalhe da execução mostra estes; a comparação não os lista.
      mse: "MSE (val)",
      test_mse: "MSE (teste)",
      best_val_miou: "Melhor mIoU (val)",
    },
    // Which way a metric improves, beside its name; and what the marked cell of a
    // row is. The mark describes the numbers: it is not a verdict on the runs.
    direction: {
      higher: "maior é melhor",
      lower: "menor é melhor",
    },
    extreme: {
      highest: "maior valor",
      lowest: "menor valor",
    },
    // Under the metric table when it marks a highest or lowest value (lib/compare-seeds.ts).
    seedNote: {
      "single-seed":
        "Cada run tem uma seed só: a diferença entre elas pode ser variação de seed. Para afirmar uma diferença, rode réplicas com várias seeds.",
      // When some of the compared runs are replicate groups, whose cells carry their own interval.
      "single-seed-mixed":
        "Os runs que não são médias de réplicas têm uma seed só: uma diferença em que esses runs entram pode ser variação de seed. Para afirmar uma diferença, rode réplicas com várias seeds.",
    },
    // A replicate group in the comparison: its cell is a mean over seeds, with the interval the report gave.
    group: {
      tag: (n: number) => `média de ${n} ${n === 1 ? "seed" : "seeds"}`,
      cellTitle: (n: number, low: string | null, high: string | null) =>
        low !== null && high !== null
          ? `média de ${n} seeds · IC 95%: [${low}, ${high}]`
          : `média de ${n} ${n === 1 ? "seed" : "seeds"} · sem IC (uma seed só)`,
      noCell:
        "Uma comparação replicada não tem um valor só para esta linha: abra o grupo para ver cada variante e os testes pareados.",
    },
    // Shown instead of the comparison when the selected runs are of different tasks.
    mixedTasks: {
      title: "Tarefas diferentes numa só comparação",
      body: "Métricas de tarefas diferentes não se comparam: o mAP de uma detecção e o R² de uma regressão não medem a mesma coisa nem estão na mesma escala. Volte ao histórico e selecione runs da mesma tarefa.",
    },
    configDiffTitle: "// diff de configuração (células destacadas = diferentes da 1ª run)",
    // The rows of the configuration table.
    config: {
      architecture: "Arquitetura",
      numClasses: "Num classes",
      pretrained: "Pretrained",
      task: "Task",
      learningRate: "Learning rate",
      optimizer: "Optimizer",
      batchSize: "Batch size",
      epochsMax: "Epochs (max)",
      weightDecay: "Weight decay",
      seed: "Seed",
      mixedPrecision: "Mixed precision",
      scheduler: "Scheduler",
      imageSize: "Image size",
      horizontalFlip: "Horizontal flip",
      rotation: "Rotation (°)",
      colorJitter: "Color jitter",
      preprocessing: "Preprocessing",
    },
    preprocessingTitle: "// pipelines de pré-processamento",
    noPreprocessing: "sem pré-processamento",
    // The epoch curves under the tables (lib/compare-curves.ts says which task draws which).
    curvePicker: "Curvas",
    curveTitle: (label: string) => `${label} × epoch`,
    // Runs with no per-epoch history are left out of the chart. A replicate set is the
    // usual case: it keeps the mean over its seeds, each seed keeps its own epochs.
    noCurves: (names: string, replicates: boolean) =>
      `Sem curva por epoch, ficam fora do gráfico: ${names}.` +
      (replicates
        ? " Um conjunto de réplicas guarda a média das seeds, não o histórico de cada epoch: abra uma das seeds para ver a curva."
        : ""),
    // Keys are the names in run.json `history`, of every task.
    curves: {
      train_loss: "Loss de treino",
      train_accuracy: "Acurácia de treino",
      val_loss: "Val loss",
      val_accuracy: "Val accuracy",
      map50_95: "Val mAP@50-95",
      map50: "Val mAP@50",
      precision: "Val precisão",
      recall: "Val recall",
      box_loss: "Val box loss",
      val_box_loss: "Val box loss",
      train_box_loss: "Box loss de treino",
      train_cls_loss: "Cls loss de treino",
      train_dfl_loss: "DFL loss de treino",
      val_cls_loss: "Val cls loss",
      val_dfl_loss: "Val DFL loss",
      val_r2: "Val R²",
      val_rmse: "Val RMSE",
      val_mae: "Val MAE",
      val_mse: "Val MSE",
      val_miou: "Val mIoU",
      val_dice: "Val Dice",
      val_pixel_acc: "Val acurácia de pixel",
      // A anomalia pontua cada época no split de teste: o AUROC se chama `test_auroc`
      // desde o ADR-241; o F1 ainda vem do backend com o prefixo `val_`.
      test_auroc: "AUROC (teste)",
      val_image_f1: "F1 da imagem (teste)",
      val_threshold: "Limiar de decisão",
    },
  },
  // The first-run guide (components/GuidedTour.tsx). The steps are `tour`.
  // A tela "Começando do zero" (ADR-207): para quem nunca treinou um modelo.
  // Um capítulo por conceito, na ordem de lib/learn.ts; cada um tem um título,
  // parágrafos e, quando ajuda, os termos novos em uma linha cada.
  learn: {
    menuTitle: "Começando do zero",
    menuSummary:
      "Para quem nunca treinou um modelo: os conceitos com figuras e um treino de verdade para assistir.",
    inviteLink: "Nunca treinei um modelo: começar do zero",
    eyebrow: "guia · começando do zero",
    title: "Treinar um modelo, do zero",
    lead: "Você não precisa programar nem conhecer a área para chegar ao fim desta página. Ela explica o que um treino faz, o que cada tela pede e o que os números do resultado querem dizer. São uns dez minutos de leitura.",
    close: "Fechar",
    closeTitle: "Fechar o guia (Esc)",
    railLabel: "Capítulos",
    chapterOf: (n: number, total: number) => `${n} de ${total}`,
    termsLabel: "em uma linha",
    illustrative: "Figura ilustrativa: os números não vêm de um treino.",
    opensOutside: "abre no navegador",
    chapters: {
      idea: {
        title: "O que é treinar um modelo",
        body: [
          "Um modelo de visão computacional é um programa que recebe uma imagem e devolve uma resposta: de que classe ela é, onde estão os objetos, quanto vale uma medida. Ninguém escreve as regras dessa resposta. O modelo começa com milhões de números ajustáveis, os pesos, e aprende as regras com exemplos.",
          "Treinar é repetir três passos. O modelo vê algumas imagens e arrisca uma resposta. Uma conta, a função de perda, mede o tamanho do erro. O erro volta pelo modelo e corrige um pouco cada peso. Depois de milhares de repetições, as respostas melhoram.",
        ],
        figureLabel: "Desenho de uma rede: as imagens entram, a resposta sai e a correção volta",
        legend: { data: "imagens indo", gradient: "correção voltando", validation: "validação" },
        caption:
          "É o mesmo desenho que a aba Código ao vivo mostra durante um treino. O ponto cheio são as imagens indo, o anel é a correção voltando e o losango é a validação.",
        terms: [
          ["peso", "um dos números que o treino ajusta; um modelo tem milhões."],
          ["perda (loss)", "o tamanho do erro numa leva de imagens; o treino tenta diminuí-la."],
          ["gradiente", "a direção em que cada peso deve mudar para o erro cair."],
        ],
      },
      data: {
        title: "Os dados: exemplos com a resposta certa",
        body: [
          "Para classificar, o dataset é uma pasta com uma subpasta por classe: as imagens de cada classe ficam na subpasta que leva o nome dela. É assim que o VisionForge sabe a resposta certa de cada imagem.",
          "As imagens são divididas em três partes que nunca se misturam. O treino é o que o modelo estuda. A validação é uma prova ao fim de cada época, para ver se ele está aprendendo. O teste é a prova final, com imagens que ele nunca viu, usada uma vez só.",
          "Na etapa Dados você aponta a pasta, e o VisionForge mostra as divisões e as classes que encontrou. Se ainda não tem imagens, o botão “usar dataset de exemplo” cria um conjunto pequeno para o primeiro treino.",
        ],
        figureLabel: "Quarenta imagens divididas em treino, validação e teste",
        parts: { train: "treino", val: "validação", test: "teste" },
        partNotes: {
          train: "o modelo estuda",
          val: "prova a cada época",
          test: "prova final",
        },
        caption: "Uma divisão comum: 70% para o treino, 15% para a validação e 15% para o teste.",
        screenAlt: "Etapa Dados da classificação com o dataset de exemplo carregado",
        screenCaption: "A etapa Dados, com o dataset de exemplo: três divisões e duas classes encontradas.",
        terms: [
          ["dataset", "o conjunto de imagens, com a resposta certa de cada uma."],
          ["classe", "uma das respostas possíveis, como “gato” ou “defeito”."],
          ["divisão (split)", "cada uma das partes: treino, validação e teste."],
        ],
      },
      loop: {
        title: "Épocas, lotes e taxa de aprendizado",
        body: [
          "O modelo não vê todas as imagens de uma vez. Ele recebe um lote (batch) por vez, por exemplo 32 imagens, corrige os pesos e passa ao lote seguinte. Quando todos os lotes do treino passaram, terminou uma época. Um treino tem várias épocas: o modelo revê as mesmas imagens e erra menos a cada volta.",
          "A taxa de aprendizado (learning rate) é o tamanho de cada correção, e é o número que mais muda o resultado. Pequena demais, o treino anda devagar. Grande demais, as correções passam do ponto e o erro não assenta.",
          "Na etapa Treinamento esses campos aparecem primeiro: épocas, tamanho do batch e taxa de aprendizado. Os outros já vêm com valores que funcionam e ficam recolhidos em “avançado”.",
        ],
        figureLabel: "Uma época: os lotes de imagens passam pelo modelo, um de cada vez",
        batch: (n: number) => `lote ${n}`,
        epochDone: "passaram todos: 1 época",
        caption: "Cada lote corrige os pesos uma vez. Uma época é uma passada por todos os lotes.",
        terms: [
          ["lote (batch)", "as imagens que o modelo vê antes de cada correção."],
          ["época", "uma passada completa pelas imagens de treino."],
          ["taxa de aprendizado", "o tamanho de cada correção nos pesos."],
        ],
      },
      curves: {
        title: "Ler as curvas: aprender ou decorar",
        body: [
          "Durante o treino o VisionForge desenha a perda de cada época em duas curvas: a do treino e a da validação. As duas devem cair. Troque a taxa de aprendizado na figura e veja o que muda.",
          "É para isso que a validação existe: ela mostra o momento em que estudar mais deixa de ajudar. O VisionForge guarda os pesos da melhor época na validação, não os da última.",
        ],
        figureLabel: "Curvas de perda do treino e da validação por época",
        rateLabel: "taxa de aprendizado",
        rates: { low: "baixa", good: "adequada", high: "alta" },
        train: "treino",
        val: "validação",
        epochAxis: "época",
        lossAxis: "perda",
        best: (epoch: number) => `melhor época: ${epoch}`,
        notes: {
          low: "Taxa baixa: as duas curvas caem, mas devagar. Trinta épocas não bastaram.",
          good: (epoch: number) =>
            `Taxa adequada: o erro cai rápido. Depois da época ${epoch} a validação volta a subir enquanto o treino continua caindo. O modelo começou a decorar as imagens de treino, o que se chama overfitting. Os pesos guardados são os da época ${epoch}.`,
          high: "Taxa alta: o erro pula de um lado para o outro e não assenta.",
        },
        terms: [
          ["overfitting", "o modelo decora o treino e piora nas imagens que não viu."],
          ["melhor época", "a de menor perda na validação; é dela que os pesos são guardados."],
        ],
      },
      result: {
        title: "O resultado: quanto o modelo acerta",
        body: [
          "Terminado o treino, o modelo é medido no teste. A acurácia é a fração de imagens que ele acertou. A matriz de confusão abre esse número: cada linha é a classe verdadeira e cada coluna é a classe que o modelo respondeu. A diagonal são os acertos; fora dela, cada célula diz qual classe foi confundida com qual.",
          "Um número sozinho pode ser sorte. O treino parte de pesos sorteados, e a seed fixa esse sorteio. Mudar a seed muda um pouco o resultado. Para saber quanto, a estratégia Réplicas repete o treino com várias seeds e dá a média com um intervalo de confiança.",
          "Cada tarefa tem a sua métrica: acurácia na classificação, mAP na detecção, mIoU na segmentação, R² na regressão e AUROC na anomalia. A ideia é sempre a mesma: medir em imagens que o modelo não viu.",
        ],
        figureLabel: "Matriz de confusão de três classes em 60 imagens de teste",
        trueAxis: "classe verdadeira",
        predictedAxis: "classe prevista",
        classes: ["A", "B", "C"],
        accuracy: (correct: number, total: number, percent: string) =>
          `${correct} acertos em ${total} imagens: acurácia de ${percent}`,
        caption: "A diagonal são os acertos. A classe B foi confundida com C duas vezes e com A outras duas.",
        screenAlt: "Resultado de uma execução no Histórico, com métricas e curvas por época",
        screenCaption: "O resultado de um treino no Histórico: métricas no topo e as curvas por época.",
        terms: [
          ["acurácia", "a fração de imagens em que o modelo acertou."],
          ["seed", "o número que fixa os sorteios do treino, para ele poder ser repetido."],
          ["métrica", "a conta que resume o resultado; cada tarefa tem a sua."],
        ],
      },
      watch: {
        title: "Veja um treino acontecer",
        body: [
          "A gravação mostra um treino real de oito épocas no dataset de exemplo, na CPU, da etapa Revisão ao resultado. A barra avança a cada época, o log mostra a perda caindo, e no fim o resultado abre no Histórico.",
          "O próximo passo é fazer o seu. O guia Primeiro treino acompanha cada clique na própria tela, com o dataset de exemplo, e leva poucos minutos.",
        ],
        filmAlt: "Gravação de um treino de oito épocas, do clique em Treinar ao resultado",
        filmCaption: "Um treino de verdade, gravado nesta interface. A gravação pula os intervalos entre os quadros.",
        start: "Fazer o primeiro treino guiado",
      },
      stack: {
        title: "O que roda por trás",
        body: [
          "O VisionForge não tem um treino próprio escondido: ele organiza bibliotecas abertas que a área inteira usa, e a aba Código ao vivo mostra o código que está rodando. Vale conhecer cada uma pelo nome.",
        ],
        items: {
          pytorch: "A biblioteca de redes neurais em que todo modelo aqui é treinado.",
          torchvision: "Arquiteturas prontas, pesos pré-treinados e transformações de imagem.",
          timm: "Centenas de arquiteturas a mais, escolhidas pelo nome.",
          ultralytics: "YOLO e RT-DETR para detecção de objetos. Vem instalado com o VisionForge (AGPL-3.0).",
          sklearn: "As métricas do resultado e a divisão do K-fold.",
          optuna: "A busca guiada de hiperparâmetros.",
          onnx: "Roda o modelo exportado em ONNX, fora do PyTorch.",
          fastapi: "O servidor local com que esta interface conversa.",
          react: "A interface que você está usando.",
          pydantic: "Confere a configuração antes de o treino começar.",
        },
      },
      more: {
        title: "Para aprender mais",
        body: [
          "Esta página dá o vocabulário. Para entender a área de verdade, estes materiais são gratuitos e muito usados em cursos.",
        ],
        resourcesTitle: "Cursos e livros",
        resources: {
          d2lPt: "Livro aberto com teoria e código lado a lado. Em português.",
          crashCourse: "Curso introdutório do Google, com exercícios. Em português.",
          threeBlue: "Vídeos com animações de como uma rede neural aprende. Em inglês.",
          fastai: "Curso prático: você treina um modelo já na primeira aula. Em inglês.",
          cs231n: "O curso de Stanford sobre redes neurais para visão computacional. Em inglês.",
          pytorchTutorials: "Os tutoriais oficiais do PyTorch. Em inglês.",
          deepLearningBook: "O livro-texto da área, com a matemática por trás. Em inglês.",
        },
        docsTitle: "A documentação do VisionForge",
        docs: {
          firstTraining: "Primeiro treino, passo a passo",
          strategies: "Quando usar K-fold, busca, réplicas e comparação",
          afterTraining: "O que fazer com o resultado",
          datasets: "Explorar, auditar e redividir um dataset",
          features: "Tudo o que o VisionForge faz",
          allGuides: "Todos os guias",
        },
        footnote: "Os links abrem no navegador e precisam de internet.",
      },
    },
  },
  guidedTour: {
    dialogLabel: "Guia do VisionForge",
    closeLabel: "Fechar o guia",
    eyebrow: "Primeira vez por aqui",
    inviteTitle: "Quer um guia?",
    inviteBody:
      "Há dois. O tour da interface faz sete paradas curtas pelos pontos principais: onde escolher a tarefa, como apontar o dataset, o que já vem decidido para você e onde os resultados ficam guardados. O primeiro treino leva você por um treino de verdade, com um dataset de exemplo que o VisionForge cria, e espera você fazer cada passo. Dá para sair a qualquer momento — e os dois continuam no menu “guia” do cabeçalho.",
    // Num servidor compartilhado só o tour é oferecido (ADR-216).
    inviteBodyTourOnly:
      "O tour da interface faz paradas curtas pelos pontos principais: onde escolher a tarefa, como apontar o dataset, o que já vem decidido para você e onde os resultados ficam guardados. Dá para sair a qualquer momento — e ele continua no menu “guia” do cabeçalho.",
    notNow: "Agora não",
    next: "Continuar →",
    finish: "Concluir",
    // Under a step that waits for the researcher: what is still missing, and then that it is done.
    gateDone: "Feito — pode continuar.",
  },
  // The seven stops of the guide (lib/tour.ts `tourSteps`).
  tour: {
    tabs: {
      title: "Escolha o tipo de treino",
      body: "Cada aba é uma tarefa completa: classificação, detecção, regressão, segmentação e anomalia. Trocar de aba troca o formulário inteiro, as métricas e a cor da interface — nada é compartilhado por acidente entre elas.",
    },
    dataset: {
      title: "Aponte a pasta do dataset",
      body: "Escolha a pasta raiz e o VisionForge procura sozinho as subpastas de treino, validação e teste pelos nomes usuais. Se o seu dataset usa outros nomes, os seletores ao lado deixam você corrigir sem renomear nada no disco.",
    },
    parameters: {
      title: "Os parâmetros que importam ficam na frente",
      body: "Cada painel mostra primeiro o essencial — épocas, batch, taxa de aprendizado — e guarda o resto em “Avançado”, recolhido. Os valores que já vêm preenchidos foram medidos por tarefa, então começar sem mexer em nada é uma escolha válida. O “i” ao lado de cada rótulo explica o que aquele campo faz.",
    },
    device: {
      title: "GPU ou CPU",
      body: "O VisionForge detecta o que existe na máquina e escolhe a GPU quando ela está disponível. Dá para forçar a CPU aqui: é mais lento, mas roda em qualquer lugar e serve para conferir se um erro é do código ou da placa.",
    },
    train: {
      title: "Treinar",
      body: "O botão roda exatamente o que está selecionado — um treino simples, uma busca em grade, validação cruzada ou réplicas. Enquanto roda, uma tela mostra o progresso e as métricas de cada época; você pode minimizá-la e voltar a ela depois. Ela também tem o botão Parar: a execução termina a época em andamento, não começa nada novo e guarda o que já foi feito — dobras, modelos, réplicas ou trials interrompidos ficam fora da média e do ranking.",
    },
    history: {
      title: "Tudo fica salvo",
      body: "Cada execução guarda em disco a configuração, as métricas de todas as épocas, os gráficos e os pesos. O histórico deixa você reabrir, comparar duas execuções lado a lado, continuar um treino interrompido e testar o modelo em imagens novas.",
    },
    datasets: {
      title: "Seus datasets",
      body: "Aqui você baixa um dataset (torchvision, Roboflow, Kaggle ou Hugging Face) para a sua pasta de datasets e aponta qualquer tarefa para ele. Com a pasta definida, o painel da tarefa mostra a distribuição das classes — vale conferir antes do primeiro treino: quase todo resultado estranho começa em um dataset desbalanceado.",
    },
  },
  // The guide menu and the guides' own texts (lib/guides/, ADR-115). The tour's
  // stops are `tour`; "Primeiro treino" is `guides.firstTraining`.
  guides: {
    menuLabel: "Guias",
    tour: {
      title: "Tour da interface",
      summary: "Sete paradas pelos pontos principais da tela.",
    },
    firstTraining: {
      title: "Primeiro treino",
      summary:
        "Um treino de verdade, passo a passo, com um dataset de exemplo da tarefa da aba ativa.",
      action: "Criar dataset de exemplo",
      created: (path: string) => `Pronto, criado em ${path}.`,
      existed: (path: string) => `Essa pasta já existia, então vou usá-la: ${path}.`,
      failed: (message: string) => `Não deu para criar o dataset: ${message}`,
      datasetWaiting: "Preencha o campo do dataset para continuar.",
      trainWaiting: "Clique em Treinar para continuar.",
      resultWaiting: "Aguardando o treino terminar…",
      history: {
        title: "Tudo ficou salvo",
        body: "O treino já está no Histórico, em outputs/models/<nome>/<data> (na pasta do seu perfil, se você usa um). O run.json guarda a configuração e as métricas de cada época; para ver o efeito do acaso, escolha Réplicas na estratégia: a mesma configuração treina com várias seeds e o relatório dá a média ± IC 95% de cada métrica.",
      },
      // O roteiro de cada tarefa (ADR-117): o que são os dados, os parâmetros que
      // importam, o que olhar durante o treino e a métrica do resultado.
      tasks: {
        classification: {
          sample: {
            title: "Crie um dataset de exemplo",
            body: "Para o primeiro treino você não precisa de imagens suas: o botão abaixo cria um dataset sintético de duas classes. Ele vem dividido em treino, validação e teste porque cada parte tem um papel: o modelo aprende no treino, a validação mostra durante o treino se ele está generalizando, e o teste só entra no fim, com imagens que o modelo nunca viu.",
          },
          dataset: {
            title: "Aponte o dataset",
            body: "O campo do dataset agora aponta para a pasta de exemplo, e o VisionForge já achou as subpastas train, val e test e as duas classes (class_a e class_b), ajustando o modelo para elas. Com um dataset seu, é aqui que você escolhe a pasta.",
          },
          parameters: {
            title: "Os poucos parâmetros que importam",
            body: "Troque as épocas para 3: cada época é uma passada completa pelas imagens de treino, e três bastam neste dataset. O tamanho do batch (imagens por passo) e a taxa de aprendizado (o tamanho de cada passo) podem ficar como estão, e o resto também. Na primeira vez o modelo baixa os pesos pré-treinados da ResNet-18 (uns 45 MB), que depois ficam em cache.",
          },
          train: {
            title: "Treine",
            body: "Clique em Treinar. Se a máquina não tem GPU, escolha CPU no seletor ao lado: com este dataset o treino leva poucos segundos.",
          },
          watching: {
            title: "O que está acontecendo",
            body: "A tela de treino mostra a época atual e, a cada época, a loss de treino e a de validação. Loss é o erro do modelo, e as duas devem cair. A de treino é medida durante a época, com o modelo ainda mudando; a de validação, ao fim dela, em imagens que ele não usou para aprender. A aba “Código ao vivo”, aberta ao lado do log, mostra o passo em que o treino está e o código real desse passo, com os números ao vivo.",
          },
          result: {
            title: "O resultado",
            body: "Quando terminar, abra “Ver resultados” e compare as duas losses: se a de treino continua caindo e a de validação para ou sobe, o modelo está decorando o treino (overfitting). A acurácia perto de 100% aqui é de propósito, porque estes dados são fáceis: ela ensina a mecânica, não o que esperar com imagens reais.",
          },
          others: {
            title: "E nas outras tarefas?",
            body: "Detecção: caixas no formato YOLO, medida por mAP.\nSegmentação: máscaras por pixel, medida por mIoU.\nRegressão: um CSV com o valor a prever, medida por R² e RMSE.\nAnomalia: só imagens normais no treino, medida por AUROC.\nDados sintéticos são fáceis de propósito: para saber o que esperar, baixe um dataset real no cartão de download de Datasets. Para fazer o mesmo em outra tarefa, abra este guia com a aba dela ativa.",
          },
        },
        detection: {
          sample: {
            title: "Crie um dataset de exemplo",
            body: "Detecção precisa de imagens e de caixas. O botão abaixo cria oito imagens sintéticas de 128 px, cada uma com um quadrado claro no meio, e um .txt de mesmo nome com a caixa no formato YOLO: classe, centro x, centro y, largura e altura, tudo entre 0 e 1. As pastas images/ e labels/ têm train e val; o mAP é medido na validação.",
          },
          dataset: {
            title: "Aponte o dataset",
            body: "O campo agora aponta para a pasta de exemplo, e o VisionForge ajustou o tamanho da imagem para 128 px e o número de classes para 1, a classe object que o classes.txt da pasta declara. O cartão destacado conta imagens e caixas por divisão: quatro e quatro, uma caixa por imagem. Não há pasta de teste, e tudo bem.",
          },
          parameters: {
            title: "Os poucos parâmetros que importam",
            body: "Aqui, deixe tudo como está. Com poucas épocas o YOLO mal sai do aquecimento e o mAP fica perto de zero: as 100 do padrão são o que ele precisa, e neste dataset levam cerca de um minuto na CPU. O modelo é o YOLO11n pré-treinado, e na primeira vez o Ultralytics baixa os pesos dele (uns 5 MB).",
          },
          train: {
            title: "Treine",
            body: "Clique em Treinar. Se a máquina não tem GPU, escolha CPU no seletor ao lado: com este dataset as 100 épocas levam cerca de um minuto.",
          },
          watching: {
            title: "O que está acontecendo",
            body: "A tela de treino mostra a época atual e, a cada época, o mAP, a precisão, o recall e as losses da validação. A de caixa (box) mede onde o modelo põe a caixa; a de classe (cls), se ele acerta o que há nela. Nas primeiras épocas o mAP fica perto de zero e só sobe depois do aquecimento: é o esperado. A aba “Código ao vivo”, aberta ao lado do log, mostra o passo em que o treino está e o código real desse passo, com os números ao vivo.",
          },
          result: {
            title: "O resultado",
            body: "Quando terminar, abra “Ver resultados”. O mAP50-95 é a precisão média das detecções para limiares de IoU (a sobreposição entre a caixa prevista e a real) de 0,5 a 0,95. Perto de 1 aqui é de propósito, porque o quadrado é fácil: ele ensina a mecânica, não o que esperar com fotos reais, onde valores bem menores são normais.",
          },
          others: {
            title: "E com dados seus?",
            body: "Com um dataset seu, a pasta precisa de images/ e labels/ com train e val (ou de um data.yaml, como os exportados pelo Roboflow) e de um classes.txt com os nomes. Dados sintéticos são fáceis de propósito: para saber o que esperar, baixe um dataset real no cartão de download de Datasets. Para fazer o mesmo em outra tarefa, abra este guia com a aba dela ativa.",
          },
        },
        regression: {
          sample: {
            title: "Crie um dataset de exemplo",
            body: "Regressão prevê um número a partir da imagem. O botão abaixo cria imagens sintéticas de uma cor lisa e um manifesto CSV por divisão (train.csv, val.csv e test.csv) com duas colunas: image, o nome do arquivo, e target, o valor a prever, que aqui cresce com o vermelho da imagem. São 12 linhas de treino, 6 de validação e 4 de teste.",
          },
          dataset: {
            title: "Aponte o dataset",
            body: "O campo agora aponta para a pasta de exemplo, e o VisionForge ajustou o tamanho da imagem para 64 px. Os nomes dos CSVs e das colunas (image e target) já são os do padrão do formulário. O cartão destacado confere os manifestos: as linhas de cada divisão, se as colunas existem e se as imagens estão na pasta images/.",
          },
          parameters: {
            title: "Os poucos parâmetros que importam",
            body: "Troque as épocas para 30 e o tamanho do batch para 4. Com 12 imagens de treino, o batch de 32 dá um passo só por época, e 30 épocas seriam 30 passos, pouco para aprender; com 4 são 90. A loss (MSE) é a padrão de regressão. Na primeira vez o modelo baixa os pesos pré-treinados da ResNet-18 (uns 45 MB), que depois ficam em cache.",
          },
          train: {
            title: "Treine",
            body: "Clique em Treinar. Se a máquina não tem GPU, escolha CPU no seletor ao lado: com este dataset o treino leva cerca de um minuto.",
          },
          watching: {
            title: "O que está acontecendo",
            body: "A tela de treino mostra a época atual e, a cada época, a loss de treino e as métricas da validação: RMSE e MAE, o erro típico na unidade do alvo (menor é melhor), e R², que vale 1 para um modelo perfeito e 0 para um que sempre prevê a média. O R² oscila de uma época para outra, e o resultado fica com a melhor delas; nas primeiras ele pode ser negativo, porque o modelo ainda é pior que a média. A aba “Código ao vivo”, aberta ao lado do log, mostra o passo em que o treino está e o código real desse passo, com os números ao vivo.",
          },
          result: {
            title: "O resultado",
            body: "Quando terminar, abra “Ver resultados”. Olhe o R² e o RMSE da validação (6 imagens): R² perto de 0,9 é um bom ajuste, e estes dados são fáceis de propósito. O R² do teste tem só 4 imagens e oscila muito de uma execução para outra: um valor baixo ali é, em boa parte, ruído de amostra pequena, não necessariamente defeito do modelo.",
          },
          others: {
            title: "E com dados seus?",
            body: "Com dados seus, você precisa de uma pasta com as imagens e de um CSV por divisão, com a coluna do nome do arquivo e uma ou mais colunas-alvo (os nomes ficam no cartão Dataset). Dados sintéticos são fáceis de propósito: para saber o que esperar, baixe um dataset real no cartão de download de Datasets. Para fazer o mesmo em outra tarefa, abra este guia com a aba dela ativa.",
          },
        },
        segmentation: {
          sample: {
            title: "Crie um dataset de exemplo",
            body: "Segmentação classifica cada pixel. O botão abaixo cria pares de imagem e máscara: em cada pasta de divisão há images/ e masks/, com arquivos de mesmo nome. A máscara é uma imagem em tons de cinza em que cada pixel guarda o número da classe: 0 é o fundo, e 1 e 2 são as duas classes de um retângulo colorido. São 6 pares de treino, 3 de validação e 2 de teste.",
          },
          dataset: {
            title: "Aponte o dataset",
            body: "O campo agora aponta para a pasta de exemplo, e o VisionForge ajustou o tamanho da imagem para 64 px e o número de classes do modelo para 3: os valores 0, 1 e 2 que o cartão destacado achou nas máscaras. Esse número tem de cobrir todos os valores das máscaras, ou o treino para. O cartão também confere se cada imagem tem a sua máscara.",
          },
          parameters: {
            title: "Os poucos parâmetros que importam",
            body: "Troque as épocas para 8 e o tamanho do batch para 2: com 6 imagens de treino, o batch de 8 do padrão dá um passo só por época, e poucas épocas não bastam. A loss é a entropia cruzada, a padrão de segmentação, e o U-Net é treinado do zero, sem baixar pesos.",
          },
          train: {
            title: "Treine",
            body: "Clique em Treinar. Se a máquina não tem GPU, escolha CPU no seletor ao lado: com este dataset o treino leva cerca de um minuto.",
          },
          watching: {
            title: "O que está acontecendo",
            body: "A tela de treino mostra a época atual e, a cada época, a loss e as métricas da validação: o mIoU (a sobreposição média entre a máscara prevista e a real, por classe), o Dice (parecido, mais generoso) e a acurácia por pixel. Como o fundo ocupa quase tudo, a acurácia por pixel é a mais otimista das três: confie no mIoU. A aba “Código ao vivo”, aberta ao lado do log, mostra o passo em que o treino está e o código real desse passo, com os números ao vivo.",
          },
          result: {
            title: "O resultado",
            body: "Quando terminar, abra “Ver resultados”: o mIoU e o Dice da validação e do teste. Perto de 1 aqui é de propósito, porque os retângulos são fáceis: o resultado ensina a mecânica, não o que esperar com imagens reais, onde valores bem menores são normais.",
          },
          others: {
            title: "E com dados seus?",
            body: "Com dados seus, cada divisão precisa de images/ e masks/ com arquivos de mesmo nome, e a máscara guarda o número da classe em cada pixel (um valor como 255 pode marcar pixels a ignorar). Dados sintéticos são fáceis de propósito: para saber o que esperar, baixe um dataset real no cartão de download de Datasets. Para fazer o mesmo em outra tarefa, abra este guia com a aba dela ativa.",
          },
        },
        anomaly: {
          sample: {
            title: "Crie um dataset de exemplo",
            body: "Detecção de anomalias aprende só com imagens normais. O botão abaixo cria 8 imagens sintéticas de textura lisa em train/good e, em test/, 4 normais (good) e 4 com defeito (defect), um quadrado branco que as normais nunca têm. O modelo nunca vê um defeito no treino: ele só é testado com eles.",
          },
          dataset: {
            title: "Aponte o dataset",
            body: "O campo agora aponta para a pasta de exemplo, e o VisionForge ajustou o tamanho da imagem para 64 px. Os nomes das pastas (train, test e good) já são os do padrão. O cartão destacado conta as imagens normais do treino e as do teste, separando as normais das com defeito.",
          },
          parameters: {
            title: "Os poucos parâmetros que importam",
            body: "Troque as épocas para 3. O método é o autoencoder: ele aprende a recriar imagens normais, e uma imagem com defeito é recriada mal, o que a denuncia. O PatchCore, a outra opção, não treina por épocas: guarda características das imagens normais e compara cada imagem nova com elas. O resto pode ficar como está.",
          },
          train: {
            title: "Treine",
            body: "Clique em Treinar. Se a máquina não tem GPU, escolha CPU no seletor ao lado: com este dataset o treino leva cerca de um minuto.",
          },
          watching: {
            title: "O que está acontecendo",
            body: "A tela de treino mostra a época atual e, a cada época, a loss de reconstrução (o erro ao recriar uma imagem normal, que deve cair) e, medidos nas imagens de teste, o AUROC e o F1 de imagem. Com o PatchCore não há épocas: a tela mostra fases (extraindo features, montando o banco e pontuando), cada uma com o seu progresso. A aba “Código ao vivo”, aberta ao lado do log, mostra o passo em que o treino está e o código real desse passo, com os números ao vivo.",
          },
          result: {
            title: "O resultado",
            body: "Quando terminar, abra “Ver resultados”. O AUROC mede se o modelo dá notas mais altas às imagens com defeito do que às normais: 1 é perfeito, 0,5 é sorte. O F1 de imagem depende também do limiar, o ponto de corte da nota, calculado nas normais do treino: pode ficar abaixo de 1 mesmo com AUROC 1. Aqui os defeitos são fáceis de propósito.",
          },
          others: {
            title: "E com dados seus?",
            body: "Com dados seus, a pasta precisa de train/good, só com imagens normais, e de test/ com uma subpasta good e uma por tipo de defeito (os nomes ficam no cartão Dataset). Dados sintéticos são fáceis de propósito: para saber o que esperar, baixe um dataset real no cartão de download de Datasets. Para fazer o mesmo em outra tarefa, abra este guia com a aba dela ativa.",
          },
        },
      },
    },
  },
};

export type Dict = typeof pt;

/** The form a ModelAdvice note appears on. The measured numbers are classification's. */
export type ModelAdviceTask = "classification" | "regression" | "segmentation";

/** What the collapse note is worded from: the response's evidence and where it is shown. */
export interface CollapseFacts {
  architecture: string;
  /** The one model of the family that was actually run. */
  measuredOn: string;
  accuracy: number;
  /** What `measuredOn` reached at the suggested setting; null where that was not run. */
  recoveredAccuracy: number | null;
  optimizer: string;
  learningRate: number;
  task: ModelAdviceTask;
}

# RASCUNHO — não vigente até revisão do Marcus

Documento de trabalho interno. Não é protocolo registrado, não altera
`PROTOCOL.md` e não tem efeito até o Marcus revisar, editar e incorporar o que
quiser (incorporar = editar `PROTOCOL.md` e registrar em **Deviations**).
Tudo na seção 2 e a coluna "mitigação" da seção 3 são PROPOSTAS. Referência: #229.

Este rascunho complementa o que o repo já fixou. Não repete o que já está em
`PROTOCOL.md`, `RUNBOOK.md`, `FORM.md` e `PILOT_TASKS.md`; aponta o que falta.

## 1. O que o repo já define (fato verificado nos arquivos)

Objetivo
- Duas perguntas por sessão: usabilidade (instalar pelo README e fazer o fluxo
  principal sem ajuda; SUS) e aprendizado (o guia "Primeiro treino" com as
  animações melhora a compreensão; quiz antes e depois). `PROTOCOL.md:6-16`

Público
- Os primeiros 5–15 convidados: estudantes e pesquisadores que treinam ou querem
  treinar modelos de visão. `PROTOCOL.md:20-22`
- Sem nome, e-mail ou dado identificável; só perguntas de contexto grosseiras
  (experiência, sistema operacional, GPU). `PROTOCOL.md:22-24`, `FORM.md:30-36`

Tarefas
- T1 instalar pelo README e abrir a interface; T2 seguir o guia "Primeiro treino";
  T3 abrir "Como funciona" durante um treino; T4 rodar 3 seeds e ler média ± IC
  95%; T5 abrir uma run e baixar o model card. `PROTOCOL.md:38-48`
- Participante recebe só o link do PyPI, o README e `docs/INSTALL.md`.
  `PROTOCOL.md:55-56`
- Piloto: tarefas de exploração próprias, sessões fora da amostra registrada.
  `PILOT_TASKS.md:1-5`, `PILOT_TASKS.md:18-27`

Ordem da sessão
- Contexto, pré-quiz, tarefas, pós-quiz (mesmas 5 perguntas, outra ordem), SUS,
  duas perguntas abertas. `PROTOCOL.md:36-53`, `FORM.md:38-98`
- Pós-quiz na ordem Q3, Q5, Q1, Q4, Q2. `FORM.md:76`

Métricas
- Por tarefa: `outcome`, `elapsed_seconds`, `assistance_count`.
  `PROTOCOL.md:49-51`, `RUNBOOK.md:25-34`, `session_template.csv:1`
- `outcome` = `completed` | `assisted` | `failed` | `withdrawn`.
  `PROTOCOL.md:69-74`
- Tempo em segundos, do fim da leitura do enunciado até concluir ou desistir.
  `PROTOCOL.md:75-78`, `RUNBOOK.md:29-31`
- Intervenção = dica, resposta, demonstração ou ação sobre como fazer a tarefa.
  Reler o enunciado e consertar a gravação/sessão não contam.
  `PROTOCOL.md:65-68`
- Análise só descritiva; sem teste de significância; SUS por participante, média,
  DP e faixa, sem escala adjetiva; tempos em mediana e faixa, falhas contadas e
  não cronometradas. `PROTOCOL.md:99-114`

Instrumentos
- SUS, versão em português de Lourenço, Carmona & Lopes (2022), citada em
  `PROTOCOL.md:84-88`. Não reabri a fonte neste rascunho; `BACKLOG.md:244` já pede
  conferir a citação do SUS na fonte antes de ela entrar em paper.
- Quiz de 5 questões escrito para o estudo, não validado. `PROTOCOL.md:89-95`
- Perguntas abertas. `PROTOCOL.md:96-97`, `FORM.md:98`

Facilitação
- Um facilitador, mesma abertura, mesma resposta a "como faço?": "Faça como faria
  sozinho(a); se travar, me diga e eu ajudo." `PROTOCOL.md:59-64`
- No pós-quiz e no SUS o facilitador sai da vista e não comenta. `PROTOCOL.md:79-80`

Anonimato, consentimento, ética
- Consentimento na primeira página do formulário; continuar = concordar; pode
  parar a qualquer momento. `FORM.md:18-28`, `PROTOCOL.md:30-32`
- Identificador aleatório de sessão; sem gravação de tela por padrão; revisar
  texto livre antes de compartilhar. `RUNBOOK.md:16-18`
- O protocolo cita a Resolução CNS 510/2016 e manda confirmar com orientador ou
  CEP antes de relatar em paper. `PROTOCOL.md:26-28`

Piloto
- Uma sessão piloto marcada separadamente, mudanças registradas antes da primeira
  coleta válida; versão fixada (release/commit, README, formulário).
  `RUNBOOK.md:11-13`, `PILOT_TASKS.md:7-10`, `PILOT_TASKS.md:36-38`

Limitações já declaradas
- Sem grupo de controle, efeito de prática, facilitador é o autor, amostra pequena
  e convidada, quiz não validado. `PROTOCOL.md:116-132`

Pendências já listadas
- Quem facilita; n-alvo (5–15) e regra de parada; pré-registro externo.
  `PROTOCOL.md:134-141`, `BACKLOG.md:219`

## 2. Regras de coleta propostas

Cada item é PROPOSTA. O que já existe no repo não é repetido.

P1. PROPOSTA — Critérios de inclusão.
Adulto que treina, ou quer treinar, modelos de visão e que nunca usou o
VisionForge. Máquina própria ou fornecida com os sistemas que o `INSTALL.md`
cobre. Consentimento dado.

P2. PROPOSTA — Critérios de exclusão (decididos antes dos dados).
Já usou ou viu o VisionForge antes da sessão. Participou do piloto. Colaborou no
desenvolvimento. Relação de orientação ou subordinação com o facilitador
(constrangimento para criticar). Sem condição de cumprir T1 por limite de
hardware declarado antes da sessão: troca de máquina ou remarcação, não exclusão
do dado.

P3. PROPOSTA — Roteiro fixo e ordem.
Tarefas sempre em T1 a T5, ordem fixa (já é o caso, `PROTOCOL.md:38-48`; as
tarefas dependem umas das outras). Roteiro de abertura e de encerramento
escritos por extenso, lidos ou ditos sem variação, guardados com a versão do
estudo. Cada enunciado de tarefa lido palavra por palavra.

P4. PROPOSTA — O que o facilitador pode dizer.
- O texto do enunciado, de novo, palavra por palavra.
- A frase fixa de `PROTOCOL.md:61-62`.
- "Pode continuar" e agradecimentos neutros, sem avaliar o acerto.
- Lembrar de manter a aba do formulário aberta (`FORM.md:13-14`).
- Resolver falha da própria sessão (rede, cronômetro, formulário), anotada em
  `notes_redacted`.

P5. PROPOSTA — O que o facilitador não pode dizer ou fazer.
- Dica, nome de botão, caminho de menu, mensagem de erro explicada ou
  demonstração sem contar como intervenção (`assistance_count`).
- Comentar respostas do quiz, do SUS ou das perguntas abertas.
- Justificar, defender ou explicar decisões de design durante a sessão.
- Dizer qual resposta é a esperada ou se o participante "foi bem".
- Corrigir silenciosamente o ambiente do participante (instalar dependência,
  abrir o terminal por ele) sem contar como intervenção.

P6. PROPOSTA — O que é registrado e como.
- Por tarefa: os três campos já definidos, em segundos, no cronômetro.
- `issue_category` e `notes_redacted` preenchidos durante a sessão, não de
  memória depois. Classificar a categoria na hora; reclassificar só com
  justificativa em `notes_redacted`.
- Verbalizações: anotação à mão de frases literais relevantes, entre aspas, sem
  parafrasear na hora. Sem gravação de áudio ou vídeo por padrão
  (`RUNBOOK.md:17-18`); mudar isso é decisão da seção 4.
- Falha, desistência e erro de instalação são registrados e mantidos. Não
  substituir por tentativa posterior bem-sucedida (`PILOT_TASKS.md:31-33`).
- Cada linha do CSV guarda `software_version`; mudar de versão no meio da coleta
  é desvio registrado (`RUNBOOK.md:47-48`).

P7. PROPOSTA — Critério de parada por tarefa.
Tempo máximo por tarefa fixado antes dos dados (valor: decisão do Marcus, seção
4). Ao atingir o tempo máximo, registrar `failed` com os segundos do limite e
seguir para a próxima tarefa, desde que ela seja viável (T2 a T5 dependem de T1
concluída; se T1 falhar, definir de antemão se a sessão continua com
instalação assistida por fora da medição).

P8. PROPOSTA — Critério de parada do estudo.
Número alvo e regra de parada fixados antes do primeiro participante válido
(`PROTOCOL.md:138-139`). Não parar nem estender com base nos resultados parciais.
Não olhar SUS nem quiz agregados durante a coleta.

P9. PROPOSTA — Descarte de sessão, definido antes dos dados.
Descartar (registrando o motivo e mantendo a contagem de descartes) quando:
- critério de exclusão descoberto durante ou depois da sessão;
- facilitador quebrou o roteiro de forma que impede contar intervenções;
- falha de ambiente que impede avaliar a tarefa e não é do produto
  (ex.: máquina sem rede em T1), e o dado não pode ser separado;
- participante retirou o consentimento: remover os dados dele, o que é
  possível porque o formulário é anônimo apenas se o identificador de sessão
  ligar formulário e planilha (ver pergunta na seção 4);
- formulário incompleto a ponto de impedir pareamento pré/pós.
Não descartar por resultado ruim, SUS baixo ou tempo longo. Sessão com
`withdrawn` parcial é mantida e contada, não descartada.

P10. PROPOSTA — Tratamento do piloto.
Piloto fica fora da amostra (`PILOT_TASKS.md:3-4`). Quem participou do piloto não
volta como participante válido. Mudanças depois do piloto vão para **Deviations**
com data, antes do primeiro participante válido. Depois que a coleta válida
começar, o roteiro, as tarefas e a versão ficam congelados; mudança é desvio, e
os participantes antes e depois dela são reportados separadamente. Decidir se
o piloto é feito por pessoa que não seja o facilitador (seção 4).

P11. PROPOSTA — Anonimização.
- Identificador de sessão aleatório, gerado sem relação com nome, data ou ordem.
- Tabela de ligação entre participante e identificador: não existir. Se for
  inevitável (por exemplo, para retirada de consentimento), guardar separada dos
  dados e destruir depois.
- Texto livre e `notes_redacted` revisados antes de qualquer compartilhamento
  (`RUNBOOK.md:17-18`): nomes, caminhos de usuário, e-mails, nomes de dataset
  próprio.
- Data e hora da sessão guardadas apenas se necessárias, de forma grosseira.
- Onde os dados ficam e quem acessa: decisão da seção 4.

P12. PROPOSTA — Consentimento.
O texto atual está em `FORM.md:20-28`. Itens que ele não menciona e que o
Marcus pode querer decidir: o facilitador anota a sessão (observação, não só o
formulário); o que acontece com os dados se a pessoa desistir no meio; onde os
dados ficam armazenados e por quanto tempo; contato para dúvidas.
Não afirmo o que a instituição exige. Ver pergunta de ética na seção 4.

P13. PROPOSTA — Codificação qualitativa.
Categorias de `issue_category` e de "momento mais confuso" fixadas antes dos
dados (lista já existe em `RUNBOOK.md:35-36`). Codificar o texto livre só depois
de encerrada a coleta, ou de um bloco de sessões, com um livro de códigos
escrito antes. Registrar qualquer categoria nova que surgir e quando. Se houver
segunda pessoa para codificar uma amostra do texto, ela codifica sem ver a
codificação do autor.

P14. PROPOSTA — Registro de desvios.
Qualquer coisa fora deste roteiro durante a sessão entra em `notes_redacted` na
hora. Qualquer mudança no roteiro entra em **Deviations** com data e motivo
(`PROTOCOL.md:3-4`).

## 3. Ameaças e vieses deste estudo

| # | Ameaça | Onde aparece neste estudo | Mitigação proposta |
|---|--------|---------------------------|--------------------|
| A1 | Autor como facilitador (viés de desejabilidade, demanda) | `PROTOCOL.md:125-129` | Roteiro fixo, sair da vista no SUS e no quiz (já existem). Proposta adicional: outra pessoa facilita, se houver; senão, declarar como limitação. Não elimina. |
| A2 | Autor decide o que é intervenção | `PROTOCOL.md:127-128` | Definição escrita (existe). Proposta: lista de exemplos contados e não contados antes dos dados; segunda pessoa observando em algumas sessões, se houver. Sem segunda pessoa: sem mitigação, declarar como limitação. |
| A3 | Amostra de conveniência, convidados do autor | `PROTOCOL.md:130-131` | Sem mitigação: declarar como limitação. Descrever o perfil só com as 3 variáveis grosseiras do formulário. Não generalizar para a população de usuários. |
| A4 | Tamanho de amostra pequeno | `PROTOCOL.md:107-108` | Só descritiva, sem inferência (já definido). Mostrar cada participante individualmente. Declarar como limitação. |
| A5 | Efeito de aprendizado e de ordem entre tarefas | Ordem fixa T1–T5; T2–T5 vêm depois de T1 | Sem mitigação por contrabalanço (tarefas dependentes). Não comparar tempos entre tarefas como se fossem a mesma dificuldade. Declarar como limitação. |
| A6 | Efeito de prática no quiz | `PROTOCOL.md:122-124` | Ordem trocada no pós (existe). Sem mitigação de fundo (mesmas questões, mesma sessão): declarar; ganho lido como limite superior (já declarado). |
| A7 | Falta de grupo de controle | `PROTOCOL.md:120-121` | Sem mitigação: declarar como limitação (já declarado). Não afirmar efeito causal do guia ou das animações (`RUNBOOK.md:50-51`). |
| A8 | Quiz não validado; Q4 não é ensinada pelo guia | `PROTOCOL.md:89-95` | Q4 lida à parte (já definido). Declarar o quiz como não validado. |
| A9 | Viés de confirmação na codificação qualitativa | Texto livre, `issue_category`, "momento mais confuso" | Livro de códigos antes dos dados; codificar depois da coleta; relatar também o que contraria a hipótese; segunda codificação cega, se houver segunda pessoa. Sem segunda pessoa: declarar. |
| A10 | Contaminação entre participantes (convidados do mesmo grupo se comentam) | Convidados do círculo do autor | Pedir que não discutam a sessão antes de todos terminarem; sem como verificar. Declarar. |
| A11 | Heterogeneidade de ambiente (SO, GPU, rede) afeta tempo de T1 e T2 | Máquina do participante, 3 variáveis no formulário | Registrar versão do software e as 3 variáveis; separar falha de ambiente de falha de produto (`PILOT_TASKS.md:33-34`). Tempo de T1 não comparável entre sistemas. Declarar. |
| A12 | Participação com tarefas em máquina observada (efeito Hawthorne, pensar alto ou não) | Observação direta | Sem mitigação: declarar. |
| A13 | Auto-seleção e retenção (quem desiste é quem achou difícil) | `withdrawn`, `failed` | Contar e reportar desistências e falhas junto com os tempos (já definido: `PROTOCOL.md:113-114`). Não reportar só quem terminou. |
| A14 | Mudança de versão do software durante a coleta | `RUNBOOK.md:47-48` | Congelar versão; mudança = desvio, reportar grupos separados. |
| A15 | Tempo máximo por tarefa e regra de parada definidos depois de ver dados | Pendente em `PROTOCOL.md:138-139` | Fixar antes do primeiro participante válido (P7, P8). |
| A16 | SUS aplicado após tarefas assistidas: pontuação reflete a ajuda recebida | SUS no fim da sessão | Relatar `assistance_count` ao lado do SUS de cada participante. Sem mitigação além disso: declarar. |
| A17 | SUS com n pequeno lido como escore de população | `PROTOCOL.md:110-112` | Já definido: score individual, média, DP, faixa, sem adjetivo nem percentil. |

## 4. Decisões que só o Marcus toma

Perguntas fechadas. Nenhuma está preenchida.

Amostra e recrutamento
- [ ] N-alvo dentro de 5–15 (`PROTOCOL.md:138`): qual número fixo?
- [ ] A regra de parada é o N fixo, ou N mínimo mais critério adicional? Qual?
- [ ] Perfil: só convidados do círculo do Marcus, ou também fora dele?
- [ ] Os critérios de inclusão de P1 ficam como estão, sim ou não?
- [ ] Os critérios de exclusão de P2 ficam como estão, sim ou não? Quais mudam?
- [ ] Há exigência de nível de experiência mínimo ou máximo, sim ou não?

Facilitação
- [ ] Quem facilita: o Marcus ou outra pessoa com o mesmo roteiro?
- [ ] Haverá segunda pessoa observando ou codificando, sim ou não?
- [ ] O piloto é feito por quem?
- [ ] O orientador revisa o roteiro de P3 a P5 antes da coleta, sim ou não?

Formato
- [ ] Presencial, remoto ou os dois? Se os dois, a modalidade é registrada por
      sessão e reportada separadamente, sim ou não?
- [ ] Tempo máximo por tarefa: qual valor, em segundos, para cada T1–T5?
- [ ] Se T1 falhar, a sessão continua (com instalação feita fora da medição) ou
      termina?
- [ ] Máquina do participante ou máquina fornecida?

Gravação e dados
- [ ] Gravar áudio, tela, ambos ou nenhum? (padrão atual: nenhum,
      `RUNBOOK.md:17-18`)
- [ ] Se gravar: onde ficam os arquivos, quem acessa, por quanto tempo, e há
      consentimento específico?
- [ ] Existe ligação entre identificador de sessão e pessoa, para permitir
      retirada de consentimento, sim ou não?
- [ ] Onde ficam os dados brutos e quem tem acesso?

Instrumento
- [ ] SUS em português de `PROTOCOL.md:84-88` fica, sim ou não?
- [ ] O quiz de 5 questões fica como está, sim ou não? Algum item novo ou trocado?
- [ ] Manter o pós-quiz com as mesmas questões na mesma sessão, ou usar
      questões equivalentes distintas? (muda `PROTOCOL.md:52`)
- [ ] As duas perguntas abertas ficam, sim ou não?
- [ ] Incluir alguma medida adicional (confiança autorrelatada, satisfação), sim
      ou não?

Análise
- [ ] A análise planejada em `PROTOCOL.md:99-114` fica como está, sim ou não?
- [ ] O livro de códigos qualitativo é escrito antes da coleta, sim ou não? Por
      quem?
- [ ] Reportar sessões descartadas e motivo, sim ou não?
- [ ] Reportar participantes do período antes e depois de qualquer desvio
      separadamente, sim ou não?

Ética e registro
- [ ] A instituição exige submissão a comitê de ética e/ou TCLE para este estudo,
      sim ou não? (o protocolo cita a Resolução CNS 510/2016 em `PROTOCOL.md:26-28`
      e manda confirmar; este rascunho não afirma o que a instituição exige.
      Quem confirma e com quem?)
- [ ] Se TCLE for exigido, ele substitui o texto de `FORM.md:20-28`, sim ou não?
- [ ] Pré-registro externo (por exemplo OSF) antes da primeira sessão, sim ou não?
      Em qual plataforma?
- [ ] Este rascunho vira parte de `PROTOCOL.md`, vira documento separado, ou é
      descartado? Registrar em **Deviations** se virar parte.

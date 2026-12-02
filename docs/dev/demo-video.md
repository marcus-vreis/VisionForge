# Como regravar a demo em vídeo

O vídeo de divulgação (MP4, GIF e WebM, ~24 s) é gravado pela própria GUI,
em inglês, do clique ao resultado comparado: dataset carregado, modelo e
réplicas com 5 seeds, treino com as curvas, média e IC 95%, Grad-CAM. Nada é
montado à mão: cada quadro é um screenshot da GUI real, e os números na tela
vêm do treino que o script roda. Os vídeos não entram no git.

```powershell
cd frontend; npm ci; cd ..
.venv\Scripts\python.exe scripts\record_demo_video.py `
  --dataset "datasets\Classification - flowers102" `
  --out "$HOME\Videos\visionforge-demo"
```

Saem em `--out`: `visionforge-demo.mp4` (H.264, 1920x1080, sem áudio),
`.gif` (até 10 MB), `.webm` (VP9), cinco quadros PNG (um por etapa) e
`visionforge-demo-run.json` (o resumo das réplicas que aparece na tela).

Pré-requisitos e comportamento:

- Chrome instalado (o Playwright usa `channel: "chrome"`). Não precisa de
  ffmpeg: o Chrome codifica (`frontend/scripts/encode-demo-video.mjs`) e o
  script escreve o contêiner MP4.
- Dataset já no disco em `train/val/test` com uma pasta por classe. O script
  copia um subconjunto (20 classes, 10 imagens por classe e split) para
  `vf-demo-video` na raiz do disco, um caminho curto sem nome de usuário, e o
  apaga ao final. A pasta não pode existir (`--workspace` troca o caminho).
- Pesos do resnet18 no cache do torch (o servidor roda `--offline`).
- Usa a GPU por cerca de 1 minuto (5 seeds x 6 épocas). `--cpu` esconde a GPU.
- `--seeds`, `--epochs`, `--classes`, `--no-captions` e `--keep-frames`
  ajustam a gravação. `--gradcam-class` escolhe a pasta de teste do Grad-CAM;
  o padrão (`class_008`) é uma classe que o modelo acerta, então confira
  as predições nos quadros depois de mudar dataset, seed ou versão.
- A gravação em si é `frontend/scripts/record-demo-video.mjs`; os seletores
  são os textos em inglês da GUI, então uma mudança de rótulo quebra o script.

## Corte final: abertura, início rápido e ponteiro

O vídeo publicado (v2) não é a saída direta da gravação: parte do MP4 que
`record_demo_video.py` gera e o refaz com `scripts/compose_demo_cut.py`, sem
gravar nem treinar de novo (por isso `visionforge-demo-run.json` continua
valendo para o treino que aparece na tela).

1. Decodifique o MP4 gravado em `<n>.jpg`, um por quadro a 25 fps (por exemplo
   com `cv2.VideoCapture`), em uma pasta nova.
2. Renderize o cartão de abertura em 1920x1080: o quadro do passo Data
   desfocado e coberto por um véu claro, "VisionForge" em Bricolage Grotesque
   (acento coral da GUI) e "Train, compare and explain vision models" em
   Familjen Grotesk, com as fontes de `frontend/node_modules/@fontsource-variable`.
3. `python scripts/compose_demo_cut.py --source <quadros> --card <card.png>
   --out <pasta> --work <pasta nova>` gera MP4, GIF, WebM e os 6 PNG.

O corte: cartão por 1,4 s e fusão de 0,3 s para o passo Data (0,9 s);
Strategy com 5 seeds e Review/TRAIN a 1,5x (cerca de 1,8 s, sem o passo
Model); o treino, a média ± IC e o Grad-CAM como gravados, com 2 s no quadro
final; o ponteiro que ficava parado sobre as curvas é apagado por
`cv2.inpaint`. Os índices e a caixa do ponteiro são constantes do script e
valem para a gravação de referência: se regravar, confira-os (a caixa fica
sobre o gráfico de perda, a partir do clique na aba Results até o clique em
View results).

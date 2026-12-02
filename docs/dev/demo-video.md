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

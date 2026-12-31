# Exportar um modelo para o Hugging Face Hub

No **Histórico**, abra uma execução individual com checkpoint e selecione a
exportação para o Hugging Face Hub. A prévia é local e funciona sem token.
Confira o model card, a lista de arquivos e a origem dos pesos. No checkpoint
`.pt` ou `.pth`, os caminhos locais reconhecidos ficam só com o nome final; os
pesos não mudam, nem o arquivo da execução. O resto vai como foi gravado: pode
conter classes e outros metadados internos, como o endereço (sem usuário nem
senha; só o usuário `git` é mantido) e o branch do repositório git que o Ultralytics anota. Um checkpoint no formato antigo do
PyTorch (anterior ao 1.6), um `.onnx` ou um `.safetensors` vai sem essa troca, como foi gravado. O arquivo de métricas é uma seleção do registro, não o run.json
completo.

Para habilitar o envio, o ambiente do servidor deve ter o extra `visionforge-studio[hub]`.
Salve um token de escrita com o menor escopo possível no perfil selecionado.
Em servidor compartilhado, qualquer pessoa que possa escolher esse perfil pode
usar, substituir ou remover o token. Prefira acesso HTTPS quando a interface
for acessada pela rede. Remover o token da interface apaga a cópia local;
para revogá-lo, use a conta do Hugging Face.

Informe o destino no formato usuário/modelo ou organização/modelo. Somente o
botão de envio publica os arquivos. O servidor recusa um destino público ou
de visibilidade desconhecida. Se o pacote mudar após a prévia, abra outra
prévia e confira os arquivos antes de confirmar. A exportação não transforma
os pesos em um modelo compatível com Transformers.

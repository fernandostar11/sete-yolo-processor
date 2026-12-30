---
title: SETE Video Processor
emoji: 🤾
colorFrom: green
colorTo: gray
sdk: docker
app_port: 7860
---

Open-source player and ball tracking for handball videos (early stage).

Given a YouTube video segment (up to 5 minutes), it detects and tracks players and the ball with YOLOv8, estimates which players belong to a chosen team by jersey color, and returns their positions in image coordinates.

**Limitations:** it does not detect goals, and accuracy on handball has not been validated. The small, fast ball is often hard to detect.

## Subir e conectar

1. Copie esta pasta para um Docker Space do Hugging Face, ou outro host Docker
   com HTTPS. A imagem inicial usa CPU. Ela é apropriada para validar trechos;
   não há promessa de velocidade de produção nem de disponibilidade contínua.
2. Nos **Secrets** do host, defina `YOLO_API_KEY` com um segredo aleatório de
   pelo menos 32 caracteres. Não coloque no código nem no frontend.
3. Nas variáveis de servidor do SETE, salve `YOLO_API_URL` com a origem HTTPS
   do processador e `YOLO_API_KEY` com o mesmo segredo (marcado como secret).
   Publique uma nova versão do SETE para aplicar o ambiente.
4. Confira `/health` com autenticação Bearer e `ready:true`. No SETE aparecerá
   a opção **YOLO + Gemini**. Comece com 30–60 segundos de uma gravação pública.

O processador não foi hospedado automaticamente: é preciso acesso ao host.
Não habilite um endereço temporário de desenvolvimento como produção.

## Operação

- Um processo Uvicorn e um worker; BoT-SORT não compartilha estado entre jogos.
- SQLite em `SETE_DATA_DIR` (padrão `/tmp/sete-yolo`). Monte volume durável em
  produção. Dados efêmeros podem exigir reprocessamento após reinício.
- `YOLO_MODEL` padrão `yolov8s.pt`; aceita checkpoint COCO compatível ou pesos
  próprios de handebol com classes `person` e `sports ball`.
- `YOLO_SAMPLE_FPS=10` é o compromisso inicial de custo. A bola pequena e rápida
  pede resolução/FPS maiores e um dataset de handebol para melhorar a detecção.
- `YOLO_IMGSZ=640`; `device` CUDA automático quando PyTorch/CUDA disponíveis.
  A imagem CPU entregue precisa de wheels CUDA adequadas para usar GPU.
- Apenas a cor do time escolhido é estimada; outras pessoas ficam sem equipe
  confirmada. Goleiro com uniforme diferente não é ligado ao time por palpite.
- Pontos estão em coordenadas normalizadas **da imagem**, não em metros de
  quadra. Não são radar calibrado, distância percorrida ou número de camisa.
- O endpoint aceita somente um ID válido do YouTube. `yt-dlp` usa FFmpeg para
  obter o trecho. Gravação pública pode continuar indisponível ao servidor
  por restrições do YouTube; falha não libera estatísticas fictícias.
- Fila limitada a 20 pedidos. PUT repetido é idempotente; input diferente com
  mesmo ID retorna 409. Jobs concluídos são removíveis após 24 horas.
- O SETE só consome o trecho após persistir o scout e o rastreamento juntos.
  Cancelar devolve os créditos reservados ainda não consumidos.
- A página precisa permanecer aberta para solicitar os próximos trechos; o
  trecho YOLO já enviado continua na fila mesmo se a página for fechada.

## Validar antes de vender como recurso de IA validado

Conferir partidas reais com anotação humana: bola, continuidade dos IDs,
cores, cortes, replays, goles defendidos/confirmados, latência e custo por minuto.
Os testes de código não medem precisão esportiva. Confira também os termos
de licenciamento dos pesos e do Ultralytics para a implantação escolhida:
https://www.ultralytics.com/license

## Modo gratuito no Render

Use Dockerfile.free ou render.yaml. Ultralytics exporta YOLOv8n durante o build.
OpenCV DNN roda sem PyTorch, a 320 pixels e 2 FPS. Rastreamento por IoU
é mais simples que BoT-SORT e pode trocar IDs. A redução de custo não
melhora precisão: bola pequena e rápida pode ser perdida.

Plano free sem disco pago: suspensão por inatividade e fila efêmera.
Comece por 30 segundos. Não há garantia de velocidade ou disponibilidade
para assinantes. O SETE continua com Gemini até conectar o serviço real.

O SETE aguarda a inicialização por até cerca de dois minutos, repetindo o mesmo
pedido. Enquanto o processador não estiver pronto, a criação não reserva
créditos. Interrupções temporárias durante um trecho não o consomem: é possível
retomar ou cancelar. A fila local pode sumir ao reiniciar; resultados já salvos
no SETE continuam no banco do site.

O modo leve limita também as threads de decodificação e do FFmpeg. Testes
locais: 5 verificações de API passaram; inferência ONNX real numa pequena
filmagem sintética passou junto com a fila/API, sem importar PyTorch, com pico
de aproximadamente 159 MiB antes da limitação adicional de threads. Isso não
valida precisão em handebol, consumo do download nem o limite no Render.
O download de um trecho público do YouTube não pôde ser validado nesta sessão
porque o ambiente local rejeitou a cadeia do certificado TLS; a verificação
de certificados permanece habilitada.

Render free não torna as chamadas Gemini ilimitadas ou gratuitas: a etapa de
scout/sugestões mantém a cota e os custos da chave configurada. Builds e tráfego
também têm franquias; conferir o limite de gastos antes de ativar o serviço.

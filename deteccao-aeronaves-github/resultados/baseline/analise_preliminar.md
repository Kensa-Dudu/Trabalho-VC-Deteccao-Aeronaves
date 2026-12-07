# Resultados preliminares — comparação de HOG, SIFT e YOLOv8n

## Protocolo experimental

- Dataset: FGVC-Aircraft 2013b, com foco na localização da aeronave principal anotada.
- Subconjuntos oficiais amostrados: 240 imagens de treino, 24 de validação e 30 de teste; semente 42; dimensão máxima de 512 pixels.
- HOG + SVM linear e SIFT + Bag of Visual Words (100 palavras) + SVM linear: treinados no subconjunto de treino; limiar inicial de decisão do SVM igual a 0.
- YOLOv8n: pesos pré-treinados no COCO, sem ajuste fino no FGVC-Aircraft; classe airplane; confiança mínima de 0,25 e imgsz=640.
- Detecção correta: IoU ≥ 0,5, com correspondência única por anotação. Detecções excedentes são contadas como falsos positivos relativamente às anotações disponíveis.
- Os quatro arquivos JSON foram conferidos: contêm os mesmos 30 IDs e as mesmas caixas anotadas. As métricas abaixo foram calculadas a partir dos resultados exportados.

## Resultados iniciais

| Método | Dispositivo | TP | FP | FN | Precisão | Recall | F1 | Melhor IoU médio | ms/imagem |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| HOG + SVM | CPU | 26 | 339 | 4 | 7,12% | 86,67% | 13,16% | 64,79% | 2626,67 |
| SIFT + BoVW + SVM | CPU | 28 | 1440 | 2 | 1,91% | 93,33% | 3,74% | 63,62% | 2458,66 |
| YOLOv8n (COCO) | Tesla T4 | 29 | 10 | 1 | 74,36% | 96,67% | 84,06% | 90,45% | 15,26 |
| YOLOv8n (COCO) | CPU | 29 | 10 | 1 | 74,36% | 96,67% | 84,06% | 90,45% | 92,96 |

O melhor IoU médio considera a maior sobreposição por imagem, incluindo zero quando não há detecção; não representa a média restrita aos verdadeiros positivos.

## Discussão preliminar

Os detectores clássicos localizaram a maioria das aeronaves anotadas, mas produziram diversas detecções excedentes. Isso explica o recall elevado e a precisão baixa. A classificação de janelas independentes pode reconhecer partes da aeronave ou padrões de fundo; o BoVW também reduz a informação de organização espacial dos descritores. Esses são fatores plausíveis a investigar, não causas isoladas experimentalmente.

O YOLO apresentou o maior F1 nesta configuração. A execução em CPU e GPU gerou as mesmas contagens e praticamente as mesmas caixas e escores, com diferenças numéricas muito pequenas. O tempo médio observado na CPU foi cerca de 6,1 vezes o da GPU. Na CPU, o YOLO também apresentou tempo inferior ao dos métodos clássicos (aproximadamente 28,3 vezes em relação ao HOG e 26,4 em relação ao SIFT). Essas razões são descritivas, não um benchmark controlado: as execuções ocorreram em sessões diferentes do Colab e não foi comprovada a equivalência de hardware, threads ou carga do sistema. Os FPS são estimativas derivadas do tempo médio medido e não da reprodução completa de vídeo.

## Limitações

O YOLO dispõe de pré-treinamento externo, ao contrário dos classificadores clássicos treinados no pequeno subconjunto de treino. A comparação não controla orçamento de treinamento. O FGVC-Aircraft anota a aeronave principal e pode conter aeronaves secundárias sem anotações; por isso, falsos positivos relativos à anotação não são necessariamente todos erros semânticos. A amostra de teste é pequena, composta por fotografias com aeronaves, e não permite generalizar os resultados para vídeos de aeroportos, cenas sem aviões ou classificação de decolagens.

## Próximos passos

Preservar estes resultados como referência inicial. Calibrar os parâmetros de HOG/SIFT usando exclusivamente as imagens de validação (sem selecionar parâmetros pelo desempenho no teste) e incorporar as versões revisadas separadamente. Registrar as configurações efetivamente utilizadas. Como os resultados iniciais do teste já foram examinados, uma avaliação confirmatória independente seria desejável; não apresentar os ajustes posteriores como experimento completamente cego. Se não houver tempo, relatar essa limitação.

Este texto registra apenas os experimentos efetivamente realizados até a manhã de 07/12/2026. Não incorpora melhorias ainda não recebidas de João e Pedro.

# Detecção de aeronaves com HOG, SIFT e YOLOv8n

**Trabalho final — Visão Computacional | Instituto de Informática, Universidade Federal de Goiás (UFG) | 2026/2**

**Equipe:** Eduardo, João e Pedro.

## Objetivo

Comparar técnicas clássicas de visão computacional e aprendizado profundo na localização de aeronaves em fotografias. A aplicação recebe imagens, gera caixas delimitadoras (*bounding boxes*) e compara as detecções com anotações de referência. O foco é a aeronave principal de cada imagem; não é um sistema de rastreamento, identificação de modelos de aeronaves ou reconhecimento de decolagens.

## Métodos

| Método | Descrição |
|---|---|
| HOG + SVM | Histogramas de orientação de gradientes, normalização de blocos, SVM linear e janelas deslizantes multiescala. |
| SIFT + BoVW + SVM | Pontos de interesse e descritores multiescala, vocabulário visual por MiniBatchKMeans e classificação de janelas por SVM. |
| YOLOv8n | Rede neural pré-treinada no COCO, filtrada para a classe `airplane`; avaliada em CPU e GPU. |

Os métodos clássicos utilizam supressão de não máximos (NMS) para reduzir caixas redundantes. Gradientes, filtragem Gaussiana, espaço de escalas, histogramas e pontos de interesse relacionam a aplicação ao conteúdo da disciplina. Veja a [fundamentação teórica](docs/fundamentacao.md).

## Dataset e metodologia

O [FGVC-Aircraft 2013b](https://www.robots.ox.ac.uk/~vgg/data/fgvc-aircraft/) foi utilizado com suas divisões oficiais, amostradas de forma reproduzível. A faixa inferior de 20 pixels é removida e a maior dimensão das imagens é limitada a 512 pixels, preservando a proporção e ajustando as caixas. O dataset não é redistribuído neste repositório.

| Parâmetro da referência | Valor |
|---|---:|
| Imagens de treino / validação / teste | 240 / 24 / 30 |
| Semente | 42 |
| Recortes de treino HOG/SIFT | 128 × 128 pixels |
| Limiar SVM inicial | 0 |
| Vocabulário visual SIFT | 100 palavras |
| NMS dos métodos clássicos | IoU 0,4 |
| Confiança YOLO / tamanho de inferência | 0,25 / 640 |
| IoU mínimo para uma detecção correta | 0,5 |

Treino e validação são separados do teste. A referência inicial foi executada sem calibração na validação; ajustes posteriores devem utilizar somente a validação e ser registrados separadamente. Cada imagem contém uma anotação principal: no máximo uma caixa é considerada verdadeiro positivo, e as demais contam como falsos positivos. As métricas incluem precision, recall, F1, melhor IoU médio por imagem e tempo médio de inferência.

## Como executar

### Google Colab (recomendado)

1. Acesse [Google Colab](https://colab.research.google.com/) e carregue o arquivo [`notebooks/deteccao_aeronaves.ipynb`](notebooks/deteccao_aeronaves.ipynb) deste repositório.
2. Em **Ambiente de execução → Alterar tipo de ambiente de execução**, selecione uma GPU T4, se disponível. O notebook também permite CPU.
3. Execute as seções de dependências, configuração e infraestrutura comum. O download oficial (cerca de 2,75 GB) ocorre no runtime remoto. Confirme `Treino: 240 Validação: 24 Teste: 30` e a imagem anotada.
4. Execute a seção YOLO, incluindo a avaliação em CPU, e as células dos métodos clássicos. Mantenha `RUN_FINE_TUNING = False` para reproduzir a referência. `RUN_HOG` e `RUN_SIFT` controlam a execução dos classificadores clássicos.
5. Na seção de comparação, confira a tabela, o gráfico e as imagens anotadas (verde: referência; vermelho: detecções). Ative `EXPORTAR_RESULTADOS = True` e execute a célula de exportação se quiser baixar os resultados. As saídas novas podem variar ligeiramente conforme o ambiente.

### Execução local (opcional)

Com Python 3.10 ou superior e espaço suficiente para o dataset e dependências, execute na raiz do repositório:

```bash
python -m pip install -r requirements.txt
python -m jupyter notebook
```

Abra `notebooks/deteccao_aeronaves.ipynb` e execute na ordem. As células de upload/download específicas do Colab devem permanecer desativadas localmente. As saídas ficam em `aircraft_project/results_comparison/` relativamente ao diretório de trabalho do notebook. O ambiente local não foi validado de ponta a ponta com o dataset real.

### Conferir resultados já registrados (sem dataset ou GPU)

Na raiz do repositório, execute:

```bash
python src/recalcular_metricas.py
```

Esse script utiliza somente a biblioteca padrão do Python e os JSON históricos. Confere IDs e anotações com o manifesto e recalcula as métricas a partir das caixas, sem treinar modelos ou baixar fotografias.

## Resultados experimentais de referência

Resultados das execuções de 6–7/12/2026, sobre as mesmas 30 imagens de teste, antes dos ajustes dos detectores clássicos:

| Método | Dispositivo | TP | FP | FN | Precision | Recall | F1 | Melhor IoU médio | ms/imagem |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| HOG + SVM | CPU | 26 | 339 | 4 | 7,12% | 86,67% | 13,16% | 0,6479 | 2626,67 |
| SIFT + BoVW + SVM | CPU | 28 | 1440 | 2 | 1,91% | 93,33% | 3,74% | 0,6362 | 2458,66 |
| YOLOv8n | CPU | 29 | 10 | 1 | 74,36% | 96,67% | 84,06% | 0,9045 | 92,96 |
| YOLOv8n | Tesla T4 | 29 | 10 | 1 | 74,36% | 96,67% | 84,06% | 0,9045 | 15,26 |

![Gráfico de precision, recall e F1 dos três métodos na primeira execução](resultados/baseline/metricas.png)

Os classificadores clássicos localizaram boa parte das aeronaves, mas geraram muitas caixas excedentes. O YOLO apresentou melhor equilíbrio entre precisão e recall nesta configuração. As execuções em CPU e GPU produziram as mesmas contagens de acertos e erros, com menor tempo observado na GPU. Os arquivos [CSV](resultados/baseline/metricas_preliminares.csv), [manifesto](resultados/baseline/manifest.json) e JSON individuais preservam os resultados reais; consulte a [análise experimental](resultados/baseline/analise_preliminar.md) para mais detalhes.

### Limitações

- A amostra de 30 imagens é pequena e todas contêm uma aeronave principal anotada; não avalia cenas sem aeronaves nem vídeos de aeroportos.
- O FGVC-Aircraft não anota necessariamente todas as aeronaves visíveis. Caixas adicionais podem corresponder a aeronaves secundárias reais.
- O YOLO utiliza pesos pré-treinados no COCO, enquanto HOG e SIFT são treinados em um subconjunto do FGVC-Aircraft. Não há equivalência de orçamento de treinamento.
- Os tempos excluem treinamento, leitura de imagens e visualização. A comparação entre sessões e dispositivos do Colab não controla hardware e carga do sistema.
- Os resultados iniciais do teste já foram observados; ajustes posteriores devem ser interpretados como análise exploratória, sem alegar avaliação cega independente.

## Estrutura do repositório

```text
deteccao-aeronaves/
├── README.md
├── requirements.txt
├── .gitignore
├── notebooks/
│   └── deteccao_aeronaves.ipynb
├── src/
│   └── recalcular_metricas.py
├── docs/
│   └── fundamentacao.md
├── dados/
│   └── README.md
├── resultados/
│   └── baseline/  # JSON, manifesto, CSV, gráfico e análise histórica
└── apresentacao/
    └── link_video.md
```

O notebook é o código-fonte principal e contém todas as funções de preparação, treinamento, inferência e visualização. Não há cópias paralelas dos detectores em módulos distintos, evitando inconsistências entre versões.

## Apresentação

O link do vídeo será registrado em [`apresentacao/link_video.md`](apresentacao/link_video.md).

## Referências

- Dalal, N.; Triggs, B. *Histograms of Oriented Gradients for Human Detection*. CVPR, 2005. https://doi.org/10.1109/CVPR.2005.177
- Lowe, D. G. *Distinctive Image Features from Scale-Invariant Keypoints*. IJCV, 2004. https://doi.org/10.1023/B:VISI.0000029664.99615.94
- Sivic, J.; Zisserman, A. *Video Google: A Text Retrieval Approach to Object Matching in Videos*. ICCV, 2003.
- Maji, S. et al. *Fine-Grained Visual Classification of Aircraft*. 2013. [Dataset oficial](https://www.robots.ox.ac.uk/~vgg/data/fgvc-aircraft/).
- Documentação: [OpenCV](https://docs.opencv.org/), [scikit-image](https://scikit-image.org/), [scikit-learn](https://scikit-learn.org/), [Ultralytics YOLOv8](https://docs.ultralytics.com/models/yolov8/).
- Material didático da disciplina Visão Computacional/UFG: *Image Filtering*, *Image Scaling*, *Low Level Features*, HW03 e atividade de pirâmides.

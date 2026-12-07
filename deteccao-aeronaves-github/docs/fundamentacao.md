## Fundamentação teórica e metodologia

### 1. Problema e objetivo

A detecção de aeronaves em imagens consiste em localizar o objeto por meio de uma caixa delimitadora (*bounding box*), diferentemente da classificação de imagens, que apenas atribui uma categoria à imagem. Neste trabalho, comparamos duas abordagens clássicas — HOG associado a SVM e SIFT associado a Bag of Visual Words e SVM — com um detector baseado em aprendizado profundo, YOLOv8n. O objetivo é analisar a capacidade de localizar a aeronave principal anotada em fotografias, considerando qualidade da localização, erros de detecção e tempo de processamento. Não se pretende identificar modelos de aeronaves, rastrear objetos ou reconhecer eventos de decolagem.

### 2. Gradientes e descritores de características

Uma imagem digital pode ser representada por uma matriz de intensidades $I(x,y)$. As derivadas parciais discretas $I_x$ e $I_y$ representam variações de intensidade nas direções horizontal e vertical. A magnitude e a orientação do gradiente são dadas por

$$m(x,y)=\sqrt{I_x^2+I_y^2},\qquad \theta(x,y)=\operatorname{atan2}(I_y,I_x).$$

Gradientes de magnitude elevada evidenciam transições de intensidade, que podem corresponder a contornos da fuselagem, das asas e da cauda. Essas propriedades são estudadas nos slides *Low Level Features – Part 01* e no HW03, que utiliza Sobel e outros filtros derivativos. HOG e SIFT também exploram gradientes, mas não são simplesmente aplicações do operador Sobel: cada descritor possui sua própria forma de calcular e organizar características.

### 3. HOG — Histogram of Oriented Gradients

O HOG descreve a distribuição local das orientações dos gradientes, preservando parte da organização espacial da forma do objeto (Dalal e Triggs, 2005). A imagem é dividida em células; em cada célula, os pixels contribuem para um histograma de orientações, ponderados pela magnitude de seus gradientes. De forma simplificada, o voto acumulado em um intervalo angular $b$ pode ser representado por

$$h_b=\sum_{p\in C}m(p)\,w_b(\theta(p)),$$

em que $C$ representa a célula e $w_b$ representa a contribuição da orientação ao intervalo $b$. As células são reunidas em blocos, cujos histogramas são normalizados para reduzir a sensibilidade a variações de contraste. Uma forma da normalização L2-Hys é

$$v'=\frac{v}{\sqrt{\|v\|_2^2+\varepsilon^2}},\qquad u=\min(v',0.2),\qquad \hat v=\frac{u}{\sqrt{\|u\|_2^2+\varepsilon^2}}.$$

O vetor final é obtido concatenando os blocos normalizados. Na implementação de referência, cada recorte é convertido para cinza e redimensionado para $128\times128$ pixels. Utilizamos `skimage.feature.hog` com 9 orientações não sinalizadas (intervalo de 0° a 180°), células de $8\times8$ e blocos de $2\times2$ células, normalizados por L2-Hys. Com blocos sobrepostos por uma célula, o descritor possui $15\times15\times4\times9=8100$ componentes.

O descritor HOG não fornece uma caixa delimitadora por si só. O vetor de características é usado por um classificador linear SVM, que decide se cada janela candidata contém uma aeronave. Contornos característicos podem facilitar a detecção, mas mudanças de perspectiva, proporção, rotação e fundo podem prejudicar o reconhecimento. O redimensionamento de recortes retangulares para um quadrado também pode deformar a forma original.

### 4. SIFT — Scale-Invariant Feature Transform

O SIFT identifica pontos de interesse em múltiplas escalas e descreve sua vizinhança por informações de gradiente (Lowe, 2004). A representação em espaço de escalas pode ser escrita como

$$L(x,y,\sigma)=G(x,y,\sigma)*I(x,y),\qquad G(x,y,\sigma)=\frac{1}{2\pi\sigma^2}e^{-\frac{x^2+y^2}{2\sigma^2}},$$

onde $*$ denota convolução e $\sigma$ controla a suavização Gaussiana. A diferença entre imagens suavizadas em escalas próximas é

$$D(x,y,\sigma)=L(x,y,k\sigma)-L(x,y,\sigma),\qquad k>1.$$

O algoritmo procura extremos locais de $D$ no espaço e na escala, refina as localizações e descarta candidatos instáveis. Atribui uma orientação dominante a cada ponto e constrói um descritor local baseado em histogramas de gradientes. O descritor SIFT convencional possui 128 componentes ($4\times4$ regiões com 8 orientações cada). A seleção de escala e a orientação dominante conferem robustez a mudanças de escala e rotação, mas não garantem invariância a qualquer transformação de perspectiva ou oclusão.

A relação com a disciplina está na filtragem Gaussiana, nas pirâmides de imagens, na análise multiescala e nos pontos de interesse, abordados em *Low Level Features – Parts 01 e 02*, no HW03 e no exercício de pirâmides. O SIFT não utiliza Harris diretamente como detector de pontos neste projeto; são métodos distintos que compartilham fundamentos de características locais. Utilizamos `cv2.SIFT_create(nfeatures=200)` na referência, após converter e redimensionar os recortes para $128\times128$.

#### 4.1. Bag of Visual Words (BoVW)

Uma janela pode conter uma quantidade variável de descritores SIFT. Para utilizar um classificador de dimensão fixa, agrupamos descritores do treino com K-means. O objetivo conceitual do agrupamento é minimizar a soma das distâncias quadráticas aos centros:

$$\min_{c_1,\ldots,c_K}\sum_i\min_{1\leq j\leq K}\|d_i-c_j\|_2^2.$$

Cada centro $c_j$ representa uma palavra visual. Para uma janela, cada descritor é associado ao centro mais próximo; a frequência de cada palavra forma o histograma normalizado

$$h_j=\frac{n_j}{\sum_{\ell=1}^K n_\ell}.$$

Na referência, usamos `MiniBatchKMeans` com até 100 centros e amostramos no máximo 20.000 descritores do conjunto de treinamento para construir o vocabulário. Janelas sem descritores recebem vetor de zeros. O histograma resultante é classificado por SVM. O BoVW permite reconhecer padrões de uma categoria sem exigir correspondência com uma fotografia específica, mas descarta a posição relativa das palavras visuais; regiões com texturas semelhantes podem produzir histogramas parecidos mesmo quando não representam aviões.

### 5. SVM, janelas deslizantes e supressão de não máximos

O SVM linear aprende uma fronteira de decisão entre vetores de características de aeronaves e de fundo. Seu escore é

$$s(z)=w^Tz+b,$$

onde $z$ é o vetor HOG ou BoVW, $w$ contém os pesos aprendidos e $b$ é o intercepto. Na configuração inicial, usamos `LinearSVC` com $C=1$ e pesos de classe balanceados. Uma janela é aceita quando $s(z)>\tau$, com $\tau=0$ na referência. O escore não é uma probabilidade; aumentar $\tau$ torna o detector mais seletivo, podendo reduzir falsos positivos e também perder verdadeiros positivos. O limiar deve ser escolhido na validação, não no teste.

Para treinar os classificadores, extraímos recortes positivos da caixa anotada e até quatro negativos por imagem de regiões que não interceptam essa caixa. Na inferência, são avaliadas janelas de tamanhos e proporções diferentes, sem utilizar a anotação da imagem. HOG e SIFT compartilham a estratégia inicial de propostas. Uma mesma aeronave pode gerar várias caixas sobrepostas.

A supressão de não máximos (NMS) mantém a caixa de maior escore e elimina caixas concorrentes com sobreposição superior ao limiar de IoU; o processo é repetido para as caixas restantes. Na versão inicial, o limiar de NMS dos métodos clássicos é 0,4. Diminuir esse valor tende a suprimir mais caixas, mas pode eliminar objetos próximos. O princípio de manter máximos e suprimir respostas redundantes é relacionado à NMS do HW03, embora naquele exercício a operação fosse aplicada à magnitude de gradientes e à resposta de cantos, e aqui seja aplicada a caixas de detecção.

### 6. YOLOv8n — You Only Look Once

Diferentemente dos métodos clássicos, YOLO utiliza características aprendidas por uma rede neural convolucional. O *backbone* extrai representações hierárquicas, o *neck* agrega informações de diferentes escalas e a cabeça de detecção estima caixas e escores de classes. O YOLOv8 possui cabeça de detecção sem âncoras predefinidas (*anchor-free*). A imagem é processada em uma passagem pela rede, seguida de pós-processamento, evitando a extração independente de descritores para cada janela deslizante.

Neste trabalho, utilizamos `yolov8n.pt`, variante compacta pré-treinada no COCO, filtrando apenas a classe `airplane`. O limiar inicial de confiança é 0,25 e o tamanho de inferência solicitado à biblioteca é 640 pixels (`imgsz=640`). O mesmo modelo é avaliado em CPU e GPU. A comparação não controla a quantidade ou a origem dos dados de treinamento: os classificadores clássicos são treinados no subconjunto FGVC-Aircraft, enquanto o YOLO utiliza pesos obtidos em um conjunto externo. O ajuste fino disponível no código é opcional e não foi realizado nos resultados de referência.

### 7. Protocolo experimental

Utilizamos FGVC-Aircraft 2013b, originalmente destinado à classificação fina de aeronaves e que disponibiliza uma caixa da aeronave principal por fotografia. A preparação utiliza as divisões oficiais, com seleção pseudoaleatória reproduzível (semente 42). A faixa inferior de 20 pixels é removida, seguindo a recomendação do dataset; as imagens são reduzidas, quando necessário, para dimensão máxima de 512 pixels, preservando a proporção e ajustando as coordenadas das caixas. Isso mantém a mesma entrada de referência para os três métodos.

| Conjunto | Imagens | Finalidade |
|---|---:|---|
| Treinamento | 240 | Aprender SVM e vocabulário visual |
| Validação | 24 | Selecionar parâmetros dos métodos clássicos, quando calibrados |
| Teste | 30 | Avaliar as configurações selecionadas |

Os resultados de referência foram obtidos com parâmetros iniciais, sem calibração na validação. As versões revisadas, caso incorporadas, devem selecionar seus parâmetros usando somente a validação e registrar as alterações. O manifesto registra os IDs e coordenadas para assegurar a comparação sobre as mesmas imagens. A resolução e o tamanho da amostra foram escolhidos para viabilizar o experimento no prazo disponível.

### 8. Métricas de avaliação

A sobreposição entre uma caixa prevista $B_p$ e a anotação $B_g$ é medida pela interseção sobre união:

$$IoU(B_p,B_g)=\frac{|B_p\cap B_g|}{|B_p\cup B_g|}.$$

Uma imagem com pelo menos uma predição de $IoU\geq0.5$ produz um verdadeiro positivo (TP), limitado a um por imagem. Todas as outras caixas previstas contam como falsos positivos (FP); se nenhuma caixa atingir o limiar, a imagem produz um falso negativo (FN). Esse protocolo avalia a aeronave principal anotada, e não todas as aeronaves visíveis. As métricas agregadas são

$$Precision=\frac{TP}{TP+FP},\qquad Recall=\frac{TP}{TP+FN},\qquad F1=\frac{2\,Precision\,Recall}{Precision+Recall}.$$

A precisão indica a proporção de caixas consideradas corretas; o recall indica a proporção de alvos anotados localizados; o F1 sintetiza ambas as medidas. Também registramos a média do maior IoU de cada imagem, incluindo zero quando não há caixas, e o tempo médio de inferência após aquecimento, excluindo treinamento, leitura de arquivos e geração de gráficos. A taxa estimada de imagens por segundo é o inverso do tempo médio em segundos. Ela não representa a velocidade de uma aplicação completa em vídeo.

**Limitações do protocolo:** todas as fotografias possuem uma aeronave principal anotada; portanto, a avaliação não mede o comportamento em imagens sem aeronaves. Aviões secundários não anotados podem ser contados como FP. O melhor IoU médio pode ser favorecido por um grande número de propostas, devendo ser interpretado junto com precisão e F1. Os tempos em CPU e GPU e entre sessões distintas do Colab não constituem um benchmark de hardware controlado. A amostra pequena e a diferença de treinamento impedem generalizações sobre superioridade universal entre algoritmos.

### Referências

- LAUREANO, G. T. *Low Level Features – Part 01; Part 02; Image Filtering; Image Scaling*. Material didático da disciplina Visão Computacional, Instituto de Informática/UFG. HW03 e exercício de pirâmides de imagens.
- DALAL, N.; TRIGGS, B. *Histograms of Oriented Gradients for Human Detection*. CVPR, 2005. DOI: [10.1109/CVPR.2005.177](https://doi.org/10.1109/CVPR.2005.177).
- LOWE, D. G. *Distinctive Image Features from Scale-Invariant Keypoints*. International Journal of Computer Vision, v. 60, p. 91–110, 2004. DOI: [10.1023/B:VISI.0000029664.99615.94](https://doi.org/10.1023/B:VISI.0000029664.99615.94).
- SIVIC, J.; ZISSERMAN, A. *Video Google: A Text Retrieval Approach to Object Matching in Videos*. ICCV, 2003. Referência para a representação por palavras visuais.
- MAJI, S. et al. *Fine-Grained Visual Classification of Aircraft*. 2013. [Dataset e documentação](https://www.robots.ox.ac.uk/~vgg/data/fgvc-aircraft/).
- [scikit-image — Histogram of Oriented Gradients](https://scikit-image.org/docs/stable/auto_examples/features_detection/plot_hog.html); [OpenCV — Introduction to SIFT](https://docs.opencv.org/4.11.0/da/df5/tutorial_py_sift_intro.html); [scikit-learn — LinearSVC](https://scikit-learn.org/stable/modules/generated/sklearn.svm.LinearSVC.html); [Ultralytics — YOLOv8](https://docs.ultralytics.com/models/yolov8/).

# Óculos virtuais com Python e OpenCV

O filtro acompanha a imagem da webcam e ajusta uma armação de óculos ao rosto em tempo real. A distância entre os olhos determina a largura da armação. A diferença de altura entre eles permite calcular a inclinação.

![Armação com fundo transparente usada pelo filtro](Oculos.png)

## Como executar

Use Python 3 em um computador com webcam e interface gráfica. Na pasta do repositório, execute no PowerShell em Windows

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install opencv-python
.\.venv\Scripts\python.exe face_tracking.py
```

Em Linux ou macOS, use `python3` para criar o ambiente e `.venv/bin/python` nos comandos seguintes. Permita o acesso à câmera quando solicitado. Pressione **Esc** na janela do filtro para sair.

## Como funciona

1. [face_tracking.py](face_tracking.py) abre a câmera de índice 0 e converte cada quadro para tons de cinza.
2. Os classificadores Haar incluídos no OpenCV localizam rostos frontais e possíveis olhos em cada rosto.
3. O programa compara pares de olhos e considera a separação horizontal e a diferença de altura. A largura dos óculos corresponde a cerca de 2,4 vezes a distância entre os centros dos olhos.
4. O filtro redimensiona e gira [Oculos.png](Oculos.png) e usa a transparência da imagem para sobrepor a armação ao vídeo.

## Experimentos e limitações

| Experimento | O que observar |
| --- | --- |
| Aproxime-se da câmera e incline a cabeça levemente. | Veja se a largura e a rotação acompanham o movimento. |
| Cubra um olho ou fique de perfil. | O rosto pode continuar detectado mesmo quando o filtro perde o par de olhos. |
| Compare iluminação frontal e contraluz. | A distância útil e a estabilidade variam com a câmera, o contraste e o movimento. |
| Coloque dois rostos no quadro. | Compare o contador de rostos com o número de armações exibidas. |

**Detecção e reconhecimento.** O programa procura padrões visuais de rostos e olhos. Ele não identifica pessoas. Óculos escuros, máscaras e oclusões podem reduzir a precisão.

Se a armação não carregar, confira se você executou o script na pasta de `Oculos.png` e se o arquivo mantém o canal alfa. Se a câmera não abrir, confira as permissões do sistema e se outro aplicativo já está usando a webcam.

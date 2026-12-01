# Inspector RETIE: verificación automática de conexiones fase, neutro y tierra con visión computacional

Proyecto final de **Visión Computacional con Deep Learning** (Universidad Autónoma de Occidente, 2026-2). Profesor: Nicolás Llanos Neuta.
Integrantes: Leonardo Monsalve Gómez, Alfonso Marino Alfonso López y Juan Esteban Ruiz Calero.

Con la cámara del celular, el sistema **detecta los 3 conductores de una bornera o un tomacorriente, reconoce su rol por el color (código RETIE) y decide si cada uno llega a su borne**. Entrega un veredicto **OK / NO OK / REVISAR** con la posición del error, el tipo de falla (sustitución, intercambio o ciclo), el nivel de riesgo y la instrucción de corrección. Todo pasa en una **app móvil** que corre el modelo dentro del teléfono, sin servidor y sin internet.

![Pipeline](docs/pipeline.png)

## Qué tiene de particular
- **Detector propio entrenado desde cero** (sin pesos preentrenados): una sola etapa, sin anclas. Predice el centro de cada cable (idea de CenterNet) y usa una skip connection tipo U-Net. Tiene unos 5 M de parámetros.
- **Posproceso con reglas eléctricas**: deduce a qué borne llegó cada cable invertido, el tipo de error y el riesgo (fase y tierra cruzadas = CRÍTICO). Verificado al 100 % con las anotaciones reales.
- **App móvil (PWA)**: corre el modelo en el celular con ONNX Runtime Web. Da alerta de color, vibración y sonido, instrucciones, historial, tablero del turno y exportación a CSV. Su lógica en JavaScript da **el mismo diagnóstico** que el notebook (verificado en 40 de 40 imágenes).
- **Evaluación en dos niveles**: el modelo (mAP por clase, matriz de confusión) y el sistema (exactitud del veredicto, **tasa de falsos OK** y tipo de error frente a los metadatos).

## Estructura
```
├── Proyecto_Final_VC_RETIE.ipynb   # notebook principal: las 6 fases, experimentos, evaluación y exportación
├── retie_core.py                   # modelo, decodificación, posproceso, dibujo e inspección (Python)
├── app_movil/                      # APP PARA CELULAR (abrir index.html desde un servidor HTTPS)
│   ├── index.html, estilos.css     # interfaz: Inspeccionar · Historial · Ajustes
│   ├── retie.js                    # preproceso, decodificación y posproceso (traducción de retie_core.py)
│   ├── app.js                      # cámara, alertas, historial, tablero y CSV
│   ├── modelo_retie.onnx, config.json  # modelo final entrenado en el notebook (C · sin skip)
│   ├── ort/                        # ONNX Runtime Web (corre el modelo en el navegador)
│   └── manifest.json, sw.js, iconos   # instalación como app y funcionamiento sin internet
├── app_gradio.py                   # vista web opcional para computador
├── resultados/                     # figuras y CSV de la ejecución final (curvas, matrices, evaluación, registro)
├── docs/pipeline.png, docs/guion_video.md
└── requirements.txt
```

## Cómo ejecutarlo
### 1. Entrenar y evaluar (Google Colab)
1. Sube `dataset_monofasico_RETIE.zip` a `MyDrive/proyecto_vc/` en Google Drive.
2. Abre `Proyecto_Final_VC_RETIE.ipynb` en Colab, elige **GPU (T4)** y ejecuta todo. Tarda unos 40 minutos con los 4 experimentos.
3. En `salidas/app_movil_modelo/` quedan `modelo_retie.onnx` y `config.json`. La app ya trae los de esta ejecución; si vuelves a entrenar, cópialos dentro de `app_movil/`.

### 2. Publicar la app y abrirla en el celular (GitHub Pages, gratis)
La cámara del navegador exige HTTPS, y GitHub Pages lo da:
1. Sube el repositorio a GitHub (con la carpeta `app_movil/` y el modelo nuevo).
2. En el repositorio: *Settings → Pages → Branch: `main`, carpeta `/ (root)` → Save*.
3. Al minuto, la app queda en `https://<usuario>.github.io/<repositorio>/app_movil/`.
4. Ábrela en el celular, permite la cámara y **agrégala a la pantalla de inicio**: en Android, menú ⋮ → *Agregar a pantalla principal*; en iPhone (Safari), botón compartir → *Agregar a inicio*. Desde ahí funciona como una app, incluso sin internet.

Para probarla en el computador: doble clic en `app_movil/iniciar_app.bat` (Windows), o `cd app_movil` y `python -m http.server 8000`, y abre `http://localhost:8000`. No funciona abriendo `index.html` con doble clic, porque el navegador bloquea la carga del modelo desde `file://`. Si la abres desde el celular por la red local (sin HTTPS), la cámara en vivo no funciona, pero el botón **Tomar o subir foto** sí.

### 3. Uso
- **Inspeccionar**: encuadra la conexión en la guía y toca *Inspeccionar*, o usa *Tomar o subir foto*. Recibes la alerta (verde, roja con vibración y pitidos, o amarilla), la foto anotada, las instrucciones y la tabla cable / borne / estado.
- **Historial**: tablero del turno (aprobadas, bloqueadas, tipos de error y severidad), registro con miniaturas, exportar CSV y borrar.
- **Ajustes**: umbral de confianza, vibración y sonido, y cargar otro modelo (`.onnx` + `config.json`).

## Datos
`dataset_monofasico_RETIE`: 1500 imágenes **sintéticas** de 512×512 con 3 cajas por imagen en formato COCO y 6 clases: `fase_correcta`, `neutro_correcto`, `tierra_correcta`, `fase_invertida`, `neutro_invertido` y `tierra_invertida`. Tiene 7 fondos, borneras y tomacorrientes, y marcas F/L, N y T/PE/GND/símbolo. Partición: 850 de entrenamiento y 150 de validación (de `dataset/`) y **500 de prueba** (`validacion/`).

## Resultados
Modelo final: **C · sin skip** (4,4 M de parámetros, entrenado desde cero en 21 min en una GPU T4). Conjunto de prueba: 500 imágenes que el modelo nunca vio.

| Métrica (prueba) | Valor |
|---|---|
| mAP@0.5 | **0,913** |
| mAP@0.75 | 0,875 |
| mAP@[.5:.95] | **0,673** |
| Cables con la clase exacta (de los localizados) | 94,2 % |
| Exactitud del veredicto OK / NO OK | 88,4 % |
| Conexiones con error detectadas | **99,0 %** |
| Tasa de falsos OK (conexión mala aprobada) | **1,0 %** (3 de 306) |
| Tasa de falsas alarmas (correcta enviada a revisión) | 19,6 % |
| Tipo de error diagnosticado correctamente | 82,8 % |
| Tiempo por imagen | 3,1 ms en GPU · 69 ms en CPU |

| Experimento | Parámetros | mAP@0.5 (prueba) | mAP@[.5:.95] (prueba) | Lectura |
|---|---|---|---|---|
| A · base | 4,97 M | 0,909 | 0,673 | referencia |
| B · sin aumento de datos | 4,97 M | 0,776 | 0,664 | sobreajuste: la decisión que más aporta es el aumento |
| C · sin skip connection | 4,38 M | **0,913** | **0,673** | igual al base con menos parámetros: elegido |
| D · mitad de canales | 1,24 M | 0,844 | 0,633 | 4 veces más pequeño, pierde 4 puntos |

Hallazgos principales: casi todos los errores son de **estado** (76) y no de **color** (11), y el punto débil son las **borneras** con bornes pegados (veredicto correcto 78 % frente a 97 % en tomacorrientes).

## Limitaciones
Los datos son sintéticos, y el desempeño con fotos reales debe medirse (sección 9.5 del notebook). El alcance es solo monofásico de 3 hilos a 120 V. El color depende de la iluminación, así que conviene buena luz al tomar la foto.

## Referencias principales
RETIE (Res. 90708 de 2013, código de colores para conductores) · Zhou et al. (2019), *Objects as points* · Lin et al. (2017), *Focal loss* · Ronneberger et al. (2015), *U-Net* · Rezatofighi et al. (2019), *GIoU* · Tobin et al. (2017), *Domain randomization* · ONNX Runtime Web. Lista completa en el notebook.

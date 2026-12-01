# -*- coding: utf-8 -*-
"""
retie_core.py
Núcleo del sistema de verificación de conexiones fase / neutro / tierra (RETIE).

Contiene lo que comparten el notebook y las aplicaciones:
  - configuración (clases, roles, colores),
  - el detector DetectorRETIE (entrenado desde cero, sin pesos preentrenados),
  - la decodificación de la salida de la red (picos + NMS),
  - el posproceso que convierte detecciones en un diagnóstico RETIE,
  - el dibujo del resultado y la función inspeccionar() de punta a punta.

Proyecto final · Visión Computacional con Deep Learning · UAO
Leonardo Monsalve Gómez, Alfonso Marino Alfonso López, Juan Esteban Ruiz Calero
"""
# ==== BLOQUE: configuracion ====
import itertools, os, time, json, csv, datetime
import numpy as np
import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.ops import nms

# Las 6 clases del dataset, en el orden de sus id (1..6) -> índices 0..5 en la red
CLASES = ['fase_correcta', 'neutro_correcto', 'tierra_correcta',
          'fase_invertida', 'neutro_invertido', 'tierra_invertida']
NUM_CLASES = len(CLASES)

# Cada clase se descompone en dos partes que el posproceso usa por separado:
#   rol del cable (lo dice su COLOR)  y  estado (si coincide o no con el borne)
ROL_DE_CLASE = ['fase', 'neutro', 'tierra', 'fase', 'neutro', 'tierra']
ESTA_INVERTIDA = [False, False, False, True, True, True]
ROLES = ['fase', 'neutro', 'tierra']

# Código de colores RETIE para un circuito monofásico de 3 hilos
COLOR_RETIE = {'fase': 'negro, rojo o azul', 'neutro': 'blanco', 'tierra': 'verde'}
MARCAS_BORNE = {'fase': 'F / L', 'neutro': 'N', 'tierra': 'T / PE / GND / símbolo de tierra'}

N_CABLES_ESPERADOS = 3          # monofásico 3 hilos: fase, neutro y tierra

# ==== BLOQUE: modelo ====
class ConvBNReLU(nn.Module):
    """conv k×k → BatchNorm → ReLU"""
    def __init__(self, c_in, c_out, k=3, s=1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(c_in, c_out, kernel_size=k, stride=s, padding=k // 2, bias=False),
            nn.BatchNorm2d(c_out),
            nn.ReLU(inplace=True))

    def forward(self, x):
        return self.net(x)


class DobleConv(nn.Module):
    """(conv 3×3 → BN → ReLU) × 2, el mismo bloque de la U-Net de clase"""
    def __init__(self, c_in, c_out):
        super().__init__()
        self.net = nn.Sequential(ConvBNReLU(c_in, c_out), ConvBNReLU(c_out, c_out))

    def forward(self, x):
        return self.net(x)


class Bajar(nn.Module):
    """max-pool 2×2 → DobleConv: divide la resolución entre 2"""
    def __init__(self, c_in, c_out):
        super().__init__()
        self.net = nn.Sequential(nn.MaxPool2d(2), DobleConv(c_in, c_out))

    def forward(self, x):
        return self.net(x)


class DetectorRETIE(nn.Module):
    """
    Detector de una etapa, sin anclas, entrenado desde cero.

    Codificador: stem (stride 2) + 4 niveles Bajar  ->  mapas a 1/4, 1/8, 1/16 y 1/32.
    Cuello: como en la U-Net, se sube el mapa de 1/32 con una convolución transpuesta
            y se concatena con el de 1/16 (skip connection). Así el mapa final combina
            "qué hay" (1/32, mucho contexto) con "dónde está" (1/16, más detalle).
    Cabeza: en cada celda de la rejilla de 1/16 predice
            1 valor de "centro de objeto" (heatmap), 6 puntajes de clase y 4 de caja.
    """
    STRIDE = 16

    def __init__(self, base=32, n_clases=NUM_CLASES, usar_skip=True):
        super().__init__()
        c = [base, base * 2, base * 4, base * 8, base * 8]
        self.base, self.usar_skip = base, usar_skip
        self.stem = ConvBNReLU(3, c[0], k=3, s=2)          # 1/2
        self.down1 = Bajar(c[0], c[1])                      # 1/4
        self.down2 = Bajar(c[1], c[2])                      # 1/8
        self.down3 = Bajar(c[2], c[3])                      # 1/16
        self.down4 = Bajar(c[3], c[4])                      # 1/32
        self.up = nn.ConvTranspose2d(c[4], c[3], kernel_size=2, stride=2)
        self.fusion = DobleConv(c[3] * 2 if usar_skip else c[3], c[3])
        self.cabeza = nn.Sequential(ConvBNReLU(c[3], c[3]),
                                    nn.Conv2d(c[3], 1 + n_clases + 4, kernel_size=1))
        # El heatmap arranca cerca de 0 (casi todas las celdas son fondo): estabiliza el inicio
        nn.init.constant_(self.cabeza[-1].bias[0], -2.19)

    def forward(self, x):
        x = self.stem(x)
        x = self.down1(x)
        x = self.down2(x)
        x16 = self.down3(x)          # 1/16
        x32 = self.down4(x16)        # 1/32 (el más profundo)
        x = self.up(x32)             # 1/32 -> 1/16
        if self.usar_skip:
            x = torch.cat([x16, x], dim=1)
        x = self.fusion(x)
        return self.cabeza(x)        # B × (1 + 6 + 4) × H/16 × W/16


def contar_parametros(modelo):
    return sum(p.numel() for p in modelo.parameters() if p.requires_grad)

# ==== BLOQUE: decodificacion ====
def separar_salida(salida):
    """Divide la salida cruda de la red en heatmap, clases y caja."""
    hm = salida[:, 0]                    # B × h × w   (logit del centro)
    cls = salida[:, 1:1 + NUM_CLASES]    # B × 6 × h × w
    caja = salida[:, 1 + NUM_CLASES:]    # B × 4 × h × w  (dx, dy, w, h)
    return hm, cls, caja


def cajas_desde_salida(caja, tam):
    """Convierte la regresión de cada celda en cajas [x1, y1, x2, y2] en píxeles del tamaño de entrada."""
    B, _, h, w = caja.shape
    s = tam / w
    ys, xs = torch.meshgrid(torch.arange(h, device=caja.device), torch.arange(w, device=caja.device), indexing='ij')
    cx = (xs + torch.sigmoid(caja[:, 0])) * s           # desplazamiento dentro de la celda
    cy = (ys + torch.sigmoid(caja[:, 1])) * s
    bw = torch.sigmoid(caja[:, 2]) * tam                # ancho y alto como fracción de la imagen
    bh = torch.sigmoid(caja[:, 3]) * tam
    return torch.stack([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], dim=1)  # B × 4 × h × w


@torch.no_grad()
def decodificar(salida, tam, umbral=0.3, top_k=10, iou_nms=0.5):
    """
    Salida de la red -> lista (una por imagen) de dicts con boxes, scores y labels.
    1. Picos del heatmap: una celda es candidata si es el máximo de su vecindad 3×3.
    2. Puntaje = probabilidad de centro × probabilidad de la clase ganadora.
    3. NMS sin distinguir clase (dos cables no pueden ocupar el mismo lugar).
    """
    hm, cls, caja = separar_salida(salida.float())
    hm = torch.sigmoid(hm)
    picos = (hm == F.max_pool2d(hm[:, None], 3, stride=1, padding=1)[:, 0]).float() * hm
    prob_cls = cls.softmax(dim=1)
    p_cls, etiqueta = prob_cls.max(dim=1)
    puntaje = picos * p_cls
    cajas = cajas_desde_salida(caja, tam)
    resultados = []
    for b in range(salida.shape[0]):
        p = puntaje[b].flatten()
        k = min(top_k, p.numel())
        val, idx = p.topk(k)
        mantener = val >= umbral
        val, idx = val[mantener], idx[mantener]
        bx = cajas[b].reshape(4, -1)[:, idx].T.clamp(0, tam)
        lb = etiqueta[b].flatten()[idx]
        if len(idx) > 0:
            keep = nms(bx, val, iou_nms)
            bx, val, lb = bx[keep], val[keep], lb[keep]
        resultados.append({'boxes': bx.cpu(), 'scores': val.cpu(), 'labels': lb.cpu()})
    return resultados

# ==== BLOQUE: posproceso ====
def ordenar_posiciones(cajas):
    """Numera los cables P1, P2, P3 a lo largo de la dirección en que están alineados los bornes."""
    centros = np.array([[(b[0] + b[2]) / 2, (b[1] + b[3]) / 2] for b in cajas])
    if len(centros) < 2:
        return list(range(len(centros)))
    eje = 0 if np.ptp(centros[:, 0]) >= np.ptp(centros[:, 1]) else 1   # horizontal o vertical
    return list(np.argsort(centros[:, eje]))


def inferir_bornes(roles_cable, invertidos):
    """
    Deduce a qué borne (rol) está conectado cada cable.
    - Un cable correcto está en el borne de su mismo rol.
    - En monofásico de 3 hilos hay exactamente un borne de fase, uno de neutro y uno de tierra.
    - Un cable invertido está en un borne de rol distinto al suyo.
    Se prueban todas las asignaciones posibles de los bornes libres y se guardan las consistentes.
    """
    n = len(roles_cable)
    borne = [roles_cable[i] if not invertidos[i] else None for i in range(n)]
    libres = [r for r in ROLES if r not in [b for b in borne if b is not None]]
    idx_inv = [i for i in range(n) if invertidos[i]]
    opciones = []
    if len(idx_inv) == len(libres):
        for perm in itertools.permutations(libres):
            if all(perm[k] != roles_cable[i] for k, i in enumerate(idx_inv)):
                opciones.append(perm)
    if len(opciones) == 1:
        for k, i in enumerate(idx_inv):
            borne[i] = opciones[0][k]
        return borne, True
    return borne, len(idx_inv) == 0          # ambiguo (por ejemplo una rotación de los 3)


def riesgo_conexion(rol_cable, rol_borne):
    """Riesgo eléctrico de que un cable de rol_cable termine en un borne de rol_borne."""
    par = {rol_cable, rol_borne}
    if 'tierra' in par and 'fase' in par:
        return 3, ('CRÍTICO', 'fase y tierra cruzadas: el conductor de protección (y las partes metálicas '
                              'conectadas a él) puede quedar energizado; riesgo de electrocución')
    if par == {'fase', 'neutro'}:
        return 2, ('ALTO', 'polaridad invertida: el interruptor o la protección quedarían sobre el neutro '
                           'y el equipo seguiría energizado aun apagado')
    if par == {'neutro', 'tierra'}:
        return 2, ('ALTO', 'neutro y tierra cruzados: circula corriente por el conductor de protección '
                           'y la puesta a tierra deja de ser confiable')
    return 1, ('MEDIO', 'conductor con color no reglamentario')


def interpretar_conexion(cajas, puntajes, etiquetas, n_esperados=N_CABLES_ESPERADOS):
    """
    Convierte las detecciones del modelo en un diagnóstico útil para el operario.
    El modelo solo dice qué cable ve, dónde y si su color coincide con el borne;
    esta función decide el veredicto, el tipo de error, el riesgo y qué corregir.
    """
    cajas = [list(map(float, b)) for b in cajas]
    puntajes = [float(s) for s in puntajes]
    etiquetas = [int(l) for l in etiquetas]
    # Solo hay 3 cables por conexión: nos quedamos con las 3 detecciones más seguras
    orden_conf = np.argsort(puntajes)[::-1][:n_esperados]
    cajas = [cajas[i] for i in orden_conf]
    puntajes = [puntajes[i] for i in orden_conf]
    etiquetas = [etiquetas[i] for i in orden_conf]
    orden = ordenar_posiciones(cajas)
    cajas = [cajas[i] for i in orden]
    puntajes = [puntajes[i] for i in orden]
    etiquetas = [etiquetas[i] for i in orden]

    roles = [ROL_DE_CLASE[l] for l in etiquetas]
    inv = [ESTA_INVERTIDA[l] for l in etiquetas]
    resultado = {'veredicto': 'OK', 'modo_error': 'ninguno', 'severidad': 'NINGUNA',
                 'n_cables': len(cajas), 'cables': [], 'mensajes': []}

    if len(cajas) < n_esperados:
        resultado.update(veredicto='REVISAR', modo_error='incompleto', severidad='ALTO')
        resultado['mensajes'].append(f'Se detectaron {len(cajas)} de {n_esperados} cables: '
                                     'falta un conductor o no es visible. Revisión manual.')

    bornes, deducido = inferir_bornes(roles, inv) if len(cajas) == n_esperados else ([None] * len(cajas), False)
    nivel_max = 0
    for k in range(len(cajas)):
        cable = {'posicion': f'P{k + 1}', 'bbox': [round(v, 1) for v in cajas[k]],
                 'clase': CLASES[etiquetas[k]], 'confianza': round(puntajes[k], 3),
                 'rol_cable': roles[k], 'rol_borne': bornes[k],
                 'estado': 'invertido' if inv[k] else 'correcto'}
        resultado['cables'].append(cable)
        if inv[k]:
            if bornes[k] is not None:
                nivel, (sev, motivo) = riesgo_conexion(roles[k], bornes[k])
                resultado['mensajes'].append(
                    f"{cable['posicion']}: cable de {roles[k]} ({COLOR_RETIE[roles[k]]}) conectado al borne de "
                    f"{bornes[k]} ({MARCAS_BORNE[bornes[k]]}). Reubicar o reemplazar. Riesgo {sev}: {motivo}.")
            else:
                nivel, sev = 2, 'ALTO'
                resultado['mensajes'].append(
                    f"{cable['posicion']}: cable de {roles[k]} ({COLOR_RETIE[roles[k]]}) en un borne que no es de {roles[k]}.")
            nivel_max = max(nivel_max, nivel)

    n_inv = sum(inv)
    roles_correctos = [roles[k] for k in range(len(roles)) if not inv[k]]
    if len(roles_correctos) != len(set(roles_correctos)):
        # Físicamente imposible: dos cables "correctos" del mismo rol (solo hay un borne de cada tipo)
        resultado.update(veredicto='REVISAR', modo_error='inconsistente', severidad='ALTO')
        resultado['mensajes'].append('Predicción inconsistente (dos cables correctos del mismo rol). '
                                     'Repetir la captura o revisar manualmente.')
        return resultado
    if n_inv == 3 and not deducido and len(set(roles)) == 3:
        nivel_max = 3      # en cualquier rotación de F, N y T, la fase o la tierra cae en el borne del otro
    if n_inv > 0:
        resultado['veredicto'] = 'NO OK'
        resultado['modo_error'] = {1: 'sustitucion', 2: 'intercambio'}.get(n_inv, 'ciclo')
        resultado['severidad'] = {1: 'MEDIO', 2: 'ALTO', 3: 'CRÍTICO'}[nivel_max]
        if n_inv == 3 and not deducido:
            resultado['mensajes'].append('Los tres conductores están rotados: rehacer la conexión completa '
                                         'siguiendo el código de colores.')
    elif resultado['veredicto'] == 'OK':
        resultado['mensajes'].append('Conexión conforme al código de colores RETIE (fase, neutro y tierra en su borne).')
    return resultado

# ==== BLOQUE: dibujo ====
_COLOR_OK = (46, 160, 67)      # RGB
_COLOR_MAL = (215, 38, 61)
_COLOR_REV = (240, 160, 20)


def _fuente(tam):
    from PIL import ImageFont
    import matplotlib
    ruta = os.path.join(matplotlib.get_data_path(), 'fonts', 'ttf', 'DejaVuSans-Bold.ttf')
    try:
        return ImageFont.truetype(ruta, tam)
    except OSError:
        return ImageFont.load_default()


def dibujar_resultado(img_rgb, resultado, ancho_salida=640):
    """Foto con una caja por cable (verde = correcto, rojo = invertido) y una franja con el veredicto."""
    from PIL import Image, ImageDraw
    h, w = img_rgb.shape[:2]
    esc = ancho_salida / w
    img = cv2.resize(img_rgb, (ancho_salida, int(h * esc)))
    banda = 70
    lienzo = Image.new('RGB', (img.shape[1], img.shape[0] + banda), (30, 30, 30))
    lienzo.paste(Image.fromarray(img), (0, banda))
    d = ImageDraw.Draw(lienzo)
    f_t, f_c = _fuente(26), _fuente(15)
    for c in resultado['cables']:
        x1, y1, x2, y2 = [v * esc for v in c['bbox']]
        col = _COLOR_MAL if c['estado'] == 'invertido' else _COLOR_OK
        d.rectangle([x1, y1 + banda, x2, y2 + banda], outline=col, width=4)
        txt = f"{c['posicion']} {c['rol_cable']} {'MAL' if c['estado'] == 'invertido' else 'OK'} {c['confianza']:.2f}"
        tw = d.textlength(txt, font=f_c)
        d.rectangle([x1, y1 + banda, x1 + tw + 8, y1 + banda + 20], fill=col)
        d.text((x1 + 4, y1 + banda + 2), txt, fill=(255, 255, 255), font=f_c)
    col_v = {'OK': _COLOR_OK, 'NO OK': _COLOR_MAL}.get(resultado['veredicto'], _COLOR_REV)
    d.rectangle([0, 0, lienzo.width, banda], fill=col_v)
    d.text((14, 8), resultado['veredicto'], fill=(255, 255, 255), font=f_t)
    sub = (f"error: {resultado['modo_error']}  ·  riesgo: {resultado['severidad']}"
           if resultado['veredicto'] != 'OK' else 'conexión conforme RETIE')
    d.text((14, 42), sub, fill=(255, 255, 255), font=f_c)
    return np.array(lienzo)

# ==== BLOQUE: inspeccion ====
def preparar_imagen(img_rgb, tam, media, std):
    """Redimensiona a tam×tam y normaliza con la media y desviación del entrenamiento."""
    x = cv2.resize(img_rgb, (tam, tam), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    x = (x - np.array(media, np.float32)) / np.array(std, np.float32)
    return torch.from_numpy(x).permute(2, 0, 1)


def validar_entrada(img_rgb, lado_min=256, nitidez_min=15.0, brillo=(35, 225)):
    """Control de calidad de la foto antes de inferir: tamaño, nitidez (varianza del Laplaciano) y brillo."""
    problemas = []
    h, w = img_rgb.shape[:2]
    gris = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    nitidez = float(cv2.Laplacian(gris, cv2.CV_64F).var())
    media = float(gris.mean())
    if min(h, w) < lado_min:
        problemas.append(f'resolución baja ({w}x{h})')
    if nitidez < nitidez_min:
        problemas.append(f'imagen borrosa (nitidez {nitidez:.0f})')
    if not brillo[0] <= media <= brillo[1]:
        problemas.append(f'iluminación inadecuada (brillo medio {media:.0f})')
    return len(problemas) == 0, problemas, {'nitidez': round(nitidez, 1), 'brillo': round(media, 1)}


@torch.no_grad()
def inspeccionar(img_rgb, modelo, cfg, device='cpu', umbral=0.3):
    """
    Pipeline completo para UNA foto:
    validar -> preprocesar -> inferir -> decodificar -> interpretar (RETIE).
    Retorna el diagnóstico como diccionario (se puede guardar como JSON).
    """
    t0 = time.time()
    ok, problemas, calidad = validar_entrada(img_rgb)
    # Fotos no cuadradas (celular 4:3): se recorta el cuadrado central para no deformar los cables
    h, w = img_rgb.shape[:2]
    lado = min(h, w)
    y0, x0 = (h - lado) // 2, (w - lado) // 2
    recorte = img_rgb[y0:y0 + lado, x0:x0 + lado]
    x = preparar_imagen(recorte, cfg['tam'], cfg['media'], cfg['std'])[None].to(device)
    modelo.eval()
    det = decodificar(modelo(x), cfg['tam'], umbral=umbral)[0]
    esc = lado / cfg['tam']
    cajas = (det['boxes'].numpy() * esc + np.array([x0, y0, x0, y0])).tolist()
    resultado = interpretar_conexion(cajas, det['scores'].tolist(), det['labels'].tolist())
    resultado['calidad_imagen'] = calidad
    if not ok:
        resultado['mensajes'].insert(0, 'Advertencia de captura: ' + '; '.join(problemas))
    resultado['tiempo_ms'] = round((time.time() - t0) * 1000, 1)
    return resultado


def cargar_modelo(ruta, device='cpu'):
    """Carga el checkpoint exportado por el notebook (pesos + configuración)."""
    ck = torch.load(ruta, map_location=device, weights_only=False)
    cfg = ck['config']
    modelo = DetectorRETIE(base=cfg['base'], usar_skip=cfg.get('usar_skip', True)).to(device)
    modelo.load_state_dict(ck['pesos'])
    modelo.eval()
    return modelo, cfg

# ==== BLOQUE: integracion ====
def registrar(resultado, ruta_csv, nombre_imagen=''):
    """Agrega una fila al registro de inspecciones (trazabilidad de la estación)."""
    nuevo = not os.path.exists(ruta_csv)
    with open(ruta_csv, 'a', newline='', encoding='utf-8') as f:
        wr = csv.writer(f)
        if nuevo:
            wr.writerow(['fecha_hora', 'imagen', 'veredicto', 'modo_error', 'severidad', 'n_cables',
                         'detalle', 'tiempo_ms'])
        detalle = ' | '.join(f"{c['posicion']}:{c['clase']}" for c in resultado['cables'])
        wr.writerow([datetime.datetime.now().isoformat(timespec='seconds'), nombre_imagen, resultado['veredicto'],
                     resultado['modo_error'], resultado['severidad'], resultado['n_cables'], detalle,
                     resultado.get('tiempo_ms', '')])


def alerta_operario(resultado):
    """
    Traduce el veredicto en la alerta que da la app móvil al operario:
    pantalla verde (OK, puede continuar), roja con vibración y sonido (NO OK, bloquear y corregir)
    o amarilla (REVISAR, repetir la captura o revisión manual).
    """
    return {'OK': 'alerta VERDE: conexión aprobada, puede continuar',
            'NO OK': 'alerta ROJA + vibración y sonido: bloquear la pieza y corregir',
            'REVISAR': 'alerta AMARILLA: repetir la captura o revisar manualmente'}[resultado['veredicto']]

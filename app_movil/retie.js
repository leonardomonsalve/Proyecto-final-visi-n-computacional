/*
  retie.js: lógica del Inspector RETIE para la app móvil.
  Es la traducción a JavaScript de retie_core.py (mismo preproceso, decodificación y posproceso),
  para que el diagnóstico en el celular sea idéntico al del notebook.
*/
(function (global) {
  'use strict';

  const CLASES = ['fase_correcta', 'neutro_correcto', 'tierra_correcta',
                  'fase_invertida', 'neutro_invertido', 'tierra_invertida'];
  const NUM_CLASES = 6;
  const ROL_DE_CLASE = ['fase', 'neutro', 'tierra', 'fase', 'neutro', 'tierra'];
  const ESTA_INVERTIDA = [false, false, false, true, true, true];
  const ROLES = ['fase', 'neutro', 'tierra'];
  const COLOR_RETIE = { fase: 'negro, rojo o azul', neutro: 'blanco', tierra: 'verde' };
  const MARCAS_BORNE = { fase: 'F / L', neutro: 'N', tierra: 'T / PE / GND / símbolo de tierra' };
  const N_CABLES_ESPERADOS = 3;

  const sigmoide = (v) => 1 / (1 + Math.exp(-v));

  // ------------------------------------------------------------------ preproceso
  /** Recorta el cuadrado central (como en clase, para no deformar), lo lleva a tam×tam y normaliza. */
  function preprocesar(fuente, anchoFuente, altoFuente, cfg) {
    const lado = Math.min(anchoFuente, altoFuente);
    const x0 = Math.floor((anchoFuente - lado) / 2);
    const y0 = Math.floor((altoFuente - lado) / 2);
    const tam = cfg.tam;
    const lienzo = document.createElement('canvas');
    lienzo.width = tam; lienzo.height = tam;
    const ctx = lienzo.getContext('2d', { willReadFrequently: true });
    ctx.imageSmoothingEnabled = true; ctx.imageSmoothingQuality = 'high';
    ctx.drawImage(fuente, x0, y0, lado, lado, 0, 0, tam, tam);
    const px = ctx.getImageData(0, 0, tam, tam).data;
    const datos = new Float32Array(3 * tam * tam);
    const n = tam * tam;
    for (let i = 0; i < n; i++) {
      for (let c = 0; c < 3; c++) {
        datos[c * n + i] = (px[4 * i + c] / 255 - cfg.media[c]) / cfg.std[c];
      }
    }
    return { datos, recorte: { x0, y0, lado } };
  }

  /** Control de calidad de la foto: resolución, nitidez (varianza del Laplaciano) y brillo. */
  function validarEntrada(fuente, anchoFuente, altoFuente) {
    const L = 256;
    const c = document.createElement('canvas');
    c.width = L; c.height = L;
    const ctx = c.getContext('2d', { willReadFrequently: true });
    const lado = Math.min(anchoFuente, altoFuente);
    ctx.drawImage(fuente, (anchoFuente - lado) / 2, (altoFuente - lado) / 2, lado, lado, 0, 0, L, L);
    const p = ctx.getImageData(0, 0, L, L).data;
    const g = new Float32Array(L * L);
    let suma = 0;
    for (let i = 0; i < L * L; i++) { g[i] = 0.299 * p[4 * i] + 0.587 * p[4 * i + 1] + 0.114 * p[4 * i + 2]; suma += g[i]; }
    const brillo = suma / (L * L);
    let m = 0, m2 = 0, k = 0;
    for (let y = 1; y < L - 1; y++) {
      for (let x = 1; x < L - 1; x++) {
        const i = y * L + x;
        const lap = g[i - L] + g[i + L] + g[i - 1] + g[i + 1] - 4 * g[i];
        m += lap; m2 += lap * lap; k++;
      }
    }
    const nitidez = m2 / k - (m / k) ** 2;
    const problemas = [];
    if (Math.min(anchoFuente, altoFuente) < 256) problemas.push(`resolución baja (${anchoFuente}x${altoFuente})`);
    if (nitidez < 15) problemas.push(`imagen borrosa (nitidez ${nitidez.toFixed(0)})`);
    if (brillo < 35 || brillo > 225) problemas.push(`iluminación inadecuada (brillo medio ${brillo.toFixed(0)})`);
    return { ok: problemas.length === 0, problemas, calidad: { nitidez: +nitidez.toFixed(1), brillo: +brillo.toFixed(1) } };
  }

  // ------------------------------------------------------------------ decodificación
  function iou(a, b) {
    const ix = Math.max(0, Math.min(a[2], b[2]) - Math.max(a[0], b[0]));
    const iy = Math.max(0, Math.min(a[3], b[3]) - Math.max(a[1], b[1]));
    const inter = ix * iy;
    const ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter;
    return ua > 0 ? inter / ua : 0;
  }

  /** Salida de la red (1×11×h×w) -> detecciones: picos 3×3 del heatmap, puntaje = centro × clase, NMS. */
  function decodificar(salida, h, w, tam, umbral = 0.3, topK = 10, iouNms = 0.5) {
    const n = h * w;
    const s = tam / w;
    const hm = new Float32Array(n);
    for (let i = 0; i < n; i++) hm[i] = sigmoide(salida[i]);
    const cand = [];
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        const i = y * w + x;
        let esPico = true;
        for (let dy = -1; dy <= 1 && esPico; dy++) {
          for (let dx = -1; dx <= 1; dx++) {
            const yy = y + dy, xx = x + dx;
            if (yy < 0 || yy >= h || xx < 0 || xx >= w) continue;
            if (hm[yy * w + xx] > hm[i]) { esPico = false; break; }
          }
        }
        if (!esPico) continue;
        let mx = -Infinity;
        for (let c = 0; c < NUM_CLASES; c++) mx = Math.max(mx, salida[(1 + c) * n + i]);
        let sum = 0, mejor = 0, pMejor = -1;
        for (let c = 0; c < NUM_CLASES; c++) {
          const e = Math.exp(salida[(1 + c) * n + i] - mx);
          sum += e;
          if (e > pMejor) { pMejor = e; mejor = c; }
        }
        const puntaje = hm[i] * (pMejor / sum);
        const cx = (x + sigmoide(salida[(7) * n + i])) * s;
        const cy = (y + sigmoide(salida[(8) * n + i])) * s;
        const bw = sigmoide(salida[(9) * n + i]) * tam;
        const bh = sigmoide(salida[(10) * n + i]) * tam;
        const caja = [cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2].map((v) => Math.min(Math.max(v, 0), tam));
        cand.push({ caja, puntaje, etiqueta: mejor });
      }
    }
    cand.sort((a, b) => b.puntaje - a.puntaje);
    const top = cand.slice(0, topK).filter((d) => d.puntaje >= umbral);
    const quedan = [];
    for (const d of top) {
      if (quedan.every((q) => iou(q.caja, d.caja) <= iouNms)) quedan.push(d);
    }
    return quedan;
  }

  // ------------------------------------------------------------------ posproceso RETIE
  function permutaciones(arr) {
    if (arr.length <= 1) return [arr.slice()];
    const out = [];
    arr.forEach((v, i) => {
      for (const p of permutaciones(arr.slice(0, i).concat(arr.slice(i + 1)))) out.push([v].concat(p));
    });
    return out;
  }

  function inferirBornes(rolesCable, invertidos) {
    const n = rolesCable.length;
    const borne = rolesCable.map((r, i) => (invertidos[i] ? null : r));
    const usados = borne.filter((b) => b !== null);
    const libres = ROLES.filter((r) => !usados.includes(r));
    const idxInv = [];
    for (let i = 0; i < n; i++) if (invertidos[i]) idxInv.push(i);
    const opciones = [];
    if (idxInv.length === libres.length) {
      for (const perm of permutaciones(libres)) {
        if (idxInv.every((i, k) => perm[k] !== rolesCable[i])) opciones.push(perm);
      }
    }
    if (opciones.length === 1) {
      idxInv.forEach((i, k) => { borne[i] = opciones[0][k]; });
      return { borne, deducido: true };
    }
    return { borne, deducido: idxInv.length === 0 };
  }

  function riesgoConexion(rolCable, rolBorne) {
    const par = new Set([rolCable, rolBorne]);
    if (par.has('tierra') && par.has('fase'))
      return [3, 'CRÍTICO', 'fase y tierra cruzadas: el conductor de protección (y las partes metálicas conectadas a él) puede quedar energizado; riesgo de electrocución'];
    if (par.has('fase') && par.has('neutro') && par.size === 2)
      return [2, 'ALTO', 'polaridad invertida: el interruptor o la protección quedarían sobre el neutro y el equipo seguiría energizado aun apagado'];
    if (par.has('neutro') && par.has('tierra') && par.size === 2)
      return [2, 'ALTO', 'neutro y tierra cruzados: circula corriente por el conductor de protección y la puesta a tierra deja de ser confiable'];
    return [1, 'MEDIO', 'conductor con color no reglamentario'];
  }

  function ordenarPosiciones(cajas) {
    const c = cajas.map((b) => [(b[0] + b[2]) / 2, (b[1] + b[3]) / 2]);
    if (c.length < 2) return c.map((_, i) => i);
    const ptp = (k) => Math.max(...c.map((p) => p[k])) - Math.min(...c.map((p) => p[k]));
    const eje = ptp(0) >= ptp(1) ? 0 : 1;
    return c.map((p, i) => i).sort((a, b) => c[a][eje] - c[b][eje]);
  }

  /** Detecciones -> diagnóstico (veredicto, tipo de error, riesgo, borne inferido e instrucciones). */
  function interpretarConexion(dets, nEsperados = N_CABLES_ESPERADOS) {
    let d = dets.slice().sort((a, b) => b.puntaje - a.puntaje).slice(0, nEsperados);
    const orden = ordenarPosiciones(d.map((x) => x.caja));
    d = orden.map((i) => d[i]);
    const roles = d.map((x) => ROL_DE_CLASE[x.etiqueta]);
    const inv = d.map((x) => ESTA_INVERTIDA[x.etiqueta]);
    const res = { veredicto: 'OK', modo_error: 'ninguno', severidad: 'NINGUNA', n_cables: d.length, cables: [], mensajes: [] };

    if (d.length < nEsperados) {
      Object.assign(res, { veredicto: 'REVISAR', modo_error: 'incompleto', severidad: 'ALTO' });
      res.mensajes.push(`Se detectaron ${d.length} de ${nEsperados} cables: falta un conductor o no es visible. Revisión manual.`);
    }
    const { borne, deducido } = d.length === nEsperados ? inferirBornes(roles, inv) : { borne: d.map(() => null), deducido: false };
    let nivelMax = 0;
    d.forEach((x, k) => {
      const cable = { posicion: `P${k + 1}`, bbox: x.caja.map((v) => +v.toFixed(1)), clase: CLASES[x.etiqueta],
                      confianza: +x.puntaje.toFixed(3), rol_cable: roles[k], rol_borne: borne[k],
                      estado: inv[k] ? 'invertido' : 'correcto' };
      res.cables.push(cable);
      if (inv[k]) {
        let nivel;
        if (borne[k] !== null) {
          const [nv, sev, motivo] = riesgoConexion(roles[k], borne[k]);
          nivel = nv;
          res.mensajes.push(`${cable.posicion}: cable de ${roles[k]} (${COLOR_RETIE[roles[k]]}) conectado al borne de ${borne[k]} (${MARCAS_BORNE[borne[k]]}). Reubicar o reemplazar. Riesgo ${sev}: ${motivo}.`);
        } else {
          nivel = 2;
          res.mensajes.push(`${cable.posicion}: cable de ${roles[k]} (${COLOR_RETIE[roles[k]]}) en un borne que no es de ${roles[k]}.`);
        }
        nivelMax = Math.max(nivelMax, nivel);
      }
    });
    const nInv = inv.filter(Boolean).length;
    const correctos = roles.filter((_, k) => !inv[k]);
    if (correctos.length !== new Set(correctos).size) {
      Object.assign(res, { veredicto: 'REVISAR', modo_error: 'inconsistente', severidad: 'ALTO' });
      res.mensajes.push('Predicción inconsistente (dos cables correctos del mismo rol). Repetir la captura o revisar manualmente.');
      return res;
    }
    if (nInv === 3 && !deducido && new Set(roles).size === 3) nivelMax = 3;
    if (nInv > 0) {
      res.veredicto = 'NO OK';
      res.modo_error = { 1: 'sustitucion', 2: 'intercambio' }[nInv] || 'ciclo';
      res.severidad = { 1: 'MEDIO', 2: 'ALTO', 3: 'CRÍTICO' }[nivelMax];
      if (nInv === 3 && !deducido)
        res.mensajes.push('Los tres conductores están rotados: rehacer la conexión completa siguiendo el código de colores.');
    } else if (res.veredicto === 'OK') {
      res.mensajes.push('Conexión conforme al código de colores RETIE (fase, neutro y tierra en su borne).');
    }
    return res;
  }

  // ------------------------------------------------------------------ inspección completa
  /** validar -> preprocesar -> inferir (ONNX en el celular) -> decodificar -> interpretar. */
  async function inspeccionar(sesion, fuente, ancho, alto, cfg, umbral) {
    const t0 = performance.now();
    const val = validarEntrada(fuente, ancho, alto);
    const { datos, recorte } = preprocesar(fuente, ancho, alto, cfg);
    const entrada = new global.ort.Tensor('float32', datos, [1, 3, cfg.tam, cfg.tam]);
    const salida = (await sesion.run({ [sesion.inputNames[0]]: entrada }))[sesion.outputNames[0]];
    const [, , h, w] = salida.dims;
    const dets = decodificar(salida.data, h, w, cfg.tam, umbral);
    // cajas: de tam×tam al recorte cuadrado de la foto original
    const esc = recorte.lado / cfg.tam;
    dets.forEach((x) => {
      x.caja = [x.caja[0] * esc + recorte.x0, x.caja[1] * esc + recorte.y0, x.caja[2] * esc + recorte.x0, x.caja[3] * esc + recorte.y0];
    });
    const res = interpretarConexion(dets);
    res.calidad_imagen = val.calidad;
    if (!val.ok) res.mensajes.unshift('Advertencia de captura: ' + val.problemas.join('; '));
    res.recorte = recorte;
    res.tiempo_ms = +(performance.now() - t0).toFixed(1);
    return res;
  }

  // ------------------------------------------------------------------ dibujo
  const COLOR_OK = '#2ea043', COLOR_MAL = '#d7263d', COLOR_REV = '#f0a014';

  function dibujarResultado(lienzo, fuente, ancho, alto, res, anchoSalida = 900) {
    const r = res.recorte;
    const esc = anchoSalida / r.lado;
    lienzo.width = anchoSalida; lienzo.height = anchoSalida;
    const ctx = lienzo.getContext('2d');
    ctx.drawImage(fuente, r.x0, r.y0, r.lado, r.lado, 0, 0, anchoSalida, anchoSalida);
    const fs = Math.round(anchoSalida / 34);
    ctx.font = `bold ${fs}px system-ui, sans-serif`;
    ctx.lineWidth = Math.max(3, anchoSalida / 180);
    for (const c of res.cables) {
      const [x1, y1, x2, y2] = c.bbox.map((v, i) => (v - (i % 2 === 0 ? r.x0 : r.y0)) * esc);
      const col = c.estado === 'invertido' ? COLOR_MAL : COLOR_OK;
      ctx.strokeStyle = col; ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);
      const txt = `${c.posicion} ${c.rol_cable} ${c.estado === 'invertido' ? 'MAL' : 'OK'} ${c.confianza.toFixed(2)}`;
      const tw = ctx.measureText(txt).width;
      ctx.fillStyle = col; ctx.fillRect(x1, y1, tw + 12, fs + 10);
      ctx.fillStyle = '#fff'; ctx.fillText(txt, x1 + 6, y1 + fs + 1);
    }
  }

  function colorVeredicto(v) { return v === 'OK' ? COLOR_OK : v === 'NO OK' ? COLOR_MAL : COLOR_REV; }

  global.RETIE = { CLASES, preprocesar, validarEntrada, decodificar, interpretarConexion, inspeccionar,
                   dibujarResultado, colorVeredicto, iou };
})(typeof window !== 'undefined' ? window : globalThis);

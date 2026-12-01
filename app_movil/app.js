/* app.js: interfaz de la app móvil (cámara, resultado, alertas, historial y ajustes). */
(function () {
  'use strict';
  const $ = (id) => document.getElementById(id);
  const CLAVE_HISTORIAL = 'retie_historial_v1';
  const CLAVE_AJUSTES = 'retie_ajustes_v1';
  let sesion = null, cfg = null, ultimo = null;

  // ---------------------------------------------------------------- ajustes persistentes
  const leerJSON = (k, def) => { try { return JSON.parse(localStorage.getItem(k)) ?? def; } catch (e) { return def; } };
  const guardarJSON = (k, v) => { try { localStorage.setItem(k, JSON.stringify(v)); } catch (e) { /* almacenamiento lleno o bloqueado */ } };
  const ajustes = Object.assign({ umbral: null, vibrar: true, sonido: true }, leerJSON(CLAVE_AJUSTES, {}));

  // ---------------------------------------------------------------- modelo
  async function cargarModelo(modelo, config) {
    $('estado-modelo').textContent = 'Cargando modelo…';
    ort.env.wasm.wasmPaths = new URL('ort/', location.href).href;
    ort.env.wasm.numThreads = 1;
    cfg = config;
    sesion = await ort.InferenceSession.create(modelo, { executionProviders: ['wasm'] });
    if (ajustes.umbral == null) ajustes.umbral = cfg.umbral ?? 0.3;
    $('umbral').value = ajustes.umbral; $('valor-umbral').textContent = (+ajustes.umbral).toFixed(2);
    const m = cfg.metricas_prueba || {};
    $('info-modelo').innerHTML = `Experimento: <b>${cfg.experimento || '-'}</b> · entrada ${cfg.tam}×${cfg.tam}` +
      (m.mAP50 != null ? `<br>Prueba: mAP@0.5 = ${(+m.mAP50).toFixed(3)}, mAP@[.5:.95] = ${(+m.mAP50_95).toFixed(3)}` : '') +
      (m.exactitud_veredicto != null ? `, veredicto correcto ${(100 * m.exactitud_veredicto).toFixed(1)} %` : '') +
      (cfg.demo ? '<br><b>Modelo de demostración</b> (entrenado en CPU). Reemplácelo por el modelo final del notebook.' : '');
    $('estado-modelo').textContent = `Modelo listo · funciona sin internet${cfg.demo ? ' · demo' : ''}`;
    $('btn-inspeccionar').disabled = false;
  }

  async function iniciar() {
    if (location.protocol === 'file:') {
      $('estado-modelo').textContent = 'Abierto como archivo: el navegador bloquea el modelo. Ejecute iniciar_app.bat (o python -m http.server) y abra http://localhost:8000';
      alert('La app no funciona abriendo index.html con doble clic.\n\nEjecute iniciar_app.bat en la carpeta app_movil (o en una terminal: python -m http.server 8000) y abra http://localhost:8000');
      return;
    }
    try {
      const config = await (await fetch('config.json')).json();
      await cargarModelo('modelo_retie.onnx', config);
    } catch (e) {
      console.error(e);
      $('estado-modelo').textContent = 'No se pudo cargar el modelo: cárguelo en Ajustes.';
    }
    iniciarCamara();
    pintarHistorial();
    if ('serviceWorker' in navigator && location.protocol.startsWith('http')) {
      navigator.serviceWorker.register('sw.js').catch(() => {});
    }
  }

  // ---------------------------------------------------------------- cámara
  async function iniciarCamara() {
    const video = $('video');
    if (!navigator.mediaDevices?.getUserMedia) { $('sin-camara').classList.remove('oculto'); return; }
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: { ideal: 'environment' }, width: { ideal: 1280 }, height: { ideal: 1280 } }, audio: false });
      video.srcObject = stream;
      await video.play();
    } catch (e) {
      $('sin-camara').classList.remove('oculto');
    }
  }

  // ---------------------------------------------------------------- inspección
  async function inspeccionarFuente(fuente, ancho, alto, origen) {
    if (!sesion) { alert('El modelo aún no está cargado.'); return; }
    $('cargando').classList.remove('oculto');
    await new Promise((r) => setTimeout(r, 30));            // deja pintar el aviso
    try {
      // congelamos la foto en un canvas: así el resultado no cambia si el video sigue corriendo
      const foto = document.createElement('canvas');
      foto.width = ancho; foto.height = alto;
      foto.getContext('2d').drawImage(fuente, 0, 0, ancho, alto);
      const res = await RETIE.inspeccionar(sesion, foto, ancho, alto, cfg, +ajustes.umbral);
      RETIE.dibujarResultado($('lienzo'), foto, ancho, alto, res);
      ultimo = res;
      mostrarResultado(res);
      alertar(res.veredicto);
      registrar(res, origen);
    } catch (e) {
      console.error(e);
      alert('Error al inspeccionar: ' + e.message);
    } finally {
      $('cargando').classList.add('oculto');
    }
  }

  function mostrarResultado(res) {
    const sem = $('semaforo');
    sem.className = 'semaforo' + (res.veredicto === 'NO OK' ? ' mal' : res.veredicto === 'REVISAR' ? ' rev' : '');
    $('veredicto').textContent = res.veredicto;
    $('sub-veredicto').textContent = res.veredicto === 'OK' ? 'Conexión conforme RETIE: puede continuar'
      : res.veredicto === 'NO OK' ? `Bloquear y corregir · error: ${res.modo_error} · riesgo: ${res.severidad}`
      : 'Revisión manual: repita la captura';
    const ul = $('mensajes'); ul.innerHTML = '';
    for (const m of res.mensajes) {
      const li = document.createElement('li');
      li.textContent = m;
      li.className = m.includes('CRÍTICO') ? 'critico' : (m.includes('ALTO') || m.includes('Revisión')) ? 'alto' : m.startsWith('Conexión conforme') ? 'okm' : '';
      ul.appendChild(li);
    }
    const tb = $('tabla-cables'); tb.innerHTML = '';
    for (const c of res.cables) {
      const tr = document.createElement('tr');
      tr.innerHTML = `<td>${c.posicion}</td><td>${c.rol_cable}</td><td>${c.rol_borne ?? '?'}</td>` +
        `<td><span class="etq ${c.estado === 'invertido' ? 'mal' : 'ok'}">${c.estado}</span></td><td>${c.confianza.toFixed(2)}</td>`;
      tb.appendChild(tr);
    }
    $('pie-resultado').textContent = `Tiempo de análisis: ${res.tiempo_ms} ms en el celular · nitidez ${res.calidad_imagen.nitidez} · brillo ${res.calidad_imagen.brillo}`;
    $('captura').classList.add('oculto');
    $('resultado').classList.remove('oculto');
    $('btn-compartir').classList.toggle('oculto', !navigator.canShare);
    window.scrollTo({ top: 0, behavior: 'smooth' });
  }

  // ---------------------------------------------------------------- alertas (reemplazan al semáforo físico)
  let audio = null;
  function pitido(frec, dur, inicio) {
    audio = audio || new (window.AudioContext || window.webkitAudioContext)();
    const o = audio.createOscillator(), g = audio.createGain();
    o.frequency.value = frec; o.type = 'square';
    g.gain.setValueAtTime(0.08, audio.currentTime + inicio);
    g.gain.setValueAtTime(0, audio.currentTime + inicio + dur);
    o.connect(g); g.connect(audio.destination);
    o.start(audio.currentTime + inicio); o.stop(audio.currentTime + inicio + dur + 0.02);
  }
  function alertar(veredicto) {
    if (ajustes.vibrar && navigator.vibrate) {
      navigator.vibrate(veredicto === 'OK' ? 120 : veredicto === 'NO OK' ? [300, 120, 300, 120, 300] : [200, 100, 200]);
    }
    if (ajustes.sonido) {
      try {
        if (veredicto === 'OK') pitido(1320, 0.12, 0);
        else if (veredicto === 'NO OK') [0, 0.3, 0.6].forEach((t) => pitido(440, 0.2, t));
        else pitido(800, 0.25, 0);
      } catch (e) { /* sin audio */ }
    }
  }

  // ---------------------------------------------------------------- historial y tablero
  function miniatura() {
    const c = document.createElement('canvas'); c.width = 120; c.height = 120;
    c.getContext('2d').drawImage($('lienzo'), 0, 0, 120, 120);
    return c.toDataURL('image/jpeg', 0.6);
  }
  function registrar(res, origen) {
    const h = leerJSON(CLAVE_HISTORIAL, []);
    h.unshift({ fecha_hora: new Date().toISOString().slice(0, 19), imagen: origen, veredicto: res.veredicto,
                modo_error: res.modo_error, severidad: res.severidad, n_cables: res.n_cables,
                detalle: res.cables.map((c) => `${c.posicion}:${c.clase}`).join(' | '), tiempo_ms: res.tiempo_ms,
                miniatura: miniatura() });
    guardarJSON(CLAVE_HISTORIAL, h.slice(0, 100));
    pintarHistorial();
  }
  function barras(id, conteo) {
    const cont = $(id); cont.innerHTML = '';
    const entradas = Object.entries(conteo).sort((a, b) => b[1] - a[1]);
    if (!entradas.length) { cont.className = 'barras vacio'; cont.textContent = 'Sin errores registrados.'; return; }
    cont.className = 'barras';
    const max = Math.max(...entradas.map((e) => e[1]));
    for (const [k, v] of entradas) {
      const f = document.createElement('div'); f.className = 'fila';
      f.innerHTML = `<span>${k}</span><div class="pista"><div class="relleno" style="width:${(100 * v / max).toFixed(0)}%"></div></div><b>${v}</b>`;
      cont.appendChild(f);
    }
  }
  function pintarHistorial() {
    const h = leerJSON(CLAVE_HISTORIAL, []);
    const malas = h.filter((x) => x.veredicto !== 'OK');
    $('kpi-total').textContent = h.length;
    $('kpi-ok').textContent = h.length - malas.length;
    $('kpi-mal').textContent = malas.length;
    $('kpi-tiempo').textContent = h.length ? Math.round(h.reduce((s, x) => s + x.tiempo_ms, 0) / h.length) : 0;
    const contar = (campo) => malas.reduce((o, x) => (o[x[campo]] = (o[x[campo]] || 0) + 1, o), {});
    barras('barras-modo', contar('modo_error'));
    barras('barras-severidad', contar('severidad'));
    const ul = $('lista-historial'); ul.innerHTML = '';
    for (const x of h.slice(0, 30)) {
      const li = document.createElement('li');
      const col = RETIE.colorVeredicto(x.veredicto);
      li.innerHTML = `<img src="${x.miniatura}" alt=""><div><span class="v" style="color:${col}">${x.veredicto}</span> ` +
        `${x.veredicto !== 'OK' ? '· ' + x.modo_error + ' · ' + x.severidad : ''}<small>${x.fecha_hora.replace('T', ' ')} · ${x.tiempo_ms} ms</small></div>`;
      ul.appendChild(li);
    }
  }
  function exportarCSV() {
    const h = leerJSON(CLAVE_HISTORIAL, []);
    const cols = ['fecha_hora', 'imagen', 'veredicto', 'modo_error', 'severidad', 'n_cables', 'detalle', 'tiempo_ms'];
    const filas = [cols.join(',')].concat(h.slice().reverse().map((x) => cols.map((c) => `"${String(x[c]).replace(/"/g, '""')}"`).join(',')));
    const blob = new Blob(['﻿' + filas.join('\n')], { type: 'text/csv;charset=utf-8' });
    const a = document.createElement('a');
    a.href = URL.createObjectURL(blob); a.download = 'registro_inspecciones.csv'; a.click();
  }

  // ---------------------------------------------------------------- eventos
  $('btn-inspeccionar').addEventListener('click', () => {
    const v = $('video');
    if (!v.videoWidth) { $('archivo').click(); return; }
    inspeccionarFuente(v, v.videoWidth, v.videoHeight, 'camara');
  });
  $('archivo').addEventListener('change', (e) => {
    const f = e.target.files[0]; if (!f) return;
    const img = new Image();
    img.onload = () => { inspeccionarFuente(img, img.naturalWidth, img.naturalHeight, f.name); URL.revokeObjectURL(img.src); };
    img.src = URL.createObjectURL(f);
    e.target.value = '';
  });
  $('btn-nueva').addEventListener('click', () => {
    $('resultado').classList.add('oculto'); $('captura').classList.remove('oculto');
  });
  $('btn-compartir').addEventListener('click', async () => {
    if (!ultimo) return;
    const blob = await new Promise((r) => $('lienzo').toBlob(r, 'image/jpeg', 0.9));
    const archivo = new File([blob], 'inspeccion_retie.jpg', { type: 'image/jpeg' });
    const texto = `Inspector RETIE: ${ultimo.veredicto}\n` + ultimo.mensajes.join('\n');
    try {
      if (navigator.canShare && navigator.canShare({ files: [archivo] })) await navigator.share({ files: [archivo], text: texto });
      else await navigator.share({ text: texto });
    } catch (e) { /* cancelado */ }
  });
  document.querySelectorAll('.pestanas button').forEach((b) => b.addEventListener('click', () => {
    document.querySelectorAll('.pestanas button').forEach((x) => x.classList.toggle('activa', x === b));
    document.querySelectorAll('.vista').forEach((v) => v.classList.toggle('activa', v.id === 'vista-' + b.dataset.vista));
    if (b.dataset.vista === 'historial') pintarHistorial();
  }));
  $('umbral').addEventListener('input', (e) => {
    ajustes.umbral = +e.target.value; $('valor-umbral').textContent = ajustes.umbral.toFixed(2); guardarJSON(CLAVE_AJUSTES, ajustes);
  });
  $('vibrar').checked = ajustes.vibrar; $('sonido').checked = ajustes.sonido;
  $('vibrar').addEventListener('change', (e) => { ajustes.vibrar = e.target.checked; guardarJSON(CLAVE_AJUSTES, ajustes); });
  $('sonido').addEventListener('change', (e) => { ajustes.sonido = e.target.checked; guardarJSON(CLAVE_AJUSTES, ajustes); });
  $('btn-csv').addEventListener('click', exportarCSV);
  $('btn-borrar').addEventListener('click', () => {
    if (confirm('¿Borrar todo el registro de inspecciones?')) { guardarJSON(CLAVE_HISTORIAL, []); pintarHistorial(); }
  });
  $('archivo-modelo').addEventListener('change', async (e) => {
    const archivos = [...e.target.files];
    const onnx = archivos.find((f) => f.name.endsWith('.onnx'));
    const json = archivos.find((f) => f.name.endsWith('.json'));
    if (!onnx || !json) { alert('Seleccione juntos el archivo .onnx y su config.json'); return; }
    try {
      ajustes.umbral = null;
      await cargarModelo(new Uint8Array(await onnx.arrayBuffer()), JSON.parse(await json.text()));
      alert('Modelo cargado: ' + onnx.name);
    } catch (err) { alert('No se pudo cargar el modelo: ' + err.message); }
  });

  iniciar();
})();

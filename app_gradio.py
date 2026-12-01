# -*- coding: utf-8 -*-
"""
Aplicación web del Inspector RETIE (Gradio).

El operario sube o toma una foto de la bornera o el tomacorriente y recibe:
foto anotada, veredicto OK / NO OK / REVISAR, instrucciones de corrección y el JSON del diagnóstico.
Cada inspección se agrega al registro CSV. (La app principal para el operario es la app móvil de app_movil/.)

Uso:
    pip install -r requirements.txt
    python app_gradio.py --modelo modelo_retie.pt                 # abre http://127.0.0.1:7860
"""
import argparse
import gradio as gr
import torch
from retie_core import cargar_modelo, inspeccionar, dibujar_resultado, registrar, alerta_operario

parser = argparse.ArgumentParser()
parser.add_argument('--modelo', default='modelo_retie.pt')
parser.add_argument('--registro', default='registro_inspecciones.csv')
parser.add_argument('--compartir', action='store_true', help='crear un enlace público temporal')
args = parser.parse_args()

device = 'cuda' if torch.cuda.is_available() else 'cpu'
modelo, cfg = cargar_modelo(args.modelo, device)


def app_inspeccion(imagen):
    if imagen is None:
        return None, 'Sube o toma una foto.', {}
    res = inspeccionar(imagen, modelo, cfg, device, umbral=cfg.get('umbral', 0.3))
    registrar(res, args.registro, 'app_gradio')
    senal = alerta_operario(res)
    texto = f"## {res['veredicto']}\n" + '\n'.join(f'- {m}' for m in res['mensajes']) + f'\n\n_{senal}_'
    return dibujar_resultado(imagen, res), texto, res


demo = gr.Interface(
    fn=app_inspeccion,
    inputs=gr.Image(type='numpy', sources=['upload', 'webcam'], label='Foto de la conexión'),
    outputs=[gr.Image(label='Resultado'), gr.Markdown(), gr.JSON(label='Diagnóstico')],
    title='Inspector RETIE: fase, neutro y tierra',
    description='Verificación automática del código de colores (fase negra, roja o azul; neutro blanco; tierra verde) '
                'y de que cada conductor llegue a su borne.',
    flagging_mode='never')

if __name__ == '__main__':
    demo.launch(share=args.compartir)

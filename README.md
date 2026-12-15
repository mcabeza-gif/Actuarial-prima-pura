# Sismos en el Eje Cafetero: cuántos sí, cuándo no

**Memo para la Unidad de Gestión del Riesgo de Desastres de Manizales**
Proyecto final · Taller en Ciencia de Datos y Aprendizaje Automático · Especialización en Estadística · UNAL Manizales · 2026-II

[![Abrir en Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/mcabeza-gif/Actuarial-prima-pura/blob/main/proyectos/final/p10_sismos.ipynb)
· Enunciado: [Enunciado_10_sismos.pdf](https://github.com/cmorregof/taller-cd-ml-2026-2/blob/main/documentos/proyecto_final/Enunciado_10_sismos.pdf)
· Tablero: https://actuarial-prima-pura-hfy7bguvafzgesdtpgxptj.streamlit.app/

## La decisión en tres frases

1. **Qué recomiendo.** Planear para unos **4 sismos de magnitud 4 o más al año** en el Eje Cafetero (entre 1 y 9 con 90 % de confianza en 2027), con capacidad de atención para 5. Tratar como **casi segura (94 %, intervalo de 77 % a 99 %) la ocurrencia de al menos un sismo de magnitud 6 o más en los próximos 30 años**, y priorizar desde ya el reforzamiento de hospitales, escuelas y estaciones de bomberos, el cumplimiento de la NSR-10 y los simulacros.
2. **Por qué.** Los sismos principales llegan como un proceso de Poisson. Su tasa se estima bien con 53 años de catálogo, pero el momento de cada uno no tiene memoria: llevar tiempo sin sismos no acerca el próximo. Por eso se planea con frecuencias y probabilidades, nunca con fechas.
3. **Qué tan seguro estoy y qué lo cambiaría.** La probabilidad a 30 años es robusta: va del 74 % al 99 % según el método y la caja. El conteo anual es menos firme, porque el catálogo cambió su capacidad de detección en 1991 y en 2011 y la cifra depende de la caja. Lo cambiaría un catálogo homogéneo del Servicio Geológico Colombiano y un estudio que traduzca magnitudes en sacudida del suelo en Manizales.

## Cifras clave

| Pregunta | Respuesta | Método |
|---|---|---|
| ¿Cuántos sismos de M ≥ 4 en 2027? | 4,1 (90 %: 1 a 9) | Media móvil de 15 años, escogida en validación; intervalo con Binomial Negativa |
| ¿Por qué cuántos y no cuándo? | La espera entre sismos es exponencial (CV = 1,05; KS p = 0,97), pero el conteo anual es Poisson estable | Proceso de Poisson, falta de memoria |
| ¿P(al menos un M ≥ 6 en 30 años)? | 94 % (77 %–99 %); solo superficiales: 46 % | Tasa de Poisson con intervalo exacto de Garwood; cruce con Gutenberg-Richter |

Matiz importante: 7 de los 9 sismos de M ≥ 6 de la caja fueron **intermedios** (100–160 km de profundidad, en la placa de Nazca) y llegan atenuados. Los **superficiales** cercanos, como el de Armenia de 1999, son los más dañinos y ocurren unas 2 veces por siglo.

## Cómo correrlo desde un clon limpio

```bash
git clone https://github.com/mcabeza-gif/Actuarial-prima-pura.git
cd Actuarial-prima-pura
pip install -r requirements.txt
jupyter nbconvert --to notebook --execute proyectos/final/p10_sismos.ipynb   # el cuaderno completo
streamlit run tablero.py                                                       # el tablero
```

Los datos ya vienen congelados en `datos/`. Para volver a bajarlos de la fuente, con la misma fecha de corte, se corre `python sismos.py`.

## Qué hay en el repositorio

| Archivo | Qué es |
|---|---|
| `proyectos/final/p10_sismos.ipynb` | Cuaderno con formulación, datos, modelado y comunicación, con las salidas guardadas, los fundamentos matemáticos de cada método y un formulario anexo. |
| `sismos.py` | Módulo compartido por el cuaderno y el tablero: descarga y congelamiento de datos, desagrupamiento de réplicas, modelos, métricas, probabilidades y mapas. Corrido como script, congela los datos. |
| `tablero.py` | Tablero de Streamlit: se pueden cambiar la caja, el umbral, el año de inicio, la ventana, las réplicas, el horizonte y los costos. |
| `datos/sismos_base.csv`, `datos/sismos_ampliada.csv` | Catálogo ANSS ComCat del USGS (M ≥ 2,5) para la caja base y la ampliada, con corte al 12-12-2026. |
| `datos/procedencia.json` | Fuente, consulta, fecha de corte y huella MD5 de cada archivo. |
| `datos/colombia_departamentos.geojson` | Límites de departamentos y ciudades (Natural Earth, dominio público) para los mapas. |

## Fuentes y licencias

- U.S. Geological Survey, Earthquake Hazards Program (2017). *ANSS Comprehensive Catalog of Earthquake Events and Products*. https://doi.org/10.5066/F7MS3QZH. Dominio público.
- Natural Earth, 1:10m Cultural Vectors. Dominio público.

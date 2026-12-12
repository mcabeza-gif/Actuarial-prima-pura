"""Tablero del proyecto Sismos del Eje Cafetero.

Usa el mismo módulo (`sismos.py`) y los mismos datos congelados (`datos/`) que el cuaderno,
así que con las opciones por defecto muestra los mismos números.

    streamlit run tablero.py
"""
import matplotlib.pyplot as plt          # gráficas
import pydeck as pdk                     # mapa interactivo (viene con Streamlit)
import numpy as np                       # cálculo numérico
import pandas as pd                      # tablas
import streamlit as st                   # interfaz web del tablero
from scipy import stats                  # distribuciones (Binomial Negativa, Poisson)

import sismos as S                       # módulo compartido con el cuaderno

PALETA = ["#1D4E89", "#D7263D", "#1B998B", "#6C4AB6", "#5BC0EB", "#F49097", "#9AA5B1"]   # colores del curso
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.titleweight": "bold",
                     "axes.prop_cycle": plt.cycler(color=PALETA)})   # mismo estilo de gráficas que el cuaderno

st.set_page_config(page_title="Sismos del Eje Cafetero", layout="wide")   # título de la pestaña y diseño ancho


@st.cache_data                           # guarda el resultado: no se recalcula cada vez que se mueve una opción
def catalogo(caja: str) -> pd.DataFrame:
    t = S.limpiar(S.cargar_catalogo(caja))   # lee la copia congelada y la limpia
    t["principal"] = S.desagrupar(t)         # marca réplicas (Gardner-Knopoff)
    return t


@st.cache_data
def departamentos() -> dict:
    """Solo los polígonos de los departamentos, con el Eje Cafetero marcado para pintarlo distinto."""
    geo = S._geografia()
    poligonos = [f for f in geo["features"] if f["geometry"]["type"] == "MultiPolygon"]
    for f in poligonos:
        f["properties"]["eje"] = int(f["properties"]["nombre"] in S.EJE_CAFETERO)
    return {"type": "FeatureCollection", "features": poligonos}


def color_rgb(hexa: str, alfa: int = 190) -> list:
    return [int(hexa[i:i + 2], 16) for i in (1, 3, 5)] + [alfa]     # "#D7263D" -> [215, 38, 61, alfa]


def mapa_interactivo(sismos: pd.DataFrame, umbral: float, caja: str, colombia_entera: bool) -> pdk.Deck:
    """Mapa de Colombia con los departamentos, la caja de estudio y los sismos medidos.

    Tamaño: magnitud. Color: profundidad (los mismos colores del mapa estático). Al pasar el
    cursor sobre un sismo se ven su fecha, magnitud, profundidad y lugar.
    """
    d = sismos[sismos["mag"] >= umbral].copy()
    d["clase"] = S.clase_profundidad(d["depth"]).astype(str)
    d["color"] = d["clase"].map({c: color_rgb(h) for c, h in S.COLORES_PROFUNDIDAD.items()})
    d["radio"] = 700 * 1.8 ** (d["mag"] - 2.5)                      # metros: cada grado de magnitud multiplica el radio por 1,8
    d["fecha"] = d["time"].dt.strftime("%Y-%m-%d")
    d = d[["longitude", "latitude", "mag", "depth", "place", "fecha", "clase", "color", "radio"]]
    b = S.CAJAS[caja]
    rectangulo = [{"contorno": [[b["minlongitud"], b["minlatitud"]], [b["maxlongitud"], b["minlatitud"]],
                                [b["maxlongitud"], b["maxlatitud"]], [b["minlongitud"], b["maxlatitud"]]]}]
    capas = [
        pdk.Layer("GeoJsonLayer", departamentos(), stroked=True, filled=True, pickable=False,
                  get_fill_color="properties.eje ? [243, 235, 211, 150] : [244, 245, 247, 40]",
                  get_line_color=[120, 130, 140, 200], line_width_min_pixels=1),
        pdk.Layer("PolygonLayer", rectangulo, get_polygon="contorno", filled=False, stroked=True,
                  get_line_color=[0, 0, 0, 220], line_width_min_pixels=2),
        pdk.Layer("ScatterplotLayer", d.sort_values("mag"), get_position=["longitude", "latitude"],
                  get_radius="radio", get_fill_color="color", get_line_color=[255, 255, 255, 200],
                  line_width_min_pixels=0.5, stroked=True, pickable=True, auto_highlight=True),
    ]
    vista = (pdk.ViewState(latitude=4.6, longitude=-74.2, zoom=4.6) if colombia_entera
             else pdk.ViewState(latitude=4.95, longitude=-75.5, zoom=7.2))
    ayuda = {"html": "<b>{fecha}</b> · M {mag}<br/>Profundidad: {depth} km ({clase})<br/>{place}",
             "style": {"fontSize": "12px"}}
    return pdk.Deck(layers=capas, initial_view_state=vista, tooltip=ayuda, map_style="light")


# ---------------------------------------------------------------- opciones
with st.sidebar:                         # todo lo que sigue va en la barra lateral
    st.header("Opciones")
    caja = st.radio("Caja de coordenadas", list(S.CAJAS), format_func=lambda c: {"base": "Base: Caldas, Risaralda y Quindío",
                                                                                 "ampliada": "Ampliada: +1° por lado"}[c])   # elegir caja
    umbral = st.select_slider("Magnitud mínima para el conteo anual", [3.5, 4.0, 4.5, 5.0], value=4.0)   # umbral del conteo
    inicio = st.slider("Año de inicio (completitud)", 1973, 2000, 1973)   # primer año del conteo
    k = st.slider("Ventana de la media móvil (años)", 3, 25, 15)          # hiperparámetro k del modelo elegido
    sin_replicas = st.toggle("Quitar réplicas del conteo anual", value=False,
                             help="Desagrupamiento de Gardner y Knopoff (1974). Por defecto se dejan, porque la oficina también las atiende.")
    st.divider()
    fuerte = st.select_slider("Magnitud del sismo «fuerte»", [5.5, 6.0, 6.5, 7.0], value=6.0)   # qué se considera fuerte
    horizonte = st.slider("Horizonte de planeación (años)", 5, 100, 30, step=5)                # H de la probabilidad
    solo_superficiales = st.toggle("Solo sismos superficiales (< 40 km)", value=False,
                                   help="Los superficiales cercanos son los más dañinos, como el de Armenia de 1999.")
    st.divider()
    cu = st.slider("Costo de quedarse corto / costo de sobrar", 1.0, 10.0, 3.0, 0.5)          # c_u / c_o de la regla operativa

sismos = catalogo(caja)                                                  # catálogo de la caja elegida
datos_conteo = sismos[sismos["principal"]] if sin_replicas else sismos   # con o sin réplicas, según la opción

# ---------------------------------------------------------------- cálculos
conteo = S.conteo_anual(datos_conteo, umbral, inicio)                    # conteo anual desde `inicio` hasta 2025
periodo = S.periodo_de(conteo.index)                                     # entrenamiento / validación / prueba
entrenamiento = conteo[periodo == "entrenamiento"]
phi = max(entrenamiento.var() / entrenamiento.mean(), 1.0001) if entrenamiento.mean() > 0 else 1.0001   # φ (al menos 1 para la BN)
lam = conteo.iloc[-k:].mean()                                            # pronóstico 2027: media de los últimos k años
n_nb, p_nb = lam / (phi - 1), 1 / phi                                    # parámetros de la Binomial Negativa
lo, hi = stats.nbinom.ppf([0.05, 0.95], n_nb, p_nb)                      # intervalo de predicción al 90 %

fin = pd.Timestamp(S.CORTE, tz="UTC")                                    # fin del periodo observado
sel = sismos[(sismos["mag"] >= fuerte) & sismos["principal"] & (sismos["anio"] >= 1930)]   # sismos fuertes principales desde 1930
if solo_superficiales:
    sel = sel[sel["depth"] < 40]                                         # solo los corticales
anios_obs = (fin - pd.Timestamp("1930-01-01", tz="UTC")).days / 365.25   # años observados
prob = S.prob_al_menos_uno(len(sel), anios_obs, horizonte)               # λ̂, P = 1 − e^(−λH) e intervalo de Garwood

# ---------------------------------------------------------------- encabezado
st.title("Sismos del Eje Cafetero: cuántos sí, cuándo no")
st.caption(f"Catálogo ANSS ComCat del USGS, congelado al {S.CORTE}. Caja {caja}: {S.CAJAS[caja]}.")

c1, c2, c3 = st.columns(3)                                               # tres indicadores lado a lado
c1.metric(f"Sismos M ≥ {umbral} esperados en 2027", f"{lam:.1f}", help=f"Media móvil de los últimos {k} años completos.")
c1.caption(f"Intervalo al 90 %: de {lo:.0f} a {hi:.0f} sismos")
c2.metric(f"P(al menos un M ≥ {fuerte}) en {horizonte} años", f"{prob['P']:.0%}")
c2.caption(f"Intervalo al 90 %: {prob['P baja']:.0%} a {prob['P alta']:.0%} · {len(sel)} sismos desde 1930"
           + (" (solo superficiales)" if solo_superficiales else ""))
c3.metric("Periodo de retorno", f"{prob['periodo de retorno (años)']:.0f} años" if np.isfinite(prob["periodo de retorno (años)"]) else "sin eventos")
c3.caption("Promedio de años entre sismos fuertes. No es una fecha: el próximo puede llegar mañana o en décadas.")

pestanas = st.tabs(["Mapa", "Conteo anual y modelos", "Por qué no se sabe cuándo", "Decisión"])   # cuatro pestañas

# ---------------------------------------------------------------- mapa
with pestanas[0]:
    st.subheader("Los sismos medidos en el mapa de Colombia")
    colombia_entera = st.toggle("Ver toda Colombia", value=False)
    desde = st.slider("Sismos desde el año", 1930, S.ANIO_ULTIMO + 1, 1930)
    medidos = sismos[sismos["anio"] >= desde]
    st.pydeck_chart(mapa_interactivo(medidos, umbral, caja, colombia_entera), height=560)
    st.caption(f"{(medidos['mag'] >= umbral).sum()} sismos de magnitud {umbral} o más desde {desde}, en la caja {caja} "
               "(rectángulo negro). Tamaño: magnitud. Color: profundidad, como en el mapa de abajo. "
               "Pasa el cursor sobre un punto para ver su fecha, magnitud, profundidad y lugar. "
               "Departamentos: Natural Earth. Fondo del mapa: CARTO y OpenStreetMap.")
    st.divider()
    izq, der = st.columns(2)
    with izq:                                                            # mapa de epicentros
        fig, ax = plt.subplots(figsize=(7, 7))
        S.mapa_epicentros(sismos[sismos["anio"] >= 1930], ax, umbral=umbral, etiquetar_desde=fuerte,
                          cajas=(caja,) if caja == "base" else ("base", "ampliada"),
                          extension=(-76.9, -74.1, 3.7, 6.2) if caja == "base" else (-77.6, -73.4, 2.8, 7.1))
        st.pyplot(fig)
    with der:                                                            # corte de profundidad
        fig, ax = plt.subplots(figsize=(7, 7))
        S.perfil_profundidad(sismos, ax, umbral=umbral, caja=caja)
        st.pyplot(fig)
    st.caption("Color: profundidad. Los sismos azules (100-160 km) ocurren en la placa de Nazca bajo la cordillera; "
               "los rojos (< 40 km) son corticales, menos frecuentes y más dañinos cuando caen cerca de una ciudad.")

# ---------------------------------------------------------------- conteo y modelos
with pestanas[1]:
    pronosticos = {"promedio del entrenamiento (base)": pd.Series(entrenamiento.mean(), index=conteo.index),
                   "igual que el año anterior (base)": conteo.shift(1)}   # las dos líneas base
    for m in S.MODELOS:                                                  # los cuatro modelos, con origen móvil
        pronosticos[m.replace("k años", f"k = {k}")] = S.pronosticar(conteo, m, k=k)
    filas = {}
    for nombre, f in pronosticos.items():                                # MAE de cada modelo en validación y prueba
        for p in ("validación", "prueba"):
            idx = periodo[periodo == p].index
            filas[(nombre, p)] = S.metricas(conteo.loc[idx], f.reindex(idx), phi)["MAE"]
    tabla = pd.Series(filas).unstack().sort_values("validación")         # tabla modelo × periodo, ordenada por validación
    fig, ax = plt.subplots(figsize=(12, 3.5))
    colores = {"entrenamiento": PALETA[0], "validación": PALETA[2], "prueba": PALETA[1]}
    ax.bar(conteo.index, conteo, color=[colores[p] for p in periodo], alpha=0.6)   # barras del conteo anual
    movil = pronosticos[f"media móvil (k = {k})"].reindex(conteo.index)
    ax.plot(movil.index, movil, color=PALETA[3], lw=2, label=f"media móvil k = {k} (un año adelante)")
    ax.axhline(entrenamiento.mean(), color="black", ls="--", lw=1, label="promedio del entrenamiento")
    ax.errorbar([S.ANIO_ULTIMO + 2], [lam], yerr=[[lam - lo], [hi - lam]], fmt="o", color=PALETA[3], capsize=4, label="2027 (90 %)")   # pronóstico 2027 con su intervalo
    ax.set(ylabel=f"sismos M ≥ {umbral} por año", title=f"Conteo anual {'sin' if sin_replicas else 'con'} réplicas")
    ax.legend(fontsize=8)
    st.pyplot(fig)
    st.markdown("**Error absoluto medio (sismos por año)**: se escoge con validación (2011-2018); la prueba (2019-2025) se mira al final.")
    st.dataframe(tabla.round(2), width="stretch")

# ---------------------------------------------------------------- por qué no cuándo
with pestanas[2]:
    principales = sismos[(sismos["mag"] >= 4.5) & sismos["principal"] & sismos["anio"].between(1973, S.ANIO_ULTIMO)].sort_values("time")
    espera = principales["time"].diff().dt.total_seconds().dropna() / 86400   # días entre sismos principales consecutivos
    media = espera.mean()                                                # espera media w̄
    x = np.sort(espera.to_numpy())
    fig, ejes = plt.subplots(1, 2, figsize=(12, 4))
    ejes[0].semilogy(x, 1 - np.arange(1, len(x) + 1) / (len(x) + 1), "o", ms=3, label="observado")   # supervivencia empírica
    ejes[0].semilogy(x, np.exp(-x / media), color=PALETA[1], label="exponencial (sin memoria)")       # e^(−w/w̄)
    ejes[0].set(xlabel="días entre sismos principales M ≥ 4,5", ylabel="P(espera > x)", title="El cuándo: sin memoria")
    ejes[0].legend(fontsize=8)
    y = S.conteo_anual(principales, 4.5, 1973)                           # conteo anual de sismos principales
    kk = np.arange(0, y.max() + 2)
    ejes[1].bar(kk - 0.2, [(y == i).mean() for i in kk], 0.4, label="años observados")                 # frecuencias observadas
    ejes[1].bar(kk + 0.2, stats.poisson.pmf(kk, y.mean()), 0.4, color=PALETA[1], label=f"Poisson(λ = {y.mean():.2f})")   # Poisson teórica
    ejes[1].set(xlabel="sismos principales M ≥ 4,5 en un año", ylabel="fracción de años", title="El cuántos: estable")
    ejes[1].legend(fontsize=8)
    plt.tight_layout(); st.pyplot(fig)
    st.markdown(f"El tiempo entre sismos principales es exponencial (coeficiente de variación {espera.std() / media:.2f}; "
                "una exponencial da 1): llevar tiempo sin sismos no acerca el próximo. Pero el número por año sigue una "
                "Poisson estable, y su promedio se estima cada vez mejor con más años de catálogo.")

# ---------------------------------------------------------------- decisión
with pestanas[3]:
    q = cu / (cu + 1)                                                    # cuantil crítico c_u / (c_u + c_o), con c_o = 1
    optima = int(stats.nbinom.ppf(q, n_nb, p_nb))                        # capacidad óptima (vendedor de periódicos)
    capacidades = np.arange(0, int(hi) + 6)                              # capacidades candidatas
    kv = np.arange(0, 200)                                               # valores posibles del conteo
    pmf = stats.nbinom.pmf(kv, n_nb, p_nb)                               # P(Y = k)
    costo = [(cu * np.clip(kv - c, 0, None) + np.clip(c - kv, 0, None)) @ pmf for c in capacidades]   # G(c) = c_u·E(Y−c)⁺ + E(c−Y)⁺
    izq, der = st.columns(2)
    with izq:
        st.subheader("Operativa: capacidad de atención para 2027")
        st.write(f"Si quedarse corto cuesta {cu:g} veces lo que cuesta sobrar, conviene reservar para el cuantil "
                 f"{q:.0%}: **{optima} sismos**. Planear con la media ({lam:.1f}) deja "
                 f"{1 - stats.nbinom.cdf(np.floor(lam), n_nb, p_nb):.0%} de probabilidad de quedarse corto.")
        st.dataframe(pd.DataFrame({"capacidad": capacidades, "P(quedarse corto)": 1 - stats.nbinom.cdf(capacidades, n_nb, p_nb),
                                   "costo esperado": costo}).set_index("capacidad").round(3), width="stretch")
    with der:
        st.subheader(f"Estratégica: prepararse para un M ≥ {fuerte}")
        cl = st.slider("Costo de prepararse / pérdida evitada (C/L)", 0.05, 0.95, 0.3, 0.05)   # escenario de costos
        decision = "**PREPARAR**" if prob["P"] > cl else "no preparar"   # regla: preparar si P > C/L
        st.write(f"Regla: preparar si P > C/L. Con P = {prob['P']:.0%} y C/L = {cl:.2f}, la regla dice {decision}.")
        fig, ax = plt.subplots(figsize=(6, 3.5))
        pp = np.linspace(0, 1, 101)
        ax.plot(pp, pp, color=PALETA[1], label="no preparar: P·L")       # costo esperado de no prepararse
        ax.axhline(cl, color=PALETA[0], label="preparar: C")             # costo de prepararse
        ax.axvspan(prob["P baja"], prob["P alta"], color=PALETA[1], alpha=0.12, label="P estimada (90 %)")
        ax.axvline(prob["P"], color=PALETA[1], ls="--")
        ax.set(xlabel="probabilidad del sismo fuerte en el horizonte", ylabel="costo esperado / L")
        ax.legend(fontsize=8)
        st.pyplot(fig)

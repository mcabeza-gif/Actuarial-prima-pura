"""Herramientas del proyecto Sismos del Eje Cafetero.

Un solo módulo para que el cuaderno y el tablero calculen exactamente lo mismo:

- `cargar_catalogo`: lee el catálogo congelado en `datos/` o, si no existe, lo baja del
  USGS con una fecha de corte FIJA y lo congela con su huella MD5.
- `desagrupar`: quita réplicas y premonitores con las ventanas de Gardner y Knopoff (1974).
- `conteo_anual`, `pronosticar`, `metricas`: la partición temporal y los modelos.
- `prob_al_menos_uno`: probabilidad de al menos un evento en un horizonte, con su intervalo.
- `dibujar_fondo`, `mapa_epicentros`, `mapa_tasa`, `perfil_profundidad`: los mapas.

Se corre también como script para congelar los datos desde cero:

    python sismos.py
"""
from __future__ import annotations          # permite anotaciones de tipo modernas (str | dict) en versiones viejas de Python

import hashlib                              # calcula la huella MD5 de los archivos (detecta cambios)
import io                                   # convierte el texto descargado en un «archivo» que pandas pueda leer
import json                                 # lee y escribe el registro de procedencia y el GeoJSON
import pathlib                              # manejo de rutas independiente del sistema operativo

import numpy as np                          # cálculo numérico
import pandas as pd                         # tablas de datos
from scipy import stats                     # distribuciones de probabilidad

RAIZ = pathlib.Path(__file__).resolve().parent     # carpeta donde vive este archivo = raíz del repositorio
DATOS = RAIZ / "datos"                             # carpeta de datos congelados
USGS = "https://earthquake.usgs.gov/fdsnws/event/1/"   # servicio FDSN de eventos del USGS

# Fecha de corte fija: sin ella, cada corrida traería sismos nuevos y la prueba cambiaría.
CORTE = "2026-12-12"
DESDE = "1900-01-01"                        # inicio de la consulta (el catálogo útil empieza mucho después)
MAGNITUD_MINIMA = 2.5                       # magnitud mínima que se pide al USGS

# Caja base: rodea a Caldas, Risaralda y Quindío (la misma del cuaderno de arranque).
CAJAS = {
    "base": dict(minlatitud=4.0, maxlatitud=5.9, minlongitud=-76.4, maxlongitud=-74.6),
    # Caja ampliada: un grado más hacia cada lado, para medir cuánto depende la respuesta de la caja.
    "ampliada": dict(minlatitud=3.0, maxlatitud=6.9, minlongitud=-77.4, maxlongitud=-73.6),
}

ANIO_ULTIMO = 2025        # último año completo
FIN_ENTRENAMIENTO = 2010  # entrenamiento: hasta 2010
FIN_VALIDACION = 2018     # validación: 2011-2018; prueba: 2019-2025


# --------------------------------------------------------------------------- datos
def _md5(ruta: pathlib.Path) -> str:
    return hashlib.md5(ruta.read_bytes()).hexdigest()   # huella de 32 caracteres; cambia si cambia un solo byte


def _bajar_usgs(caja: dict) -> pd.DataFrame:
    """Consulta el servicio FDSN del USGS por tramos de diez años (tope: 20.000 filas por consulta)."""
    import requests                                  # solo se necesita al descargar; se importa aquí

    # Parámetros de la consulta: la caja, la magnitud mínima, solo sismos, formato CSV, en orden cronológico.
    params = dict(minlatitude=caja["minlatitud"], maxlatitude=caja["maxlatitud"],
                  minlongitude=caja["minlongitud"], maxlongitude=caja["maxlongitud"],
                  minmagnitude=MAGNITUD_MINIMA, eventtype="earthquake", format="csv", orderby="time-asc")
    cortes = pd.date_range(DESDE, CORTE, freq="10YS").strftime("%Y-%m-%d").tolist()   # inicios de década entre DESDE y CORTE
    tramos = list(zip([DESDE] + cortes, cortes + [CORTE]))                               # pares (inicio, fin) de cada tramo
    partes = []                                                                          # aquí se guardan las tablas de cada tramo
    for inicio, fin in tramos:
        r = requests.get(USGS + "query", params={**params, "starttime": inicio, "endtime": fin}, timeout=300)   # consulta un tramo
        r.raise_for_status()                                                             # si el servidor responde error, se detiene
        if r.text.strip():                                                               # si el tramo trae datos…
            partes.append(pd.read_csv(io.StringIO(r.text)))                              # …los convierte en tabla
    tabla = pd.concat(partes, ignore_index=True).drop_duplicates("id")                   # une los tramos y quita repetidos por id
    return tabla.sort_values("time").reset_index(drop=True)                              # ordena por tiempo


def cargar_catalogo(caja: str | dict = "base", forzar: bool = False) -> pd.DataFrame:
    """Catálogo de la caja pedida. Lee la copia congelada; si no existe (o `forzar`), la baja y la congela.

    `caja` es el nombre de una caja de `CAJAS` o un diccionario con las cuatro coordenadas.
    """
    if isinstance(caja, str):                                  # caja dada por nombre
        nombre, coords = caja, CAJAS[caja]
    else:                                                      # caja dada por coordenadas: se arma un nombre con ellas
        coords = caja
        nombre = "caja_" + "_".join(f"{coords[k]:g}" for k in ("minlatitud", "maxlatitud", "minlongitud", "maxlongitud"))
    ruta = DATOS / f"sismos_{nombre}.csv"                      # archivo congelado de esa caja
    registro = DATOS / "procedencia.json"                      # registro de fuente, fecha y MD5
    procedencia = json.loads(registro.read_text()) if registro.exists() else {}   # lo lee si existe

    if forzar or not ruta.exists():                            # hay que descargar
        DATOS.mkdir(exist_ok=True)                             # crea la carpeta si falta
        print(f"[{nombre}] Bajo el catálogo del USGS (FDSN) hasta el corte {CORTE}…")
        _bajar_usgs(coords).to_csv(ruta, index=False)          # descarga y guarda en CSV
        procedencia[ruta.name] = dict(                         # deja constancia de la procedencia
            fuente="USGS ANSS ComCat, servicio FDSN de eventos", url=USGS, caja=coords,
            desde=DESDE, corte=CORTE, magnitud_minima=MAGNITUD_MINIMA,
            descargado=pd.Timestamp.now(tz="UTC").isoformat(timespec="seconds"), md5=_md5(ruta))
        registro.write_text(json.dumps(procedencia, indent=2, ensure_ascii=False))   # guarda el registro
    else:                                                      # ya existe la copia: se verifica que nadie la haya modificado
        esperado = procedencia.get(ruta.name, {}).get("md5")
        if esperado and esperado != _md5(ruta):
            raise RuntimeError(f"La copia {ruta.name} no coincide con su huella MD5: alguien la modificó.")

    tabla = pd.read_csv(ruta)                                  # lee el catálogo congelado
    tabla["time"] = pd.to_datetime(tabla["time"], format="ISO8601", utc=True)   # texto ISO 8601 → fecha y hora en UTC
    print(f"[{nombre}] {len(tabla)} sismos, del {tabla['time'].min():%Y-%m-%d} al {tabla['time'].max():%Y-%m-%d}"
          f" | MD5 {procedencia.get(ruta.name, {}).get('md5', '?')}")
    return tabla


def limpiar(sismos: pd.DataFrame) -> pd.DataFrame:
    """Deja solo sismos (no explosiones), con magnitud y coordenadas, sin duplicados."""
    t = sismos.copy()                                          # copia: no modifica la tabla original
    if "type" in t:
        t = t[t["type"] == "earthquake"]                       # quita explosiones, derrumbes, etc.
    t = t.dropna(subset=["time", "latitude", "longitude", "mag"]).drop_duplicates("id")   # sin vacíos esenciales ni repetidos
    t["anio"] = t["time"].dt.year                              # año calendario de cada sismo
    return t.sort_values("time").reset_index(drop=True)


# --------------------------------------------------------------------------- réplicas
def _ventanas_gk(m: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Ventanas de Gardner y Knopoff (1974): radio en km y duración en días según la magnitud."""
    radio = 10 ** (0.1238 * m + 0.983)                                                    # L(M) en km
    dias = np.where(m >= 6.5, 10 ** (0.032 * m + 2.7389), 10 ** (0.5409 * m - 0.547))    # T(M) en días (dos tramos)
    return radio, dias


def _distancia_km(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))                  # grados → radianes
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2   # fórmula del haversine
    return 6371.0 * 2 * np.arcsin(np.sqrt(a))                                             # d = 2R·arcsen(√a), R = 6371 km


def desagrupar(sismos: pd.DataFrame) -> pd.Series:
    """Marca con True los sismos principales. Se recorren de mayor a menor magnitud: cada uno
    que siga libre absorbe como réplica (o premonitor) a los más pequeños que caen dentro de
    su ventana de espacio y tiempo."""
    t = sismos.reset_index(drop=True)                                  # índices 0..n-1
    m = t["mag"].to_numpy()                                            # magnitudes
    dias = (t["time"] - t["time"].min()).dt.total_seconds().to_numpy() / 86400   # tiempo de cada sismo en días
    lat, lon = t["latitude"].to_numpy(), t["longitude"].to_numpy()     # coordenadas
    radio, duracion = _ventanas_gk(m)                                  # ventana de cada sismo
    principal = np.ones(len(t), dtype=bool)                            # al inicio, todos son principales
    for i in np.argsort(-m, kind="stable"):                            # del más grande al más pequeño
        if not principal[i]:                                           # si ya fue absorbido por uno mayor, se salta
            continue
        cerca = (np.abs(dias - dias[i]) <= duracion[i]) & (m <= m[i])   # dentro de la ventana de tiempo y no mayores
        cerca &= _distancia_km(lat[i], lon[i], lat, lon) <= radio[i]    # y dentro de la ventana de distancia
        cerca[i] = False                                               # el sismo no se absorbe a sí mismo
        principal[cerca] = False                                       # los demás quedan marcados como réplicas o premonitores
    return pd.Series(principal, index=sismos.index, name="principal")  # con el índice original de la tabla


# --------------------------------------------------------------------------- magnitudes
def valor_b(mag: pd.Series, mc: float, dm: float = 0.1) -> tuple[float, float]:
    """Valor b de Gutenberg-Richter por máxima verosimilitud (Aki 1965, corrección de Utsu)
    y su error estándar (Shi y Bolt 1982)."""
    m = mag[mag >= mc].to_numpy()                                      # solo magnitudes sobre la completitud
    b = np.log10(np.e) / (m.mean() - (mc - dm / 2))                    # b = log10(e) / (M̄ − (Mc − ΔM/2))
    se = 2.3 * b**2 * np.sqrt(((m - m.mean()) ** 2).sum() / (len(m) * (len(m) - 1)))   # σ_b = 2,30·b²·√(Σ(M−M̄)²/(n(n−1)))
    return b, se


# --------------------------------------------------------------------------- conteo y modelos
def conteo_anual(sismos: pd.DataFrame, umbral: float, inicio: int, fin: int = ANIO_ULTIMO) -> pd.Series:
    anios = pd.RangeIndex(inicio, fin + 1, name="anio")                # todos los años del periodo
    return (sismos.loc[sismos["mag"] >= umbral].groupby(sismos["time"].dt.year).size()   # sismos ≥ umbral por año
            .reindex(anios, fill_value=0).rename("sismos"))            # años sin sismos = 0


def periodo_de(anios: pd.Index) -> pd.Series:
    return pd.Series(np.where(anios <= FIN_ENTRENAMIENTO, "entrenamiento",           # etiqueta cada año con su periodo
                              np.where(anios <= FIN_VALIDACION, "validación", "prueba")), index=anios)


def _glm_poisson(anios: np.ndarray, y: np.ndarray, anio_nuevo: int) -> float:
    """Poisson con tendencia: log λ = a + b·(año). Máxima verosimilitud por Newton."""
    x = np.column_stack([np.ones_like(anios, dtype=float), (anios - anios.mean()) / 10])   # matriz X: [1, (año − media)/10]
    beta = np.array([np.log(max(y.mean(), 1e-3)), 0.0])               # punto de partida: tasa constante = media
    for _ in range(50):                                               # a lo sumo 50 iteraciones de Newton-Raphson
        mu = np.exp(x @ beta)                                         # μ = exp(Xβ)
        paso = np.linalg.solve(x.T @ (mu[:, None] * x) + 1e-6 * np.eye(2), x.T @ (y - mu))   # (XᵀWX)⁻¹·Xᵀ(y − μ)
        beta += paso                                                  # β ← β + paso
        if np.abs(paso).max() < 1e-8:                                 # convergió
            break
    return float(np.exp(beta @ [1.0, (anio_nuevo - anios.mean()) / 10]))   # λ̂ del año nuevo


MODELOS = {                                                           # cada modelo recibe (historia h, años a, ventana k)
    "promedio acumulado": lambda h, a, k: h.mean(),                   # tasa de Poisson con toda la historia
    "mediana acumulada": lambda h, a, k: float(np.median(h)),         # minimiza el error absoluto
    "media móvil (k años)": lambda h, a, k: h[-k:].mean(),            # tasa de los últimos k años
    "Poisson con tendencia": lambda h, a, k: _glm_poisson(a, h, a[-1] + 1),   # GLM log-lineal en el tiempo
}


def pronosticar(conteo: pd.Series, modelo: str, k: int = 10, primer_anio: int | None = None) -> pd.Series:
    """Pronóstico de un paso adelante con origen móvil: el pronóstico del año t usa SOLO los
    años anteriores a t. Así ningún modelo ve el futuro (no hay fuga)."""
    f = MODELOS[modelo]                                               # la función del modelo
    anios = conteo.index.to_numpy()
    y = conteo.to_numpy().astype(float)
    salida = {}
    for i, anio in enumerate(anios):
        if i < 2 or (primer_anio is not None and anio < primer_anio):  # hacen falta al menos 2 años de historia
            continue
        salida[anio] = f(y[:i], anios[:i], k)                         # y[:i] = solo los años anteriores a `anio`
    return pd.Series(salida, name=modelo)


def devianza_poisson(y, mu) -> float:
    y, mu = np.asarray(y, float), np.maximum(np.asarray(mu, float), 1e-9)   # evita log(0) si μ = 0
    termino = np.where(y > 0, y * np.log(np.where(y > 0, y, 1) / mu), 0.0)  # y·ln(y/μ), con 0·ln 0 = 0
    return float(2 * np.mean(termino - (y - mu)))                           # D = (2/T)·Σ[y ln(y/μ) − (y − μ)]


def cobertura(y, mu, phi: float = 1.0, nivel: float = 0.90) -> float:
    """Fracción de años dentro del intervalo de predicción. phi=1: Poisson; phi>1: Binomial Negativa
    con la misma media y varianza phi·μ."""
    y, mu = np.asarray(y, float), np.maximum(np.asarray(mu, float), 1e-9)
    a = (1 - nivel) / 2                                               # 0,05 a cada lado
    if phi <= 1:                                                      # sin sobredispersión: cuantiles de Poisson
        lo, hi = stats.poisson.ppf(a, mu), stats.poisson.ppf(1 - a, mu)
    else:                                                             # con sobredispersión: Binomial Negativa
        n, p = mu / (phi - 1), 1 / phi                                # n = μ/(φ−1), p = 1/φ
        lo, hi = stats.nbinom.ppf(a, n, p), stats.nbinom.ppf(1 - a, n, p)
    return float(np.mean((y >= lo) & (y <= hi)))                      # fracción de años dentro del intervalo


def metricas(y: pd.Series, mu: pd.Series, phi: float = 1.0) -> dict:
    comunes = y.index.intersection(mu.dropna().index)                 # años que tienen dato y pronóstico
    y, mu = y.loc[comunes], mu.loc[comunes]
    return {"MAE": float(np.mean(np.abs(y - mu))), "devianza Poisson": devianza_poisson(y, mu),
            "cobertura 90%": cobertura(y, mu, phi), "años": len(comunes)}


# --------------------------------------------------------------------------- probabilidad
def prob_al_menos_uno(n_eventos: int, anios_observados: float, horizonte: float, nivel: float = 0.90) -> dict:
    """P(al menos un evento en `horizonte` años) = 1 - exp(-λ·horizonte), con λ = n / años.
    El intervalo sale del intervalo exacto (Garwood) de la tasa de Poisson."""
    a = (1 - nivel) / 2                                               # α/2
    lam = n_eventos / anios_observados                                # λ̂ = n / T
    lam_lo = stats.chi2.ppf(a, 2 * n_eventos) / 2 / anios_observados if n_eventos > 0 else 0.0   # χ²_{α/2}(2n) / (2T)
    lam_hi = stats.chi2.ppf(1 - a, 2 * (n_eventos + 1)) / 2 / anios_observados                   # χ²_{1−α/2}(2n+2) / (2T)
    p = lambda l: 1 - np.exp(-l * horizonte)                          # P(N(H) ≥ 1) = 1 − e^(−λH)
    return {"tasa anual": lam, "periodo de retorno (años)": 1 / lam if lam else np.inf,
            "P": p(lam), "P baja": p(lam_lo), "P alta": p(lam_hi), "tasa baja": lam_lo, "tasa alta": lam_hi}


# --------------------------------------------------------------------------- mapas
EJE_CAFETERO = ("Caldas", "Risaralda", "Quindío")                    # departamentos que se resaltan
CIUDADES_MAPA = ("Manizales", "Pereira", "Armenia", "Medellín", "Cali", "Bogota", "Ibagué", "Quibdó", "Cartago", "Tuluá")
COLORES_PROFUNDIDAD = {"superficial (<40 km)": "#D7263D", "intermedia 40-70": "#F49097", "intermedia (>70 km)": "#1D4E89"}


def clase_profundidad(depth: pd.Series) -> pd.Series:
    return pd.cut(depth, [-1, 40, 70, 700], labels=list(COLORES_PROFUNDIDAD))   # tres clases de profundidad


def _geografia() -> dict:
    return json.loads((DATOS / "colombia_departamentos.geojson").read_text())   # límites y ciudades (Natural Earth)


def dibujar_fondo(ax, extension=(-77.6, -73.4, 2.8, 7.1), cajas=("base", "ampliada"), etiquetas=True):
    """Departamentos de Colombia (resaltando el Eje Cafetero), ciudades y las cajas de estudio.
    Fuente de los límites: Natural Earth 1:10m, dominio público."""
    from matplotlib.patches import Polygon, Rectangle                # figuras geométricas de matplotlib

    geo = _geografia()
    for f in geo["features"]:                                         # recorre departamentos y ciudades
        nombre = f["properties"]["nombre"]
        if f["geometry"]["type"] == "MultiPolygon":                   # es un departamento
            eje = nombre in EJE_CAFETERO
            for poly in f["geometry"]["coordinates"]:                 # cada polígono (algunos departamentos tienen islas)
                ax.add_patch(Polygon(poly[0], closed=True, facecolor="#F3EBD3" if eje else "#F4F5F7",
                                     edgecolor="#9AA5B1", lw=0.6 if not eje else 1.0, zorder=0))   # borde exterior, relleno suave
        elif etiquetas and nombre in CIUDADES_MAPA:                   # es una ciudad que se rotula
            x, y = f["geometry"]["coordinates"]
            if extension[0] < x < extension[1] and extension[2] < y < extension[3]:   # solo si cae dentro del mapa
                ax.plot(x, y, "s", color="black", ms=3.5, zorder=5)   # cuadrito negro
                ax.annotate(nombre.replace("Bogota", "Bogotá"), (x, y), xytext=(3, 3), textcoords="offset points",
                            fontsize=7.5, zorder=6, bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.7))
    estilos = {"base": dict(ec="black", ls="-", lw=1.6), "ampliada": dict(ec="#6C4AB6", ls="--", lw=1.2)}   # línea de cada caja
    for nombre in cajas:
        c = CAJAS[nombre]
        ax.add_patch(Rectangle((c["minlongitud"], c["minlatitud"]), c["maxlongitud"] - c["minlongitud"],
                               c["maxlatitud"] - c["minlatitud"], fill=False, zorder=4, label=f"caja {nombre}", **estilos[nombre]))
    ax.set_xlim(extension[:2]); ax.set_ylim(extension[2:])            # encuadre del mapa
    ax.set_aspect(1 / np.cos(np.radians(np.mean(extension[2:]))))    # corrige la deformación: 1° de longitud = cos(lat)·1° de latitud
    ax.set_xlabel("longitud"); ax.set_ylabel("latitud")
    ax.set_facecolor("#DDEAF3")      # el mar (Pacífico) y lo que queda fuera de Colombia
    return ax


def mapa_epicentros(sismos: pd.DataFrame, ax, umbral: float = 4.0, cajas=("base", "ampliada"),
                    extension=(-77.6, -73.4, 2.8, 7.1), titulo=None, etiquetar_desde: float = 6.0):
    """Epicentros con magnitud ≥ umbral: color = profundidad, tamaño = magnitud. Los ≥ etiquetar_desde van con su año."""
    dibujar_fondo(ax, extension, cajas)                               # mapa base
    d = sismos[sismos["mag"] >= umbral].copy()                        # sismos sobre el umbral
    d["clase"] = clase_profundidad(d["depth"])
    for clase, color in COLORES_PROFUNDIDAD.items():                  # una capa por clase de profundidad
        s = d[d["clase"] == clase]
        ax.scatter(s["longitude"], s["latitude"], s=2.2 ** (s["mag"] * 1.6) / 6, c=color, alpha=0.55,   # tamaño crece exponencialmente con M
                   edgecolors="white", linewidths=0.3, zorder=3, label=f"{clase} ({len(s)})")
    fuertes = d[d["mag"] >= etiquetar_desde]                          # sismos que se marcan con estrella
    ax.scatter(fuertes["longitude"], fuertes["latitude"], marker="*", s=180, c="gold", edgecolors="black", lw=0.7, zorder=7)
    for _, r in fuertes.iterrows():                                   # rótulo «año · magnitud»
        ax.annotate(f"{r['time']:%Y} · M{r['mag']:.1f}", (r["longitude"], r["latitude"]), xytext=(4, -9),
                    textcoords="offset points", fontsize=7, zorder=8, fontweight="bold")
    leyenda = ax.legend(fontsize=7, loc="lower left", framealpha=0.9)
    for h in leyenda.legend_handles:                                  # en la leyenda, todos los puntos del mismo tamaño
        if hasattr(h, "set_sizes"):
            h.set_sizes([30])
    ax.set_title(titulo or f"Epicentros de magnitud ≥ {umbral} (color: profundidad; ★: M ≥ {etiquetar_desde:g})")
    return ax


def mapa_tasa(sismos: pd.DataFrame, ax, umbral: float = 4.5, inicio: int = 1973, fin: int = ANIO_ULTIMO,
              celda: float = 0.25, extension=(-77.6, -73.4, 2.8, 7.1), cajas=("base", "ampliada")):
    """Tasa anual de sismos principales por celda de `celda` grados: dónde se concentra el «cuántos»."""
    dibujar_fondo(ax, extension, cajas)           # ciudades (zorder 5) y cajas (4) quedan encima de la malla (2)
    d = sismos[(sismos["mag"] >= umbral) & sismos["anio"].between(inicio, fin)]   # sismos del periodo y sobre el umbral
    xb = np.arange(extension[0], extension[1] + celda, celda)        # bordes de las celdas en longitud
    yb = np.arange(extension[2], extension[3] + celda, celda)        # bordes de las celdas en latitud
    h, _, _ = np.histogram2d(d["longitude"], d["latitude"], bins=[xb, yb])   # conteo de sismos por celda
    tasa = np.ma.masked_equal(h.T / (fin - inicio + 1), 0)           # tasa anual por celda; las celdas vacías no se pintan
    malla = ax.pcolormesh(xb, yb, tasa, cmap="magma_r", alpha=0.8, zorder=2, vmin=0)   # dibuja la malla de colores
    ax.set_title(f"Sismos principales M ≥ {umbral} por año y por celda de {celda}° ({inicio}-{fin})")
    return malla                                                      # se devuelve para poder agregar la barra de colores


def perfil_profundidad(sismos: pd.DataFrame, ax, umbral: float = 4.0, caja: str = "base"):
    """Corte de profundidad contra longitud: deja ver la placa de Nazca hundiéndose bajo la cordillera."""
    c = CAJAS[caja]
    d = sismos[(sismos["mag"] >= umbral) & sismos["latitude"].between(c["minlatitud"], c["maxlatitud"])
               & sismos["longitude"].between(c["minlongitud"], c["maxlongitud"])].copy()   # sismos dentro de la caja
    d["clase"] = clase_profundidad(d["depth"])
    ax.scatter(d["longitude"], d["depth"], s=2.2 ** (d["mag"] * 1.6) / 6, c=d["clase"].map(COLORES_PROFUNDIDAD).astype(str),
               alpha=0.6, edgecolors="white", linewidths=0.3)        # longitud en x, profundidad en y
    f = d[d["mag"] >= 6]                                              # sismos fuertes con estrella
    ax.scatter(f["longitude"], f["depth"], marker="*", s=180, c="gold", edgecolors="black", lw=0.7, zorder=5)
    ax.invert_yaxis()                                                 # la profundidad crece hacia abajo
    ax.set(xlabel="longitud (oeste → este)", ylabel="profundidad (km)", title=f"Corte de profundidad en la caja {caja} (M ≥ {umbral})")
    return ax


if __name__ == "__main__":                                            # solo al correr `python sismos.py`
    for nombre in CAJAS:
        cargar_catalogo(nombre, forzar=True)                          # vuelve a bajar y congelar cada caja

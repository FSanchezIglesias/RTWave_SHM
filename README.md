# RTWave_SHM

**Simulación de la propagación de ondas elásticas guiadas en placas delgadas mediante trazado de rayos, para el diseño y la evaluación de sistemas de monitorización de la salud estructural (SHM, *Structural Health Monitoring*).**

Autores: **Fernando Sánchez Iglesias** y **Daniel del Río Velilla** (Universidad Politécnica de Madrid)

## Índice

1. [Ficha técnica](#ficha-técnica)
2. [Descripción](#descripción)
3. [Aportación científico-técnica](#aportación-científico-técnica)
4. [Funcionalidades](#funcionalidades)
5. [Requisitos e instalación](#requisitos-e-instalación)
6. [Ejemplo de uso](#ejemplo-de-uso)
7. [Estructura del repositorio](#estructura-del-repositorio)
8. [Versiones](#versiones)
9. [Rendimiento](#rendimiento)
10. [Publicaciones relacionadas](#publicaciones-relacionadas)
11. [Cómo citar](#cómo-citar)
12. [Licencia](#licencia)

## Ficha técnica

| Campo | Detalle |
|---|---|
| **Nombre** | RTWave_SHM |
| **Autores** | Fernando Sánchez Iglesias ([ORCID 0000-0001-7364-1691](https://orcid.org/0000-0001-7364-1691)) y Daniel del Río Velilla ([ORCID 0000-0002-5999-157X](https://orcid.org/0000-0002-5999-157X)) |
| **Entidad** | Universidad Politécnica de Madrid (UPM) |
| **Versión actual** | 2.0.1 (diciembre de 2026) |
| **Primera versión en el repositorio** | 14 de octubre de 2023 |
| **Repositorio** | <https://github.com/FSanchezIglesias/RTWave_SHM> |
| **Lenguaje** | Python 3 |
| **Ámbito** | Ingeniería aeroespacial; monitorización de la salud estructural mediante ondas guiadas (ondas de Lamb) y transductores piezoeléctricos (PZT) |
| **Licencia** | MIT (archivo [LICENSE](LICENSE)) |
| **Metadatos de cita** | [CITATION.cff](CITATION.cff) |

## Descripción

Los sistemas de SHM basados en ondas guiadas utilizan redes de transductores piezoeléctricos que emiten y registran ondas de Lamb en estructuras de pared delgada, como los paneles y revestimientos de material compuesto de las aeronaves. Para diseñar estos sistemas (posición de los sensores, frecuencia de excitación, sensibilidad a distintos tipos de daño) hay que simular la propagación de las ondas en un gran número de configuraciones. Los métodos numéricos convencionales, como los elementos finitos explícitos, necesitan mallas muy finas e incrementos de tiempo muy pequeños, por lo que cada simulación resulta costosa.

RTWave_SHM resuelve la propagación mediante trazado de rayos. El frente de onda que emite la fuente se discretiza en rayos que avanzan de forma independiente y transportan el espectro de la señal de excitación en uno de los dos modos fundamentales: simétrico (S0) o antisimétrico (A0). La dispersión se aplica como un desfase dependiente de la frecuencia y la atenuación, como un amortiguamiento propio de cada medio. Cuando un rayo alcanza un contorno, se divide en rayos reflejados y refractados, con posible conversión de modo. La señal en cada sensor se obtiene sumando la contribución de los rayos que atraviesan su superficie. El resultado son señales temporales sintéticas en los sensores y mapas de rayos y del campo de ondas, con un coste de cálculo muy inferior al de un modelo de elementos finitos.

## Aportación científico-técnica

- **Implementación de código abierto de una metodología propia.** El código, publicado con licencia MIT, implementa la metodología de trazado de rayos para ondas de Lamb desarrollada en la tesis doctoral de Fernando Sánchez Iglesias y en las publicaciones asociadas (véase [Publicaciones relacionadas](#publicaciones-relacionadas)). La metodología tiene en cuenta la dispersión, la anisotropía del material, el amortiguamiento, los cambios de material o de espesor y la división de los rayos, con conversión de modo, en los contornos.
- **Modelo de sensor.** La señal se integra a lo largo de la superficie del transductor, de modo que las señales simuladas son comparables con las que registran los PZT en los ensayos.
- **Eficiencia computacional (versión 2).** La reescritura interna de la versión 2 reduce el tiempo del caso de referencia de 2525 s a 7,6 s, una aceleración de unas 334 veces, con diferencias respecto a la versión original del orden de la precisión de máquina. Esta mejora hace viables campañas de simulación extensas: estudios paramétricos, optimización de la colocación de sensores o generación de bases de datos de señales.
- **Herramientas de contraste** con ensayos (lectura de los ficheros del sistema de adquisición ScanGenie) y con modelos de elementos finitos de Abaqus.

## Funcionalidades

**Modelo físico**

- Propagación independiente de los modos S0 y A0, con haces de rayos emitidos desde un punto o desde un sensor (`Beam`, `Beam_from_pzt`), en todas las direcciones o en un sector angular.
- Señales de excitación: ráfagas senoidales con ventana de Hann (por defecto), de Hamming o con envolvente gaussiana, con frecuencia central y número de ciclos configurables.
- Dispersión: cada componente de frecuencia se propaga con su propia velocidad, que depende del producto frecuencia·espesor y de la dirección. Puede desactivarse (`dispersive=False`) para propagar con la velocidad de la frecuencia dominante.
- Anisotropía: la velocidad depende de la dirección de propagación y de la orientación del material (`theta`).
- Atenuación por amortiguamiento en cada medio (`xi`).
- Contornos rectos (`Segment`): reflexión especular, refracción entre medios según la ley de Snell, conversión de modo S0↔A0 y pérdidas en el contorno, con coeficientes de reparto configurables (`ratio_rfl`, `ratio_mode`, `boundary_losses`).
- Los rayos cuya amplitud cae por debajo de una tolerancia dejan de propagarse.

**Sensores y resultados**

- Sensores rectangulares, cuadrados y circulares. La señal se integra a lo largo de las cuerdas que recorren los rayos dentro del sensor, con ventana configurable y cálculo opcional en varios procesos.
- Mapa de rayos (`Map2D`): cálculo hasta un instante dado o por etapas (`calc_t`, `calc_iter`) y señal de todos los sensores (`calc_signal`).
- Gráficos: mapa de rayos en 2D y en 3D (`plot2d`, `plot3d`), con cada medio situado en el espacio mediante una matriz de rotación y un origen, y campo de ondas en un instante sobre una malla (`plot2d_contour`).
- Almacenamiento en HDF5 de los rayos (`flush_rays_to_h5`) y de las señales de los sensores (`save_signals`).

**Utilidades**

- Lectura de ficheros `.mat` del sistema ScanGenie y funciones de postproceso: envolvente de Hilbert, energía acumulada y espectro (FFT).
- Constantes de un material piezoeléctrico y cálculo de la tensión en un PZT a partir de resultados de Abaqus. Esta última función requiere herramientas externas que no se incluyen en el repositorio.

## Requisitos e instalación

- Python 3. El código se ha comprobado con Python 3.11 y las versiones mínimas que fija `requirements.txt` (NumPy 2.0, SciPy 1.13, Numba 0.60, h5py 3.11, tqdm 4.60 y Matplotlib 3.9), y con Python 3.12 y 3.13 y las versiones más recientes de cada paquete.
- Dependencias (`requirements.txt`): `numpy`, `scipy`, `numba`, `h5py`, `tqdm` y `matplotlib`.
- Opcionales, indicadas como comentario en `requirements.txt`: `names` (solo para asignar un nombre aleatorio a los sensores creados sin el argumento `name`) y `pandas` (solo para `Map2D.save_signals(..., use_pandas=True)`).

```bash
git clone https://github.com/FSanchezIglesias/RTWave_SHM.git
pip install -r RTWave_SHM/requirements.txt
```

Los módulos se importan como paquete `RTWave_SHM` (por ejemplo, `from RTWave_SHM.geom.map_2d import Map2D`). Por eso la carpeta clonada debe conservar el nombre `RTWave_SHM` y la carpeta que la contiene debe estar en la ruta de búsqueda de Python. Basta con guardar los scripts en esa carpeta (o abrir allí la sesión interactiva) o con añadirla a `PYTHONPATH`:

```bash
export PYTHONPATH="/ruta/a/la/carpeta/que/contiene/RTWave_SHM:$PYTHONPATH"
```

## Ejemplo de uso

El ejemplo modela dos medios (aluminio y titanio) separados por un contorno recto, con una fuente puntual en el primero y un sensor circular en el segundo.

### Importaciones

```python
import numpy as np
import matplotlib.pyplot as plt

from RTWave_SHM.geom.objects_2d import Segment, medium
from RTWave_SHM.geom.map_2d import Map2D
from RTWave_SHM.RayTracing.Sensors import Sensor
from RTWave_SHM.RayTracing.Ray import Beam
```

### Geometría

```python
s1 = Segment(np.array([-500., -100.]), np.array([500., 100.]))  # contorno entre los dos medios
pzt = Sensor('circ', [[0., -200.], 12.], name='PZT-1')          # sensor circular: centro y radio
```

### Velocidades de propagación

```python
class WS:
    def __init__(self, E, nu, rho):
        # Velocidades límite como ejemplo: se ignora la dependencia con la frecuencia y el ángulo
        self.S0 = lambda x: np.sqrt((E * (1 - nu)) / (rho * (1 + nu) * (1 - 2 * nu))) / 1000
        self.A0 = lambda x: np.sqrt(E / (2 * rho * (1 + nu))) / 1000
```

### Medios separados por `s1`

```python
# Medio 1: aluminio, 1 mm de espesor
m1 = medium(WS(70000., 0.31, 2.7e-9), 1.)
m1.add_objs([s1])

# Medio 2: titanio, 2 mm de espesor, con amortiguamiento; contiene el sensor
m2 = medium(WS(110000., 0.27, 4.5e-9), 2., xi=1.e-3)
m2.add_objs([s1, pzt])
```

### Haz inicial

```python
t = np.linspace(0., 1.e-4, 100000)  # vector de tiempos [s]

# 20 direcciones × 2 modos (S0 y A0) = 40 rayos; ráfaga de 3 ciclos a 300 kHz
ibeam = Beam(20, [[0., 200.]], medium=m1, f=300.e3, npeaks=3, nfft=500, t=t)
```

### Mapa de rayos y cálculo

```python
m = Map2D(ibeam, [m1, m2])
pzt.map = m  # en las versiones 2.0.x, un sensor añadido con add_objs debe vincularse al mapa
m.calc_t()
```

### Señal en el sensor y mapa de rayos

```python
y = pzt.signal()
plt.plot(t, y)

m.plot2d()
plt.show()
```

Con estos datos se trazan 82 rayos y la señal del sensor alcanza su máximo hacia t ≈ 74 µs, que corresponde a la llegada del modo S0. La primera ejecución tarda algo más porque Numba compila y guarda en caché las funciones aceleradas.

### Unidades

El código asume las siguientes unidades:

- longitudes y espesores en mm, tiempo en s y frecuencia en Hz;
- las funciones de velocidad reciben el producto frecuencia·espesor en MHz·mm y devuelven la velocidad en m/s (equivalente a mm/ms); internamente se multiplica por 10³ para trabajar en mm/s;
- en el ejemplo, el módulo de Young se expresa en MPa y la densidad en t/mm³.

### Definición de las velocidades

El objeto de velocidades (`ws`) de cada medio debe tener dos atributos invocables, `S0` y `A0`. Cada uno recibe una tupla `(fd, theta)` y devuelve la velocidad en m/s:

- `fd`: producto frecuencia·espesor, en MHz·mm;
- `theta`: ángulo de propagación en radianes, calculado como el ángulo de la dirección del rayo más el ángulo `theta` del medio y reducido al intervalo [0, π).

En casos reales, estas funciones interpolan las curvas de dispersión del material o del laminado. Si el objeto define además un método `batch_speed(kind, fd, theta)` que acepte un vector de valores `fd`, el código lo usa para evaluar todas las frecuencias en una sola llamada.

## Estructura del repositorio

```text
RTWave_SHM/
├── geom/
│   ├── objects_2d.py         # Medios (medium) y contornos (Segment)
│   ├── map_2d.py             # Mapa de rayos (Map2D): cálculo, señales, gráficos y HDF5
│   └── geom_utils.py         # Operaciones geométricas e intersecciones compiladas con Numba
├── RayTracing/
│   ├── Ray.py                # Rayos (Ray) y haces iniciales (Beam, Beam_from_pzt)
│   ├── Sensors.py            # Sensores rectangulares, cuadrados y circulares
│   └── Signal.py             # Señales de excitación
├── utils_rays/
│   ├── ray_utils.py          # Reflexión, refracción, conversión de modo, campo en malla y E/S HDF5
│   ├── aux_functions.py      # Lectura de ensayos ScanGenie y postproceso de señales
│   ├── read_abq_CE2tests.py  # Lectura de resultados de Abaqus (requiere herramientas externas)
│   ├── Constants_PZT.py      # Constantes de material piezoeléctrico
│   └── math_utils.py         # Integración numérica
├── __init__.py               # Paquete RTWave_SHM (define __version__)
├── requirements.txt          # Dependencias
├── CITATION.cff              # Metadatos de cita
├── LICENSE                   # Licencia MIT
└── README.md
```

## Versiones

- **Versión 1** (octubre de 2023 – octubre de 2025). Implementación de referencia en Python y NumPy, desarrollada por Fernando Sánchez Iglesias. Su último estado corresponde al commit `9b00afb`.
- **Versión 2.0.0** (2 de julio de 2026). Desarrollada por Daniel del Río Velilla. Mantiene la geometría y la interfaz pública de la versión 1 y reescribe la implementación interna para reducir el tiempo de cálculo (véase [Rendimiento](#rendimiento)). Incluye además dos cambios deliberados en el modelo:
  - el pulso de excitación tiene amplitud unitaria, de modo que la señal escala linealmente con la potencia asignada a cada rayo (en la versión 1 escalaba con su cuadrado);
  - tras cada reflexión se vuelve a evaluar la curva de dispersión en la nueva dirección de propagación (en la versión 1 se conservaba la de la dirección inicial del rayo), lo que afecta a los medios anisótropos.
- **Versión 2.0.1** (14 de diciembre de 2026). Versión de mantenimiento, sin cambios en el cálculo: licencia MIT en sustitución de la anterior, archivo `CITATION.cff` con los metadatos de cita, `requirements.txt` con todas las dependencias, número de versión en el paquete (`RTWave_SHM.__version__`) y documentación ampliada.
- **En desarrollo.** En la rama `controlled-acceleration` se trabaja en la difracción en aristas (inspirada en la Teoría Uniforme de la Difracción), los contornos elípticos, los daños modelados como huecos sin malla auxiliar y los scripts de verificación frente a soluciones analíticas y de diferencias finitas. Estas funcionalidades no forman parte de las versiones publicadas.

## Rendimiento

La versión 2 se obtuvo a partir de la versión 1 mediante una secuencia de optimizaciones incrementales. Cada paso se validó frente a la salida original mediante el error cuadrático medio normalizado (NRMSE) antes de aceptarlo. En conjunto, el caso de referencia pasa de 2525,09 s a 7,56 s, unas **334 veces más rápido**.

| Paso | Optimización | Tiempo (s) | Mejora del paso (×) | Mejora acumulada (×) | NRMSE |
|---:|---|---:|---:|---:|---:|
| 0 | Implementación original (Python puro) | 2525,09 | — | 1,0 | — |
| 1 | Compilación con Numba | 231,36 | 10,91 | 10,9 | 1,8·10⁻¹⁶ |
| 2 | Caché de rayos en memoria | 115,19 | 2,01 | 21,9 | 1,8·10⁻¹⁶ |
| 3 | Descarte de rayos de amplitud nula | 51,43 | 2,24 | 49,1 | 1,8·10⁻¹⁶ |
| 4 | Caché del hash de los rayos | 48,62 | 1,06 | 51,9 | 1,8·10⁻¹⁶ |
| 5 | Cálculo diferido de `fft_speed` (rayos sin propagar) | 48,11 | 1,01 | 52,5 | 1,8·10⁻¹⁶ |
| 6 | Vectorización de `fft_speed` | 22,80 | 2,11 | 110,7 | 1,8·10⁻¹⁶ |
| 7 | Extracción de invariantes en la integración de la señal | 21,85 | 1,04 | 115,6 | 1,9·10⁻¹⁶ |
| 8 | Control del recolector de basura y caché de medios | 21,58 | 1,01 | 117,0 | 1,9·10⁻¹⁶ |
| 9 | Paso de integración más grueso † | 19,47 | 1,11 | — | 6,8·10⁻⁴ |
| 10 | Frecuencia dominante en caché | 21,50 | 1,004 | 117,4 | 1,9·10⁻¹⁶ |
| 11 | Coeficiente de fase precalculado | 21,16 | 1,02 | 119,4 | 2,0·10⁻¹⁶ |
| 12 | Interpolación 2D por lotes | 10,16 | 2,08 | 248,6 | 2,1·10⁻¹⁶ |
| 13 | Vector de frecuencias FFT compartido | 8,80 | 1,15 | 286,9 | 2,1·10⁻¹⁶ |
| 14 | Recurrencia por pasos | 7,56 | 1,16 | 334,0 | 3,0·10⁻¹⁵ |

La mejora del paso se mide respecto al paso aceptado anterior y la acumulada, respecto a la implementación original (paso 0).

† El paso 9 elevó el NRMSE por encima del umbral aceptable y se revirtió: los pasos 10 y siguientes parten del paso 8.

## Publicaciones relacionadas

La metodología que implementa RTWave_SHM se describe y valida en los siguientes trabajos:

1. Sánchez Iglesias, F. y Fernández López, A. (2023). Evaluating Structural Details' Influence on Elastic Wave Propagation for Composite Structures via Ray Tracing. *Sensors*, 23(16), 7220. <https://doi.org/10.3390/s23167220>
2. Sánchez Iglesias, F., Fernández López, A. y Güemes Gordo, A. (2023). Ray Tracing Methodology for Elastic Wave Propagation Improve Simulation Applied to Aeronautic Composite Structures. En *Structural Health Monitoring 2023*. <https://doi.org/10.12783/shm2023/36953>
3. Sánchez Iglesias, F., García Serrano, A., Pedraza Rodríguez, A. y Fernández López, A. (2025). Validation of a ray-tracing-based guided Lamb wave propagation methodology in aerostructures. *Structural Health Monitoring*, 24(2), 1043–1059. <https://doi.org/10.1177/14759217241249056>
4. Sánchez Iglesias, F. (2025). *Development of elastic wave propagation techniques for Structural Health Monitoring* [Tesis doctoral, Universidad Politécnica de Madrid]. <https://oa.upm.es/88801/>

## Cómo citar

Si utiliza este software, cite la versión empleada. Los metadatos de cita están en [CITATION.cff](CITATION.cff); a partir de ese archivo, GitHub ofrece la referencia en formato APA y BibTeX en el enlace «Cite this repository».

> Sánchez Iglesias, F. y del Río Velilla, D. (2026). *RTWave_SHM: simulación de la propagación de ondas elásticas guiadas en placas delgadas mediante trazado de rayos* (versión 2.0.1) [Software]. <https://github.com/FSanchezIglesias/RTWave_SHM>

```bibtex
@software{rtwave_shm_2026,
  author  = {Sánchez Iglesias, Fernando and del Río Velilla, Daniel},
  title   = {{RTWave\_SHM}: simulación de la propagación de ondas elásticas guiadas en placas delgadas mediante trazado de rayos},
  year    = {2026},
  version = {2.0.1},
  url     = {https://github.com/FSanchezIglesias/RTWave_SHM}
}
```

Para la metodología, cite además las publicaciones [1] y [3].

## Licencia

RTWave_SHM se distribuye bajo la licencia MIT. El texto completo está en el archivo [LICENSE](LICENSE).

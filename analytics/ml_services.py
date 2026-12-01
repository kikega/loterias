from __future__ import annotations

import json
import logging
import math
import os
import tempfile
import threading
from collections import Counter
from datetime import date, datetime, timedelta
from itertools import combinations
from pathlib import Path
from typing import Optional, Any

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from django.core.cache import cache

from .models import Sorteo

logger = logging.getLogger(__name__)

RUTA_JSON = Path(__file__).resolve().parent.parent / "sorteos.json"
RUTA_MODELOS = Path(__file__).resolve().parent / "modelos_entrenados"
RUTA_MODELOS.mkdir(parents=True, exist_ok=True)

_TRAINING_LOCKS: dict[str, threading.Lock] = {}
_TRAINING_LOCKS_GUARD = threading.Lock()


def _obtener_lock_entrenamiento(tipo_sorteo: str) -> threading.Lock:
    """Devuelve un lock por tipo de sorteo para evitar carreras en reentrenamientos concurrentes."""
    with _TRAINING_LOCKS_GUARD:
        if tipo_sorteo not in _TRAINING_LOCKS:
            _TRAINING_LOCKS[tipo_sorteo] = threading.Lock()
        return _TRAINING_LOCKS[tipo_sorteo]


def _seleccionar_dispositivo() -> torch.device:
    """Selecciona CUDA si está disponible; en caso contrario CPU."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ---------------------------------------------------------------------------
# CONFIGURACIÓN DE SORTEOS
# ---------------------------------------------------------------------------

_CONFIG_CACHE: list[dict] | None = None


def cargar_config_sorteos() -> list[dict]:
    """
    Carga la configuración de sorteos desde el archivo JSON de configuración.
    Implementa almacenamiento en caché en memoria para evitar lecturas de disco repetidas.

    Returns:
        list[dict]: Lista de diccionarios de configuración de sorteos.

    Raises:
        FileNotFoundError: Si el archivo sorteos.json no existe.
        ValueError: Si el formato del JSON no es una lista.
    """
    global _CONFIG_CACHE
    if _CONFIG_CACHE is not None:
        return _CONFIG_CACHE
    if not RUTA_JSON.exists():
        raise FileNotFoundError(f"No se encontró: {RUTA_JSON}")
    with RUTA_JSON.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError("El JSON debe contener una lista de sorteos.")
    _CONFIG_CACHE = data
    return data


def config_por_tipo(tipo: str) -> dict:
    """
    Obtiene la configuración específica para un tipo de sorteo determinado.

    Args:
        tipo (str): Nombre del sorteo (p. ej. 'primitiva', 'gordo').

    Returns:
        dict: Configuración asociada al sorteo.

    Raises:
        ValueError: Si el tipo de sorteo no existe en la configuración.
    """
    for cfg in cargar_config_sorteos():
        if cfg["sorteo"] == tipo:
            return cfg
    raise ValueError(f"Tipo de sorteo '{tipo}' no encontrado en sorteos.json")


def tipos_disponibles() -> list[str]:
    """
    Retorna la lista de identificadores de sorteos disponibles.

    Returns:
        list[str]: Lista con los nombres de sorteo habilitados.
    """
    return [cfg["sorteo"] for cfg in cargar_config_sorteos()]


# ---------------------------------------------------------------------------
# DATOS: Django ORM → DataFrame
# ---------------------------------------------------------------------------


def df_desde_orm(tipo_sorteo: str) -> pd.DataFrame:
    """
    Consulta la base de datos PostgreSQL mediante el ORM de Django y convierte
    los sorteos en un DataFrame estructurado y ordenado por fecha.

    Args:
        tipo_sorteo (str): Tipo del sorteo a recuperar.

    Returns:
        pd.DataFrame: DataFrame ordenado con columnas tipadas para los números del sorteo.
    """
    cfg = config_por_tipo(tipo_sorteo)
    qs = Sorteo.objects.filter(tipo_sorteo=tipo_sorteo).order_by("fecha")
    rows = list(qs.values_list("fecha", "bolas", "especiales"))
    if not rows:
        return pd.DataFrame()

    num_cols = cfg["numeros"]
    num_esp_cols = cfg["numeros_especiales"]
    len_num = len(num_cols)
    len_esp = len(num_esp_cols)

    registros: list[dict[str, Any]] = []
    for fecha, bolas, especiales in rows:
        bolas_list = bolas or []
        esp_list = especiales or []
        reg: dict[str, Any] = {"Fecha": pd.to_datetime(fecha)}
        for i in range(len_num):
            reg[num_cols[i]] = bolas_list[i] if i < len(bolas_list) else None
        for i in range(len_esp):
            reg[num_esp_cols[i]] = esp_list[i] if i < len(esp_list) else None
        registros.append(reg)

    df = pd.DataFrame.from_records(registros)
    for col in num_cols + num_esp_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").astype("Int64")
    df.sort_values("Fecha", inplace=True)
    df.reset_index(drop=True, inplace=True)
    return df


# ---------------------------------------------------------------------------
# ANÁLISIS CLÁSICO
# ---------------------------------------------------------------------------


def analizar_frecuencia_numeros(
    df: pd.DataFrame, columnas: list[str]
) -> pd.DataFrame:
    """
    Calcula la frecuencia de aparición absoluta y relativa (%) de cada número.

    Args:
        df (pd.DataFrame): Datos históricos del sorteo.
        columnas (list[str]): Nombres de las columnas con los números a analizar.

    Returns:
        pd.DataFrame: DataFrame ordenado con el número, su frecuencia y probabilidad.
    """
    if df.empty:
        return pd.DataFrame()
    todos = pd.concat([df[col] for col in columnas]).dropna()
    freq = todos.value_counts()
    total = len(todos)
    resultado = pd.DataFrame({"Numero": freq.index, "Frecuencia": freq.values})
    resultado["Probabilidad (%)"] = (resultado["Frecuencia"] / total * 100).round(3)
    resultado.sort_values("Numero", inplace=True)
    resultado.reset_index(drop=True, inplace=True)
    return resultado


def analizar_diferencia_fechas(
    df: pd.DataFrame, columnas: list[str]
) -> pd.DataFrame:
    """
    Analiza el espaciado temporal entre apariciones de cada número, calculando
    las medias, mínimos y máximos de días sin salir, así como su última aparición.
    Optimizado mediante vectorización completa con melt y groupby.

    Args:
        df (pd.DataFrame): Datos históricos del sorteo.
        columnas (list[str]): Columnas que representan los números sorteados.

    Returns:
        pd.DataFrame: Estadísticas temporales por número.
    """
    if df.empty:
        return pd.DataFrame()

    valid_cols = [c for c in columnas if c in df.columns]
    if not valid_cols:
        return pd.DataFrame()

    melted = df.melt(id_vars=["Fecha"], value_vars=valid_cols, value_name="Numero").dropna(subset=["Numero"])
    if melted.empty:
        return pd.DataFrame()

    melted["Numero"] = melted["Numero"].astype(int)
    melted = melted.drop_duplicates(subset=["Fecha", "Numero"]).sort_values("Fecha")
    melted["diff_days"] = melted.groupby("Numero")["Fecha"].diff().dt.days

    stats = (
        melted.groupby("Numero")
        .agg(
            Dias_Promedio=("diff_days", "mean"),
            Dias_Min=("diff_days", "min"),
            Dias_Max=("diff_days", "max"),
            Ultima_Aparicion=("Fecha", "max"),
            Conteo=("Fecha", "count"),
        )
        .reset_index()
    )

    stats = stats[stats["Conteo"] > 1].copy()
    if stats.empty:
        return pd.DataFrame()

    stats["Dias Promedio"] = stats["Dias_Promedio"].round(2)
    stats["Dias Min"] = stats["Dias_Min"].astype(int)
    stats["Dias Max"] = stats["Dias_Max"].astype(int)
    stats["Ultima Aparicion"] = stats["Ultima_Aparicion"]
    resultado = stats[["Numero", "Dias Promedio", "Dias Min", "Dias Max", "Ultima Aparicion"]].sort_values("Numero")
    resultado.reset_index(drop=True, inplace=True)
    return resultado


def analizar_combinaciones(
    df: pd.DataFrame, columnas: list[str], tamano_grupo: int
) -> list[tuple[tuple[int, ...], int]]:
    """
    Busca los grupos (parejas, tríos) de números que más frecuentemente
    aparecen juntos en un mismo sorteo. Optimizado mediante vectorización NumPy.

    Args:
        df (pd.DataFrame): Datos históricos del sorteo.
        columnas (list[str]): Columnas de los números principales.
        tamano_grupo (int): Tamaño del grupo de combinación (2 para parejas, 3 para tríos).

    Returns:
        list[tuple[tuple[int, ...], int]]: Las 15 combinaciones más frecuentes.
    """
    if df.empty:
        return []
    # Convertir a array de numpy directamente y omitir nulos para optimizar la velocidad
    arr = df[columnas].dropna(how="any").values.astype(int)
    contador: Counter = Counter()
    for row in arr:
        row.sort()
        contador.update(combinations(row, tamano_grupo))
    return contador.most_common(15)


def calcular_indice_tendencia(
    df_freq: pd.DataFrame,
    df_fechas: pd.DataFrame,
    fecha_referencia: date,
    peso_urgencia: float = 0.7,
    peso_frecuencia: float = 0.3,
) -> pd.DataFrame:
    """
    Combina la urgencia (días desde la última aparición en relación a su promedio)
    y la frecuencia histórica de cada número para generar un Índice de Tendencia.

    Args:
        df_freq (pd.DataFrame): Frecuencia histórica de los números.
        df_fechas (pd.DataFrame): Análisis de espaciado temporal de apariciones.
        fecha_referencia (date): Fecha teórica del próximo sorteo para los cálculos de días.
        peso_urgencia (float, opcional): Ponderación asignada al tiempo de ausencia.
        peso_frecuencia (float, opcional): Ponderación asignada a la frecuencia global.

    Returns:
        pd.DataFrame: Listado de números ordenados por su Índice de Tendencia descendente.
    """
    df = pd.merge(df_freq, df_fechas, on="Numero")
    fecha_ref_ts = pd.to_datetime(fecha_referencia)
    df["Dias Sin Salir"] = (fecha_ref_ts - df["Ultima Aparicion"]).dt.days.clip(lower=0)
    df["Urgencia"] = df["Dias Sin Salir"] / df["Dias Promedio"].replace(0, np.nan)
    df["Urgencia"] = df["Urgencia"].fillna(0.0)
    # Tasa de riesgo acotada (estilo supervivencia exponencial): evita que un único valor
    # atípico (p.ej. urgencia=6.0) aplaste la escala del resto de números al normalizar.
    urgencia_acotada = 1.0 - np.exp(-df["Urgencia"].clip(lower=0.0))
    rango = df["Frecuencia"].max() - df["Frecuencia"].min()
    df["Freq Norm"] = (
        (df["Frecuencia"] - df["Frecuencia"].min()) / rango
        if rango > 0
        else 0.5
    )
    df["Indice"] = (
        urgencia_acotada * peso_urgencia + df["Freq Norm"] * peso_frecuencia
    )
    df.sort_values("Indice", ascending=False, inplace=True)
    df.reset_index(drop=True, inplace=True)
    return df


# ---------------------------------------------------------------------------
# CADENAS DE MARKOV
# ---------------------------------------------------------------------------


def _median_fast(lst: list[int]) -> float:
    """
    Calcula rápidamente la mediana de una lista de enteros en Python puro.
    Optimiza la sobrecarga de importar o convertir a arrays NumPy en bucles pesados.

    Args:
        lst (list[int]): Lista de números enteros.

    Returns:
        float: Mediana calculada.
    """
    n = len(lst)
    if n == 0:
        return 0.0
    s_lst = sorted(lst)
    mid = n // 2
    if n % 2 != 0:
        return float(s_lst[mid])
    return (s_lst[mid - 1] + s_lst[mid]) / 2.0


class MarkovLoteria:
    """
    Clase que modela las transiciones de estado de un sorteo como una Cadena de Markov.
    Permite evaluar paridad, decenios medidos y sumas por terciles de los sorteos sucesivos.
    """
    TIPOS_ESTADO = ("paridad", "decenio", "zona_suma")

    def __init__(self, tipo_estado: str = "zona_suma") -> None:
        """
        Inicializa la instancia especificando la métrica de transición.

        Args:
            tipo_estado (str, opcional): Tipo de estado ('paridad', 'decenio', 'zona_suma').
        """
        if tipo_estado not in self.TIPOS_ESTADO:
            raise ValueError(f"tipo_estado debe ser uno de {self.TIPOS_ESTADO}")
        self.tipo_estado = tipo_estado
        self.matriz_transicion: pd.DataFrame = pd.DataFrame()
        self.estados_secuencia: list[str] = []
        self._terciles: Optional[tuple[float, float]] = None

    def definir_estado(self, bolas: list[int]) -> str:
        """
        Clasifica una combinación de bolas en un estado nominal según la métrica activa.

        Args:
            bolas (list[int]): Lista de bolas obtenidas en el sorteo.

        Returns:
            str: Nombre representativo del estado.
        """
        if self.tipo_estado == "paridad":
            pares = sum(1 for b in bolas if b % 2 == 0)
            impares = len(bolas) - pares
            if pares > impares:
                return "par_dom"
            if impares > pares:
                return "impar_dom"
            return "empate"
        if self.tipo_estado == "decenio":
            base = int(float(_median_fast(bolas)) // 10) * 10
            return f"{base}-{base + 9}"
        if self._terciles is None:
            raise RuntimeError("Calcula terciles llamando a construir_matriz_transicion()")
        total = sum(bolas)
        q33, q66 = self._terciles
        if total <= q33:
            return "bajo"
        if total <= q66:
            return "medio"
        return "alto"

    def construir_matriz_transicion(
        self, df: pd.DataFrame, columnas: list[str]
    ) -> pd.DataFrame:
        """
        Genera la matriz de probabilidad de transición a partir del historial.
        Optimizado para evitar iterrows de pandas y procesar transiciones en milisegundos.

        Args:
            df (pd.DataFrame): Datos históricos del sorteo.
            columnas (list[str]): Columnas que contienen los números de sorteo.

        Returns:
            pd.DataFrame: Matriz de transiciones con probabilidades relativas.
        """
        arr = df[columnas].dropna(how="all").values.astype(int)
        list_of_bolas = [row.tolist() for row in arr]

        if self.tipo_estado == "zona_suma":
            sumas = [sum(b) for b in list_of_bolas]
            q33, q66 = float(np.percentile(sumas, 33)), float(
                np.percentile(sumas, 66)
            )
            self._terciles = (q33, q66)
            estados = []
            for s in sumas:
                if s <= q33:
                    estados.append("bajo")
                elif s <= q66:
                    estados.append("medio")
                else:
                    estados.append("alto")
        else:
            estados = []
            for b in list_of_bolas:
                estados.append(self.definir_estado(b))

        self.estados_secuencia = estados
        contador: Counter = Counter(zip(estados[:-1], estados[1:]))
        estados_unicos = sorted(set(estados))
        matriz = pd.DataFrame(0, index=estados_unicos, columns=estados_unicos)
        for (origen, destino), cuenta in contador.items():
            matriz.loc[origen, destino] = cuenta
        totales = matriz.sum(axis=1)
        self.matriz_transicion = matriz.div(totales, axis=0).fillna(0)
        return self.matriz_transicion

    def probabilidad_siguiente_estado(self, estado_actual: str) -> pd.Series:
        """
        Devuelve la distribución de probabilidad para el siguiente estado partiendo del actual.

        Args:
            estado_actual (str): Estado de origen actual.

        Returns:
            pd.Series: Serie ordenada con las probabilidades relativas de transición.
        """
        if self.matriz_transicion.empty:
            raise RuntimeError("Llama primero a construir_matriz_transicion()")
        if estado_actual not in self.matriz_transicion.index:
            return pd.Series(dtype=float)
        return self.matriz_transicion.loc[estado_actual].sort_values(ascending=False)


# ---------------------------------------------------------------------------
# MODELOS ESTADÍSTICOS COMPLEMENTARIOS (BAYESIANO Y MARKOV/PMI POR BOLA)
# ---------------------------------------------------------------------------


def calcular_probabilidades_bayesianas(
    df: pd.DataFrame,
    columnas: list[str],
    max_numero: int,
    cant_bolas: int,
    decay: float = 0.997,
    prior_strength: float = 25.0,
) -> dict[int, float]:
    """
    Estima probabilidades posteriores mediante un modelo Beta-Binomial / Dirichlet
    con decaimiento exponencial temporal. Combina un prior uniforme (k/N) con
    conteos históricos ponderados por recencia para evitar sobreajuste.

    Args:
        df (pd.DataFrame): Historial ordenado cronológicamente.
        columnas (list[str]): Columnas de bolas principales.
        max_numero (int): Número máximo del bombo.
        cant_bolas (int): Cantidad de bolas extraídas por sorteo.
        decay (float): Factor de decaimiento por sorteo (p.ej. 0.997 -> vida media ~230 sorteos).
        prior_strength (float): Fuerza del prior uniforme (pseudoconteos).

    Returns:
        dict[int, float]: Mapa {numero: probabilidad posterior calibrada}.
    """
    p0 = cant_bolas / float(max_numero)
    if df.empty:
        return {i: p0 for i in range(1, max_numero + 1)}

    arr = df[columnas].fillna(0).values.astype(int)
    n_rows = len(arr)
    pesos = decay ** np.arange(n_rows - 1, -1, -1, dtype=np.float64)
    peso_total = float(pesos.sum())

    conteos = np.zeros(max_numero, dtype=np.float64)
    for col_idx in range(arr.shape[1]):
        vals = arr[:, col_idx]
        mask = (vals >= 1) & (vals <= max_numero)
        np.add.at(conteos, vals[mask] - 1, pesos[mask])

    alpha_prior = prior_strength * p0
    probs = (alpha_prior + conteos) / (prior_strength + peso_total)
    return {i + 1: float(probs[i]) for i in range(max_numero)}


def calcular_score_coocurrencia_markov(
    df: pd.DataFrame,
    columnas: list[str],
    max_numero: int,
    cant_bolas: int,
    shrinkage: float = 30.0,
) -> tuple[dict[int, float], np.ndarray]:
    """
    Construye dos estructuras de afinidad entre bolas individuales:
    1. Matriz de transición de Markov de 1er orden bola-a-bola P(j en t+1 | i en t)
       con contracción bayesiana (shrinkage) hacia la probabilidad uniforme k/N.
    2. Matriz simétrica de Información Mutua Puntual (PMI) de coocurrencia en un mismo sorteo.

    Args:
        df (pd.DataFrame): Historial ordenado cronológicamente.
        columnas (list[str]): Columnas de bolas principales.
        max_numero (int): Número máximo del bombo.
        cant_bolas (int): Cantidad de bolas extraídas por sorteo.
        shrinkage (float): Pseudoconteos de regularización hacia el prior uniforme.

    Returns:
        tuple[dict[int, float], np.ndarray]:
            - Probabilidad condicional de cada bola dado el último sorteo registrado.
            - Matriz PMI (max_numero x max_numero) de afinidad intra-sorteo.
    """
    p0 = cant_bolas / float(max_numero)
    pmi_zero = np.zeros((max_numero, max_numero), dtype=np.float32)
    if df.empty or len(df) < 5:
        return {i: p0 for i in range(1, max_numero + 1)}, pmi_zero

    arr = df[columnas].fillna(0).values.astype(int)
    n_rows = len(arr)
    multihot = np.zeros((n_rows, max_numero), dtype=np.float32)
    for col_idx in range(arr.shape[1]):
        vals = arr[:, col_idx]
        mask = (vals >= 1) & (vals <= max_numero)
        multihot[np.nonzero(mask)[0], vals[mask] - 1] = 1.0

    # 1. Transición bola-a-bola: T[i, j] = veces que j sale en t+1 tras salir i en t
    trans_counts = multihot[:-1].T @ multihot[1:]  # (N, N)
    row_counts = multihot[:-1].sum(axis=0, keepdims=True).T  # (N, 1)
    trans_probs = (trans_counts + shrinkage * p0) / (row_counts + shrinkage)

    # Condicionar sobre las bolas del último sorteo real
    ult_vec = multihot[-1]
    n_ult = float(ult_vec.sum())
    if n_ult > 0:
        cond_probs = (ult_vec @ trans_probs) / n_ult
    else:
        cond_probs = np.full(max_numero, p0, dtype=np.float64)

    # 2. Matriz PMI intra-sorteo con suavizado
    cooc = multihot.T @ multihot  # (N, N)
    np.fill_diagonal(cooc, 0.0)
    marg = multihot.sum(axis=0)  # (N,)
    p_marg = (marg + 1.0) / (n_rows + 2.0)
    p_pair = (cooc + 0.5) / (n_rows + 1.0)
    expected = np.outer(p_marg, p_marg)
    pmi = np.log(np.clip(p_pair / np.clip(expected, 1e-9, None), 1e-6, None)).astype(np.float32)
    np.fill_diagonal(pmi, 0.0)

    scores = {i + 1: float(cond_probs[i]) for i in range(max_numero)}
    return scores, pmi


# ---------------------------------------------------------------------------
# DEEP LEARNING: ARQUITECTURA TEMPORAL HÍBRIDA (TCN + BiGRU + ATENCIÓN)
# ---------------------------------------------------------------------------

VENTANA_TEMPORAL_DEFAULT = 15
NUM_CANALES_BOLA = 4  # multihot, recencia log-gap, EMA corta, EMA larga
NUM_FEATURES_CALENDARIO = 4  # sin/cos día semana, sin/cos mes


class HiperparametrosLSTM:
    """
    Clase contenedora de los hiperparámetros de entrenamiento del modelo neuronal temporal.
    """

    def __init__(
        self,
        epochs: int = 45,
        batch_size: int = 32,
        lr: float = 0.001,
        patience: int = 9,
        weight_decay: float = 0.02,
        label_smoothing: float = 0.005,
        ventana: int = VENTANA_TEMPORAL_DEFAULT,
    ) -> None:
        """
        Inicializa los hiperparámetros del optimizador y del ciclo de entrenamiento.

        Args:
            epochs (int, opcional): Número de épocas máximas.
            batch_size (int, opcional): Tamaño de lote.
            lr (float, opcional): Tasa de aprendizaje inicial.
            patience (int, opcional): Épocas de espera para parada temprana (early stopping).
            weight_decay (float, opcional): Regularización L2 desacoplada para AdamW.
            label_smoothing (float, opcional): Suavizado de etiquetas centrado en el prior k/N.
            ventana (int, opcional): Longitud de la ventana temporal de entrada.
        """
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.patience = patience
        self.weight_decay = weight_decay
        self.label_smoothing = label_smoothing
        self.ventana = ventana


class LSTMLoteria(nn.Module):
    """
    Red Neuronal Temporal Híbrida que combina:
    - Proyección de características multi-canal con normalización y dropout.
    - Bloque Convolucional Temporal Multi-Escala (TCN kernels 3 y 5) con conexión residual.
    - GRU Bidireccional compacta (menor sobreajuste que LSTM pesada en series cortas).
    - Atención temporal escalada + fusión residual del último paso temporal.
    - Inicialización de sesgo en log-odds del prior (k/N) y temperatura calibrable.
    """

    def __init__(
        self,
        input_size: int,
        hidden_size: int = 64,
        num_capas: int = 2,
        dropout: float = 0.3,
        in_features: Optional[int] = None,
        cant_bolas: int = 6,
    ) -> None:
        """
        Inicializa las capas de la red temporal híbrida.

        Args:
            input_size (int): Rango máximo de números posibles en el sorteo (dimensión de salida).
            hidden_size (int, opcional): Neuronas en las capas ocultas recurrentes.
            num_capas (int, opcional): Capas GRU apiladas.
            dropout (float, opcional): Coeficiente de regularización dropout.
            in_features (int, opcional): Dimensión de entrada por paso temporal (por defecto input_size).
            cant_bolas (int, opcional): Bolas por sorteo para inicializar el sesgo en el prior exacto.
        """
        super().__init__()
        self.input_size = input_size
        self.in_features = in_features if in_features is not None else input_size
        self.hidden_size = hidden_size
        self.num_capas = num_capas
        self.dropout_rate = dropout
        self.cant_bolas = cant_bolas

        d_model = max(32, hidden_size)
        half_d = d_model // 2
        other_d = d_model - half_d

        # Proyección de entrada
        self.input_proj = nn.Linear(self.in_features, d_model)
        self.input_ln = nn.LayerNorm(d_model)
        self.input_drop = nn.Dropout(dropout * 0.5)

        # Bloque convolucional temporal multi-escala (TCN ligero)
        self.conv3 = nn.Conv1d(d_model, half_d, kernel_size=3, padding=1)
        self.conv5 = nn.Conv1d(d_model, other_d, kernel_size=5, padding=2)
        self.conv_ln = nn.LayerNorm(d_model)

        # Bloque recurrente bidireccional (BiGRU)
        self.gru = nn.GRU(
            input_size=d_model,
            hidden_size=hidden_size,
            num_layers=num_capas,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_capas > 1 else 0.0,
        )

        # Atención temporal escalada
        self.attn_proj = nn.Sequential(
            nn.Linear(hidden_size * 2, hidden_size),
            nn.Tanh(),
            nn.Linear(hidden_size, 1),
        )

        # Cabeza clasificadora con LayerNorm y GELU
        self.fc_hidden = nn.Linear(hidden_size * 2, hidden_size)
        self.ln = nn.LayerNorm(hidden_size)
        self.act = nn.GELU()
        self.dropout = nn.Dropout(dropout)
        self.fc_output = nn.Linear(hidden_size, input_size)

        # Buffer de temperatura para calibración post-hoc en validación
        self.register_buffer("temperature", torch.tensor(1.0, dtype=torch.float32))

        # Inicializar sesgo de salida con los log-odds del prior teórico k/N
        p0 = min(max(cant_bolas / float(max(input_size, 2)), 1e-4), 1.0 - 1e-4)
        prior_logit = math.log(p0 / (1.0 - p0))
        nn.init.constant_(self.fc_output.bias, prior_logit)

    def forward(self, x_input: torch.Tensor) -> torch.Tensor:
        """
        Ejecuta la propagación hacia adelante retornando logits no acotados.

        Args:
            x_input (torch.Tensor): Tensores de entrada (Lote, Ventana, in_features).

        Returns:
            torch.Tensor: Logits de salida para cada número (Lote, input_size).
        """
        h = self.act(self.input_ln(self.input_proj(x_input)))
        h = self.input_drop(h)

        # Rama convolucional multi-escala con conexión residual
        h_t = h.transpose(1, 2)  # (B, d_model, T)
        c3 = self.conv3(h_t)
        c5 = self.conv5(h_t)
        conv_out = torch.cat([c3, c5], dim=1).transpose(1, 2)  # (B, T, d_model)
        h = self.act(self.conv_ln(h + conv_out))

        # Rama recurrente BiGRU
        rnn_out, _ = self.gru(h)  # (B, T, hidden*2)

        # Atención temporal + residuo del último paso
        attn_weights = torch.softmax(self.attn_proj(rnn_out), dim=1)
        context = torch.sum(attn_weights * rnn_out, dim=1)
        fused = 0.7 * context + 0.3 * rnn_out[:, -1, :]

        hidden = self.act(self.ln(self.fc_hidden(fused)))
        hidden = self.dropout(hidden)
        return self.fc_output(hidden)

    def predecir_probabilidades(self, x_input: torch.Tensor) -> torch.Tensor:
        """
        Calcula probabilidades calibradas en [0, 1] aplicando temperature scaling + sigmoid.

        Args:
            x_input (torch.Tensor): Tensores de entrada.

        Returns:
            torch.Tensor: Probabilidades calibradas para cada número en [0, 1].
        """
        logits = self.forward(x_input)
        temp = torch.clamp(self.temperature, min=0.25, max=10.0)
        return torch.sigmoid(logits / temp)


def construir_features_temporales(
    df: pd.DataFrame,
    columnas: list[str],
    max_numero: int,
    cant_bolas: Optional[int] = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Construye de forma estrictamente causal (sin fuga de datos futuros) una representación
    enriquecida multi-canal para cada sorteo t:
    1. Multi-hot del sorteo t (N canales)
    2. Recencia normalizada log(1 + sorteos_sin_salir) (N canales)
    3. EMA de corto plazo estandarizada (alpha=0.15, N canales)
    4. EMA de medio plazo estandarizada (alpha=0.03, N canales)
    5. Características cíclicas de calendario: sin/cos día de semana y mes (4 canales)

    Args:
        df (pd.DataFrame): Historial ordenado cronológicamente.
        columnas (list[str]): Columnas de bolas principales.
        max_numero (int): Número máximo en el bombo.
        cant_bolas (int, opcional): Número de bolas por sorteo.

    Returns:
        tuple[np.ndarray, np.ndarray]:
            - features: array float32 de forma (n_rows, 4 * max_numero + 4)
            - multihot: array float32 de forma (n_rows, max_numero)
    """
    n_rows = len(df)
    if n_rows == 0:
        return (
            np.zeros((0, NUM_CANALES_BOLA * max_numero + NUM_FEATURES_CALENDARIO), dtype=np.float32),
            np.zeros((0, max_numero), dtype=np.float32),
        )

    arr = df[columnas].fillna(0).values.astype(int)
    k = cant_bolas if cant_bolas is not None else len(columnas)
    p0 = min(max(k / float(max(max_numero, 2)), 1e-4), 1.0 - 1e-4)
    std_p0 = math.sqrt(p0 * (1.0 - p0))

    multihot = np.zeros((n_rows, max_numero), dtype=np.float32)
    for col_idx in range(arr.shape[1]):
        vals = arr[:, col_idx]
        mask = (vals >= 1) & (vals <= max_numero)
        multihot[np.nonzero(mask)[0], vals[mask] - 1] = 1.0

    # Canales causales acumulados paso a paso
    recency = np.zeros((n_rows, max_numero), dtype=np.float32)
    ema_short = np.zeros((n_rows, max_numero), dtype=np.float32)
    ema_long = np.zeros((n_rows, max_numero), dtype=np.float32)

    gap = np.full(max_numero, float(max_numero) / max(k, 1), dtype=np.float32)
    s_ema = np.full(max_numero, p0, dtype=np.float32)
    l_ema = np.full(max_numero, p0, dtype=np.float32)
    log_scale = math.log1p(2.0 * max_numero)
    alpha_s = 0.15
    alpha_l = 0.03

    for t in range(n_rows):
        row = multihot[t]
        gap = np.where(row > 0.5, 0.0, gap + 1.0)
        s_ema = (1.0 - alpha_s) * s_ema + alpha_s * row
        l_ema = (1.0 - alpha_l) * l_ema + alpha_l * row

        recency[t] = np.log1p(gap) / log_scale
        ema_short[t] = np.clip((s_ema - p0) / std_p0, -3.0, 3.0)
        ema_long[t] = np.clip((l_ema - p0) / std_p0, -3.0, 3.0)

    # Características cíclicas de calendario
    cal = np.zeros((n_rows, NUM_FEATURES_CALENDARIO), dtype=np.float32)
    if "Fecha" in df.columns:
        fechas = pd.to_datetime(df["Fecha"], errors="coerce")
        dow = fechas.dt.dayofweek.fillna(0).to_numpy(dtype=np.float32)
        mes = (fechas.dt.month.fillna(1).to_numpy(dtype=np.float32) - 1.0)
        cal[:, 0] = np.sin(2.0 * np.pi * dow / 7.0)
        cal[:, 1] = np.cos(2.0 * np.pi * dow / 7.0)
        cal[:, 2] = np.sin(2.0 * np.pi * mes / 12.0)
        cal[:, 3] = np.cos(2.0 * np.pi * mes / 12.0)

    features = np.concatenate([multihot, recency, ema_short, ema_long, cal], axis=1)
    return features.astype(np.float32), multihot


def preparar_secuencias_lstm(
    df: pd.DataFrame,
    columnas: list[str],
    max_numero: int,
    ventana: int = VENTANA_TEMPORAL_DEFAULT,
    enriquecido: bool = True,
    cant_bolas: Optional[int] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Transforma la serie temporal de sorteos en un conjunto supervisado de tensores de PyTorch.
    Cuando `enriquecido=True`, utiliza características temporales multi-canal causales.

    Args:
        df (pd.DataFrame): Historial del sorteo.
        columnas (list[str]): Nombres de las columnas con las bolas principales.
        max_numero (int): Número máximo en el bombo de sorteos.
        ventana (int, opcional): Longitud de la ventana temporal de entrada.
        enriquecido (bool, opcional): Si True, usa features multi-canal; si False, solo multi-hot.
        cant_bolas (int, opcional): Bolas por sorteo.

    Returns:
        tuple[torch.Tensor, torch.Tensor]: Tupla de tensores (Entradas, Salidas objetivo).
    """
    feat_dim = (
        NUM_CANALES_BOLA * max_numero + NUM_FEATURES_CALENDARIO
        if enriquecido
        else max_numero
    )
    if df.empty or len(df) <= ventana:
        return (
            torch.empty(0, ventana, feat_dim, dtype=torch.float32),
            torch.empty(0, max_numero, dtype=torch.float32),
        )

    features, multihot = construir_features_temporales(
        df, columnas, max_numero, cant_bolas=cant_bolas
    )
    sec_base = features if enriquecido else multihot
    n_rows = len(sec_base)

    # Ventanas deslizantes vectorizadas (sin bucles pesados en Python)
    x_arr = np.lib.stride_tricks.sliding_window_view(sec_base[:-1], ventana, axis=0)
    # sliding_window_view coloca la dimensión de ventana al final: (N_seq, F, ventana) -> transponer
    x_arr = np.ascontiguousarray(np.swapaxes(x_arr, 1, 2))
    y_arr = np.ascontiguousarray(multihot[ventana:n_rows])

    return (
        torch.from_numpy(x_arr).to(dtype=torch.float32),
        torch.from_numpy(y_arr).to(dtype=torch.float32),
    )


def preparar_ultima_secuencia_lstm(
    df: pd.DataFrame,
    columnas: list[str],
    max_numero: int,
    ventana: int = VENTANA_TEMPORAL_DEFAULT,
    enriquecido: bool = True,
    cant_bolas: Optional[int] = None,
) -> Optional[torch.Tensor]:
    """
    Construye el tensor de entrada para predecir el PRÓXIMO sorteo futuro utilizando
    estrictamente los últimos `ventana` sorteos registrados (incluyendo el más reciente).

    Args:
        df (pd.DataFrame): Historial ordenado cronológicamente.
        columnas (list[str]): Columnas de bolas principales.
        max_numero (int): Número máximo del bombo.
        ventana (int, opcional): Longitud de la ventana temporal.
        enriquecido (bool, opcional): Si True, usa features multi-canal.
        cant_bolas (int, opcional): Bolas por sorteo.

    Returns:
        Optional[torch.Tensor]: Tensor de forma (1, ventana, feat_dim) o None si faltan datos.
    """
    if df.empty or len(df) < ventana:
        return None
    features, multihot = construir_features_temporales(
        df, columnas, max_numero, cant_bolas=cant_bolas
    )
    sec_base = features if enriquecido else multihot
    ultima = np.ascontiguousarray(sec_base[-ventana:])
    return torch.from_numpy(ultima).unsqueeze(0).to(dtype=torch.float32)


def evaluar_modelo_probabilistico(
    probs: np.ndarray,
    y_true: np.ndarray,
    cant_bolas: int,
) -> dict[str, float]:
    """
    Evalúa la calidad probabilística y predictiva de un modelo frente a la línea base
    uniforme aleatoria teórica: Log-Loss (BCE), Brier Score, Error de Calibración (ECE),
    aciertos medios en Top-k y Recall@15.

    Args:
        probs (np.ndarray): Probabilidades predichas (M, N).
        y_true (np.ndarray): Etiquetas multi-hot reales (M, N).
        cant_bolas (int): Número de bolas por sorteo (k).

    Returns:
        dict[str, float]: Diccionario con métricas del modelo y sus referencias aleatorias.
    """
    if len(probs) == 0:
        return {}

    n_balls = probs.shape[1]
    p_base = cant_bolas / float(n_balls)
    eps = 1e-7
    p_clip = np.clip(probs, eps, 1.0 - eps)

    bce = float(-np.mean(y_true * np.log(p_clip) + (1.0 - y_true) * np.log(1.0 - p_clip)))
    bce_base = float(-(p_base * np.log(p_base) + (1.0 - p_base) * np.log(1.0 - p_base)))

    brier = float(np.mean((probs - y_true) ** 2))
    brier_base = float(p_base * (1.0 - p_base))

    # Expected Calibration Error (ECE) en 10 bins
    p_flat = probs.ravel()
    y_flat = y_true.ravel()
    bins = np.linspace(0.0, 1.0, 11)
    ece = 0.0
    total = float(len(p_flat))
    for b_idx in range(10):
        low, high = bins[b_idx], bins[b_idx + 1]
        mask = (p_flat >= low) & (p_flat < high if b_idx < 9 else p_flat <= high)
        count = int(mask.sum())
        if count > 0:
            ece += (count / total) * abs(float(p_flat[mask].mean()) - float(y_flat[mask].mean()))

    # Aciertos medios en Top-k y Top-15
    topk_idx = np.argsort(-probs, axis=1)[:, :cant_bolas]
    hits_k = float(np.mean(np.take_along_axis(y_true, topk_idx, axis=1).sum(axis=1)))
    rand_hits_k = float((cant_bolas * cant_bolas) / float(n_balls))

    k15 = min(15, n_balls)
    top15_idx = np.argsort(-probs, axis=1)[:, :k15]
    hits_15 = float(np.mean(np.take_along_axis(y_true, top15_idx, axis=1).sum(axis=1)))
    rand_hits_15 = float((k15 * cant_bolas) / float(n_balls))

    return {
        "val_bce": round(bce, 5),
        "baseline_bce": round(bce_base, 5),
        "val_brier": round(brier, 5),
        "baseline_brier": round(brier_base, 5),
        "val_ece": round(float(ece), 5),
        "mean_prob": round(float(probs.mean()), 5),
        "true_prob": round(p_base, 5),
        "hit_at_k": round(hits_k, 4),
        "rand_hit_at_k": round(rand_hits_k, 4),
        "hit_at_15": round(hits_15, 4),
        "rand_hit_at_15": round(rand_hits_15, 4),
    }


def _calibrar_temperatura(
    modelo: LSTMLoteria,
    x_val: torch.Tensor,
    y_val: torch.Tensor,
    device: torch.device,
) -> float:
    """
    Ajusta el parámetro escalar de temperatura sobre el conjunto de validación
    para minimizar la pérdida BCE exacta y garantizar probabilidades calibradas.
    """
    modelo.eval()
    with torch.no_grad():
        logits = modelo(x_val.to(device))
        targets = y_val.to(device)
        criterion = nn.BCEWithLogitsLoss()

        # Búsqueda en rejilla fina (más robusta y rápida que LBFGS en 1D)
        best_t = 1.0
        best_loss = float(criterion(logits, targets).item())
        for t_cand in np.concatenate([np.linspace(0.5, 2.0, 31), np.linspace(2.2, 5.0, 15)]):
            loss_val = float(criterion(logits / float(t_cand), targets).item())
            if loss_val < best_loss:
                best_loss = loss_val
                best_t = float(t_cand)

    modelo.temperature.fill_(best_t)
    return best_t


def entrenar_lstm(
    modelo: LSTMLoteria,
    x_tensor: torch.Tensor,
    y_tensor: torch.Tensor,
    hp: Optional[HiperparametrosLSTM] = None,
    verbose: bool = False,
    val_split: float = 0.15,
) -> dict[str, float]:
    """
    Entrena los pesos del modelo neuronal temporal utilizando pérdida BCE calibrada
    (con suavizado de etiquetas centrado en el prior k/N, eliminando el sesgo de pos_weight),
    optimizador AdamW, CosineAnnealingLR con calentamiento, corte de gradientes,
    parada temprana (early stopping) y calibración post-hoc de temperatura.

    Args:
        modelo (LSTMLoteria): Modelo a entrenar.
        x_tensor (torch.Tensor): Tensores de entrada (N_seq, Ventana, in_features).
        y_tensor (torch.Tensor): Tensores de salida objetivo (N_seq, input_size).
        hp (HiperparametrosLSTM, opcional): Hiperparámetros de entrenamiento.
        verbose (bool, opcional): Activa el reporte de pérdida y métricas en consola.
        val_split (float, opcional): Proporción final reservada cronológicamente para validación.

    Returns:
        dict[str, float]: Métricas de evaluación y calibración sobre validación.
    """
    if hp is None:
        hp = HiperparametrosLSTM()

    torch.manual_seed(42)
    np.random.seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)

    n_samples = len(x_tensor)
    if n_samples < 20:
        return {}

    device = _seleccionar_dispositivo()
    modelo.to(device)

    n_val = max(1, int(n_samples * val_split))
    n_train = n_samples - n_val

    # División estrictamente cronológica (sin fuga temporal)
    x_train, y_train = x_tensor[:n_train], y_tensor[:n_train]
    x_val, y_val = x_tensor[n_train:], y_tensor[n_train:]

    train_ds = TensorDataset(x_train, y_train)
    val_ds = TensorDataset(x_val, y_val)
    train_loader = DataLoader(train_ds, batch_size=hp.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=hp.batch_size, shuffle=False)

    cant_bolas = max(1, int(round(y_tensor.sum(dim=1).mean().item())))
    p0 = cant_bolas / float(max(modelo.input_size, 1))
    eps = hp.label_smoothing

    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(
        modelo.parameters(), lr=hp.lr, weight_decay=hp.weight_decay
    )
    warmup_epochs = min(3, max(1, hp.epochs // 10))

    def _lr_lambda(ep: int) -> float:
        if ep < warmup_epochs:
            return float(ep + 1) / float(warmup_epochs)
        progress = (ep - warmup_epochs) / float(max(1, hp.epochs - warmup_epochs))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)

    best_val_loss = float("inf")
    best_weights = None
    patience_counter = 0
    epochs_run = 0

    for epoch in range(1, hp.epochs + 1):
        epochs_run = epoch
        modelo.train()
        total_train_loss = 0.0
        for batch_x, batch_y in train_loader:
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)
            # Label smoothing centrado en el prior teórico p0 (preserva calibración marginal)
            if eps > 0.0:
                batch_y_smooth = batch_y * (1.0 - eps) + p0 * eps
            else:
                batch_y_smooth = batch_y

            optimizer.zero_grad(set_to_none=True)
            logits = modelo(batch_x)
            loss = criterion(logits, batch_y_smooth)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(modelo.parameters(), max_norm=1.0)
            optimizer.step()
            total_train_loss += loss.item()

        scheduler.step()
        avg_train = total_train_loss / len(train_loader)

        # Validación sin smoothing (BCE real)
        modelo.eval()
        total_val_loss = 0.0
        with torch.no_grad():
            for vx, vy in val_loader:
                vx = vx.to(device)
                vy = vy.to(device)
                v_logits = modelo(vx)
                v_loss = criterion(v_logits, vy)
                total_val_loss += v_loss.item()

        avg_val = total_val_loss / len(val_loader)

        if avg_val < best_val_loss - 1e-6:
            best_val_loss = avg_val
            best_weights = {k: v.detach().cpu().clone() for k, v in modelo.state_dict().items()}
            patience_counter = 0
        else:
            patience_counter += 1

        if verbose and (epoch % 5 == 0 or epoch == 1 or epoch == hp.epochs):
            print(
                f"  Época {epoch:2d}/{hp.epochs} | Train BCE: {avg_train:.4f} | Val BCE: {avg_val:.4f} (mejor: {best_val_loss:.4f})"
            )

        if patience_counter >= hp.patience:
            if verbose:
                print(f"  Parada temprana (Early stopping) activada en época {epoch}.")
            break

    if best_weights is not None:
        modelo.load_state_dict(best_weights)

    # Calibración post-hoc de temperatura en validación
    best_temp = _calibrar_temperatura(modelo, x_val, y_val, device)

    # Evaluación final de métricas en validación
    modelo.eval()
    with torch.no_grad():
        val_probs = modelo.predecir_probabilidades(x_val.to(device)).cpu().numpy()

    metricas = evaluar_modelo_probabilistico(val_probs, y_val.numpy(), cant_bolas)
    metricas["temperature"] = round(best_temp, 4)
    metricas["epochs_run"] = float(epochs_run)

    # Devolver el modelo a CPU para inferencia ligera y persistencia agnóstica de dispositivo
    modelo.to("cpu")
    modelo.eval()

    if verbose and metricas:
        print(
            f"  Validación ({device.type.upper()}): BCE={metricas['val_bce']:.4f} "
            f"(base={metricas['baseline_bce']:.4f}) | Brier={metricas['val_brier']:.4f} "
            f"(base={metricas['baseline_brier']:.4f}) | ECE={metricas['val_ece']:.4f} | "
            f"T={best_temp:.2f} | Hit@k={metricas['hit_at_k']:.3f} (rand={metricas['rand_hit_at_k']:.3f})"
        )

    return metricas


def predecir_distribucion_completa_lstm(
    modelo: LSTMLoteria,
    ultima_secuencia: torch.Tensor,
) -> dict[int, float]:
    """
    Genera el mapa completo de probabilidades estimadas para todos los números posibles.

    Args:
        modelo (LSTMLoteria): Modelo de predicción entrenado.
        ultima_secuencia (torch.Tensor): Última secuencia observada (1, Ventana, in_features).

    Returns:
        dict[int, float]: Diccionario con mapeo de cada número a su probabilidad calibrada.
    """
    modelo.eval()
    with torch.no_grad():
        if hasattr(modelo, "predecir_probabilidades"):
            probs = modelo.predecir_probabilidades(ultima_secuencia).squeeze(0).cpu().numpy()
        else:
            out = modelo(ultima_secuencia).squeeze(0)
            probs = (torch.sigmoid(out) if out.max() > 1.0 or out.min() < 0.0 else out).cpu().numpy()
    return {i + 1: float(probs[i]) for i in range(modelo.input_size)}


def predecir_tendencias_lstm(
    modelo: LSTMLoteria,
    ultima_secuencia: torch.Tensor,
    top_k: int = 15,
) -> list[tuple[int, float]]:
    """
    Genera predicciones ordenadas de probabilidad de aparición para los top_k números.

    Args:
        modelo (LSTMLoteria): Modelo de predicción entrenado.
        ultima_secuencia (torch.Tensor): Última secuencia observada (1, Ventana, in_features).
        top_k (int, opcional): Número de predicciones principales a retornar.

    Returns:
        list[tuple[int, float]]: Pares (Número, Probabilidad estimada).
    """
    dist = predecir_distribucion_completa_lstm(modelo, ultima_secuencia)
    resultados = sorted(dist.items(), key=lambda par: par[1], reverse=True)
    return resultados[:top_k]


# ---------------------------------------------------------------------------
# PERSISTENCIA DEL MODELO
# ---------------------------------------------------------------------------


def ruta_modelo_guardado(tipo_sorteo: str) -> Path:
    """
    Devuelve la ruta absoluta del archivo de pesos guardados (.pt) del modelo temporal.

    Args:
        tipo_sorteo (str): Tipo del sorteo.

    Returns:
        Path: Ruta de persistencia.
    """
    return RUTA_MODELOS / f"lstm_{tipo_sorteo}.pt"


def ruta_meta_modelo(tipo_sorteo: str) -> Path:
    """Devuelve la ruta del archivo JSON de metadatos y métricas del modelo."""
    return RUTA_MODELOS / f"lstm_{tipo_sorteo}_meta.json"


def modelo_existe(tipo_sorteo: str) -> bool:
    """
    Verifica si existe el archivo de pesos guardado en disco para un sorteo.

    Args:
        tipo_sorteo (str): Tipo del sorteo.

    Returns:
        bool: True si el archivo existe, False de lo contrario.
    """
    return ruta_modelo_guardado(tipo_sorteo).exists()


def guardar_modelo(
    modelo: LSTMLoteria,
    tipo_sorteo: str,
    metricas: Optional[dict[str, Any]] = None,
    ventana: int = VENTANA_TEMPORAL_DEFAULT,
) -> None:
    """
    Guarda el diccionario de estados del modelo en disco de manera atómica
    usando un archivo temporal único (seguro frente a hilos concurrentes)
    y persiste los metadatos de arquitectura y métricas de validación en JSON.

    Args:
        modelo (LSTMLoteria): Modelo entrenado a guardar.
        tipo_sorteo (str): Nombre identificativo del sorteo.
        metricas (dict, opcional): Métricas de validación del entrenamiento.
        ventana (int, opcional): Ventana temporal usada durante el entrenamiento.
    """
    ruta = ruta_modelo_guardado(tipo_sorteo)
    RUTA_MODELOS.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(dir=RUTA_MODELOS, suffix=".tmp")
    os.close(fd)
    temp_ruta = Path(temp_name)
    try:
        state_cpu = {k: v.detach().cpu() for k, v in modelo.state_dict().items()}
        torch.save(state_cpu, temp_ruta)
        temp_ruta.replace(ruta)
    except Exception:
        if temp_ruta.exists():
            temp_ruta.unlink(missing_ok=True)
        raise

    meta = {
        "arch": "TCN_BiGRU_Attn_v2",
        "input_size": modelo.input_size,
        "in_features": getattr(modelo, "in_features", modelo.input_size),
        "hidden_size": modelo.hidden_size,
        "num_capas": getattr(modelo, "num_capas", 2),
        "dropout": getattr(modelo, "dropout_rate", 0.3),
        "cant_bolas": getattr(modelo, "cant_bolas", 6),
        "ventana": ventana,
        "temperature": float(modelo.temperature.item()) if hasattr(modelo, "temperature") else 1.0,
        "metricas": metricas or {},
        "trained_at": datetime.now().isoformat(timespec="seconds"),
    }
    meta_ruta = ruta_meta_modelo(tipo_sorteo)
    fd_m, temp_meta_name = tempfile.mkstemp(dir=RUTA_MODELOS, suffix=".meta.tmp")
    os.close(fd_m)
    temp_meta = Path(temp_meta_name)
    try:
        temp_meta.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
        temp_meta.replace(meta_ruta)
    except Exception:
        if temp_meta.exists():
            temp_meta.unlink(missing_ok=True)
        raise


def cargar_meta_modelo(tipo_sorteo: str) -> dict[str, Any]:
    """Lee de forma segura los metadatos del modelo guardado si existen."""
    meta_ruta = ruta_meta_modelo(tipo_sorteo)
    try:
        if meta_ruta.exists():
            return json.loads(meta_ruta.read_text(encoding="utf-8"))
    except Exception:
        pass
    return {}


def cargar_modelo(
    tipo_sorteo: str,
    input_size: int,
    in_features: Optional[int] = None,
) -> Optional[LSTMLoteria]:
    """
    Carga e inicializa el modelo neuronal guardado previamente en disco
    utilizando weights_only=True para prevenir riesgos de deserialización arbitraria.
    Infiere automáticamente la arquitectura exacta desde el state_dict o metadatos.

    Args:
        tipo_sorteo (str): Nombre del sorteo.
        input_size (int): Dimensión del bombo de números.
        in_features (int, opcional): Dimensión esperada de entrada por paso temporal.

    Returns:
        Optional[LSTMLoteria]: Instancia de la red entrenada lista para inferencia,
                              o None si no hay pesos guardados o falla la carga.
    """
    ruta = ruta_modelo_guardado(tipo_sorteo)
    if not ruta.exists():
        return None
    try:
        state_dict = torch.load(ruta, map_location="cpu", weights_only=True)
        if not isinstance(state_dict, dict):
            return None

        # Inferir dimensiones directamente desde los pesos guardados si es arquitectura v2
        if "input_proj.weight" in state_dict and "fc_output.weight" in state_dict:
            saved_in_features = int(state_dict["input_proj.weight"].shape[1])
            saved_out_size = int(state_dict["fc_output.weight"].shape[0])
            saved_hidden = int(state_dict["fc_hidden.weight"].shape[0])
            if saved_out_size != input_size:
                logger.warning(
                    f"Dimensión incompatible para {tipo_sorteo}: modelo={saved_out_size}, esperado={input_size}"
                )
                return None
            if in_features is not None and saved_in_features != in_features:
                logger.warning(
                    f"Features incompatibles para {tipo_sorteo}: modelo={saved_in_features}, esperado={in_features}"
                )
                return None
            meta = cargar_meta_modelo(tipo_sorteo)
            modelo = LSTMLoteria(
                input_size=input_size,
                hidden_size=saved_hidden,
                num_capas=int(meta.get("num_capas", 2)),
                dropout=float(meta.get("dropout", 0.3)),
                in_features=saved_in_features,
                cant_bolas=int(meta.get("cant_bolas", 6)),
            )
            modelo.load_state_dict(state_dict)
            modelo.eval()
            return modelo

        # Checkpoint legado (arquitectura anterior incompatible): pedir reentrenamiento
        logger.warning(
            f"El checkpoint guardado para {tipo_sorteo} usa una arquitectura anterior; se requiere reentrenamiento."
        )
        return None
    except Exception as e:
        logger.warning(f"No se pudieron cargar los pesos del modelo para {tipo_sorteo}: {e}")
        return None


# ---------------------------------------------------------------------------
# CACHÉ DE ANÁLISIS
# ---------------------------------------------------------------------------


def clave_cache_analisis(tipo_sorteo: str) -> str:
    """
    Genera la clave única de caché para los resultados del análisis de un sorteo.
    """
    return f"analisis_loteria_{tipo_sorteo}"


def invalidar_cache_sorteo(tipo_sorteo: str) -> None:
    """
    Invalida los datos cacheados de análisis y pesos adaptativos ante nuevos registros.
    """
    cache.delete(clave_cache_analisis(tipo_sorteo))
    logger.info(f"Caché invalidada para sorteo: {tipo_sorteo}")


# ---------------------------------------------------------------------------
# ORQUESTADOR POR TIPO DE SORTEO
# ---------------------------------------------------------------------------


class ResultadoAnalisis:
    """
    Clase contenedora de todas las métricas analíticas recopiladas en un análisis completo.
    """

    def __init__(self, tipo_sorteo: str) -> None:
        """
        Inicializa las variables e indicadores vacíos de resultados de análisis.

        Args:
            tipo_sorteo (str): Nombre del sorteo analizado.
        """
        self.tipo_sorteo = tipo_sorteo
        self.total_sorteos: int = 0
        self.frecuencias: pd.DataFrame = pd.DataFrame()
        self.patrones_temporales: pd.DataFrame = pd.DataFrame()
        self.indice_tendencia: pd.DataFrame = pd.DataFrame()
        self.combinaciones_pares: list = []
        self.combinaciones_trios: list = []
        self.markov: dict[str, dict] = {}
        self.lstm_top: list[tuple[int, float]] = []
        self.lstm_distribucion: dict[int, float] = {}
        self.bayesian_distribucion: dict[int, float] = {}
        self.markov_bolas_distribucion: dict[int, float] = {}
        self.pmi_matriz: Optional[np.ndarray] = None
        self.estadisticas_suma: Optional[tuple[float, float]] = None
        self.metricas_modelo: dict[str, Any] = {}
        self.frecuencias_especiales: pd.DataFrame = pd.DataFrame()
        self.especiales_resumen: dict[str, dict[int, tuple[int, pd.Timestamp]]] = {}


def ejecutar_analisis(
    tipo_sorteo: str, entrenar: bool = False
) -> ResultadoAnalisis:
    """
    Función orquestadora que ejecuta los análisis descriptivos de frecuencias, combinaciones,
    cadenas de Markov, modelos estadísticos (Bayesiano + Markov/PMI por bola) y la red neuronal
    temporal híbrida sobre el tipo de sorteo seleccionado.
    Utiliza una capa de caché en memoria de Django para respuestas instantáneas (<10ms).

    Args:
        tipo_sorteo (str): Nombre del sorteo (p. ej. 'primitiva', 'gordo').
        entrenar (bool, opcional): Permite forzar el reentrenamiento de la red neuronal (False por defecto).

    Returns:
        ResultadoAnalisis: Estructura con todos los datos e indicadores estadísticos y de ML.
    """
    clave = clave_cache_analisis(tipo_sorteo)
    if not entrenar:
        cached: Optional[ResultadoAnalisis] = cache.get(clave)
        if cached is not None:
            return cached

    cfg = config_por_tipo(tipo_sorteo)
    df = df_desde_orm(tipo_sorteo)
    resultado = ResultadoAnalisis(tipo_sorteo)
    if df.empty:
        return resultado

    resultado.total_sorteos = len(df)
    cols = cfg["numeros"]
    cols_esp = cfg["numeros_especiales"]
    limites = LIMITES_SORTEO.get(tipo_sorteo)
    max_num = (
        int(limites["max_num"])
        if limites
        else int(pd.concat([df[c] for c in cols]).dropna().max())
    )
    cant_bolas = int(limites["cant_bolas"]) if limites else len(cols)

    resultado.frecuencias = analizar_frecuencia_numeros(df, cols)
    resultado.patrones_temporales = analizar_diferencia_fechas(df, cols)
    resultado.combinaciones_pares = analizar_combinaciones(df, cols, 2)
    resultado.combinaciones_trios = analizar_combinaciones(df, cols, 3)

    if not resultado.frecuencias.empty and not resultado.patrones_temporales.empty:
        prox = _proxima_fecha(tipo_sorteo)
        resultado.indice_tendencia = calcular_indice_tendencia(
            resultado.frecuencias, resultado.patrones_temporales, prox
        )

    # Estadísticas históricas de la suma para coherencia combinatoria
    sumas_validas = df[cols].dropna(how="any").sum(axis=1).to_numpy(dtype=np.float64)
    if len(sumas_validas) >= 2:
        std_s = float(np.std(sumas_validas))
        resultado.estadisticas_suma = (float(np.mean(sumas_validas)), std_s if std_s > 1e-6 else 1.0)

    # Modelos estadísticos complementarios (Bayesiano + Markov/PMI bola-a-bola)
    resultado.bayesian_distribucion = calcular_probabilidades_bayesianas(
        df, cols, max_num, cant_bolas
    )
    resultado.markov_bolas_distribucion, resultado.pmi_matriz = calcular_score_coocurrencia_markov(
        df, cols, max_num, cant_bolas
    )

    for tipo in MarkovLoteria.TIPOS_ESTADO:
        markov = MarkovLoteria(tipo_estado=tipo)
        markov.construir_matriz_transicion(df, cols)
        bolas_ult = df[cols].dropna().iloc[-1].astype(int).tolist()
        estado_actual = markov.definir_estado(bolas_ult)
        dist = markov.probabilidad_siguiente_estado(estado_actual)
        resultado.markov[tipo] = {
            "matriz": markov.matriz_transicion,
            "estado_actual": estado_actual,
            "distribucion": dist,
        }

    ventana = VENTANA_TEMPORAL_DEFAULT
    in_features = NUM_CANALES_BOLA * max_num + NUM_FEATURES_CALENDARIO
    x_tensor, y_tensor = preparar_secuencias_lstm(
        df, cols, max_num, ventana=ventana, enriquecido=True, cant_bolas=cant_bolas
    )

    if x_tensor.shape[0] >= 20:
        if not entrenar:
            modelo = cargar_modelo(tipo_sorteo, max_num, in_features=in_features)
            if modelo is not None:
                meta = cargar_meta_modelo(tipo_sorteo)
                resultado.metricas_modelo = meta.get("metricas", {})
        else:
            hp = HiperparametrosLSTM(ventana=ventana)
            modelo = LSTMLoteria(
                input_size=max_num,
                hidden_size=64,
                num_capas=2,
                dropout=0.3,
                in_features=in_features,
                cant_bolas=cant_bolas,
            )
            metricas = entrenar_lstm(modelo, x_tensor, y_tensor, hp=hp, verbose=True)
            guardar_modelo(modelo, tipo_sorteo, metricas=metricas, ventana=ventana)
            resultado.metricas_modelo = metricas

        if modelo is not None:
            # CORRECCIÓN CRÍTICA: predecir el PRÓXIMO sorteo usando los últimos `ventana` sorteos
            # (incluyendo el más reciente), en lugar de x_tensor[-1] que predecía el último ya ocurrido.
            ultima_seq = preparar_ultima_secuencia_lstm(
                df, cols, max_num, ventana=ventana, enriquecido=True, cant_bolas=cant_bolas
            )
            if ultima_seq is not None:
                resultado.lstm_distribucion = predecir_distribucion_completa_lstm(modelo, ultima_seq)
                resultado.lstm_top = predecir_tendencias_lstm(modelo, ultima_seq, top_k=15)

    if cols_esp:
        resultado.frecuencias_especiales = analizar_frecuencia_numeros(df, cols_esp)
        # Resumen vectorizado por columna especial (frecuencia y última aparición) sin reconsultar DB
        for col_e in cols_esp:
            if col_e in df.columns:
                sub = df[["Fecha", col_e]].dropna()
                if not sub.empty:
                    sub_int = sub[col_e].astype(int)
                    grp = sub.assign(_val=sub_int).groupby("_val")["Fecha"].agg(["count", "max"])
                    resultado.especiales_resumen[col_e] = {
                        int(num): (int(row["count"]), row["max"])
                        for num, row in grp.iterrows()
                    }

    cache.set(clave, resultado, timeout=3600)
    return resultado


def _proxima_fecha(tipo_sorteo: str) -> date:
    """
    Calcula una fecha estimada para el próximo sorteo, redondeando al próximo domingo.

    Args:
        tipo_sorteo (str): Tipo de sorteo.

    Returns:
        date: Fecha estimada.
    """
    hoy = date.today()
    dias_hasta_domingo = (6 - hoy.weekday() + 7) % 7 or 7
    return hoy + timedelta(days=dias_hasta_domingo)


# ---------------------------------------------------------------------------
# LÓGICA DE PREDICCIONES SEMANALES, ENSEMBLE Y OPTIMIZADOR COMBINATORIO
# ---------------------------------------------------------------------------

LIMITES_SORTEO = {
    "primitiva": {
        "min_num": 1,
        "max_num": 49,
        "cant_bolas": 6,
        "especiales": [
            {"nombre": "Complementario", "min": 1, "max": 49},
            {"nombre": "Reintegro", "min": 0, "max": 9}
        ]
    },
    "euromillones": {
        "min_num": 1,
        "max_num": 50,
        "cant_bolas": 5,
        "especiales": [
            {"nombre": "Estrella1", "min": 1, "max": 12},
            {"nombre": "Estrella2", "min": 1, "max": 12}
        ]
    },
    "gordo": {
        "min_num": 1,
        "max_num": 54,
        "cant_bolas": 5,
        "especiales": [
            {"nombre": "Clave", "min": 0, "max": 9}
        ]
    }
}


def obtener_anio_semana_iso(fecha: date) -> tuple[int, int]:
    """
    Obtiene el año y el número de semana según el estándar ISO 8601.

    Args:
        fecha (date): Fecha de referencia.

    Returns:
        tuple[int, int]: Año y número de semana ISO.
    """
    iso_calendar = fecha.isocalendar()
    return iso_calendar[0], iso_calendar[1]


def obtener_pesos_adaptativos(tipo_sorteo: str) -> tuple[float, float]:
    """
    Analiza el rendimiento histórico de aciertos de las estrategias
    para calibrar los pesos de la predicción híbrida (aprendizaje adaptativo).

    Args:
        tipo_sorteo (str): Tipo de sorteo.

    Returns:
        tuple[float, float]: Pesos (W_lstm, W_tendencia) auto-ajustados.
    """
    from .models import CombinacionPredicha

    combs_historicas = CombinacionPredicha.objects.filter(
        prediccion_semanal__tipo_sorteo=tipo_sorteo,
        procesado=True
    )

    aciertos_lstm = 0
    aciertos_tendencia = 0

    for c in combs_historicas:
        total_aciertos_comb = 0
        for fecha_sorteo, aciertos_info in c.aciertos_por_sorteo.items():
            total_aciertos_comb += aciertos_info.get("total_bolas", 0)

        if c.estrategia == "lstm_pura":
            aciertos_lstm += total_aciertos_comb
        elif c.estrategia == "tendencia_pura":
            aciertos_tendencia += total_aciertos_comb

    # Suavizado de Laplace para evitar división por cero o pesos sesgados inicialmente
    denominador = aciertos_lstm + aciertos_tendencia + 2.0
    w_lstm = (aciertos_lstm + 1.0) / denominador
    w_tendencia = 1.0 - w_lstm

    return w_lstm, w_tendencia


def normalizar_scores(
    scores: dict[int, float],
    rango: list[int],
) -> dict[int, float]:
    """
    Normaliza un diccionario de puntuaciones a [0, 1] combinando estandarización
    por rango percentil y z-score sigmoide. Garantiza que modelos con varianzas
    distintas (p. ej. probabilidades calibradas frente a índices heurísticos)
    contribuyan de forma equitativa en el ensemble.
    """
    if not rango:
        return {}
    vals = np.array([float(scores.get(n, 0.0)) for n in rango], dtype=np.float64)
    std = float(np.std(vals))
    if std < 1e-12:
        return {n: 0.5 for n in rango}

    # Z-score acotado por sigmoide + percentil de rango para robustez frente a outliers
    z = (vals - float(np.mean(vals))) / std
    z_sig = 1.0 / (1.0 + np.exp(-z))
    orden = np.argsort(np.argsort(vals))
    rank_norm = orden / float(max(len(rango) - 1, 1))
    combinado = 0.6 * z_sig + 0.4 * rank_norm
    return {n: float(combinado[idx]) for idx, n in enumerate(rango)}


def optimizar_combinacion(
    scores: dict[int, float],
    rango: list[int],
    cant_bolas: int,
    estadisticas_suma: Optional[tuple[float, float]] = None,
    markov_info: Optional[dict[str, dict]] = None,
    pmi_matriz: Optional[np.ndarray] = None,
    bolas_penalizadas: Optional[set[int]] = None,
    penalizacion_solape: float = 0.0,
    seed: int = 42,
    n_candidatos: int = 500,
) -> list[int]:
    """
    Optimiza la selección de una combinación de `cant_bolas` números combinando:
    1. Puntuación media del modelo (objetivo principal).
    2. Coherencia de suma histórica (distribución gaussiana + zona_suma de Markov).
    3. Coherencia de paridad esperada según cadena de Markov.
    4. Diversidad de decenas (evita concentrar todas las bolas en 1-2 decenas).
    5. Penalización por secuencias de 3+ números consecutivos.
    6. Sinergia de coocurrencia intra-sorteo (matriz PMI).
    7. Penalización suave de solapamiento (opcional) para mejorar cobertura de boleto.

    Returns:
        list[int]: Combinación óptima ordenada ascendentemente.
    """
    if len(rango) <= cant_bolas:
        return sorted(rango)

    norm_scores = normalizar_scores(scores, rango)
    score_arr = np.array([norm_scores[n] for n in rango], dtype=np.float64)
    bolas_arr = np.array(rango, dtype=int)

    # Extraer objetivos de Markov si están disponibles
    prob_impar_dom = 0.5
    prob_par_dom = 0.5
    zona_suma_pref = None
    if markov_info:
        if "paridad" in markov_info and "distribucion" in markov_info["paridad"]:
            dist_p = markov_info["paridad"]["distribucion"]
            if hasattr(dist_p, "get"):
                prob_impar_dom = float(dist_p.get("impar_dom", 0.35))
                prob_par_dom = float(dist_p.get("par_dom", 0.35))
        if "zona_suma" in markov_info and "distribucion" in markov_info["zona_suma"]:
            dist_z = markov_info["zona_suma"]["distribucion"]
            if hasattr(dist_z, "empty") and not dist_z.empty:
                zona_suma_pref = str(dist_z.index[0])

    # Estadísticas de suma (teóricas si no hay historial suficiente)
    if estadisticas_suma is not None:
        mu_s, sigma_s = estadisticas_suma
    else:
        mu_s = cant_bolas * (rango[0] + rango[-1]) / 2.0
        sigma_s = max(10.0, mu_s * 0.22)

    penalizadas = bolas_penalizadas or set()
    min_decenas = min(3, cant_bolas)

    def _evaluar(combo: list[int]) -> float:
        # 1. Puntuación del modelo
        obj = sum(norm_scores[b] for b in combo) / float(cant_bolas)

        # 2. Coherencia de suma (campana gaussiana + ligero sesgo Markov zona_suma)
        suma = float(sum(combo))
        z_s = (suma - mu_s) / max(sigma_s, 1.0)
        coherencia_suma = math.exp(-0.5 * (z_s ** 2))
        if zona_suma_pref == "bajo" and suma < mu_s:
            coherencia_suma += 0.15
        elif zona_suma_pref == "alto" and suma > mu_s:
            coherencia_suma += 0.15
        elif zona_suma_pref == "medio" and abs(z_s) <= 0.6:
            coherencia_suma += 0.15

        # 3. Coherencia de paridad
        impares = sum(1 for b in combo if b % 2 != 0)
        pares = cant_bolas - impares
        # Equilibrio natural (evitar todo pares o todo impares)
        balance_paridad = 1.0 - abs(impares - pares) / float(cant_bolas)
        if impares > pares and prob_impar_dom > prob_par_dom:
            balance_paridad += 0.15
        elif pares > impares and prob_par_dom > prob_impar_dom:
            balance_paridad += 0.15

        # 4. Dispersión por decenas
        decenas_unicas = len({b // 10 for b in combo})
        coherencia_decenas = min(1.0, decenas_unicas / float(min_decenas))

        # 5. Penalización por 3 o más números consecutivos
        consec_max = 1
        consec_actual = 1
        for idx in range(1, len(combo)):
            if combo[idx] == combo[idx - 1] + 1:
                consec_actual += 1
                if consec_actual > consec_max:
                    consec_max = consec_actual
            else:
                consec_actual = 1
        pen_consec = 0.08 * max(0, consec_max - 2)

        # 6. Sinergia PMI intra-sorteo (si existe)
        pmi_bonus = 0.0
        if pmi_matriz is not None and pmi_matriz.shape[0] >= max(combo):
            pares_pmi = [
                float(pmi_matriz[a - 1, b - 1])
                for a, b in combinations(combo, 2)
                if a >= 1 and b >= 1
            ]
            if pares_pmi:
                pmi_bonus = float(np.clip(np.mean(pares_pmi), -0.5, 0.5)) * 0.04

        # 7. Penalización suave de solapamiento con otras apuestas del boleto
        pen_solape = 0.0
        if penalizacion_solape > 0.0 and penalizadas:
            solapes = sum(1 for b in combo if b in penalizadas)
            pen_solape = penalizacion_solape * (solapes / float(cant_bolas))

        return (
            0.72 * obj
            + 0.10 * coherencia_suma
            + 0.08 * balance_paridad
            + 0.06 * coherencia_decenas
            + pmi_bonus
            - pen_consec
            - pen_solape
        )

    # Candidato base: greedy top-k
    top_greedy = sorted(sorted(rango, key=lambda n: norm_scores[n], reverse=True)[:cant_bolas])
    mejor_combo = top_greedy
    mejor_valor = _evaluar(top_greedy)

    # Muestreo ponderado determinista (softmax con varias temperaturas para explorar el entorno top)
    rng = np.random.default_rng(seed)
    n_pool = len(rango)
    for temp, count in ((0.18, n_candidatos // 2), (0.35, n_candidatos // 2)):
        logits = (score_arr - score_arr.max()) / temp
        probs = np.exp(logits)
        probs /= probs.sum()
        for _ in range(count):
            elegidas = rng.choice(bolas_arr, size=cant_bolas, replace=False, p=probs)
            combo = sorted(int(x) for x in elegidas)
            val = _evaluar(combo)
            if val > mejor_valor:
                mejor_valor = val
                mejor_combo = combo

    return mejor_combo


def _generar_especiales_sugeridos(
    tipo_sorteo: str,
    resultado: ResultadoAnalisis,
    bolas_por_apuesta: list[list[int]],
) -> list[list[int]]:
    """
    Genera los números especiales para las 3 apuestas respetando estrictamente el bombo
    [min, max] de cada posición especial definida en LIMITES_SORTEO.
    - Si todas las posiciones comparten bombo (p. ej. Estrellas 1..12 en Euromillones),
      agrupa estadísticas y selecciona valores distintos por apuesta.
    - Si cada posición tiene un bombo diferente (p. ej. Complementario 1..49 y Reintegro 0..9
      en Primitiva), calcula puntuaciones independientes en cada rango válido y evita que
      el Complementario colisione con las bolas principales de la apuesta.
    """
    limites = LIMITES_SORTEO.get(tipo_sorteo, {})
    especiales_cfg = limites.get("especiales", [])
    if not especiales_cfg:
        return [[], [], []]

    resumen = getattr(resultado, "especiales_resumen", {})
    fecha_ref = pd.to_datetime(date.today())

    def _puntuar_bombo(nombres_cols: list[str], min_v: int, max_v: int) -> list[int]:
        conteos: dict[int, int] = {v: 0 for v in range(min_v, max_v + 1)}
        ultimas: dict[int, pd.Timestamp] = {}
        for col in nombres_cols:
            for num, (cnt, ult_f) in resumen.get(col, {}).items():
                if min_v <= num <= max_v:
                    conteos[num] += cnt
                    if num not in ultimas or ult_f > ultimas[num]:
                        ultimas[num] = ult_f

        max_freq = max(conteos.values()) if conteos else 1
        max_freq = max(max_freq, 1)
        scored: list[tuple[int, float]] = []
        for num in range(min_v, max_v + 1):
            frec = conteos[num]
            ult = ultimas.get(num, fecha_ref - pd.Timedelta(days=120))
            dias_sin_salir = max(0, (fecha_ref - ult).days)
            urgencia = 1.0 - math.exp(-dias_sin_salir / 60.0)
            score = 0.55 * urgencia + 0.45 * (frec / float(max_freq))
            scored.append((num, score))

        scored.sort(key=lambda x: x[1], reverse=True)
        return [num for num, _ in scored]

    rangos_unicos = {(e["min"], e["max"]) for e in especiales_cfg}

    # Caso 1: Mismo bombo para todas las especiales (ej. Euromillones Estrellas 1..12 o Gordo Clave 0..9)
    if len(rangos_unicos) == 1:
        min_v, max_v = next(iter(rangos_unicos))
        cant_esp = len(especiales_cfg)
        cols_names = [e["nombre"] for e in especiales_cfg]
        ordenados = _puntuar_bombo(cols_names, min_v, max_v)
        especiales_sugeridos: list[list[int]] = [[], [], []]
        usados: set[int] = set()
        for i in range(3):
            seleccion: list[int] = []
            for n in ordenados:
                if n not in usados:
                    usados.add(n)
                    seleccion.append(n)
                    if len(seleccion) == cant_esp:
                        break
            if len(seleccion) < cant_esp:
                for n in ordenados:
                    if n not in seleccion:
                        seleccion.append(n)
                        if len(seleccion) == cant_esp:
                            break
            especiales_sugeridos[i] = sorted(seleccion)
        return especiales_sugeridos

    # Caso 2: Bombos distintos por posición (ej. Primitiva: Complementario 1..49, Reintegro 0..9)
    especiales_sugeridos = [[], [], []]
    for esp_info in especiales_cfg:
        col_name = esp_info["nombre"]
        min_v, max_v = int(esp_info["min"]), int(esp_info["max"])
        ordenados = _puntuar_bombo([col_name], min_v, max_v)
        usados_pos: set[int] = set()
        es_complementario = col_name.lower() == "complementario"
        for i in range(3):
            bolas_bet = set(bolas_por_apuesta[i]) if i < len(bolas_por_apuesta) else set()
            elegido = None
            for n in ordenados:
                if n in usados_pos:
                    continue
                if es_complementario and n in bolas_bet:
                    continue
                elegido = n
                usados_pos.add(n)
                break
            if elegido is None:
                for n in ordenados:
                    if not (es_complementario and n in bolas_bet):
                        elegido = n
                        break
            especiales_sugeridos[i].append(elegido if elegido is not None else min_v)

    return especiales_sugeridos


def generar_predicciones_semanales(
    tipo_sorteo: str, anio: int, semana: int
) -> PrediccionSemanal:
    """
    Genera y guarda 3 combinaciones estimadas utilizando las 3 estrategias:
    1. Red Neuronal Temporal (lstm_pura): optimizada directamente desde el modelo neuronal.
    2. Tendencia + Bayesiano (tendencia_pura): optimizada desde el índice de tendencia y modelo bayesiano.
    3. Híbrida Adaptativa (hibrida_adaptativa): ensemble normalizado de 4 modelos
       (Red Neuronal + Tendencia + Bayesiano + Markov bola-a-bola) con pesos adaptativos
       y optimización combinatoria coherente con cadenas de Markov y PMI.

    Args:
        tipo_sorteo (str): Tipo del sorteo.
        anio (int): Año ISO.
        semana (int): Semana ISO.

    Returns:
        PrediccionSemanal: Objeto de predicción generado e insertado.
    """
    from .models import PrediccionSemanal, CombinacionPredicha

    # Verificar si ya existe
    pred, creada = PrediccionSemanal.objects.get_or_create(
        tipo_sorteo=tipo_sorteo, anio=anio, semana=semana
    )
    if not creada and pred.combinaciones.exists():
        return pred

    # Eliminar posibles combinaciones vacías e inicializar de nuevo
    pred.combinaciones.all().delete()

    # Ejecutar análisis actual
    resultado = ejecutar_analisis(tipo_sorteo, entrenar=False)
    limites = LIMITES_SORTEO[tipo_sorteo]
    cant_bolas = limites["cant_bolas"]
    todas_bolas_rango = list(range(limites["min_num"], limites["max_num"] + 1))

    # 1. Distribución del modelo neuronal temporal
    lstm_probs = getattr(resultado, "lstm_distribucion", {})
    if not lstm_probs and resultado.lstm_top:
        lstm_probs = {n: p for n, p in resultado.lstm_top}

    # 2. Puntuación de Tendencia (vectorizado sin iterrows)
    tendencia_scores: dict[int, float] = {}
    if not resultado.indice_tendencia.empty:
        tendencia_scores = dict(
            zip(
                resultado.indice_tendencia["Numero"].astype(int),
                resultado.indice_tendencia["Indice"].astype(float),
            )
        )

    # 3. Modelos estadísticos complementarios (Bayesiano + Markov bola-a-bola)
    bayes_probs = getattr(resultado, "bayesian_distribucion", {})
    markov_bolas = getattr(resultado, "markov_bolas_distribucion", {})
    pmi_matriz = getattr(resultado, "pmi_matriz", None)
    est_suma = getattr(resultado, "estadisticas_suma", None)
    markov_info = resultado.markov

    # Normalizar todos los modelos a una escala homogénea [0, 1] antes de combinar
    lstm_norm = normalizar_scores(lstm_probs, todas_bolas_rango) if lstm_probs else {n: 0.5 for n in todas_bolas_rango}
    tend_norm = normalizar_scores(tendencia_scores, todas_bolas_rango) if tendencia_scores else {n: 0.5 for n in todas_bolas_rango}
    bayes_norm = normalizar_scores(bayes_probs, todas_bolas_rango) if bayes_probs else {n: 0.5 for n in todas_bolas_rango}
    markov_b_norm = normalizar_scores(markov_bolas, todas_bolas_rango) if markov_bolas else {n: 0.5 for n in todas_bolas_rango}

    # Obtener pesos adaptativos históricos
    w_lstm, w_tendencia = obtener_pesos_adaptativos(tipo_sorteo)

    # Puntuación estadística combinada para Tendencia Pura (Tendencia + Bayesiano)
    scores_estadistico = {
        n: 0.65 * tend_norm[n] + 0.35 * bayes_norm[n]
        for n in todas_bolas_rango
    }

    # Ensemble Híbrido Adaptativo (4 modelos normalizados en escala homogénea)
    scores_hibrido = {
        n: (
            w_lstm * (0.75 * lstm_norm[n] + 0.25 * markov_b_norm[n])
            + w_tendencia * (0.55 * tend_norm[n] + 0.45 * bayes_norm[n])
        )
        for n in todas_bolas_rango
    }

    seed_base = (anio * 100 + semana) * 31 + sum(ord(ch) for ch in tipo_sorteo)

    # Selección justa e independiente por estrategia (sin degradar ninguna a sobrantes)
    # 1. LSTM Pura: elige su mejor combinación coherente desde el modelo neuronal
    bolas_lstm = optimizar_combinacion(
        scores=lstm_probs if lstm_probs else scores_estadistico,
        rango=todas_bolas_rango,
        cant_bolas=cant_bolas,
        estadisticas_suma=est_suma,
        markov_info=markov_info,
        pmi_matriz=pmi_matriz,
        seed=seed_base + 1,
    )

    # 2. Tendencia Pura: elige su mejor combinación coherente desde Tendencia + Bayesiano
    bolas_tendencia = optimizar_combinacion(
        scores=scores_estadistico,
        rango=todas_bolas_rango,
        cant_bolas=cant_bolas,
        estadisticas_suma=est_suma,
        markov_info=markov_info,
        pmi_matriz=pmi_matriz,
        bolas_penalizadas=set(bolas_lstm),
        penalizacion_solape=0.06,
        seed=seed_base + 2,
    )

    # 3. Híbrida Adaptativa: ensemble completo de 4 modelos con ligera diversificación de boleto
    bolas_hibridas = optimizar_combinacion(
        scores=scores_hibrido,
        rango=todas_bolas_rango,
        cant_bolas=cant_bolas,
        estadisticas_suma=est_suma,
        markov_info=markov_info,
        pmi_matriz=pmi_matriz,
        bolas_penalizadas=set(bolas_lstm) | set(bolas_tendencia),
        penalizacion_solape=0.08,
        seed=seed_base + 3,
    )

    # 4. Generar números especiales respetando los bombos reales de cada sorteo
    cfg = config_por_tipo(tipo_sorteo)
    cols_esp = cfg["numeros_especiales"]
    especiales_sugeridos = _generar_especiales_sugeridos(
        tipo_sorteo,
        resultado,
        [bolas_lstm, bolas_tendencia, bolas_hibridas],
    )

    # Guardar las combinaciones
    CombinacionPredicha.objects.create(
        prediccion_semanal=pred,
        orden=1,
        estrategia="lstm_pura",
        bolas=bolas_lstm,
        especiales=especiales_sugeridos[0] if cols_esp else None
    )

    CombinacionPredicha.objects.create(
        prediccion_semanal=pred,
        orden=2,
        estrategia="tendencia_pura",
        bolas=bolas_tendencia,
        especiales=especiales_sugeridos[1] if cols_esp else None
    )

    CombinacionPredicha.objects.create(
        prediccion_semanal=pred,
        orden=3,
        estrategia="hibrida_adaptativa",
        bolas=bolas_hibridas,
        especiales=especiales_sugeridos[2] if cols_esp else None
    )

    return pred


def evaluar_predicciones_semana(sorteo: Sorteo) -> None:
    """
    Compara las combinaciones estimadas de la semana del sorteo real
    e inserta los aciertos calculados (aprendizaje).

    Args:
        sorteo (Sorteo): Sorteo real recién ingresado.
    """
    from .models import PrediccionSemanal

    # Obtener año y semana ISO
    anio, semana = obtener_anio_semana_iso(sorteo.fecha)

    try:
        prediccion = PrediccionSemanal.objects.get(
            tipo_sorteo=sorteo.tipo_sorteo,
            anio=anio,
            semana=semana
        )
    except PrediccionSemanal.DoesNotExist:
        # No se generaron predicciones previas para esta semana
        return

    bolas_reales = set(sorteo.bolas_list())
    especiales_reales = set(sorteo.especiales_list())

    for comb in prediccion.combinaciones.all():
        bolas_predichas = set(comb.bolas)
        especiales_predichas = set(comb.especiales or [])

        if sorteo.tipo_sorteo == "primitiva":
            # Para Primitiva, solo comparar las 6 bolas principales por petición
            bolas_acertadas = bolas_predichas.intersection(bolas_reales)
            especiales_acertadas = set()
        else:
            bolas_acertadas = bolas_predichas.intersection(bolas_reales)
            especiales_acertadas = especiales_predichas.intersection(especiales_reales)

        # Guardar en el diccionario de aciertos bajo la fecha del sorteo
        comb.aciertos_por_sorteo[str(sorteo.fecha)] = {
            "bolas_acertadas": list(bolas_acertadas),
            "especiales_acertados": list(especiales_acertadas),
            "total_bolas": len(bolas_acertadas),
            "total_especiales": len(especiales_acertadas)
        }
        comb.procesado = True
        comb.save()


def entrenar_modelo_asincrono(tipo_sorteo: str) -> None:
    """
    Inicia un hilo en segundo plano protegido por lock por sorteo para reentrenar
    el modelo neuronal sin bloquear el hilo principal ni causar condiciones de carrera.

    Args:
        tipo_sorteo (str): Tipo del sorteo a reentrenar.
    """
    lock = _obtener_lock_entrenamiento(tipo_sorteo)

    def _tarea_entrenamiento():
        if not lock.acquire(blocking=False):
            logger.info(
                f"Ya hay un reentrenamiento en curso para {tipo_sorteo}; se omite duplicado."
            )
            return
        try:
            logger.info(f"Iniciando reentrenamiento asíncrono para {tipo_sorteo}...")
            ejecutar_analisis(tipo_sorteo, entrenar=True)
            invalidar_cache_sorteo(tipo_sorteo)
            logger.info(f"Reentrenamiento completado con éxito para {tipo_sorteo}.")
        except Exception as e:
            logger.error(f"Error en reentrenamiento asíncrono para {tipo_sorteo}: {e}", exc_info=True)
        finally:
            lock.release()

    t = threading.Thread(target=_tarea_entrenamiento, daemon=True)
    t.start()


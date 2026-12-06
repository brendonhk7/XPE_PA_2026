"""
Prova de Conceito (PoC) - Assistente Analítico Tático para League of Legends.

Arquitetura: Pipes and Filters (Ingestão -> Data Wrangling -> Motor Cognitivo -> Orquestração).
Baseado no Documento Arquitetural do Sistema (DAS) - Projeto Aplicado XP Educação / IGTI.
Autor: Brendon Fernandes de Souza (Implementação de Referência da PoC).

Responsabilidades:
1. Módulo de Ingestão (Riot API): Consumo dos endpoints Account-v1, Match-v5 (listagem com
   filtro de fila `queue` para priorizar Summoner's Rift / Ranked e resumos de partidas) e
   Timeline-v5, com tratamento rigoroso de Rate Limits (HTTP 429) via Exponential Backoff.
2. Módulo de Data Wrangling (Pandas/JSON):
   - Filtragem cirúrgica do payload de Timeline para redução drástica de volume (meta >= 80%,
     chegando a >98% na prática), mantendo apenas eventos críticos de macrogame
     (CHAMPION_KILL, WARD_PLACED, WARD_KILL, ELITE_MONSTER_KILL, BUILDING_KILL), timestamps
     e coordenadas espaciais (x, y).
   - **Segmentação Temporal por Fases do Jogo**: Classifica cada evento e agrega métricas de
     ouro, farm (CS), visão (wards), abates (K/D/A, KP%) e objetivos em três janelas táticas:
     * `PRE_15` (Early Game / Fase de Rotas: 0 a 15 min)
     * `MID_15_28` (Mid Game / Rotações e Controle de Mapa: 15 a 28 min)
     * `POST_28` (Late Game / Lutas Decisivas, Barão e Ancião: > 28 min)
   - **Amostragem Estratificada por Fase**: Garante que o payload enviado ao LLM preserve
     eventos representativos de todas as 3 fases (evitando viés apenas para o final do jogo).
3. Módulo Cognitivo (Integração Gemini API):
   - Integração com o SDK oficial `google-genai` (`from google import genai`).
   - **Retentativa Recursiva com Jitter Aleatório (5 a 10 segundos) e Modo Ilimitado**:
     Para evitar comportamento de DDoS e superar instabilidades prolongadas (`503 UNAVAILABLE`),
     sorteia um tempo aleatório entre 5.0 e 10.0 segundos a cada retentativa, aciona um callback
     visual, alterna entre modelos candidatos quando necessário e suporta flag de **Recursão
     Ilimitada (`unlimited_retries=True`)** para tentar até obter resposta.
4. Persistência e Auditoria de Logs (`save_analysis_artifacts`):
   - Permite salvar em disco (na pasta `./logs_telemetria/`) o JSON filtrado enviado à IA,
     o relatório tático em Markdown (`.md`) e, opcionalmente, o JSON bruto recebido da Riot API
     para verificação, auditoria e reuso futuro sem consumir novas requisições.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import random
import re
import sys
import time
import warnings
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple
from urllib.parse import quote

import pandas as pd
import requests
from dotenv import load_dotenv

# Aumenta o limite de recursão do interpretador Python para suportar o modo de
# Recursão Ilimitada em cenários de indisponibilidade prolongada da API externa.
if sys.getrecursionlimit() < 5000:
    sys.setrecursionlimit(5000)

# Tipo para a função de callback acionada a cada retentativa recursiva do Gemini:
# Recebe (tentativa_atual, max_tentativas_ou_0_se_ilimitado, segundos_espera_sorteados, modelo_atual, erro)
RetryCallbackType = Callable[[int, int, float, str, Exception], None]

# Prioriza o novo SDK unificado `google-genai` (`from google import genai`),
# mantendo fallback silencioso para `google.generativeai` caso necessário.
genai: Any = None
genai_types: Any = None
_USING_NEW_GENAI_SDK: bool = False

try:
    from google import genai as _modern_genai
    from google.genai import types as _modern_genai_types

    genai = _modern_genai
    genai_types = _modern_genai_types
    _USING_NEW_GENAI_SDK = True
except ImportError:
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", FutureWarning)
            import google.generativeai as _legacy_genai  # type: ignore[import-not-found]

        genai = _legacy_genai
        _USING_NEW_GENAI_SDK = False
    except ImportError:
        genai = None

# Carrega variáveis de ambiente do arquivo .env (se existir localmente)
load_dotenv()

# Configuração de Logging estruturado para observabilidade de latência e payload
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("LoLTacticalAssistant")


# ============================================================================
# CONSTANTES DE FILAS (QUEUES) E FASES TEMPORAIS DO JOGO
# ============================================================================

QUEUE_LABELS: Dict[int, str] = {
    420: "Ranqueada Solo/Duo (5v5)",
    440: "Ranqueada Flex (5v5)",
    400: "Normal Alternada (5v5)",
    430: "Normal Escolha às Cegas (5v5)",
    490: "Jogo Rápido / Quickplay (5v5)",
    700: "Clash (5v5)",
    450: "ARAM (Howling Abyss)",
    1700: "Arena",
    1900: "URF",
}

SUMMONERS_RIFT_QUEUES: Tuple[int, ...] = (420, 440, 400, 430, 490, 700)

PHASE_PRE_15: str = "PRE_15"
PHASE_MID_15_28: str = "MID_15_28"
PHASE_POST_28: str = "POST_28"

GAME_PHASES_ORDER: Tuple[str, ...] = (
    PHASE_PRE_15,
    PHASE_MID_15_28,
    PHASE_POST_28,
)

GAME_PHASE_LABELS: Dict[str, str] = {
    PHASE_PRE_15: "Pré-15 min (Early Game / Fase de Rotas)",
    PHASE_MID_15_28: "15~28 min (Mid Game / Rotações e Objetivos)",
    PHASE_POST_28: "Pós-28 min (Late Game / Barão, Ancião e Fechamento)",
}


def classify_game_phase(minute: float) -> str:
    """
    Classifica um instante de tempo (em minutos) em uma das 3 fases táticas de League of Legends:
    - `PRE_15`: 0.0 <= minute < 15.0 (Early Game: Fase de rotas, barricadas, primeiros dragões/larvas)
    - `MID_15_28`: 15.0 <= minute <= 28.0 (Mid Game: Queda de T1, controle de visão lateral, Arauto/Atakhan/Barão inicial)
    - `POST_28`: minute > 28.0 (Late Game: Lutas decisivas 5v5, Alma do Dragão, Barão Nashor e Dragão Ancião)
    """
    if minute < 15.0:
        return PHASE_PRE_15
    if minute <= 28.0:
        return PHASE_MID_15_28
    return PHASE_POST_28


# ============================================================================
# EXCEÇÕES CUSTOMIZADAS DO DOMÍNIO
# ============================================================================


class RiotAPIError(Exception):
    """Exceção base para erros de comunicação ou resposta da Riot Games API."""

    def __init__(self, message: str, status_code: Optional[int] = None) -> None:
        super().__init__(message)
        self.status_code = status_code


class RiotRateLimitError(RiotAPIError):
    """Exceção lançada quando o limite de requisições (HTTP 429) excede todas as retentativas."""

    def __init__(self, message: str) -> None:
        super().__init__(message, status_code=429)


class DataWranglingError(Exception):
    """Exceção lançada quando o payload de telemetria está malformado ou vazio."""


class CognitiveEngineError(Exception):
    """Exceção lançada em falhas de comunicação ou geração na API do Google Gemini."""


# ============================================================================
# ESTRUTURAS DE DADOS DE RESUMO DE PARTIDA E LOGS SALVOS (MODEL)
# ============================================================================


@dataclass
class MatchMetadataSummary:
    """
    Resumo executivo de uma partida extraído do endpoint `/lol/match/v5/matches/{matchId}`
    para permitir ao utilizador escolher qual partida analisar antes de invocar a IA.
    """

    match_id: str
    queue_id: int
    queue_name: str
    game_mode: str
    champion_name: str
    team_position: str
    kills: int
    deaths: int
    assists: int
    win: bool
    duration_minutes: float
    game_start_timestamp_ms: int

    @property
    def is_summoners_rift(self) -> bool:
        """Indica se a partida ocorreu em Summoner's Rift (CLASSIC / filas 5v5 tradicionais)."""
        return self.queue_id in SUMMONERS_RIFT_QUEUES or self.game_mode == "CLASSIC"

    def format_option_label(self) -> str:
        """Gera o rótulo amigável para exibição no seletor de partidas (Streamlit / CLI)."""
        result_tag = "🟢 VITÓRIA" if self.win else "🔴 DERROTA"
        role_label = self.team_position if self.team_position else "ROTA LIVRE"
        date_str = ""
        if self.game_start_timestamp_ms > 0:
            dt = datetime.fromtimestamp(
                self.game_start_timestamp_ms / 1000.0, tz=timezone.utc
            ).astimezone()
            date_str = f" | {dt.strftime('%d/%m %H:%M')}"

        return (
            f"{result_tag} — {self.queue_name} | {self.champion_name} ({role_label}) | "
            f"KDA: {self.kills}/{self.deaths}/{self.assists} | "
            f"{self.duration_minutes:.1f} min{date_str} [{self.match_id}]"
        )


@dataclass
class SavedArtifactsResult:
    """Caminhos dos arquivos de log e telemetria salvos localmente para auditoria e reuso."""

    output_dir: str
    filtered_json_path: str
    report_markdown_path: Optional[str] = None
    raw_timeline_json_path: Optional[str] = None


# ============================================================================
# 1. MÓDULO DE INGESTÃO (RIOT GAMES API - PIPE 1)
# ============================================================================


class RiotAPIClient:
    """
    Cliente HTTP resiliente para consumo da Riot Games API (Account-v1 e Match-v5).

    Implementa Exponential Backoff com Jitter e respeito ao cabeçalho `Retry-After`
    para mitigar os limites estritos do tier gratuito (20 req/s e 100 req/2 min).
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        regional_routing: str = "americas",
        max_retries: int = 4,
        base_backoff_seconds: float = 1.5,
        timeout_seconds: int = 10,
        session: Optional[requests.Session] = None,
    ) -> None:
        resolved_key = api_key or os.environ.get("RIOT_API_KEY")
        if not resolved_key:
            raise ValueError(
                "A variável de ambiente 'RIOT_API_KEY' não foi definida. "
                "Configure-a no seu ambiente ou arquivo .env antes de executar."
            )

        self.api_key: str = resolved_key
        self.regional_routing: str = regional_routing.lower()
        self.base_url: str = f"https://{self.regional_routing}.api.riotgames.com"
        self.max_retries: int = max_retries
        self.base_backoff_seconds: float = base_backoff_seconds
        self.timeout_seconds: int = timeout_seconds
        self.session: requests.Session = session or requests.Session()
        self.session.headers.update(
            {
                "X-Riot-Token": self.api_key,
                "Accept": "application/json",
            }
        )

    def _request_with_backoff(
        self, url: str, params: Optional[Dict[str, Any]] = None
    ) -> Any:
        """Executa uma requisição HTTP GET com Exponential Backoff para HTTP 429 (Rate Limit)."""
        for attempt in range(self.max_retries + 1):
            try:
                response = self.session.get(
                    url, params=params, timeout=self.timeout_seconds
                )
            except requests.RequestException as exc:
                if attempt < self.max_retries:
                    sleep_time = self.base_backoff_seconds * (2**attempt)
                    logger.warning(
                        "Falha de rede ao acessar %s (%s). Tentativa %d/%d em %.2fs...",
                        url,
                        exc,
                        attempt + 1,
                        self.max_retries,
                        sleep_time,
                    )
                    time.sleep(sleep_time)
                    continue
                raise RiotAPIError(f"Erro de conexão com a Riot API: {exc}") from exc

            if response.status_code == 200:
                return response.json()

            if response.status_code == 429:
                if attempt >= self.max_retries:
                    raise RiotRateLimitError(
                        f"Rate Limit excedido (HTTP 429) após {self.max_retries} retentativas em: {url}"
                    )

                retry_after_header = response.headers.get("Retry-After")
                if retry_after_header and retry_after_header.isdigit():
                    sleep_time = float(retry_after_header)
                else:
                    jitter = random.uniform(0.0, 0.3)
                    sleep_time = (self.base_backoff_seconds * (2**attempt)) + jitter

                logger.warning(
                    "Rate Limit atingido (HTTP 429) em %s. Aplicando Exponential Backoff: "
                    "aguardando %.2fs (tentativa %d/%d).",
                    url,
                    sleep_time,
                    attempt + 1,
                    self.max_retries,
                )
                time.sleep(sleep_time)
                continue

            if response.status_code in (500, 502, 503, 504) and attempt < self.max_retries:
                sleep_time = self.base_backoff_seconds * (2**attempt)
                logger.warning(
                    "Erro transitório HTTP %d na Riot API. Retentando em %.2fs...",
                    response.status_code,
                    sleep_time,
                )
                time.sleep(sleep_time)
                continue

            raise RiotAPIError(
                f"Erro na Riot API (HTTP {response.status_code}): {response.text}",
                status_code=response.status_code,
            )

        raise RiotRateLimitError(f"Exaustão de tentativas para o endpoint: {url}")

    def get_puuid_by_riot_id(self, game_name: str, tag_line: str) -> str:
        """Consome o endpoint Account-v1 para converter um Riot ID (gameName#tagLine) em PUUID."""
        clean_name = quote(game_name.strip())
        clean_tag = quote(tag_line.strip().lstrip("#"))
        url = f"{self.base_url}/riot/account/v1/accounts/by-riot-id/{clean_name}/{clean_tag}"

        logger.info("Consultando PUUID para Riot ID: %s#%s", game_name, tag_line)
        data = self._request_with_backoff(url)
        puuid = data.get("puuid") if isinstance(data, dict) else None
        if not puuid:
            raise RiotAPIError(
                f"PUUID não encontrado na resposta da Riot API para {game_name}#{tag_line}."
            )
        return str(puuid)

    def get_match_ids(
        self,
        puuid: str,
        count: int = 1,
        start: int = 0,
        queue: Optional[int] = None,
        match_type: Optional[str] = None,
    ) -> List[str]:
        """Consome o endpoint Match-v5 com suporte a paginação (`start` e `count`) e filtro de fila."""
        url = f"{self.base_url}/lol/match/v5/matches/by-puuid/{quote(puuid)}/ids"
        params: Dict[str, Any] = {"start": start, "count": count}
        if queue is not None:
            params["queue"] = queue
        if match_type is not None:
            params["type"] = match_type

        result = self._request_with_backoff(url, params=params)
        if not isinstance(result, list):
            raise RiotAPIError("Formato inesperado ao listar partidas do jogador.")
        return [str(match_id) for match_id in result]

    def get_latest_match_id(self, puuid: str, queue: Optional[int] = None) -> str:
        """Resgata o último Match ID jogado pelo PUUID informado."""
        matches = self.get_match_ids(puuid=puuid, count=1, start=0, queue=queue)
        if not matches:
            raise RiotAPIError(
                f"Nenhuma partida recente encontrada para o PUUID: {puuid}"
            )
        return matches[0]

    def get_match_timeline(self, match_id: str) -> Dict[str, Any]:
        """Consome o endpoint Timeline-v5 para descarregar a telemetria bruta minuto a minuto."""
        url = f"{self.base_url}/lol/match/v5/matches/{quote(match_id)}/timeline"
        logger.info("Baixando telemetria bruta (Timeline-v5) da partida %s...", match_id)
        data = self._request_with_backoff(url)
        if not isinstance(data, dict):
            raise RiotAPIError(
                f"Payload inválido retornado para a Timeline da partida {match_id}."
            )
        return data

    def get_match_details(self, match_id: str) -> Dict[str, Any]:
        """Consome o endpoint Match-v5 para obter metadados de resumo pós-partida."""
        url = f"{self.base_url}/lol/match/v5/matches/{quote(match_id)}"
        data = self._request_with_backoff(url)
        if not isinstance(data, dict):
            raise RiotAPIError(
                f"Payload inválido retornado para os detalhes da partida {match_id}."
            )
        return data

    def get_recent_matches_summaries(
        self,
        puuid: str,
        count: int = 8,
        queue: Optional[int] = None,
        exclude_aram: bool = True,
    ) -> List[MatchMetadataSummary]:
        """
        Busca as últimas partidas do jogador e retorna uma lista de `MatchMetadataSummary`
        contendo Campeão, Rota, K/D/A, Fila, Resultado e Duração para seleção na interface.
        """
        match_ids = self.get_match_ids(puuid=puuid, count=count, start=0, queue=queue)
        summaries: List[MatchMetadataSummary] = []

        for m_id in match_ids:
            try:
                details = self.get_match_details(m_id)
                info = details.get("info", {})
                if not isinstance(info, dict):
                    continue

                queue_id = int(info.get("queueId", 0))
                game_mode = str(info.get("gameMode", "UNKNOWN"))

                if exclude_aram and (queue_id == 450 or game_mode.upper() == "ARAM"):
                    logger.info(
                        "Ignorando partida %s no seletor (Modo ARAM / Queue %d).",
                        m_id,
                        queue_id,
                    )
                    continue

                queue_name = QUEUE_LABELS.get(queue_id, f"Modo {game_mode} (Fila {queue_id})")
                duration_sec = int(info.get("gameDuration", 0))
                duration_min = round(duration_sec / 60.0, 1) if duration_sec > 0 else 0.0
                start_ts = int(info.get("gameStartTimestamp", 0))

                participants = info.get("participants", [])
                player_data: Optional[Dict[str, Any]] = None
                if isinstance(participants, list):
                    for p in participants:
                        if isinstance(p, dict) and p.get("puuid") == puuid:
                            player_data = p
                            break

                if player_data is not None:
                    champ = str(player_data.get("championName", "Desconhecido"))
                    pos = str(
                        player_data.get("teamPosition")
                        or player_data.get("individualPosition")
                        or "ROTA"
                    )
                    kills = int(player_data.get("kills", 0))
                    deaths = int(player_data.get("deaths", 0))
                    assists = int(player_data.get("assists", 0))
                    win = bool(player_data.get("win", False))
                else:
                    champ = "Campeão"
                    pos = "5v5"
                    kills, deaths, assists = 0, 0, 0
                    win = False

                summaries.append(
                    MatchMetadataSummary(
                        match_id=m_id,
                        queue_id=queue_id,
                        queue_name=queue_name,
                        game_mode=game_mode,
                        champion_name=champ,
                        team_position=pos,
                        kills=kills,
                        deaths=deaths,
                        assists=assists,
                        win=win,
                        duration_minutes=duration_min,
                        game_start_timestamp_ms=start_ts,
                    )
                )
            except Exception as exc:
                logger.warning(
                    "Não foi possível carregar metadados de resumo da partida %s: %s",
                    m_id,
                    exc,
                )

        return summaries


# ============================================================================
# 2. MÓDULO DE DATA WRANGLING (PANDAS / JSON - FILTER 1 COM FASES TEMPORAIS)
# ============================================================================

CRITICAL_MACRO_EVENTS: Tuple[str, ...] = (
    "CHAMPION_KILL",
    "WARD_PLACED",
    "WARD_KILL",
    "ELITE_MONSTER_KILL",
    "BUILDING_KILL",
)

# Cota máxima de eventos por fase para amostragem estratificada (18 x 3 = até 54 eventos no LLM)
MAX_EVENTS_PER_PHASE: int = 18


@dataclass
class FilteredTelemetryPayload:
    """
    Estrutura de saída do filtro de Data Wrangling contendo:
    - `events_dataframe`: DataFrame com os eventos críticos classificados por `game_phase`.
    - `summary_metrics`: Métricas globais da partida.
    - `phase_breakdown`: Métricas detalhadas separadas entre `PRE_15`, `MID_15_28` e `POST_28`.
    """

    match_id: str
    target_puuid: Optional[str]
    target_participant_id: Optional[int]
    events_dataframe: pd.DataFrame
    summary_metrics: Dict[str, Any]
    raw_size_bytes: int
    filtered_size_bytes: int
    reduction_percentage: float
    phase_breakdown: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    compact_json: str = field(init=False)
    pretty_json: str = field(init=False)

    def _select_stratified_events_for_llm(self) -> Dict[str, List[Dict[str, Any]]]:
        """
        Realiza **Amostragem Estratificada por Fase** (`PRE_15`, `MID_15_28`, `POST_28`):
        Seleciona até `MAX_EVENTS_PER_PHASE` eventos prioritários DENTRO de cada uma das 3 fases.
        """
        grouped_events: Dict[str, List[Dict[str, Any]]] = {
            PHASE_PRE_15: [],
            PHASE_MID_15_28: [],
            PHASE_POST_28: [],
        }
        if self.events_dataframe.empty:
            return grouped_events

        df = self.events_dataframe.copy()
        if "game_phase" not in df.columns and "minute" in df.columns:
            df["game_phase"] = df["minute"].apply(classify_game_phase)

        for phase_key in GAME_PHASES_ORDER:
            phase_df = df[df["game_phase"] == phase_key]
            if phase_df.empty:
                continue

            if len(phase_df) > MAX_EVENTS_PER_PHASE and "involves_target" in phase_df.columns:
                is_global_objective = phase_df["type"].isin(
                    ["ELITE_MONSTER_KILL", "BUILDING_KILL"]
                )
                priority_df = phase_df[
                    (phase_df["involves_target"] == True) | is_global_objective  # noqa: E712
                ]
                if len(priority_df) >= MAX_EVENTS_PER_PHASE:
                    obj_df = priority_df[
                        priority_df["type"].isin(["ELITE_MONSTER_KILL", "BUILDING_KILL"])
                    ]
                    other_df = priority_df[
                        ~priority_df["type"].isin(["ELITE_MONSTER_KILL", "BUILDING_KILL"])
                    ]
                    remaining_slots = max(0, MAX_EVENTS_PER_PHASE - len(obj_df))
                    sampled_df = (
                        pd.concat([obj_df, other_df.head(remaining_slots)])
                        .sort_values(by="timestamp_ms")
                    )
                    phase_df = sampled_df
                elif not priority_df.empty:
                    phase_df = priority_df
                else:
                    phase_df = phase_df.head(MAX_EVENTS_PER_PHASE)

            grouped_events[phase_key] = phase_df.to_dict(orient="records")

        return grouped_events

    def __post_init__(self) -> None:
        """
        Gera:
        - `compact_json`: versão compactada sem espaços para envio rápido ao Motor Cognitivo.
        - `pretty_json`: versão indentada (`indent=2`) para salvamento, verificação e reuso em log.
        """
        stratified_events_by_phase = self._select_stratified_events_for_llm()
        flat_stratified_events: List[Dict[str, Any]] = []
        for phase_key in GAME_PHASES_ORDER:
            flat_stratified_events.extend(stratified_events_by_phase.get(phase_key, []))

        payload_dict = {
            "matchId": self.match_id,
            "targetParticipantId": self.target_participant_id,
            "macroSummary": self.summary_metrics,
            "phaseBreakdown": self.phase_breakdown,
            "eventsByPhase": stratified_events_by_phase,
            "criticalEvents": flat_stratified_events,
        }
        self.compact_json = json.dumps(
            payload_dict, ensure_ascii=False, separators=(",", ":")
        )
        self.pretty_json = json.dumps(
            payload_dict, ensure_ascii=False, indent=2
        )


def save_analysis_artifacts(
    filtered_payload: FilteredTelemetryPayload,
    tactical_report: Optional[str] = None,
    raw_timeline: Optional[Dict[str, Any]] = None,
    output_dir: str = "logs_telemetria",
    player_label: Optional[str] = None,
) -> SavedArtifactsResult:
    """
    Salva os artefatos processados e recebidos no sistema de arquivos local (`./logs_telemetria/`)
    para verificação, auditoria do Data Wrangling e possível reuso futuro sem novas chamadas de API.

    Arquivos gerados:
    1. `<match_id>_<player>_filtered_telemetry.json`: O arquivo JSON final otimizado e segmentado
       por fases (`PRE_15`, `MID_15_28`, `POST_28`) com todas as métricas e eventos filtrados.
    2. `<match_id>_<player>_tactical_report.md`: O relatório tático em Markdown devolvido pelo Gemini
       (caso já tenha sido gerado).
    3. `<match_id>_raw_timeline.json`: O JSON bruto original recebido da Riot API (se `raw_timeline`
       for fornecido).

    Args:
        filtered_payload: Instância `FilteredTelemetryPayload` resultante do Data Wrangling.
        tactical_report: Texto Markdown opcional gerado pelo Gemini.
        raw_timeline: Dicionário bruto opcional da Timeline-v5 recebida da Riot API.
        output_dir: Diretório de destino para os logs (padrão: 'logs_telemetria').
        player_label: Identificador opcional do jogador (`Nome#TAG`) para compor o nome do arquivo.

    Returns:
        Instância `SavedArtifactsResult` contendo os caminhos absolutos dos arquivos gerados.
    """
    target_dir = Path(output_dir).resolve()
    target_dir.mkdir(parents=True, exist_ok=True)

    safe_match = re.sub(r"[^A-Za-z0-9_\-]", "_", filtered_payload.match_id)
    safe_player = ""
    if player_label:
        cleaned_player = re.sub(r"[^A-Za-z0-9_\-]", "_", player_label.strip())
        if cleaned_player:
            safe_player = f"_{cleaned_player}"

    base_prefix = f"{safe_match}{safe_player}"

    # 1. Salva o JSON filtrado final (indentado para fácil leitura e reuso)
    filtered_path = target_dir / f"{base_prefix}_filtered_telemetry.json"
    filtered_path.write_text(filtered_payload.pretty_json, encoding="utf-8")

    # 2. Salva o relatório tático em Markdown (se disponível)
    report_path_str: Optional[str] = None
    if tactical_report and tactical_report.strip():
        report_path = target_dir / f"{base_prefix}_tactical_report.md"
        report_path.write_text(tactical_report.strip() + "\n", encoding="utf-8")
        report_path_str = str(report_path)

    # 3. Salva o JSON bruto da Timeline-v5 recebido da Riot API (se solicitado)
    raw_path_str: Optional[str] = None
    if raw_timeline is not None:
        raw_path = target_dir / f"{safe_match}_raw_timeline.json"
        raw_path.write_text(
            json.dumps(raw_timeline, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        raw_path_str = str(raw_path)

    logger.info(
        "Artefatos de telemetria e log salvos com sucesso em: %s",
        target_dir,
    )

    return SavedArtifactsResult(
        output_dir=str(target_dir),
        filtered_json_path=str(filtered_path),
        report_markdown_path=report_path_str,
        raw_timeline_json_path=raw_path_str,
    )


class TelemetryDataWrangler:
    """
    Filtro de Data Wrangling (Pipes and Filters) responsável por higienizar, comprimir e
    segmentar temporalmente a árvore JSON massiva da Timeline-v5 em 3 fases:
    - `PRE_15` (< 15 min): Fase de Rotas (Laning Phase)
    - `MID_15_28` (15 a 28 min): Mid Game (Rotações, Controle Lateral e Objetivos)
    - `POST_28` (> 28 min): Late Game (Barão, Ancião e Fechamento de Partida)
    """

    def __init__(
        self, allowed_events: Tuple[str, ...] = CRITICAL_MACRO_EVENTS
    ) -> None:
        self.allowed_events: Tuple[str, ...] = allowed_events

    @staticmethod
    def resolve_participant_id(
        timeline_json: Dict[str, Any], target_puuid: Optional[str]
    ) -> Optional[int]:
        """Identifica o `participantId` (1 a 10) correspondente ao `puuid` do jogador analisado."""
        if not target_puuid:
            return None

        info = timeline_json.get("info", {})
        participants = info.get("participants", [])
        for participant in participants:
            if isinstance(participant, dict) and participant.get("puuid") == target_puuid:
                part_id = participant.get("participantId")
                return int(part_id) if part_id is not None else None

        metadata_participants = timeline_json.get("metadata", {}).get("participants", [])
        if target_puuid in metadata_participants:
            return int(metadata_participants.index(target_puuid) + 1)

        return None

    def extract_critical_events_df(
        self,
        timeline_json: Dict[str, Any],
        target_participant_id: Optional[int] = None,
    ) -> pd.DataFrame:
        """
        Percorre os frames da Timeline, filtra os 5 eventos críticos via Pandas, extrai
        timestamps, coordenadas (x, y) e classifica cada evento na coluna `game_phase`.
        """
        if not isinstance(timeline_json, dict) or "info" not in timeline_json:
            raise DataWranglingError(
                "JSON da Timeline inválido: chave 'info' não encontrada."
            )

        frames = timeline_json.get("info", {}).get("frames", [])
        if not isinstance(frames, list):
            raise DataWranglingError(
                "JSON da Timeline inválido: 'info.frames' deve ser uma lista."
            )

        raw_events: List[Dict[str, Any]] = []
        for frame in frames:
            if not isinstance(frame, dict):
                continue
            events = frame.get("events", [])
            if isinstance(events, list):
                raw_events.extend(e for e in events if isinstance(e, dict))

        columns = [
            "timestamp_ms",
            "minute",
            "game_phase",
            "type",
            "x",
            "y",
            "actor_id",
            "victim_id",
            "assisting_ids",
            "sub_type",
            "team_id",
            "involves_target",
        ]

        if not raw_events:
            return pd.DataFrame(columns=columns)

        df_raw = pd.DataFrame(raw_events)
        if "type" not in df_raw.columns:
            return pd.DataFrame(columns=columns)

        df_filtered = df_raw[df_raw["type"].isin(self.allowed_events)].copy()
        if df_filtered.empty:
            return pd.DataFrame(columns=columns)

        records: List[Dict[str, Any]] = []
        for _, row in df_filtered.iterrows():
            event_type = str(row.get("type", ""))
            timestamp_ms = int(row.get("timestamp", 0))
            minute = round(timestamp_ms / 60000.0, 2)
            game_phase = classify_game_phase(minute)

            position = row.get("position")
            pos_x: Optional[int] = None
            pos_y: Optional[int] = None
            if isinstance(position, dict):
                pos_x = int(position["x"]) if "x" in position and pd.notna(position["x"]) else None
                pos_y = int(position["y"]) if "y" in position and pd.notna(position["y"]) else None

            actor_id: Optional[int] = None
            for key in ("killerId", "creatorId", "participantId"):
                val = row.get(key)
                if val is not None and pd.notna(val):
                    actor_id = int(val)
                    break

            victim_val = row.get("victimId")
            victim_id = (
                int(victim_val)
                if victim_val is not None and pd.notna(victim_val)
                else None
            )

            assists_raw = row.get("assistingParticipantIds")
            assisting_ids: List[int] = (
                [int(a) for a in assists_raw]
                if isinstance(assists_raw, list)
                else []
            )

            sub_type_parts = [
                str(row.get(k))
                for k in ("monsterType", "monsterSubType", "buildingType", "towerType", "wardType", "laneType")
                if row.get(k) is not None and pd.notna(row.get(k))
            ]
            sub_type = "/".join(sub_type_parts) if sub_type_parts else None

            team_val = row.get("teamId") or row.get("killerTeamId")
            team_id = (
                int(team_val) if team_val is not None and pd.notna(team_val) else None
            )

            involves_target = False
            if target_participant_id is not None:
                involves_target = (
                    actor_id == target_participant_id
                    or victim_id == target_participant_id
                    or target_participant_id in assisting_ids
                )

            records.append(
                {
                    "timestamp_ms": timestamp_ms,
                    "minute": minute,
                    "game_phase": game_phase,
                    "type": event_type,
                    "x": pos_x,
                    "y": pos_y,
                    "actor_id": actor_id,
                    "victim_id": victim_id,
                    "assisting_ids": assisting_ids,
                    "sub_type": sub_type,
                    "team_id": team_id,
                    "involves_target": involves_target,
                }
            )

        result_df = pd.DataFrame(records, columns=columns)
        return result_df.sort_values(by="timestamp_ms").reset_index(drop=True)

    @staticmethod
    def _extract_participant_snapshot_at_minute(
        frames: List[Dict[str, Any]],
        target_participant_id: Optional[int],
        max_minute: float,
    ) -> Tuple[float, int, int, int]:
        """
        Busca nos `frames` da Timeline o snapshot do participante mais próximo (e `<= max_minute`)
        para extrair `(minute_real, totalGold, totalCS, level)`.
        """
        if not frames or target_participant_id is None:
            return 0.0, 0, 0, 1

        chosen_frame: Optional[Dict[str, Any]] = None
        for frame in frames:
            if not isinstance(frame, dict):
                continue
            ts_min = int(frame.get("timestamp", 0)) / 60000.0
            if ts_min <= max_minute + 0.15:
                chosen_frame = frame
            else:
                break

        if chosen_frame is None:
            chosen_frame = frames[-1] if isinstance(frames[-1], dict) else None
        if chosen_frame is None:
            return 0.0, 0, 0, 1

        frame_min = round(int(chosen_frame.get("timestamp", 0)) / 60000.0, 2)
        part_frames = chosen_frame.get("participantFrames", {})
        if not isinstance(part_frames, dict):
            return frame_min, 0, 0, 1

        p_frame = part_frames.get(str(target_participant_id), {})
        if not isinstance(p_frame, dict):
            return frame_min, 0, 0, 1

        gold = int(p_frame.get("totalGold", 0))
        cs = int(p_frame.get("minionsKilled", 0)) + int(
            p_frame.get("jungleMinionsKilled", 0)
        )
        level = int(p_frame.get("level", 1))
        return frame_min, gold, cs, level

    def compute_phase_breakdown(
        self,
        timeline_json: Dict[str, Any],
        events_df: pd.DataFrame,
        target_participant_id: Optional[int],
    ) -> Dict[str, Dict[str, Any]]:
        """
        Calcula as métricas táticas segmentadas exatamente nas 3 fases da partida:
        - `PRE_15` (0 a 15 min)
        - `MID_15_28` (15 a 28 min)
        - `POST_28` (28 min até o fim da partida)
        """
        frames = timeline_json.get("info", {}).get("frames", [])
        total_duration_min = 0.0
        if frames and isinstance(frames[-1], dict):
            total_duration_min = round(
                max(int(frames[-1].get("timestamp", 0)) / 60000.0, 1.0), 2
            )

        _, gold_0, cs_0, _ = self._extract_participant_snapshot_at_minute(
            frames, target_participant_id, 0.0
        )
        min_15, gold_15, cs_15, lvl_15 = self._extract_participant_snapshot_at_minute(
            frames, target_participant_id, min(15.0, total_duration_min)
        )
        min_28, gold_28, cs_28, lvl_28 = self._extract_participant_snapshot_at_minute(
            frames, target_participant_id, min(28.0, total_duration_min)
        )
        min_end, gold_end, cs_end, lvl_end = self._extract_participant_snapshot_at_minute(
            frames, target_participant_id, total_duration_min + 10.0
        )

        phase_windows = {
            PHASE_PRE_15: {
                "label": GAME_PHASE_LABELS[PHASE_PRE_15],
                "window": "0:00 - 15:00",
                "active": total_duration_min > 0.0,
                "duration": round(max(min(total_duration_min, 15.0), 1.0), 2),
                "gold_delta": max(0, gold_15 - gold_0) if gold_15 >= gold_0 else gold_15,
                "cs_delta": max(0, cs_15 - cs_0),
                "end_level": lvl_15,
            },
            PHASE_MID_15_28: {
                "label": GAME_PHASE_LABELS[PHASE_MID_15_28],
                "window": "15:00 - 28:00",
                "active": total_duration_min > 15.0,
                "duration": round(
                    max(min(total_duration_min, 28.0) - min_15, 0.0), 2
                )
                if total_duration_min > 15.0
                else 0.0,
                "gold_delta": max(0, gold_28 - gold_15)
                if total_duration_min > 15.0
                else 0,
                "cs_delta": max(0, cs_28 - cs_15) if total_duration_min > 15.0 else 0,
                "end_level": lvl_28 if total_duration_min > 15.0 else lvl_15,
            },
            PHASE_POST_28: {
                "label": GAME_PHASE_LABELS[PHASE_POST_28],
                "window": "28:00+",
                "active": total_duration_min > 28.0,
                "duration": round(max(min_end - min_28, 0.0), 2)
                if total_duration_min > 28.0
                else 0.0,
                "gold_delta": max(0, gold_end - gold_28)
                if total_duration_min > 28.0
                else 0,
                "cs_delta": max(0, cs_end - cs_28) if total_duration_min > 28.0 else 0,
                "end_level": lvl_end if total_duration_min > 28.0 else lvl_28,
            },
        }

        player_team_ids = (
            list(range(1, 6))
            if (target_participant_id is not None and target_participant_id <= 5)
            else list(range(6, 11))
        )

        breakdown: Dict[str, Dict[str, Any]] = {}
        for phase_key in GAME_PHASES_ORDER:
            win_meta = phase_windows[phase_key]
            dur = float(win_meta["duration"])
            gold_earned = int(win_meta["gold_delta"])
            cs_earned = int(win_meta["cs_delta"])

            gpm_phase = round(gold_earned / dur, 1) if dur > 0 else 0.0
            cs_min_phase = round(cs_earned / dur, 2) if dur > 0 else 0.0

            if (
                events_df.empty
                or target_participant_id is None
                or "game_phase" not in events_df.columns
            ):
                phase_events = pd.DataFrame()
            else:
                phase_events = events_df[events_df["game_phase"] == phase_key]

            if phase_events.empty or target_participant_id is None:
                breakdown[phase_key] = {
                    "phaseLabel": win_meta["label"],
                    "timeWindow": win_meta["window"],
                    "activeInMatch": bool(win_meta["active"]),
                    "phaseDurationMinutes": dur,
                    "endLevel": int(win_meta["end_level"]),
                    "goldEarned": gold_earned,
                    "gpmInPhase": gpm_phase,
                    "csEarned": cs_earned,
                    "csPerMinInPhase": cs_min_phase,
                    "kills": 0,
                    "deaths": 0,
                    "assists": 0,
                    "killParticipationPct": 0.0,
                    "wardsPlaced": 0,
                    "wardsKilled": 0,
                    "eliteMonstersParticipated": 0,
                    "enemyObjectivesUncontested": 0,
                    "buildingsParticipated": 0,
                }
                continue

            kills_df = phase_events[phase_events["type"] == "CHAMPION_KILL"]
            team_kills = len(kills_df[kills_df["actor_id"].isin(player_team_ids)])

            p_kills = int((kills_df["actor_id"] == target_participant_id).sum())
            p_deaths = int((kills_df["victim_id"] == target_participant_id).sum())
            p_assists = int(
                kills_df["assisting_ids"]
                .apply(
                    lambda ids: target_participant_id in ids
                    if isinstance(ids, list)
                    else False
                )
                .sum()
            )
            kp_phase = (
                round(((p_kills + p_assists) / team_kills) * 100.0, 1)
                if team_kills > 0
                else 0.0
            )

            w_placed = int(
                (
                    (phase_events["type"] == "WARD_PLACED")
                    & (phase_events["actor_id"] == target_participant_id)
                ).sum()
            )
            w_killed = int(
                (
                    (phase_events["type"] == "WARD_KILL")
                    & (phase_events["actor_id"] == target_participant_id)
                ).sum()
            )

            monsters_df = phase_events[phase_events["type"] == "ELITE_MONSTER_KILL"]
            p_monsters = int((monsters_df["involves_target"] == True).sum())  # noqa: E712
            enemy_monsters = int(
                (
                    (~monsters_df["actor_id"].isin(player_team_ids))
                    & (monsters_df["involves_target"] == False)  # noqa: E712
                ).sum()
            )

            p_buildings = int(
                (
                    (phase_events["type"] == "BUILDING_KILL")
                    & (phase_events["involves_target"] == True)  # noqa: E712
                ).sum()
            )

            breakdown[phase_key] = {
                "phaseLabel": win_meta["label"],
                "timeWindow": win_meta["window"],
                "activeInMatch": bool(win_meta["active"]),
                "phaseDurationMinutes": dur,
                "endLevel": int(win_meta["end_level"]),
                "goldEarned": gold_earned,
                "gpmInPhase": gpm_phase,
                "csEarned": cs_earned,
                "csPerMinInPhase": cs_min_phase,
                "kills": p_kills,
                "deaths": p_deaths,
                "assists": p_assists,
                "killParticipationPct": kp_phase,
                "wardsPlaced": w_placed,
                "wardsKilled": w_killed,
                "eliteMonstersParticipated": p_monsters,
                "enemyObjectivesUncontested": enemy_monsters,
                "buildingsParticipated": p_buildings,
            }

        return breakdown

    def compute_macro_summary(
        self,
        timeline_json: Dict[str, Any],
        events_df: pd.DataFrame,
        target_participant_id: Optional[int],
    ) -> Dict[str, Any]:
        """Calcula os 4 indicadores estratégicos consolidados do Quadro 1 do DAS."""
        frames = timeline_json.get("info", {}).get("frames", [])
        duration_minutes = 0.0
        total_gold = 0
        minions_killed = 0
        jungle_minions_killed = 0

        if frames and isinstance(frames[-1], dict):
            last_frame = frames[-1]
            last_ts = int(last_frame.get("timestamp", 0))
            duration_minutes = round(max(last_ts / 60000.0, 1.0), 2)
            part_frames = last_frame.get("participantFrames", {})
            if target_participant_id is not None and isinstance(part_frames, dict):
                p_frame = part_frames.get(str(target_participant_id), {})
                if isinstance(p_frame, dict):
                    total_gold = int(p_frame.get("totalGold", 0))
                    minions_killed = int(p_frame.get("minionsKilled", 0))
                    jungle_minions_killed = int(p_frame.get("jungleMinionsKilled", 0))

        gpm = round(total_gold / duration_minutes, 1) if duration_minutes > 0 else 0.0
        cs_per_min = (
            round((minions_killed + jungle_minions_killed) / duration_minutes, 2)
            if duration_minutes > 0
            else 0.0
        )

        if events_df.empty or target_participant_id is None:
            return {
                "durationMinutes": duration_minutes,
                "goldPerMinuteGPM": gpm,
                "csPerMinute": cs_per_min,
                "wardsPlaced": 0,
                "wardsKilled": 0,
                "kills": 0,
                "deaths": 0,
                "assists": 0,
                "killParticipationPct": 0.0,
                "eliteMonstersParticipated": 0,
                "buildingsParticipated": 0,
            }

        player_team_ids = (
            list(range(1, 6)) if target_participant_id <= 5 else list(range(6, 11))
        )

        kills_df = events_df[events_df["type"] == "CHAMPION_KILL"]
        team_kills_df = kills_df[kills_df["actor_id"].isin(player_team_ids)]
        total_team_kills = len(team_kills_df)

        player_kills = int((kills_df["actor_id"] == target_participant_id).sum())
        player_deaths = int((kills_df["victim_id"] == target_participant_id).sum())
        player_assists = int(
            kills_df["assisting_ids"]
            .apply(lambda ids: target_participant_id in ids if isinstance(ids, list) else False)
            .sum()
        )

        kp_pct = (
            round(((player_kills + player_assists) / total_team_kills) * 100.0, 1)
            if total_team_kills > 0
            else 0.0
        )

        wards_placed = int(
            (
                (events_df["type"] == "WARD_PLACED")
                & (events_df["actor_id"] == target_participant_id)
            ).sum()
        )
        wards_killed = int(
            (
                (events_df["type"] == "WARD_KILL")
                & (events_df["actor_id"] == target_participant_id)
            ).sum()
        )

        objectives_df = events_df[
            (events_df["type"] == "ELITE_MONSTER_KILL")
            & (events_df["involves_target"] == True)  # noqa: E712
        ]
        buildings_df = events_df[
            (events_df["type"] == "BUILDING_KILL")
            & (events_df["involves_target"] == True)  # noqa: E712
        ]

        return {
            "durationMinutes": duration_minutes,
            "goldPerMinuteGPM": gpm,
            "csPerMinute": cs_per_min,
            "wardsPlaced": wards_placed,
            "wardsKilled": wards_killed,
            "kills": player_kills,
            "deaths": player_deaths,
            "assists": player_assists,
            "killParticipationPct": kp_pct,
            "eliteMonstersParticipated": len(objectives_df),
            "buildingsParticipated": len(buildings_df),
        }

    def filter_timeline_payload(
        self,
        timeline_json: Dict[str, Any],
        target_puuid: Optional[str] = None,
        only_target_wards: bool = True,
    ) -> FilteredTelemetryPayload:
        """
        Executa o filtro completo de Data Wrangling sobre o JSON bruto da Timeline-v5,
        reduzindo o tamanho do payload em mais de 80% e segmentando os dados nas 3 fases
        do jogo (`PRE_15`, `MID_15_28`, `POST_28`).
        """
        raw_serialized = json.dumps(
            timeline_json, ensure_ascii=False, separators=(",", ":")
        )
        raw_size_bytes = len(raw_serialized.encode("utf-8"))

        match_id = str(
            timeline_json.get("metadata", {}).get("matchId", "UNKNOWN_MATCH")
        )
        participant_id = self.resolve_participant_id(timeline_json, target_puuid)

        full_events_df = self.extract_critical_events_df(
            timeline_json=timeline_json,
            target_participant_id=participant_id,
        )

        summary_metrics = self.compute_macro_summary(
            timeline_json=timeline_json,
            events_df=full_events_df,
            target_participant_id=participant_id,
        )

        phase_breakdown = self.compute_phase_breakdown(
            timeline_json=timeline_json,
            events_df=full_events_df,
            target_participant_id=participant_id,
        )

        if only_target_wards and participant_id is not None and not full_events_df.empty:
            is_ward_event = full_events_df["type"].isin(["WARD_PLACED", "WARD_KILL"])
            compact_events_df = full_events_df[
                (~is_ward_event) | (full_events_df["involves_target"] == True)  # noqa: E712
            ].copy()
        else:
            compact_events_df = full_events_df.copy()

        llm_columns = [
            "timestamp_ms",
            "minute",
            "game_phase",
            "type",
            "x",
            "y",
            "actor_id",
            "victim_id",
            "sub_type",
            "involves_target",
        ]
        existing_cols = [c for c in llm_columns if c in compact_events_df.columns]
        compact_events_df = compact_events_df[existing_cols].reset_index(drop=True)

        payload_instance = FilteredTelemetryPayload(
            match_id=match_id,
            target_puuid=target_puuid,
            target_participant_id=participant_id,
            events_dataframe=compact_events_df,
            summary_metrics=summary_metrics,
            raw_size_bytes=raw_size_bytes,
            filtered_size_bytes=0,
            reduction_percentage=0.0,
            phase_breakdown=phase_breakdown,
        )

        filtered_size_bytes = len(payload_instance.compact_json.encode("utf-8"))
        reduction_pct = (
            round((1.0 - (filtered_size_bytes / raw_size_bytes)) * 100.0, 2)
            if raw_size_bytes > 0
            else 0.0
        )
        payload_instance.filtered_size_bytes = filtered_size_bytes
        payload_instance.reduction_percentage = reduction_pct

        logger.info(
            "Data Wrangling concluído para %s: Payload bruto=%d bytes -> Payload filtrado=%d bytes "
            "(Redução de %.2f%% | Eventos críticos totais=%d | Fases=PRE_15/MID_15_28/POST_28).",
            match_id,
            raw_size_bytes,
            filtered_size_bytes,
            reduction_pct,
            len(compact_events_df),
        )

        return payload_instance


# ============================================================================
# 3. MÓDULO COGNITIVO (INTEGRAÇÃO GOOGLE GEMINI API - JITTER 5~10s + RECURSÃO ILIMITADA)
# ============================================================================

FALLBACK_GEMINI_MODELS: Tuple[str, ...] = (
    "gemini-flash-latest",
    "gemini-2.0-flash",
    "gemini-2.5-flash",
    "gemini-3-flash-preview",
    "gemini-pro-latest",
)

SYSTEM_PROMPT_FEW_SHOT: str = """Você é um Coach Estratégico Sênior de League of Legends (nível Desafiante/Analista Profissional de eSports), especializado em análise de telemetria pós-partida (Match-v5 / Timeline-v5) segmentada por fases temporais do jogo.

SUA MISSÃO:
Analisar o pacote JSON otimizado de telemetria da partida — que contém o resumo geral (`macroSummary`), as métricas agregadas por janela temporal (`phaseBreakdown`: `PRE_15`, `MID_15_28`, `POST_28`) e os eventos críticos estratificados por fase (`eventsByPhase` com coordenadas `x, y` e `minute`) — e gerar IMEDIATAMENTE um diagnóstico tático objetivo, sem alucinações, estruturado nas 3 fases da partida:

1. **Plano de Ação 1 — Early Game (Pré-15 min | 0:00 a 15:00):** Avalie a fase de rotas, eficiência de recursos inicial (`gpmInPhase`, `csPerMinInPhase`), controle de visão inicial (`wardsPlaced`), mortes para ganks (`deaths`) e participação nos primeiros objetivos neutros (Dragões iniciais / Larvas da Criação) usando os dados de `PRE_15`.
2. **Plano de Ação 2 — Mid Game (15~28 min | 15:00 a 28:00):** Avalie a transição pós-fase de rotas, rotações laterais, conversão de pressão em estruturas (`buildingsParticipated`), controle de visão de rio/selva (`WARD_PLACED` / `WARD_KILL`), presença em lutas coletivas (`killParticipationPct`) e disputas de Dragões/Arauto/Barão usando os dados de `MID_15_28`.
3. **Plano de Ação 3 — Late Game (Pós-28 min | 28:00+) ou Fechamento de Partida:** Se a partida passou de 28 minutos (`POST_28.activeInMatch == true`), avalie o posicionamento em lutas decisivas, mortes isoladas (pickoffs), preparação de visão para Barão Nashor / Dragão Ancião e cerco final usando os dados de `POST_28`. Caso a partida tenha terminado antes dos 28 minutos, dedique o Plano 3 ao fator determinante de fechamento/snowball no final do Mid Game.

REGRAS ESTRITAS DE FORMATAÇÃO E RESTRIÇÕES (ANTI-ALUCINAÇÃO):
- Devolva APENAS o título, a linha de Resumo de Macrogame e EXATAMENTE 3 (três) "Planos de Ação" numerados (`1.`, `2.`, `3.`), um para cada fase temporal (`Pré-15 min`, `15~28 min` e `Pós-28 min`).
- PROIBIDO listar ou transcrever os eventos brutos antes dos Planos de Ação. Vá direto para o relatório formatado.
- NUNCA invente eventos, campeões ou abates que não estejam presentes no JSON enviado.
- Cite sempre os minutos (`minute`), métricas da fase (`gpmInPhase`, `wardsPlaced`, `kills`/`deaths`/`assists`) e coordenadas (`x, y`) reais extraídos do payload como evidência empírica dentro de cada fase.
- Siga rigorosamente o formato estruturado demonstrado no exemplo (Few-Shot) abaixo.

---
### EXEMPLO (FEW-SHOT INPUT RESUMIDO):
{
  "matchId": "BR1_100001",
  "targetParticipantId": 5,
  "macroSummary": {"durationMinutes": 33.5, "goldPerMinuteGPM": 275.2, "csPerMinute": 0.7, "wardsPlaced": 36, "wardsKilled": 10, "kills": 0, "deaths": 8, "assists": 23, "killParticipationPct": 69.7, "eliteMonstersParticipated": 2, "buildingsParticipated": 0},
  "phaseBreakdown": {
    "PRE_15": {"timeWindow": "0:00 - 15:00", "activeInMatch": true, "gpmInPhase": 235.0, "kills": 0, "deaths": 2, "assists": 5, "killParticipationPct": 71.4, "wardsPlaced": 11, "wardsKilled": 3, "eliteMonstersParticipated": 1, "buildingsParticipated": 0},
    "MID_15_28": {"timeWindow": "15:00 - 28:00", "activeInMatch": true, "gpmInPhase": 298.4, "kills": 0, "deaths": 2, "assists": 12, "killParticipationPct": 75.0, "wardsPlaced": 16, "wardsKilled": 5, "eliteMonstersParticipated": 1, "buildingsParticipated": 0},
    "POST_28": {"timeWindow": "28:00+", "activeInMatch": true, "gpmInPhase": 310.1, "kills": 0, "deaths": 4, "assists": 6, "killParticipationPct": 60.0, "wardsPlaced": 9, "wardsKilled": 2, "eliteMonstersParticipated": 0, "buildingsParticipated": 0}
  },
  "eventsByPhase": {
    "PRE_15": [{"minute": 6.4, "game_phase": "PRE_15", "type": "CHAMPION_KILL", "x": 11400, "y": 2100, "actor_id": 9, "victim_id": 5, "involves_target": true}],
    "MID_15_28": [{"minute": 22.83, "game_phase": "MID_15_28", "type": "ELITE_MONSTER_KILL", "x": 10046, "y": 4710, "actor_id": 4, "sub_type": "DRAGON", "involves_target": true}],
    "POST_28": [{"minute": 29.62, "game_phase": "POST_28", "type": "ELITE_MONSTER_KILL", "x": 9827, "y": 4387, "actor_id": 6, "sub_type": "DRAGON", "involves_target": false}, {"minute": 31.38, "game_phase": "POST_28", "type": "ELITE_MONSTER_KILL", "x": 5007, "y": 10471, "actor_id": 7, "sub_type": "BARON_NASHOR", "involves_target": false}]
  }
}

### EXEMPLO (FEW-SHOT OUTPUT ESPERADO):
## Diagnóstico Tático Pós-Partida por Fases (Partida: BR1_100001 | Participante #5)
**Resumo de Macrogame:** GPM: 275.2 | CS/min: 0.7 | Wards (Colocadas/Destruídas): 36/10 | KP%: 69.7% | Objetivos Neutros: 2

1. **[Plano de Ação 1 - Pré-15 min (Early Game / Fase de Rotas)]:** No período de 0 a 15 minutos, você manteve boa presença na rota inferior com 71.4% de KP (`0/2/5`) e 11 sentinelas posicionadas (`wardsPlaced: 11`), mas sofreu abate avançado aos 6.4 min `(x: 11400, y: 2100)`. **Ação para o próximo jogo:** Nos primeiros 15 minutos, sincronize o posicionamento de visão no tri-bush e no rio antes de avançar para pressionar barricadas, evitando ganks pelo flanco.
2. **[Plano de Ação 2 - 15~28 min (Mid Game / Rotações e Objetivos)]:** Entre 15 e 28 minutos foi o seu pico de impacto coletivo (`0/2/12`, 75.0% de KP, 16 wards colocadas e 5 removidas), garantindo o Dragão aos 22.83 min `(x: 10046, y: 4710)`, porém com 0 participações em torres (`buildingsParticipated: 0`). **Ação para o próximo jogo:** Após vencer lutas no Mid Game e garantir o objetivo neutro, acompanhe imediatamente seus carregadores para derrubar a torre da rota adjacente antes de retornar à base.
3. **[Plano de Ação 3 - Pós-28 min (Late Game / Decisão de Partida)]:** Após os 28 minutos, sua taxa de sobrevivência caiu drasticamente: você sofreu metade das suas mortes da partida nessa janela (`4 mortes` em 5.5 minutos, KP caindo para 60.0%), o que permitiu ao adversário conquistar o Dragão aos 29.62 min `(x: 9827, y: 4387)` e o Barão Nashor aos 31.38 min `(x: 5007, y: 10471)` sem contestação. **Ação para o próximo jogo:** Pós-28 minutos, jamais faça *facecheck* sozinho no rio para posicionar visão; avance apenas escoltado pela linha de frente com 1 minuto de antecedência do Barão/Ancião.
---
Agora analise os dados reais abaixo e devolva APENAS o relatório tático seguindo exatamente a mesma estrutura com os 3 Planos de Ação divididos entre Pré-15 min, 15~28 min e Pós-28 min:
"""


class GeminiTacticalAnalyzer:
    """
    Motor Cognitivo responsável por enviar o JSON de telemetria filtrado e segmentado
    por fases (`PRE_15`, `MID_15_28`, `POST_28`) para a API do Google Gemini.

    Implementa **Retentativa Recursiva com Jitter Aleatório (5.0 a 10.0 segundos) e Modo Ilimitado**:
    - Em vez de usar um intervalo fixo que pode gerar sincronização de pacotes / assinatura de DDoS,
      sorteia a cada falha um intervalo aleatório `random.uniform(retry_delay_min_seconds, retry_delay_max_seconds)`
      entre **5 e 10 segundos**.
    - Suporta `unlimited_retries=True` (ativável via checkbox na interface ou parâmetro), mantendo
      as chamadas recursivas com callback até que o servidor do Gemini responda com sucesso.
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        model_name: str = "gemini-flash-latest",
        temperature: float = 0.2,
        max_retries: int = 5,
        retry_delay_min_seconds: float = 5.0,
        retry_delay_max_seconds: float = 10.0,
        unlimited_retries: bool = False,
        on_retry_callback: Optional[RetryCallbackType] = None,
    ) -> None:
        """
        Configura o Motor Cognitivo do Gemini com Jitter Aleatório (5~10s) e opção de Recursão Ilimitada.

        Args:
            api_key: Chave de API do Google AI Studio (`GEMINI_API_KEY`).
            model_name: Nome do modelo Gemini preferencial (padrão 'gemini-flash-latest').
            temperature: Temperatura baixa (0.2) para evitar alucinações.
            max_retries: Número máximo de retentativas recursivas quando `unlimited_retries=False` (padrão: 5).
            retry_delay_min_seconds: Limite inferior do intervalo aleatório de espera (padrão: 5.0s).
            retry_delay_max_seconds: Limite superior do intervalo aleatório de espera (padrão: 10.0s).
            unlimited_retries: Se True, ignora `max_retries` e tenta recursivamente até conseguir resposta.
            on_retry_callback: Função de callback opcional `(attempt, max_retries, delay, model_id, error)`.
        """
        resolved_key = api_key or os.environ.get("GEMINI_API_KEY")
        if not resolved_key:
            raise ValueError(
                "A variável de ambiente 'GEMINI_API_KEY' não foi definida. "
                "Configure-a no seu ambiente ou arquivo .env antes de executar."
            )

        if genai is None:
            raise CognitiveEngineError(
                "O SDK 'google-genai' não está instalado no ambiente. Execute: pip install google-genai"
            )

        self.api_key: str = resolved_key
        env_model = os.environ.get("GEMINI_MODEL_NAME", "").strip()
        self.model_name: str = env_model if env_model else model_name
        self.temperature: float = temperature
        self.max_retries: int = max_retries
        self.retry_delay_min_seconds: float = float(retry_delay_min_seconds)
        self.retry_delay_max_seconds: float = max(
            float(retry_delay_min_seconds), float(retry_delay_max_seconds)
        )
        self.unlimited_retries: bool = bool(unlimited_retries)
        self.on_retry_callback: Optional[RetryCallbackType] = on_retry_callback
        self.client: Any = None
        self.model: Any = None

        if hasattr(genai, "Client") and not hasattr(genai, "GenerativeModel"):
            self.client = genai.Client(api_key=self.api_key)
        elif hasattr(genai, "Client") and _USING_NEW_GENAI_SDK:
            self.client = genai.Client(api_key=self.api_key)
        else:
            genai.configure(api_key=self.api_key)
            self.model = genai.GenerativeModel(
                model_name=self.model_name,
                system_instruction=SYSTEM_PROMPT_FEW_SHOT,
                generation_config={
                    "temperature": self.temperature,
                    "top_p": 0.9,
                    "max_output_tokens": 4096,
                },
            )

    def _compute_random_jitter_delay(self) -> float:
        """
        Sorteia um tempo de espera aleatório (em segundos) no intervalo fechado
        `[self.retry_delay_min_seconds, self.retry_delay_max_seconds]` (padrão: 5.0 a 10.0s)
        para evitar padrões periódicos fixos característicos de ataques DDoS / Thundering Herd.
        """
        return round(
            random.uniform(
                self.retry_delay_min_seconds, self.retry_delay_max_seconds
            ),
            2,
        )

    def _discover_available_models(self) -> List[str]:
        """Consulta a API do Google Gemini (`client.models.list()`) apenas como último recurso."""
        discovered: List[str] = []
        if self.client is None or not hasattr(self.client, "models"):
            return discovered

        try:
            for m in self.client.models.list():
                raw_name = getattr(m, "name", "") or ""
                if not raw_name:
                    continue
                clean_name = raw_name.replace("models/", "")
                lower_name = clean_name.lower()
                if not lower_name.startswith("gemini"):
                    continue
                if any(
                    excluded in lower_name
                    for excluded in (
                        "embedding",
                        "imagen",
                        "veo",
                        "tts",
                        "audio",
                        "vision",
                        "aqa",
                        "learnlm",
                    )
                ):
                    continue
                discovered.append(clean_name)
        except Exception as exc:
            logger.warning(
                "Não foi possível listar modelos dinamicamente na API do Gemini: %s",
                exc,
            )

        discovered.sort(
            key=lambda name: (
                0 if "flash" in name.lower() else 1,
                0 if "latest" in name.lower() else 1,
                name,
            )
        )
        return discovered

    def _build_candidate_models_chain(self) -> List[str]:
        """Monta a fila ordenada de modelos candidatos para tentativa."""
        chain: List[str] = [self.model_name.replace("models/", "")]
        for candidate in FALLBACK_GEMINI_MODELS:
            if candidate not in chain:
                chain.append(candidate)
        return chain

    def _invoke_modern_client(self, model_id: str, prompt: str) -> Any:
        """
        Executa uma chamada `generate_content` no SDK `google-genai` com `max_output_tokens=4096`
        e `thinking_budget=0` para resposta rápida e sem truncamento.
        """
        base_config_dict: Dict[str, Any] = {
            "system_instruction": SYSTEM_PROMPT_FEW_SHOT,
            "temperature": self.temperature,
            "top_p": 0.9,
            "max_output_tokens": 4096,
        }

        if genai_types is not None and hasattr(genai_types, "GenerateContentConfig"):
            config_kwargs: Dict[str, Any] = dict(base_config_dict)
            if hasattr(genai_types, "ThinkingConfig"):
                try:
                    config_kwargs["thinking_config"] = genai_types.ThinkingConfig(
                        thinking_budget=0
                    )
                except Exception:
                    pass
            try:
                config_obj = genai_types.GenerateContentConfig(**config_kwargs)
                return self.client.models.generate_content(
                    model=model_id,
                    contents=prompt,
                    config=config_obj,
                )
            except Exception as first_exc:
                if "thinking" in str(first_exc).lower() or "400" in str(first_exc):
                    fallback_cfg = genai_types.GenerateContentConfig(**base_config_dict)
                    return self.client.models.generate_content(
                        model=model_id,
                        contents=prompt,
                        config=fallback_cfg,
                    )
                raise

        return self.client.models.generate_content(
            model=model_id,
            contents=prompt,
            config=base_config_dict,
        )

    @staticmethod
    def _is_not_found_error(exc: Exception) -> bool:
        """Verifica se a exceção corresponde a um erro HTTP 404 (modelo inexistente/descontinuado)."""
        err_msg = str(exc).upper()
        return (
            "404" in err_msg
            or "NOT_FOUND" in err_msg
            or "NOT FOUND" in err_msg
            or "NOT SUPPORTED" in err_msg
        )

    @staticmethod
    def _is_retryable_transient_error(exc: Exception) -> bool:
        """
        Verifica se a exceção corresponde a um erro transitório de alta demanda ou limite de taxa
        (`503 UNAVAILABLE`, `429 RESOURCE_EXHAUSTED`, `500`, `502`, `504`, `OVERLOADED`, `TIMEOUT`).
        """
        err_msg = str(exc).upper()
        transient_tokens = (
            "503",
            "UNAVAILABLE",
            "HIGH DEMAND",
            "OVERLOADED",
            "429",
            "RESOURCE_EXHAUSTED",
            "RATE_LIMIT",
            "QUOTA",
            "500",
            "502",
            "504",
            "DEADLINE_EXCEEDED",
            "TIMEOUT",
            "CONNECTION",
            "INTERNAL",
        )
        return any(token in err_msg for token in transient_tokens)

    def _invoke_with_recursive_retry(
        self,
        prompt: str,
        candidates: List[str],
        candidate_idx: int = 0,
        attempt: int = 1,
        unlimited_retries: Optional[bool] = None,
        on_retry_callback: Optional[RetryCallbackType] = None,
        dynamic_discovery_done: bool = False,
    ) -> Any:
        """
        Executa a chamada ao modelo Gemini de forma **recursiva**:
        - Se ocorrer `HTTP 404 Not Found`, avança imediatamente para o próximo modelo da lista
          `candidates` via chamada recursiva.
        - Se ocorrer erro transitório (`503 UNAVAILABLE`, `429`, etc.) e (`is_unlimited` ou `attempt <= self.max_retries`):
          1. Sorteia um tempo aleatório entre `retry_delay_min_seconds` (5s) e `retry_delay_max_seconds` (10s).
          2. Aciona o callback (`on_retry_callback` ou `self.on_retry_callback`), passando `0` como
             `max_retries` quando estiver em modo ilimitado (`is_unlimited=True`).
          3. Aguarda o tempo sorteado e invoca recursivamente `_invoke_with_recursive_retry(..., attempt=attempt + 1)`.
        """
        active_callback = on_retry_callback or self.on_retry_callback
        is_unlimited = (
            self.unlimited_retries
            if unlimited_retries is None
            else bool(unlimited_retries)
        )
        current_model = candidates[min(candidate_idx, len(candidates) - 1)]
        max_label = "∞ (Ilimitado)" if is_unlimited else str(self.max_retries + 1)

        try:
            logger.info(
                "Enviando telemetria por fases para análise no modelo Gemini: %s (tentativa %d/%s)...",
                current_model,
                attempt,
                max_label,
            )
            if self.client is not None:
                response = self._invoke_modern_client(current_model, prompt)
            else:
                response = self.model.generate_content(prompt)

            self.model_name = current_model
            return response

        except Exception as exc:
            # Caso 1: Modelo não encontrado (HTTP 404) -> avança recursivamente para o próximo modelo candidato
            if self.client is not None and self._is_not_found_error(exc):
                logger.warning(
                    "Modelo '%s' indisponível na API v1beta (HTTP 404). "
                    "Alternando recursivamente para o próximo modelo candidato...",
                    current_model,
                )
                next_idx = candidate_idx + 1
                if next_idx >= len(candidates) and not dynamic_discovery_done:
                    dynamic_discovery_done = True
                    for d_model in self._discover_available_models():
                        if d_model not in candidates:
                            candidates.append(d_model)

                if next_idx < len(candidates):
                    return self._invoke_with_recursive_retry(
                        prompt=prompt,
                        candidates=candidates,
                        candidate_idx=next_idx,
                        attempt=attempt,
                        unlimited_retries=is_unlimited,
                        on_retry_callback=active_callback,
                        dynamic_discovery_done=dynamic_discovery_done,
                    )

                raise CognitiveEngineError(
                    f"Nenhum modelo Gemini compatível respondeu com sucesso (modelos testados: {candidates}). "
                    f"Último erro: {exc}"
                ) from exc

            # Caso 2: Sobrecarga temporária (503 UNAVAILABLE / 429 / 5xx) -> Jitter 5~10s + Callback + Recursão
            can_retry = is_unlimited or (attempt <= self.max_retries)
            if self._is_retryable_transient_error(exc) and can_retry:
                random_delay = self._compute_random_jitter_delay()
                effective_max = 0 if is_unlimited else self.max_retries
                retry_limit_str = "∞" if is_unlimited else str(self.max_retries)

                logger.warning(
                    "Erro transitório na API do Gemini (%s) no modelo '%s'. "
                    "Acionando callback e aguardando %.2fs (Jitter Aleatório 5~10s) "
                    "para retentativa recursiva (%d/%s)...",
                    exc,
                    current_model,
                    random_delay,
                    attempt,
                    retry_limit_str,
                )
                if active_callback is not None:
                    try:
                        active_callback(
                            attempt,
                            effective_max,
                            random_delay,
                            current_model,
                            exc,
                        )
                    except Exception as cb_exc:
                        logger.warning("Falha ao executar callback de retentativa: %s", cb_exc)

                time.sleep(random_delay)

                return self._invoke_with_recursive_retry(
                    prompt=prompt,
                    candidates=candidates,
                    candidate_idx=candidate_idx,
                    attempt=attempt + 1,
                    unlimited_retries=is_unlimited,
                    on_retry_callback=active_callback,
                    dynamic_discovery_done=dynamic_discovery_done,
                )

            raise CognitiveEngineError(
                f"Falha ao invocar a API do Google Gemini ({current_model}) após {attempt} tentativa(s): {exc}"
            ) from exc

    @staticmethod
    def _extract_response_text(response: Any) -> str:
        """Extrai blocos de texto não-pensamento (`thought != True`) da resposta do Gemini."""
        try:
            candidates = getattr(response, "candidates", None)
            if candidates and isinstance(candidates, (list, tuple)):
                first_cand = candidates[0]
                content = getattr(first_cand, "content", None)
                parts = getattr(content, "parts", None)
                if parts and isinstance(parts, (list, tuple)):
                    text_chunks: List[str] = []
                    for part in parts:
                        is_thought = getattr(part, "thought", False)
                        part_text = getattr(part, "text", None)
                        if not is_thought and isinstance(part_text, str) and part_text.strip():
                            text_chunks.append(part_text.strip())
                    if text_chunks:
                        return "\n\n".join(text_chunks).strip()
        except Exception:
            pass

        direct_text = getattr(response, "text", None)
        return str(direct_text).strip() if direct_text else ""

    def generate_tactical_report(
        self,
        filtered_payload: FilteredTelemetryPayload | str,
        on_retry_callback: Optional[RetryCallbackType] = None,
        unlimited_retries: Optional[bool] = None,
    ) -> str:
        """
        Envia o JSON otimizado e segmentado por fases (`PRE_15`, `MID_15_28`, `POST_28`)
        ao modelo Gemini com retentativa recursiva e intervalo aleatório entre 5 e 10 segundos.

        Args:
            filtered_payload: Instância `FilteredTelemetryPayload` ou string JSON otimizada.
            on_retry_callback: Callback opcional acionado a cada erro antes da espera aleatória.
            unlimited_retries: Se True, sobrescreve a configuração da instância para tentar indefinidamente.

        Returns:
            Texto em Markdown contendo o diagnóstico tático pós-partida.
        """
        json_content = (
            filtered_payload.compact_json
            if isinstance(filtered_payload, FilteredTelemetryPayload)
            else str(filtered_payload)
        )

        prompt = (
            "TELEMETRIA OTIMIZADA DA PARTIDA SEGMENTADA POR FASES (JSON):\n"
            f"{json_content}\n\n"
            "Com base APENAS nos dados acima (`phaseBreakdown` e `eventsByPhase`), gere IMEDIATAMENTE "
            "o Diagnóstico Tático Pós-Partida com exatamente 3 Planos de Ação numerados (1. Pré-15 min, "
            "2. 15~28 min, 3. Pós-28 min), sem listar eventos brutos antes:"
        )

        start_time = time.perf_counter()
        candidates = (
            self._build_candidate_models_chain()
            if self.client is not None
            else [self.model_name]
        )

        response = self._invoke_with_recursive_retry(
            prompt=prompt,
            candidates=candidates,
            candidate_idx=0,
            attempt=1,
            unlimited_retries=unlimited_retries,
            on_retry_callback=on_retry_callback,
        )

        elapsed = time.perf_counter() - start_time

        report_text = self._extract_response_text(response)
        if not report_text:
            raise CognitiveEngineError(
                "A API do Google Gemini retornou uma resposta vazia."
            )

        logger.info(
            "Inferência concluída pelo Gemini (modelo: %s) em %.2f segundos.",
            self.model_name,
            elapsed,
        )
        return report_text


# ============================================================================
# 4. ORQUESTRADOR PIPES AND FILTERS & INTERFACE CLI
# ============================================================================


def parse_riot_id(riot_id_input: str) -> Tuple[str, str]:
    """Valida e separa a entrada do utilizador no formato `NomeDoJogador#TAG` em `(game_name, tag_line)`."""
    cleaned = riot_id_input.strip()
    if not cleaned:
        raise ValueError("O Riot ID informado não pode ser vazio.")

    if "#" in cleaned:
        parts = cleaned.split("#", 1)
        game_name, tag_line = parts[0].strip(), parts[1].strip()
        if not game_name or not tag_line:
            raise ValueError(
                f"Formato inválido de Riot ID '{riot_id_input}'. Use o formato Nome#TAG (ex: Jogador#BR1)."
            )
        return game_name, tag_line

    return cleaned, "BR1"


class TacticalPipelineOrchestrator:
    """
    Orquestrador central no padrão arquitetural Pipes and Filters:
    [Filtro 1: Ingestão Riot API] -> [Filtro 2: Data Wrangling Pandas por Fases] -> [Filtro 3: Motor Cognitivo Gemini].
    """

    def __init__(
        self,
        riot_client: RiotAPIClient,
        data_wrangler: TelemetryDataWrangler,
        cognitive_analyzer: GeminiTacticalAnalyzer,
    ) -> None:
        self.riot_client = riot_client
        self.data_wrangler = data_wrangler
        self.cognitive_analyzer = cognitive_analyzer

    def run_for_match(
        self,
        puuid: str,
        match_id: str,
        on_retry_callback: Optional[RetryCallbackType] = None,
        unlimited_retries: Optional[bool] = None,
        save_logs: bool = False,
        logs_dir: str = "logs_telemetria",
        player_label: Optional[str] = None,
    ) -> Tuple[FilteredTelemetryPayload, str]:
        """Executa o pipeline a partir de um `match_id` específico já escolhido pelo utilizador."""
        pipeline_start = time.perf_counter()

        raw_timeline = self.riot_client.get_match_timeline(match_id)
        filtered_payload = self.data_wrangler.filter_timeline_payload(
            timeline_json=raw_timeline,
            target_puuid=puuid,
            only_target_wards=True,
        )
        tactical_report = self.cognitive_analyzer.generate_tactical_report(
            filtered_payload,
            on_retry_callback=on_retry_callback,
            unlimited_retries=unlimited_retries,
        )

        if save_logs:
            save_analysis_artifacts(
                filtered_payload=filtered_payload,
                tactical_report=tactical_report,
                raw_timeline=raw_timeline,
                output_dir=logs_dir,
                player_label=player_label,
            )

        total_elapsed = time.perf_counter() - pipeline_start
        logger.info(
            "Pipeline executado para a partida %s em %.2f segundos (Meta SMART: < 15.0s).",
            match_id,
            total_elapsed,
        )
        return filtered_payload, tactical_report

    def run_for_player(
        self,
        riot_id: str,
        match_id: Optional[str] = None,
        queue: Optional[int] = None,
        on_retry_callback: Optional[RetryCallbackType] = None,
        unlimited_retries: Optional[bool] = None,
        save_logs: bool = False,
        logs_dir: str = "logs_telemetria",
    ) -> Tuple[FilteredTelemetryPayload, str]:
        """Executa o fluxo completo ponta a ponta para um Riot ID informado."""
        game_name, tag_line = parse_riot_id(riot_id)
        puuid = self.riot_client.get_puuid_by_riot_id(game_name, tag_line)
        target_match_id = match_id or self.riot_client.get_latest_match_id(
            puuid, queue=queue
        )
        return self.run_for_match(
            puuid=puuid,
            match_id=target_match_id,
            on_retry_callback=on_retry_callback,
            unlimited_retries=unlimited_retries,
            save_logs=save_logs,
            logs_dir=logs_dir,
            player_label=f"{game_name}#{tag_line}",
        )


def main(argv: Optional[List[str]] = None) -> int:
    """Ponto de entrada CLI do Assistente Analítico Tático de League of Legends."""
    parser = argparse.ArgumentParser(
        description="PoC - Assistente Analítico Tático de League of Legends (Riot API + Gemini)"
    )
    parser.add_argument(
        "--riot-id",
        type=str,
        default=None,
        help="Riot ID do jogador no formato Nome#TAG (ex: 'LucasMidLaner#BR1').",
    )
    parser.add_argument(
        "--match-id",
        type=str,
        default=None,
        help="ID opcional da partida específica a ser analisada (ex: 'BR1_2983746512').",
    )
    parser.add_argument(
        "--queue",
        type=int,
        default=None,
        help="Filtro opcional de fila (ex: 420 para Solo/Duo, 440 para Flex).",
    )
    parser.add_argument(
        "--region",
        type=str,
        default="americas",
        help="Rota regional da Riot API (americas, europe, asia). Padrão: americas.",
    )
    parser.add_argument(
        "--unlimited-retries",
        action="store_true",
        help="Ativa recursão ilimitada nas chamadas ao Gemini (tenta a cada 5~10s até conseguir).",
    )
    parser.add_argument(
        "--save-logs",
        action="store_true",
        help="Salva o JSON filtrado, o JSON bruto e o relatório em ./logs_telemetria/ para auditoria e reuso.",
    )
    args = parser.parse_args(argv)

    riot_id = args.riot_id
    if not riot_id:
        try:
            riot_id = input(
                "Digite o Riot ID do jogador (ex: LucasMidLaner#BR1): "
            ).strip()
        except EOFError:
            print("Erro: Nenhum Riot ID foi fornecido na entrada padrão.", file=sys.stderr)
            return 1

    def cli_retry_callback(
        attempt: int,
        max_retries: int,
        delay: float,
        model_id: str,
        error: Exception,
    ) -> None:
        """Callback padrão de terminal acionado a cada retentativa recursiva do Gemini."""
        limit_str = "∞ (Ilimitado)" if max_retries == 0 else str(max_retries)
        print(
            f"[CALLBACK GEMINI] Sobrecarga detectada em '{model_id}' ({error}). "
            f"Nova tentativa recursiva {attempt}/{limit_str} em {delay:.2f} segundos (Jitter 5~10s)...",
            file=sys.stderr,
        )

    try:
        riot_client = RiotAPIClient(regional_routing=args.region)
        wrangler = TelemetryDataWrangler()
        analyzer = GeminiTacticalAnalyzer(
            retry_delay_min_seconds=5.0,
            retry_delay_max_seconds=10.0,
            unlimited_retries=args.unlimited_retries,
            on_retry_callback=cli_retry_callback,
        )
        orchestrator = TacticalPipelineOrchestrator(
            riot_client=riot_client,
            data_wrangler=wrangler,
            cognitive_analyzer=analyzer,
        )

        filtered_data, report = orchestrator.run_for_player(
            riot_id=riot_id,
            match_id=args.match_id,
            queue=args.queue,
            unlimited_retries=args.unlimited_retries,
            save_logs=args.save_logs,
        )

        print("\n" + "=" * 78)
        print("RELATÓRIO TÁTICO PÓS-PARTIDA - ASSISTENTE ANALÍTICO (LEAGUE OF LEGENDS)")
        print("=" * 78)
        print(
            f"Partida: {filtered_data.match_id} | "
            f"Redução de Payload (Data Wrangling): {filtered_data.reduction_percentage:.2f}% "
            f"({filtered_data.raw_size_bytes} B -> {filtered_data.filtered_size_bytes} B)"
        )
        print("-" * 78)
        print(report)
        print("=" * 78 + "\n")
        return 0

    except Exception as exc:
        logger.error("Falha na execução do pipeline: %s", exc)
        print(f"\n[ERRO] Não foi possível concluir a análise tática: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
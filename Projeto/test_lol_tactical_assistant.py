"""
Suíte de Testes Unitários e de Integração Local (TDD / Pytest) para a PoC do
Assistente Analítico Tático de League of Legends.

Utiliza `pytest` (com fixtures) e `unittest.mock` para simular de forma 100% determinística:
1. O consumo dos endpoints da Riot Games API (Account-v1, Match-v5, Timeline-v5)
   no "caminho feliz" (HTTP 200 OK), incluindo a listagem de resumos de partidas
   recentes (`get_recent_matches_summaries`) com filtragem automática de ARAM (`queueId=450`).
2. O tratamento rigoroso de Rate Limit (HTTP 429) com Exponential Backoff na Riot API.
3. O filtro de Data Wrangling em Pandas/JSON, validando:
   - Retenção exclusiva dos 5 eventos críticos (`CHAMPION_KILL`, `WARD_PLACED`, `WARD_KILL`,
     `ELITE_MONSTER_KILL`, `BUILDING_KILL`).
   - Segmentação temporal precisa entre `PRE_15` (<15m), `MID_15_28` (15~28m) e `POST_28` (>28m),
     incluindo cálculo de métricas por fase (`phase_breakdown`) e amostragem estratificada (`eventsByPhase`).
   - Redução de tamanho do payload superior a 80% (Meta SMART do DAS).
4. O Motor Cognitivo (Google Gemini API via novo SDK `google-genai`), incluindo:
   - O mecanismo de **auto-descoberta e fallback automático** quando um modelo retorna `HTTP 404 Not Found`.
   - O mecanismo de **retentativa recursiva com Jitter Aleatório (entre 5 e 10 segundos)** e
     modo de **Recursão Ilimitada (`unlimited_retries=True`)** quando a API do Gemini retorna `503 UNAVAILABLE`.
5. A persistência de arquivos e logs (`save_analysis_artifacts`) para auditoria e reuso.
6. O fluxo completo do Orquestrador (`TacticalPipelineOrchestrator` e CLI `main`).
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any, Callable, Dict, Generator, List, Tuple
from unittest.mock import MagicMock, patch

try:
    import pytest
except ImportError:

    class _PytestFallback:
        """Fallback leve para decoradores `@pytest.fixture` caso executado via `unittest` puro."""

        @staticmethod
        def fixture(func: Callable[..., Any]) -> Callable[..., Any]:
            return func

    pytest = _PytestFallback()  # type: ignore[assignment]

# Garante que o diretório do módulo principal esteja no sys.path
CURRENT_DIR = Path(__file__).resolve().parent
if str(CURRENT_DIR) not in sys.path:
    sys.path.insert(0, str(CURRENT_DIR))

import lol_tactical_assistant as poc
from lol_tactical_assistant import (
    CRITICAL_MACRO_EVENTS,
    PHASE_MID_15_28,
    PHASE_POST_28,
    PHASE_PRE_15,
    SYSTEM_PROMPT_FEW_SHOT,
    DataWranglingError,
    GeminiTacticalAnalyzer,
    RiotAPIClient,
    RiotRateLimitError,
    TacticalPipelineOrchestrator,
    TelemetryDataWrangler,
    classify_game_phase,
    main,
    parse_riot_id,
    save_analysis_artifacts,
)


# ============================================================================
# FIXTURES E GERADORES DE PAYLOAD REALISTA (TIMELINE-V5 MASSIVO DE 33 MINUTOS)
# ============================================================================


def build_realistic_massive_timeline_payload(
    match_id: str = "BR1_2983746512",
    target_puuid: str = "puuid-lucas-midlaner-003",
) -> Dict[str, Any]:
    """
    Constrói um payload JSON realista do endpoint `/lol/match/v5/matches/{matchId}/timeline`
    contendo 34 frames (0 a 33 minutos de partida, cobrindo `PRE_15`, `MID_15_28` e `POST_28`),
    `participantFrames` detalhados para os 10 jogadores e centenas de eventos de ruído intercalados
    com os 5 eventos críticos distribuídos nas 3 fases do jogo.
    """
    participants_meta = [f"puuid-player-{i:03d}" for i in range(1, 11)]
    participants_meta[2] = target_puuid  # ParticipantId = 3

    participants_info = [
        {"participantId": i, "puuid": participants_meta[i - 1]}
        for i in range(1, 11)
    ]

    frames: List[Dict[str, Any]] = []
    for minute in range(34):
        timestamp_ms = minute * 60000
        participant_frames: Dict[str, Any] = {}
        for p_id in range(1, 11):
            participant_frames[str(p_id)] = {
                "participantId": p_id,
                "currentGold": 500 + (minute * 120),
                "totalGold": 500 + (minute * 380),
                "level": min(18, 1 + (minute // 2)),
                "xp": minute * 450,
                "minionsKilled": minute * 6,
                "jungleMinionsKilled": minute * 1,
                "position": {"x": 1500 + (p_id * 800), "y": 1500 + (p_id * 800)},
                "championStats": {
                    "abilityHaste": 20,
                    "abilityPower": 180,
                    "armor": 75,
                    "armorPen": 0,
                    "attackDamage": 110,
                    "attackSpeed": 125,
                    "bonusArmorPenPercent": 0,
                    "bonusMagicPenPercent": 0,
                    "ccReduction": 0,
                    "cooldownReduction": 15,
                    "health": 1850,
                    "healthMax": 2100,
                    "healthRegen": 15,
                    "lifesteal": 0,
                    "magicPen": 18,
                    "magicResist": 52,
                    "movementSpeed": 385,
                    "omnivamp": 0,
                    "physicalVamp": 0,
                    "power": 900,
                    "powerMax": 1200,
                    "powerRegen": 25,
                    "spellVamp": 0,
                },
                "damageStats": {
                    "magicDamageDone": minute * 950,
                    "magicDamageDoneToChampions": minute * 420,
                    "magicDamageTaken": minute * 390,
                    "physicalDamageDone": minute * 600,
                    "physicalDamageDoneToChampions": minute * 150,
                    "physicalDamageTaken": minute * 410,
                    "totalDamageDone": minute * 1550,
                    "totalDamageDoneToChampions": minute * 570,
                    "totalDamageTaken": minute * 800,
                    "trueDamageDone": minute * 80,
                    "trueDamageDoneToChampions": minute * 30,
                    "trueDamageTaken": minute * 40,
                },
            }

        frame_events: List[Dict[str, Any]] = []
        for p_id in range(1, 11):
            frame_events.append(
                {
                    "timestamp": timestamp_ms + 1500,
                    "type": "ITEM_PURCHASED",
                    "participantId": p_id,
                    "itemId": 1056 + (minute % 15),
                }
            )
            frame_events.append(
                {
                    "timestamp": timestamp_ms + 3000,
                    "type": "SKILL_LEVEL_UP",
                    "participantId": p_id,
                    "skillSlot": (minute % 4) + 1,
                    "levelUpType": "NORMAL",
                }
            )

        if minute == 4:
            frame_events.append(
                {
                    "timestamp": 245000,
                    "type": "WARD_PLACED",
                    "creatorId": 3,
                    "wardType": "YELLOW_TRINKET",
                    "position": {"x": 6500, "y": 8200},
                }
            )
        elif minute == 8:
            frame_events.append(
                {
                    "timestamp": 495000,
                    "type": "CHAMPION_KILL",
                    "killerId": 3,
                    "victimId": 8,
                    "assistingParticipantIds": [2],
                    "position": {"x": 7420, "y": 7380},
                    "bounty": 300,
                }
            )
        elif minute == 11:
            frame_events.append(
                {
                    "timestamp": 665000,
                    "type": "ELITE_MONSTER_KILL",
                    "killerId": 2,
                    "killerTeamId": 100,
                    "assistingParticipantIds": [3, 4, 5],
                    "monsterType": "DRAGON",
                    "monsterSubType": "HEXTECH_DRAGON",
                    "position": {"x": 9866, "y": 4414},
                }
            )
        elif minute == 14:
            frame_events.append(
                {
                    "timestamp": 850000,
                    "type": "WARD_KILL",
                    "killerId": 3,
                    "wardType": "CONTROL_WARD",
                    "position": {"x": 8100, "y": 6400},
                }
            )
        elif minute == 17:
            frame_events.append(
                {
                    "timestamp": 1020000,
                    "type": "BUILDING_KILL",
                    "killerId": 3,
                    "assistingParticipantIds": [2],
                    "teamId": 200,
                    "buildingType": "TOWER_BUILDING",
                    "towerType": "OUTER_TURRET",
                    "laneType": "MID_LANE",
                    "position": {"x": 8955, "y": 8510},
                }
            )
        elif minute == 23:
            frame_events.append(
                {
                    "timestamp": 1380000,
                    "type": "CHAMPION_KILL",
                    "killerId": 8,
                    "victimId": 3,
                    "assistingParticipantIds": [6, 7],
                    "position": {"x": 10500, "y": 5200},
                }
            )
        elif minute == 30:
            frame_events.append(
                {
                    "timestamp": 1815000,
                    "type": "ELITE_MONSTER_KILL",
                    "killerId": 7,
                    "killerTeamId": 200,
                    "assistingParticipantIds": [6, 8, 9, 10],
                    "monsterType": "BARON_NASHOR",
                    "position": {"x": 5007, "y": 10471},
                }
            )

        frames.append(
            {
                "timestamp": timestamp_ms,
                "participantFrames": participant_frames,
                "events": frame_events,
            }
        )

    return {
        "metadata": {
            "dataVersion": "2",
            "matchId": match_id,
            "participants": participants_meta,
        },
        "info": {
            "frameInterval": 60000,
            "gameId": 2983746512,
            "participants": participants_info,
            "frames": frames,
        },
    }


MOCK_GEMINI_RESPONSE_TEXT: str = (
    "## Diagnóstico Tático Pós-Partida por Fases (Partida: BR1_2983746512 | Participante #3)\n"
    "**Resumo de Macrogame:** GPM: 395.2 | CS/min: 7.0 | Wards (Colocadas/Destruídas): 1/1 | KP%: 100.0% | Objetivos Neutros: 1\n\n"
    "1. **[Plano de Ação 1 - Pré-15 min (Early Game / Fase de Rotas)]:** Você garantiu abate aos 8.25 min `(x: 7420, y: 7380)` e rotacionou para o Dragão Hextech aos 11.08 min `(x: 9866, y: 4414)`, mas colocou apenas 1 sentinela (`wardsPlaced: 1`). **Ação para o próximo jogo:** Posicione sentinelas no rio aos 3:30 e 7:00 para proteger sua pressão na rota.\n"
    "2. **[Plano de Ação 2 - 15~28 min (Mid Game / Rotações e Objetivos)]:** Você converteu a vantagem na torre do meio aos 17.0 min `(x: 8955, y: 8510)`, porém sofreu pickoff isolado aos 23.0 min `(x: 10500, y: 5200)` com 0 sentinelas posicionadas na janela (`wardsPlaced: 0`). **Ação para o próximo jogo:** Não avance além do rio nas rotas laterais sem visão profunda.\n"
    "3. **[Plano de Ação 3 - Pós-28 min (Late Game / Decisão de Partida)]:** Aos 30.25 min `(x: 5007, y: 10471)`, a equipe adversária conquistou o Barão Nashor sem contestação (`enemyObjectivesUncontested: 1`). **Ação para o próximo jogo:** A partir dos 28 minutos, estabeleça visão no covil do Barão 60 segundos antes e agrupe com sua equipe."
)


@pytest.fixture
def mock_env_keys() -> Generator[None, None, None]:
    """Fixture Pytest que injeta variáveis de ambiente simuladas (`RIOT_API_KEY` e `GEMINI_API_KEY`)."""
    with patch.dict(
        os.environ,
        {
            "RIOT_API_KEY": "RGAPI-TEST-MOCK-KEY-0001",
            "GEMINI_API_KEY": "AIzaSyTestMockGeminiKey0001",
        },
    ):
        yield


@pytest.fixture
def massive_timeline_payload() -> Dict[str, Any]:
    """Fixture Pytest que retorna um payload realista completo da Timeline-v5 (~370 KB)."""
    return build_realistic_massive_timeline_payload()


# ============================================================================
# SUÍTE DE TESTES (COMPATÍVEL COM PYTEST E UNITTEST)
# ============================================================================


class TestLoLTacticalAssistantPoC(unittest.TestCase):
    """
    Suíte completa de testes automatizados (TDD) cobrindo Ingestão, Filtro de Partidas (Anti-ARAM),
    Data Wrangling com Segmentação por Fases (`PRE_15`, `MID_15_28`, `POST_28`), Motor Cognitivo
    (incluindo Jitter Aleatório de 5~10s, Recursão Ilimitada e Callback em erro 503), Salvamento
    de Logs e Orquestração CLI.
    """

    def setUp(self) -> None:
        self.env_patcher = patch.dict(
            os.environ,
            {
                "RIOT_API_KEY": "RGAPI-TEST-MOCK-KEY-0001",
                "GEMINI_API_KEY": "AIzaSyTestMockGeminiKey0001",
            },
        )
        self.env_patcher.start()

    def tearDown(self) -> None:
        self.env_patcher.stop()

    def test_riot_api_happy_path_account_match_and_timeline(self) -> None:
        """Verifica o Caminho Feliz (HTTP 200 OK) nos endpoints Account-v1, Match-v5 e Timeline-v5."""
        mock_session = MagicMock()
        client = RiotAPIClient(session=mock_session, base_backoff_seconds=0.01)

        resp_account = MagicMock(status_code=200)
        resp_account.json.return_value = {
            "puuid": "puuid-lucas-midlaner-003",
            "gameName": "LucasMidLaner",
            "tagLine": "BR1",
        }

        resp_matches = MagicMock(status_code=200)
        resp_matches.json.return_value = ["BR1_2983746512"]

        sample_timeline = build_realistic_massive_timeline_payload()
        resp_timeline = MagicMock(status_code=200)
        resp_timeline.json.return_value = sample_timeline

        mock_session.get.side_effect = [resp_account, resp_matches, resp_timeline]

        puuid = client.get_puuid_by_riot_id("LucasMidLaner", "BR1")
        self.assertEqual(puuid, "puuid-lucas-midlaner-003")

        latest_match = client.get_latest_match_id(puuid)
        self.assertEqual(latest_match, "BR1_2983746512")

        timeline = client.get_match_timeline(latest_match)
        self.assertEqual(timeline["metadata"]["matchId"], "BR1_2983746512")
        self.assertEqual(mock_session.get.call_count, 3)

    def test_get_recent_matches_summaries_excludes_aram_by_default(self) -> None:
        """Verifica se `get_recent_matches_summaries` filtra partidas de ARAM (`queueId=450`)."""
        mock_session = MagicMock()
        client = RiotAPIClient(session=mock_session, base_backoff_seconds=0.01)

        resp_ids = MagicMock(status_code=200)
        resp_ids.json.return_value = ["BR1_ARAM_001", "BR1_SOLOQ_002"]

        resp_aram_details = MagicMock(status_code=200)
        resp_aram_details.json.return_value = {
            "info": {
                "queueId": 450,
                "gameMode": "ARAM",
                "gameDuration": 1116,
                "gameStartTimestamp": 1730240000000,
                "participants": [
                    {
                        "puuid": "puuid-lucas-midlaner-003",
                        "championName": "Karma",
                        "teamPosition": "",
                        "kills": 6,
                        "deaths": 8,
                        "assists": 24,
                        "win": True,
                    }
                ],
            }
        }

        resp_soloq_details = MagicMock(status_code=200)
        resp_soloq_details.json.return_value = {
            "info": {
                "queueId": 420,
                "gameMode": "CLASSIC",
                "gameDuration": 1830,
                "gameStartTimestamp": 1730245000000,
                "participants": [
                    {
                        "puuid": "puuid-lucas-midlaner-003",
                        "championName": "Orianna",
                        "teamPosition": "MIDDLE",
                        "kills": 8,
                        "deaths": 2,
                        "assists": 11,
                        "win": True,
                    }
                ],
            }
        }

        mock_session.get.side_effect = [
            resp_ids,
            resp_aram_details,
            resp_soloq_details,
        ]

        summaries = client.get_recent_matches_summaries(
            puuid="puuid-lucas-midlaner-003",
            count=2,
            exclude_aram=True,
        )

        self.assertEqual(len(summaries), 1)
        self.assertEqual(summaries[0].match_id, "BR1_SOLOQ_002")
        self.assertEqual(summaries[0].champion_name, "Orianna")

    @patch("lol_tactical_assistant.time.sleep")
    def test_riot_api_rate_limit_429_recovery_with_exponential_backoff(
        self, mock_sleep: MagicMock
    ) -> None:
        """Simula duas respostas HTTP 429 seguidas de 200 OK com Exponential Backoff."""
        mock_session = MagicMock()
        client = RiotAPIClient(
            session=mock_session, max_retries=3, base_backoff_seconds=1.0
        )

        resp_429_first = MagicMock(status_code=429, headers={"Retry-After": "2"})
        resp_429_second = MagicMock(status_code=429, headers={})
        resp_200_ok = MagicMock(status_code=200)
        resp_200_ok.json.return_value = {"puuid": "puuid-recovered-after-429"}

        mock_session.get.side_effect = [
            resp_429_first,
            resp_429_second,
            resp_200_ok,
        ]

        puuid = client.get_puuid_by_riot_id("BrendonArquiteto", "BR1")
        self.assertEqual(puuid, "puuid-recovered-after-429")
        self.assertEqual(mock_session.get.call_count, 3)
        self.assertEqual(mock_sleep.call_count, 2)

    @patch("lol_tactical_assistant.time.sleep")
    def test_riot_api_rate_limit_429_exhaustion_raises_error(
        self, mock_sleep: MagicMock
    ) -> None:
        """Simula bloqueio contínuo por Rate Limit (HTTP 429) até esgotar `max_retries`."""
        mock_session = MagicMock()
        client = RiotAPIClient(
            session=mock_session, max_retries=2, base_backoff_seconds=0.5
        )

        resp_429 = MagicMock(status_code=429, headers={"Retry-After": "1"})
        mock_session.get.return_value = resp_429

        with self.assertRaises(RiotRateLimitError) as ctx:
            client.get_match_timeline("BR1_999999999")

        self.assertEqual(ctx.exception.status_code, 429)
        self.assertEqual(mock_session.get.call_count, 3)

    def test_data_wrangling_phase_segmentation_pre15_mid15_28_and_post28(
        self,
    ) -> None:
        """
        Verifica se `TelemetryDataWrangler` classifica os eventos em `PRE_15`, `MID_15_28` e `POST_28`,
        calcula `phase_breakdown` e mantém redução superior a 80%.
        """
        self.assertEqual(classify_game_phase(0.0), PHASE_PRE_15)
        self.assertEqual(classify_game_phase(14.99), PHASE_PRE_15)
        self.assertEqual(classify_game_phase(15.0), PHASE_MID_15_28)
        self.assertEqual(classify_game_phase(28.0), PHASE_MID_15_28)
        self.assertEqual(classify_game_phase(28.01), PHASE_POST_28)

        raw_timeline = build_realistic_massive_timeline_payload()
        wrangler = TelemetryDataWrangler()

        filtered = wrangler.filter_timeline_payload(
            timeline_json=raw_timeline,
            target_puuid="puuid-lucas-midlaner-003",
            only_target_wards=True,
        )

        df = filtered.events_dataframe
        self.assertFalse(df.empty)
        self.assertIn("game_phase", df.columns)
        self.assertEqual(
            set(df["game_phase"].unique()),
            {PHASE_PRE_15, PHASE_MID_15_28, PHASE_POST_28},
        )

        pb = filtered.phase_breakdown
        self.assertTrue(pb[PHASE_PRE_15]["activeInMatch"])
        self.assertTrue(pb[PHASE_MID_15_28]["activeInMatch"])
        self.assertTrue(pb[PHASE_POST_28]["activeInMatch"])

        parsed_compact = json.loads(filtered.compact_json)
        self.assertIn("phaseBreakdown", parsed_compact)
        self.assertIn("eventsByPhase", parsed_compact)
        self.assertGreaterEqual(filtered.reduction_percentage, 80.0)

    def test_save_analysis_artifacts_writes_filtered_json_report_and_raw_timeline(
        self,
    ) -> None:
        """
        Verifica se `save_analysis_artifacts` grava em disco o arquivo JSON filtrado (`pretty_json`),
        o relatório tático em Markdown e o JSON bruto original para verificação e reuso futuro.
        """
        raw_timeline = build_realistic_massive_timeline_payload()
        filtered = TelemetryDataWrangler().filter_timeline_payload(
            raw_timeline, target_puuid="puuid-lucas-midlaner-003"
        )

        with tempfile.TemporaryDirectory() as tmp_dir:
            saved = save_analysis_artifacts(
                filtered_payload=filtered,
                tactical_report=MOCK_GEMINI_RESPONSE_TEXT,
                raw_timeline=raw_timeline,
                output_dir=tmp_dir,
                player_label="Karla Mono Karma#777",
            )

            self.assertTrue(Path(saved.filtered_json_path).is_file())
            self.assertIsNotNone(saved.report_markdown_path)
            self.assertTrue(Path(saved.report_markdown_path or "").is_file())
            self.assertIsNotNone(saved.raw_timeline_json_path)
            self.assertTrue(Path(saved.raw_timeline_json_path or "").is_file())

            reloaded = json.loads(
                Path(saved.filtered_json_path).read_text(encoding="utf-8")
            )
            self.assertEqual(reloaded["matchId"], "BR1_2983746512")
            self.assertIn("phaseBreakdown", reloaded)

    def test_data_wrangling_invalid_payload_raises_error(self) -> None:
        """Garante que um payload JSON corrompido sem a chave 'info' levanta `DataWranglingError`."""
        wrangler = TelemetryDataWrangler()
        with self.assertRaises(DataWranglingError):
            wrangler.extract_critical_events_df({"metadata": {}})

    def test_cognitive_module_modern_google_genai_sdk_and_few_shot_prompt(self) -> None:
        """
        Verifica se o `GeminiTacticalAnalyzer` utiliza o novo SDK oficial `google-genai`,
        injeta o System Prompt orientado às 3 fases (`Pré-15`, `15~28`, `Pós-28`) e retorna
        os 3 Planos de Ação.
        """
        mock_modern_genai = MagicMock(spec=["Client"])
        mock_client_instance = MagicMock()
        mock_response = MagicMock(text=MOCK_GEMINI_RESPONSE_TEXT)
        mock_client_instance.models.generate_content.return_value = mock_response
        mock_modern_genai.Client.return_value = mock_client_instance

        with (
            patch.object(poc, "genai", mock_modern_genai),
            patch.object(poc, "_USING_NEW_GENAI_SDK", True),
            patch.object(poc, "genai_types", None),
        ):
            analyzer = GeminiTacticalAnalyzer(model_name="gemini-flash-latest")
            raw_timeline = build_realistic_massive_timeline_payload()
            filtered = TelemetryDataWrangler().filter_timeline_payload(
                raw_timeline, target_puuid="puuid-lucas-midlaner-003"
            )

            report = analyzer.generate_tactical_report(filtered)

            mock_modern_genai.Client.assert_called_once_with(
                api_key="AIzaSyTestMockGeminiKey0001"
            )
            _, kwargs = mock_client_instance.models.generate_content.call_args
            self.assertEqual(kwargs["model"], "gemini-flash-latest")
            self.assertEqual(
                kwargs["config"]["system_instruction"], SYSTEM_PROMPT_FEW_SHOT
            )
            self.assertIn("Plano de Ação 1 - Pré-15 min", report)
            self.assertIn("Plano de Ação 2 - 15~28 min", report)
            self.assertIn("Plano de Ação 3 - Pós-28 min", report)

    @patch("lol_tactical_assistant.time.sleep")
    def test_cognitive_module_503_random_jitter_5_to_10s_and_unlimited_recursion(
        self, mock_sleep: MagicMock
    ) -> None:
        """
        Valida que:
        1. Em caso de `503 UNAVAILABLE`, o atraso entre retentativas é um valor aleatório
           estritamente no intervalo `[5.0, 10.0]` segundos (evitando padrão fixo de DDoS).
        2. Quando `unlimited_retries=True` está ativado, o sistema continua tentando recursivamente
           mesmo além de `max_retries=2` (ex: sucede na 5ª chamada após 4 falhas 503 seguidas),
           passando `max_retries=0` no callback para indicar modo ilimitado.
        """
        mock_modern_genai = MagicMock(spec=["Client"])
        mock_client_instance = MagicMock()

        error_503 = Exception(
            "503 UNAVAILABLE. {'error': {'code': 503, 'message': "
            "'This model is currently experiencing high demand.', 'status': 'UNAVAILABLE'}}"
        )

        # Simula 4 falhas 503 consecutivas seguidas de sucesso na 5ª tentativa (mesmo com max_retries=2)
        mock_client_instance.models.generate_content.side_effect = [
            error_503,
            error_503,
            error_503,
            error_503,
            MagicMock(text=MOCK_GEMINI_RESPONSE_TEXT),
        ]
        mock_modern_genai.Client.return_value = mock_client_instance

        callback_events: List[Tuple[int, int, float, str]] = []

        def custom_retry_callback(
            attempt: int,
            max_retries: int,
            delay: float,
            model_id: str,
            err: Exception,
        ) -> None:
            callback_events.append((attempt, max_retries, delay, model_id))

        with (
            patch.object(poc, "genai", mock_modern_genai),
            patch.object(poc, "_USING_NEW_GENAI_SDK", True),
            patch.object(poc, "genai_types", None),
        ):
            analyzer = GeminiTacticalAnalyzer(
                model_name="gemini-flash-latest",
                max_retries=2,
                retry_delay_min_seconds=5.0,
                retry_delay_max_seconds=10.0,
                unlimited_retries=True,
            )
            report = analyzer.generate_tactical_report(
                '{"matchId":"BR1_3293901320"}',
                on_retry_callback=custom_retry_callback,
            )

            self.assertIn("Plano de Ação 1", report)
            self.assertEqual(
                mock_client_instance.models.generate_content.call_count, 5
            )
            self.assertEqual(mock_sleep.call_count, 4)
            self.assertEqual(len(callback_events), 4)

            for idx, (att, max_r, delay_val, model_used) in enumerate(
                callback_events, start=1
            ):
                self.assertEqual(att, idx)
                self.assertEqual(max_r, 0)  # 0 sinaliza modo ilimitado (∞)
                self.assertGreaterEqual(delay_val, 5.0)
                self.assertLessEqual(delay_val, 10.0)
                self.assertEqual(model_used, "gemini-flash-latest")

    def test_cognitive_module_404_model_auto_discovery_fallback(self) -> None:
        """Simula o erro `HTTP/1.1 404 Not Found` e verifica o fallback recursivo para `gemini-flash-latest`."""
        mock_modern_genai = MagicMock(spec=["Client"])
        mock_client_instance = MagicMock()

        mock_client_instance.models.generate_content.side_effect = [
            Exception(
                "404 NOT_FOUND: models/gemini-2.5-flash is not found for API version v1beta"
            ),
            MagicMock(text=MOCK_GEMINI_RESPONSE_TEXT),
        ]
        mock_modern_genai.Client.return_value = mock_client_instance

        with (
            patch.object(poc, "genai", mock_modern_genai),
            patch.object(poc, "_USING_NEW_GENAI_SDK", True),
            patch.object(poc, "genai_types", None),
        ):
            analyzer = GeminiTacticalAnalyzer(model_name="gemini-2.5-flash")
            report = analyzer.generate_tactical_report('{"matchId":"BR1_3297869082"}')

            self.assertIn("Plano de Ação 1", report)
            self.assertEqual(analyzer.model_name, "gemini-flash-latest")
            self.assertEqual(
                mock_client_instance.models.generate_content.call_count, 2
            )

    def test_orchestrator_end_to_end_pipeline_and_cli_main(self) -> None:
        """Testa o fluxo completo `TacticalPipelineOrchestrator` e CLI `main`."""
        mock_session = MagicMock()
        resp_account = MagicMock(status_code=200)
        resp_account.json.return_value = {"puuid": "puuid-lucas-midlaner-003"}
        resp_matches = MagicMock(status_code=200)
        resp_matches.json.return_value = ["BR1_2983746512"]
        resp_timeline = MagicMock(status_code=200)
        resp_timeline.json.return_value = build_realistic_massive_timeline_payload()
        mock_session.get.side_effect = [resp_account, resp_matches, resp_timeline]

        riot_client = RiotAPIClient(session=mock_session)
        wrangler = TelemetryDataWrangler()

        mock_modern_genai = MagicMock(spec=["Client"])
        mock_client_instance = MagicMock()
        mock_client_instance.models.generate_content.return_value = MagicMock(
            text=MOCK_GEMINI_RESPONSE_TEXT
        )
        mock_modern_genai.Client.return_value = mock_client_instance

        with (
            patch.object(poc, "genai", mock_modern_genai),
            patch.object(poc, "_USING_NEW_GENAI_SDK", True),
            patch.object(poc, "genai_types", None),
        ):
            analyzer = GeminiTacticalAnalyzer()
            orchestrator = TacticalPipelineOrchestrator(
                riot_client=riot_client,
                data_wrangler=wrangler,
                cognitive_analyzer=analyzer,
            )

            filtered_payload, report = orchestrator.run_for_player(
                "LucasMidLaner#BR1"
            )

            self.assertEqual(filtered_payload.match_id, "BR1_2983746512")
            self.assertGreaterEqual(filtered_payload.reduction_percentage, 80.0)
            self.assertIn("Diagnóstico Tático Pós-Partida", report)

        mock_session.get.side_effect = [resp_account, resp_timeline]
        with (
            patch(
                "lol_tactical_assistant.requests.Session", return_value=mock_session
            ),
            patch.object(poc, "genai", mock_modern_genai),
            patch.object(poc, "_USING_NEW_GENAI_SDK", True),
            patch.object(poc, "genai_types", None),
        ):
            exit_code = main(
                [
                    "--riot-id",
                    "LucasMidLaner#BR1",
                    "--match-id",
                    "BR1_2983746512",
                    "--unlimited-retries",
                ]
            )
            self.assertEqual(exit_code, 0)

    def test_parse_riot_id_formats(self) -> None:
        """Valida o parser de Riot ID com tag explícita, tag implícita e entradas inválidas."""
        self.assertEqual(parse_riot_id("LucasMidLaner#BR1"), ("LucasMidLaner", "BR1"))
        self.assertEqual(parse_riot_id("JogadorSemTag"), ("JogadorSemTag", "BR1"))
        with self.assertRaises(ValueError):
            parse_riot_id("   ")
        with self.assertRaises(ValueError):
            parse_riot_id("NomeSemTagValida#")


if __name__ == "__main__":
    unittest.main(verbosity=2)
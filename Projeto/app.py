"""
Camada de Apresentação (View - MVC) em Streamlit para a Prova de Conceito (PoC)
do Assistente Analítico Tático de League of Legends.

Arquitetura: Model-View-Controller (MVC) Simplificado
- Model / Services: `lol_tactical_assistant.py` (RiotAPIClient, TelemetryDataWrangler,
  GeminiTacticalAnalyzer, FilteredTelemetryPayload, MatchMetadataSummary, save_analysis_artifacts).
- Controller: Funções coordenadoras (`fetch_player_matches_flow` e `analyze_selected_match_flow`),
  que delegam exclusivamente ao backend e injetam um **Callback Visual de Retentativa**
  (`on_gemini_retry_ui_callback`) com **Jitter Aleatório (5 a 10 segundos)** e suporte a
  **Recursão Ilimitada**, além de persistência/download dos arquivos para auditoria e reuso.
- View: Este módulo (`app.py`).
"""

from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
import streamlit as st

from lol_tactical_assistant import (
    GAME_PHASE_LABELS,
    GAME_PHASES_ORDER,
    PHASE_MID_15_28,
    PHASE_POST_28,
    PHASE_PRE_15,
    CognitiveEngineError,
    DataWranglingError,
    FilteredTelemetryPayload,
    GeminiTacticalAnalyzer,
    MatchMetadataSummary,
    RiotAPIClient,
    RiotAPIError,
    RiotRateLimitError,
    SavedArtifactsResult,
    TelemetryDataWrangler,
    parse_riot_id,
    save_analysis_artifacts,
)

# Opções de filtro de fila na barra lateral para evitar partidas de ARAM
QUEUE_FILTER_OPTIONS: Dict[str, Tuple[Optional[int], bool]] = {
    "Summoner's Rift 5v5 (Ignorar ARAM)": (None, True),
    "Apenas Ranqueada Solo/Duo (Fila 420)": (420, True),
    "Apenas Ranqueada Flex (Fila 440)": (440, True),
    "Apenas Normal Alternada (Fila 400)": (400, True),
    "Todas as Partidas (Incluir ARAM)": (None, False),
}


# ============================================================================
# CONFIGURAÇÃO DA PÁGINA E CABEÇALHO (VIEW)
# ============================================================================


def configure_page() -> None:
    """Configura os metadados e o layout da página no Streamlit."""
    st.set_page_config(
        page_title="Assistente Tático de eSports - IA",
        page_icon="🎮",
        layout="wide",
        initial_sidebar_state="expanded",
    )


def render_header() -> None:
    """Renderiza o cabeçalho principal e o contexto da ferramenta para a Persona do jogador."""
    st.title("🎮 Assistente Tático de eSports - IA")
    st.markdown(
        "**Diagnóstico Pós-Partida Automatizado por Fases do Jogo (`Pré-15`, `15~28` e `Pós-28 min`)**\n\n"
        "Esta ferramenta extrai a telemetria oficial das suas partidas em **Summoner's Rift**, segmenta "
        "seu desempenho entre **Early Game (0–15m)**, **Mid Game (15–28m)** e **Late Game (28m+)** e utiliza "
        "o Google Gemini para entregar **3 Planos de Ação cronológicos e acionáveis**."
    )


# ============================================================================
# ÁREA DE INPUT E FILTROS (PASSO 1: BUSCA E CONFIGURAÇÕES DE RESILIÊNCIA/LOG)
# ============================================================================


def render_search_section() -> (
    Tuple[str, str, str, Optional[int], bool, int, bool, bool, bool, bool]
):
    """
    Renderiza os filtros laterais (Rota Regional, Filtro Anti-ARAM, Checkbox de Recursão Ilimitada
    com Jitter 5~10s e Checkbox de Salvamento de Arquivo/Log) e os campos de entrada do Riot ID.

    Returns:
        Tupla `(game_name, tag_line, regional_routing, queue_id, exclude_aram, match_count,
                unlimited_retries, auto_save_files, include_raw_timeline, search_clicked)`.
    """
    with st.sidebar:
        st.header("⚙️ Configurações de Busca")
        regional_routing = st.selectbox(
            "Rota Regional (Riot API)",
            options=["americas", "europe", "asia"],
            index=0,
            help="Selecione 'americas' para servidores BR1, NA1, LA1 e LA2.",
        )

        selected_queue_label = st.selectbox(
            "Filtro de Modo / Fila",
            options=list(QUEUE_FILTER_OPTIONS.keys()),
            index=0,
            help="Filtra automaticamente partidas de ARAM para focar a análise tática em Summoner's Rift.",
        )
        queue_id, exclude_aram = QUEUE_FILTER_OPTIONS[str(selected_queue_label)]

        match_count = st.slider(
            "Quantidade de partidas recentes para listar",
            min_value=3,
            max_value=15,
            value=8,
            step=1,
            help="Quantas partidas recentes buscar no histórico da Riot API.",
        )

        st.subheader("🛡️ Resiliência (Anti-DDoS & Gemini)")
        unlimited_retries = st.checkbox(
            "🔄 Ativar Recursão Ilimitada (Tentar até conseguir)",
            value=True,
            help=(
                "Quando marcado, se o servidor do Gemini retornar erro 503 (alta demanda), "
                "o sistema tentará recursivamente sem limite máximo, aguardando um tempo "
                "aleatório entre 5 e 10 segundos (Jitter Anti-DDoS) a cada tentativa até conseguir."
            ),
        )

        st.subheader("💾 Persistência e Logs (Reuso)")
        auto_save_files = st.checkbox(
            "📥 Salvar arquivo recebido e log localmente (./logs_telemetria)",
            value=True,
            help=(
                "Salva automaticamente em disco o arquivo JSON final filtrado e o relatório Markdown "
                "na pasta './logs_telemetria/' para verificação e reuso futuro."
            ),
        )
        include_raw_timeline = st.checkbox(
            "📦 Incluir também o JSON bruto original da Riot API no log",
            value=False,
            disabled=not auto_save_files,
            help="Salva também o arquivo bruto (~1 MB) recebido da Timeline-v5 para auditoria comparativa.",
        )

        st.caption(
            "As chaves `RIOT_API_KEY` e `GEMINI_API_KEY` são lidas automaticamente "
            "do arquivo `.env`."
        )

    st.subheader("1️⃣ Passo 1: Identificação do Jogador e Busca de Histórico")
    col_name, col_tag, col_btn = st.columns([3, 1.5, 2])

    with col_name:
        game_name_input = st.text_input(
            "Riot ID (Nome de Invocador)",
            placeholder="Ex: Karla Mono Karma (ou Nome#TAG)",
            help="Insira seu nome de jogo. Se preferir, pode digitar no formato completo Nome#TAG.",
        )

    with col_tag:
        tag_line_input = st.text_input(
            "Tagline (sem #)",
            value="BR1",
            placeholder="Ex: BR1 ou 777",
            help="Tag da sua conta Riot (ex: BR1, 777, NA1).",
        )

    with col_btn:
        st.write("")
        search_clicked = st.button(
            "🔎 Buscar Partidas Recentes",
            use_container_width=True,
        )

    return (
        game_name_input,
        tag_line_input,
        str(regional_routing),
        queue_id,
        exclude_aram,
        int(match_count),
        bool(unlimited_retries),
        bool(auto_save_files),
        bool(include_raw_timeline),
        search_clicked,
    )


# ============================================================================
# COORDENAÇÃO MVC: BUSCA DE HISTÓRICO E EXECUÇÃO DE DIAGNÓSTICO COM CALLBACK
# ============================================================================


def normalize_player_riot_id(game_name_raw: str, tag_line_raw: str) -> Tuple[str, str]:
    """Normaliza os campos da View delegando a validação de formato para `parse_riot_id` do backend."""
    cleaned_name = game_name_raw.strip()
    cleaned_tag = tag_line_raw.strip().lstrip("#")

    if "#" in cleaned_name:
        return parse_riot_id(cleaned_name)

    combined = f"{cleaned_name}#{cleaned_tag}" if cleaned_tag else cleaned_name
    return parse_riot_id(combined)


def fetch_player_matches_flow(
    game_name: str,
    tag_line: str,
    regional_routing: str,
    queue_id: Optional[int],
    exclude_aram: bool,
    match_count: int,
) -> None:
    """
    Controller (Passo 1): Consulta o PUUID do jogador e carrega o resumo das últimas partidas
    filtrando ARAM (quando configurado), salvando a lista em `st.session_state`.
    """
    st.session_state.pop("available_matches", None)
    st.session_state.pop("last_filtered_payload", None)
    st.session_state.pop("last_tactical_report", None)
    st.session_state.pop("last_saved_artifacts", None)

    try:
        riot_client = RiotAPIClient(regional_routing=regional_routing)
        with st.spinner(
            f"Buscando histórico de partidas na Riot API para {game_name}#{tag_line}..."
        ):
            puuid = riot_client.get_puuid_by_riot_id(game_name, tag_line)
            summaries = riot_client.get_recent_matches_summaries(
                puuid=puuid,
                count=match_count,
                queue=queue_id,
                exclude_aram=exclude_aram,
            )

        st.session_state["current_puuid"] = puuid
        st.session_state["current_region"] = regional_routing
        st.session_state["last_player_label"] = f"{game_name}#{tag_line}"
        st.session_state["available_matches"] = summaries

        if not summaries:
            st.warning(
                "⚠️ Nenhuma partida compatível com o filtro selecionado foi encontrada nas últimas "
                f"{match_count} partidas de **{game_name}#{tag_line}** (partidas de ARAM foram ocultadas). "
                "Tente aumentar a quantidade de partidas na barra lateral ou alterar o filtro de fila."
            )

    except RiotRateLimitError as exc:
        st.error(
            "⚠️ **Limite de Requisições Excedido (HTTP 429 - Riot API):** "
            f"Aguarde alguns segundos e tente novamente. Detalhes: `{exc}`"
        )
    except RiotAPIError as exc:
        if getattr(exc, "status_code", None) == 404:
            st.error(
                f"❌ **Jogador Não Encontrado (HTTP 404):** "
                f"Verifique se o Riot ID **{game_name}#{tag_line}** e a rota **{regional_routing}** estão corretos."
            )
        else:
            st.error(f"❌ **Erro ao comunicar com a Riot Games API:** {exc}")
    except Exception as exc:
        st.error(f"❌ **Erro ao carregar histórico de partidas:** {exc}")


def analyze_selected_match_flow(
    puuid: str,
    match_summary: MatchMetadataSummary,
    regional_routing: str,
    unlimited_retries: bool,
    auto_save_files: bool,
    include_raw_timeline: bool,
) -> Optional[Tuple[FilteredTelemetryPayload, Optional[str]]]:
    """
    Controller (Passo 2): Descarrega a Timeline-v5 da partida escolhida, executa o Data Wrangling
    segmentado em 3 fases (`PRE_15`, `MID_15_28`, `POST_28`), salva o arquivo JSON filtrado em log
    (se `auto_save_files=True`) e invoca o Google Gemini com **Jitter Aleatório (5 a 10s)** e
    opção de **Recursão Ilimitada**.
    """
    st.session_state.pop("last_filtered_payload", None)
    st.session_state.pop("last_tactical_report", None)
    st.session_state.pop("last_saved_artifacts", None)

    match_id = match_summary.match_id
    player_label = st.session_state.get("last_player_label", "Jogador")
    retry_status_placeholder = st.empty()

    def on_gemini_retry_ui_callback(
        attempt: int,
        max_retries: int,
        delay_seconds: float,
        model_id: str,
        error: Exception,
    ) -> None:
        """
        Callback acionado pelo `GeminiTacticalAnalyzer` sempre que uma chamada falha
        com erro transitório (ex: 503 UNAVAILABLE), exibindo o tempo exato sorteado
        entre 5 e 10 segundos e se está em modo de recursão ilimitada.
        """
        limit_badge = "∞ (Modo Ilimitado ativo)" if max_retries == 0 else str(max_retries)
        retry_status_placeholder.warning(
            f"⏳ **Alta demanda detectada no servidor do Gemini (`{model_id}` - HTTP 503/429).**\n\n"
            f"Aplicando proteção Anti-DDoS (Jitter Aleatório 5~10s): aguardando **{delay_seconds:.2f} segundos** "
            f"para a retentativa recursiva **#{attempt} de {limit_badge}**..."
        )

    try:
        riot_client = RiotAPIClient(regional_routing=regional_routing)
        data_wrangler = TelemetryDataWrangler()

        with st.spinner(
            f"Baixando telemetria (Timeline-v5) da partida {match_id} ({match_summary.champion_name})..."
        ):
            raw_timeline = riot_client.get_match_timeline(match_id)

        with st.spinner(
            "Segmentando telemetria entre Pré-15, 15~28 e Pós-28 min (Data Wrangling em Pandas)..."
        ):
            filtered_payload = data_wrangler.filter_timeline_payload(
                timeline_json=raw_timeline,
                target_puuid=puuid,
                only_target_wards=True,
            )

        st.session_state["last_filtered_payload"] = filtered_payload
        st.session_state["last_raw_timeline"] = raw_timeline
        st.session_state["last_selected_match_summary"] = match_summary

        # Salva imediatamente o JSON filtrado (e o bruto, se marcado) mesmo antes da chamada ao Gemini,
        # garantindo que o arquivo recebido já esteja persistido em disco para verificação e reuso.
        if auto_save_files:
            saved_initial = save_analysis_artifacts(
                filtered_payload=filtered_payload,
                tactical_report=None,
                raw_timeline=raw_timeline if include_raw_timeline else None,
                output_dir="logs_telemetria",
                player_label=player_label,
            )
            st.session_state["last_saved_artifacts"] = saved_initial

        with st.spinner(
            "Analisando Early (Pré-15), Mid (15~28) e Late Game (Pós-28) com Gemini..."
        ):
            cognitive_analyzer = GeminiTacticalAnalyzer(
                max_retries=5,
                retry_delay_min_seconds=5.0,
                retry_delay_max_seconds=10.0,
                unlimited_retries=unlimited_retries,
                on_retry_callback=on_gemini_retry_ui_callback,
            )
            tactical_report = cognitive_analyzer.generate_tactical_report(
                filtered_payload,
                on_retry_callback=on_gemini_retry_ui_callback,
                unlimited_retries=unlimited_retries,
            )

        retry_status_placeholder.empty()
        st.session_state["last_tactical_report"] = tactical_report
        st.session_state["last_gemini_model"] = cognitive_analyzer.model_name

        # Atualiza os arquivos salvos em disco incluindo agora o relatório tático em Markdown
        if auto_save_files:
            saved_complete = save_analysis_artifacts(
                filtered_payload=filtered_payload,
                tactical_report=tactical_report,
                raw_timeline=raw_timeline if include_raw_timeline else None,
                output_dir="logs_telemetria",
                player_label=player_label,
            )
            st.session_state["last_saved_artifacts"] = saved_complete

        return filtered_payload, tactical_report

    except RiotRateLimitError as exc:
        retry_status_placeholder.empty()
        st.error(
            "⚠️ **Limite de Requisições Excedido (HTTP 429 - Riot API):** "
            f"Aguarde alguns segundos e tente novamente. Detalhes: `{exc}`"
        )
    except RiotAPIError as exc:
        retry_status_placeholder.empty()
        st.error(f"❌ **Erro ao baixar telemetria da Riot API:** {exc}")
    except DataWranglingError as exc:
        retry_status_placeholder.empty()
        st.error(
            f"⚠️ **Erro no Processamento da Telemetria (Data Wrangling):** {exc}"
        )
    except CognitiveEngineError as exc:
        retry_status_placeholder.empty()
        st.error(
            f"🤖 **Erro no Motor Cognitivo (Google Gemini API):** {exc}"
        )
    except Exception as exc:
        retry_status_placeholder.empty()
        st.error(f"❌ **Erro inesperado ao processar o diagnóstico:** {exc}")

    return None


# ============================================================================
# PASSO 2: SELEÇÃO DE PARTIDA E DASHBOARD POR FASES DO JOGO (VIEW)
# ============================================================================


def render_match_selector_section(
    matches: List[MatchMetadataSummary],
) -> Tuple[Optional[MatchMetadataSummary], bool]:
    """
    Renderiza o seletor interativo (Passo 2) permitindo ao jogador escolher qual partida
    do seu histórico recente deseja analisar e acionar o botão "Gerar Diagnóstico Tático".
    """
    st.subheader("2️⃣ Passo 2: Escolha a Partida para Análise Tática")

    options_map: Dict[str, MatchMetadataSummary] = {
        m.format_option_label(): m for m in matches
    }
    col_select, col_action = st.columns([4.5, 2])

    with col_select:
        selected_label = st.selectbox(
            "Selecione uma partida recente (Campeão, Fila, KDA e Duração):",
            options=list(options_map.keys()),
            index=0,
        )

    with col_action:
        st.write("")
        analyze_clicked = st.button(
            "🚀 Gerar Diagnóstico Tático",
            type="primary",
            use_container_width=True,
        )

    selected_summary = options_map.get(str(selected_label)) if selected_label else None
    return selected_summary, analyze_clicked


def render_phase_breakdown_section(
    phase_breakdown: Dict[str, Dict[str, Any]]
) -> None:
    """
    Renderiza a visão comparativa das 3 fases do jogo (`Pré-15 min`, `15~28 min`, `Pós-28 min`)
    em 3 colunas lado a lado.
    """
    if not phase_breakdown:
        return

    st.subheader("⏱️ Desempenho Segmentado por Fase do Jogo (Pré-15 | 15~28 | Pós-28)")
    col_pre15, col_mid, col_post28 = st.columns(3)

    phase_cols = [
        (PHASE_PRE_15, "🌅 Pré-15 min (Early Game)", col_pre15),
        (PHASE_MID_15_28, "⚔️ 15~28 min (Mid Game)", col_mid),
        (PHASE_POST_28, "🔥 Pós-28 min (Late Game)", col_post28),
    ]

    for phase_key, title_text, col in phase_cols:
        p_data = phase_breakdown.get(phase_key, {})
        with col:
            st.markdown(f"##### {title_text}")
            if not p_data or not p_data.get("activeInMatch", False):
                st.caption("Partida encerrada antes desta fase.")
                continue

            dur = float(p_data.get("phaseDurationMinutes", 0.0))
            k = int(p_data.get("kills", 0))
            d = int(p_data.get("deaths", 0))
            a = int(p_data.get("assists", 0))
            kp = float(p_data.get("killParticipationPct", 0.0))
            gpm = float(p_data.get("gpmInPhase", 0.0))
            cs_min = float(p_data.get("csPerMinInPhase", 0.0))
            wp = int(p_data.get("wardsPlaced", 0))
            wk = int(p_data.get("wardsKilled", 0))
            obj_part = int(p_data.get("eliteMonstersParticipated", 0))
            obj_lost = int(p_data.get("enemyObjectivesUncontested", 0))
            bld = int(p_data.get("buildingsParticipated", 0))

            m_col1, m_col2 = st.columns(2)
            with m_col1:
                st.metric(
                    label=f"K/D/A ({p_data.get('timeWindow', '')})",
                    value=f"{k} / {d} / {a}",
                    delta=f"KP na Fase: {kp:.1f}%",
                )
                st.metric(
                    label="Visão na Fase",
                    value=f"{wp} wards",
                    delta=f"{wk} removidas",
                )
            with m_col2:
                st.metric(
                    label="GPM na Fase",
                    value=f"{gpm:.1f}",
                    delta=f"{cs_min:.1f} CS/min",
                )
                st.metric(
                    label="Objetivos / Torres",
                    value=f"{obj_part} Épicos | {bld} Torres",
                    delta=f"{obj_lost} cedidos s/ contestar",
                    delta_color="inverse" if obj_lost > 0 else "normal",
                )
            st.caption(
                f"Duração da janela: **{dur:.1f} min** | Nível ao final da fase: **{p_data.get('endLevel', 1)}**"
            )


def render_export_and_logs_section(
    filtered_payload: FilteredTelemetryPayload,
    tactical_report: Optional[str],
    raw_timeline: Optional[Dict[str, Any]],
    saved_artifacts: Optional[SavedArtifactsResult],
    player_label: str,
) -> None:
    """
    Renderiza a seção de **Persistência, Logs e Download de Arquivos** para que o utilizador
    possa verificar como ficou o arquivo final otimizado, baixar diretamente pelo navegador
    ou salvar manualmente em disco para reuso futuro.
    """
    st.subheader("💾 Arquivos Gerados e Logs para Verificação / Reuso")

    if saved_artifacts is not None:
        st.info(
            f"📂 **Arquivos salvos automaticamente em disco na pasta:** `{saved_artifacts.output_dir}`\n"
            f"- **JSON Filtrado Final (Telemetria por Fases):** `{saved_artifacts.filtered_json_path}`\n"
            + (
                f"- **Relatório Tático (Markdown):** `{saved_artifacts.report_markdown_path}`\n"
                if saved_artifacts.report_markdown_path
                else ""
            )
            + (
                f"- **JSON Bruto da Riot API (Timeline-v5):** `{saved_artifacts.raw_timeline_json_path}`"
                if saved_artifacts.raw_timeline_json_path
                else ""
            )
        )

    dl_col1, dl_col2, dl_col3 = st.columns(3)

    with dl_col1:
        st.download_button(
            label="⬇️ Baixar JSON Final Filtrado (Para Reuso)",
            data=filtered_payload.pretty_json,
            file_name=f"{filtered_payload.match_id}_filtered_telemetry.json",
            mime="application/json",
            use_container_width=True,
        )

    with dl_col2:
        if tactical_report:
            st.download_button(
                label="⬇️ Baixar Relatório Tático (.md)",
                data=tactical_report,
                file_name=f"{filtered_payload.match_id}_tactical_report.md",
                mime="text/markdown",
                use_container_width=True,
            )

    with dl_col3:
        if st.button(
            "💾 Salvar / Atualizar Cópia Local em ./logs_telemetria",
            use_container_width=True,
        ):
            saved_now = save_analysis_artifacts(
                filtered_payload=filtered_payload,
                tactical_report=tactical_report,
                raw_timeline=raw_timeline,
                output_dir="logs_telemetria",
                player_label=player_label,
            )
            st.session_state["last_saved_artifacts"] = saved_now
            st.success(
                f"Arquivos gravados com sucesso em `{saved_now.output_dir}`!"
            )

    with st.expander("📄 Inspecionar Conteúdo do Arquivo JSON Final Filtrado (Payload Enviado ao Gemini)"):
        st.code(filtered_payload.pretty_json, language="json")


def extract_action_plans(report_markdown: str) -> List[str]:
    """
    Extrai individualmente até 3 itens numerados (`1.`, `2.`, `3.`) de Planos de Ação do
    texto Markdown gerado pelo LLM para destacá-los em callouts (`st.info` / `st.success`).
    """
    pattern = re.compile(
        r"(?:^|\n)\s*(?:#{1,4}\s*)?([1-3][\.\)]\s+[^\n]+(?:\n(?!\s*(?:#{1,4}\s*)?[1-3][\.\)]\s+)[^\n]*)*)",
        re.IGNORECASE,
    )
    matches = [m.strip() for m in pattern.findall(report_markdown) if len(m.strip()) > 30]
    return matches[:3]


def render_dashboard_results(
    filtered_payload: FilteredTelemetryPayload,
    tactical_report: Optional[str],
    player_label: str,
    match_summary: Optional[MatchMetadataSummary] = None,
    gemini_model_used: Optional[str] = None,
    raw_timeline: Optional[Dict[str, Any]] = None,
    saved_artifacts: Optional[SavedArtifactsResult] = None,
) -> None:
    """
    Renderiza o Dashboard de resultados contendo os cartões de métricas gerais (`st.metric`),
    o detalhamento comparativo por fase (`Pré-15`, `15~28`, `Pós-28`), o Relatório Tático
    e a área de exportação/verificação dos arquivos gerados.
    """
    summary = filtered_payload.summary_metrics

    model_badge = f" | Modelo IA: `{gemini_model_used}`" if gemini_model_used else ""
    champ_badge = (
        f" | Campeão: **{match_summary.champion_name}** ({match_summary.queue_name})"
        if match_summary
        else ""
    )

    st.success(
        f"✅ Telemetria extraída e processada para **{player_label}** "
        f"(Partida `{filtered_payload.match_id}` | Participante #{filtered_payload.target_participant_id or 'N/A'}"
        f"{champ_badge}{model_badge})."
    )

    # 1. Métricas Chave Consolidadas da Partida (Cartões st.metric)
    st.subheader("📊 Métricas Chave Consolidadas da Partida (Macrogame)")
    col1, col2, col3, col4, col5, col6 = st.columns(6)

    duration_min = float(summary.get("durationMinutes", 0.0))
    kills = int(summary.get("kills", 0))
    deaths = int(summary.get("deaths", 0))
    assists = int(summary.get("assists", 0))
    kp_pct = float(summary.get("killParticipationPct", 0.0))
    gpm = float(summary.get("goldPerMinuteGPM", 0.0))
    cs_per_min = float(summary.get("csPerMinute", 0.0))
    wards_placed = int(summary.get("wardsPlaced", 0))
    wards_killed = int(summary.get("wardsKilled", 0))
    buildings = int(summary.get("buildingsParticipated", 0))
    monsters = int(summary.get("eliteMonstersParticipated", 0))

    with col1:
        st.metric(
            label="⏱️ Tempo de Partida",
            value=f"{duration_min:.1f} min",
        )
    with col2:
        st.metric(
            label="⚔️ Abates (K / D / A)",
            value=f"{kills} / {deaths} / {assists}",
            delta=f"KP: {kp_pct:.1f}%",
        )
    with col3:
        st.metric(
            label="🏰 Torres / Estruturas",
            value=f"{buildings}",
            delta=f"Objetivos Épicos: {monsters}",
        )
    with col4:
        st.metric(
            label="💰 Ouro / Min (GPM)",
            value=f"{gpm:.1f}",
            delta=f"{cs_per_min:.1f} CS/min",
        )
    with col5:
        st.metric(
            label="👁️ Visão (Wards)",
            value=f"{wards_placed} colocadas",
            delta=f"{wards_killed} destruídas",
        )
    with col6:
        st.metric(
            label="📉 Redução de Payload",
            value=f"{filtered_payload.reduction_percentage:.1f}%",
            delta=f"{filtered_payload.filtered_size_bytes} bytes enviados",
        )

    # 2. Painel Comparativo das 3 Fases do Jogo (Pré-15 | 15~28 | Pós-28)
    render_phase_breakdown_section(filtered_payload.phase_breakdown)

    # 3. Relatório Tático e Recomendações Acionáveis por Fase (3 Planos de Ação)
    if tactical_report:
        st.subheader("🧠 Diagnóstico Tático por Fase do Jogo (Google Gemini)")

        action_plans = extract_action_plans(tactical_report)
        if action_plans:
            st.markdown(
                "#### 🎯 Recomendações Prioritárias em Cada Ponto do Jogo"
            )
            phase_headers = [
                "🌅 Foco Tático #1 — Early Game (Pré-15 min)",
                "⚔️ Foco Tático #2 — Mid Game (15~28 min)",
                "🔥 Foco Tático #3 — Late Game (Pós-28 min / Fechamento)",
            ]
            for idx, plan_text in enumerate(action_plans):
                header_label = (
                    phase_headers[idx]
                    if idx < len(phase_headers)
                    else f"📌 Prioridade Tática #{idx + 1}"
                )
                if idx == 0:
                    st.info(f"**{header_label}**\n\n{plan_text}")
                elif idx == 1:
                    st.info(f"**{header_label}**\n\n{plan_text}")
                else:
                    st.success(f"**{header_label}**\n\n{plan_text}")

            with st.expander(
                "📄 Visualizar Relatório Completo em Markdown", expanded=False
            ):
                st.markdown(tactical_report)
        else:
            st.info(
                "💡 **Dica de Evolução:** Aplique os Planos de Ação abaixo na sua próxima partida."
            )
            st.markdown(tactical_report)

    # 4. Seção de Salvamento / Download e Inspeção do Arquivo Recebido e Filtrado
    render_export_and_logs_section(
        filtered_payload=filtered_payload,
        tactical_report=tactical_report,
        raw_timeline=raw_timeline,
        saved_artifacts=saved_artifacts,
        player_label=player_label,
    )

    # 5. Inspeção Transparente da Tabela de Eventos Filtrados com Seletor de Fase
    with st.expander("🔍 Inspecionar Tabela de Eventos Críticos Filtrados por Fase (DataFrame)"):
        st.caption(
            f"O módulo `TelemetryDataWrangler` reduziu o JSON original de "
            f"**{filtered_payload.raw_size_bytes:,} bytes** para "
            f"**{filtered_payload.filtered_size_bytes:,} bytes** "
            f"(**{filtered_payload.reduction_percentage:.2f}%** de economia de tokens)."
        )
        df_events = filtered_payload.events_dataframe
        if not df_events.empty and "game_phase" in df_events.columns:
            phase_filter_options = ["Todas as Fases"] + [
                f"{k} — {GAME_PHASE_LABELS.get(k, k)}" for k in GAME_PHASES_ORDER
            ]
            selected_phase_view = st.selectbox(
                "Filtrar tabela de eventos por fase do jogo:",
                options=phase_filter_options,
                index=0,
            )
            if selected_phase_view and selected_phase_view != "Todas as Fases":
                chosen_code = str(selected_phase_view).split(" — ", 1)[0].strip()
                df_to_show: pd.DataFrame = df_events[
                    df_events["game_phase"] == chosen_code
                ]
            else:
                df_to_show = df_events
            st.dataframe(df_to_show, use_container_width=True)
        else:
            st.dataframe(df_events, use_container_width=True)


# ============================================================================
# FUNÇÃO PRINCIPAL DA VIEW (PONTO DE ENTRADA STREAMLIT)
# ============================================================================


def main() -> None:
    """Orquestra a renderização da View no Streamlit seguindo o padrão MVC em 2 etapas."""
    configure_page()
    render_header()

    (
        game_name_raw,
        tag_line_raw,
        regional_routing,
        queue_id,
        exclude_aram,
        match_count,
        unlimited_retries,
        auto_save_files,
        include_raw_timeline,
        search_clicked,
    ) = render_search_section()

    if search_clicked:
        if not game_name_raw.strip():
            st.error(
                "⚠️ Por favor, preencha o seu **Riot ID (Nome de Invocador)** antes de buscar as partidas."
            )
            return

        try:
            game_name, tag_line = normalize_player_riot_id(
                game_name_raw, tag_line_raw
            )
        except ValueError as exc:
            st.error(f"⚠️ **Formato de Riot ID inválido:** {exc}")
            return

        fetch_player_matches_flow(
            game_name=game_name,
            tag_line=tag_line,
            regional_routing=regional_routing,
            queue_id=queue_id,
            exclude_aram=exclude_aram,
            match_count=match_count,
        )

    available_matches: List[MatchMetadataSummary] = st.session_state.get(
        "available_matches", []
    )
    if available_matches:
        selected_summary, analyze_clicked = render_match_selector_section(
            available_matches
        )
        if analyze_clicked and selected_summary is not None:
            puuid = st.session_state.get("current_puuid", "")
            region = st.session_state.get("current_region", regional_routing)
            analyze_selected_match_flow(
                puuid=puuid,
                match_summary=selected_summary,
                regional_routing=region,
                unlimited_retries=unlimited_retries,
                auto_save_files=auto_save_files,
                include_raw_timeline=include_raw_timeline,
            )

    if "last_filtered_payload" in st.session_state:
        render_dashboard_results(
            filtered_payload=st.session_state["last_filtered_payload"],
            tactical_report=st.session_state.get("last_tactical_report"),
            player_label=st.session_state.get("last_player_label", "Jogador"),
            match_summary=st.session_state.get("last_selected_match_summary"),
            gemini_model_used=st.session_state.get("last_gemini_model"),
            raw_timeline=st.session_state.get("last_raw_timeline"),
            saved_artifacts=st.session_state.get("last_saved_artifacts"),
        )


if __name__ == "__main__":
    main()
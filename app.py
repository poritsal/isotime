from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Optional

import pandas as pd
import plotly.express as px
import streamlit as st
import streamlit.components.v1 as components

try:
    import folium
except ImportError:  # pragma: no cover - optional dependency at runtime
    folium = None

from transit_planner.exports import (
    build_isochrone_geojson,
    load_node_coordinates_csv,
    serialize_isochrone_row,
    write_isochrone_summary_csv,
)
from transit_planner.graph import TransitGraph
from transit_planner.models import CostWeights, IsochroneRow, NodeRef, SearchParams
from transit_planner.polygonize import (
    build_isochrone_polygons,
    load_isochrone_points_geojson,
    load_isochrone_points_payload,
    write_isochrone_polygons_geojson,
)
from transit_planner.presets import preset_names, resolve_preset
from transit_planner.router import TransitRouter


st.set_page_config(
    page_title="Transit Planner UI",
    page_icon="🚌",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
<style>
    .stApp,
    [data-testid="stAppViewContainer"],
    [data-testid="stMain"] {
        background:
            radial-gradient(1400px 700px at 8% -8%, rgba(20, 84, 94, 0.35) 0%, transparent 58%),
            radial-gradient(1200px 760px at 96% 12%, rgba(120, 84, 20, 0.30) 0%, transparent 54%),
            linear-gradient(180deg, #0d1520 0%, #111a26 55%, #0b1320 100%) !important;
    }
    [data-testid="stMainBlockContainer"] {
        background: transparent !important;
    }
    [data-testid="stHeader"] {
        background: rgba(11, 17, 26, 0.82);
        backdrop-filter: blur(4px);
    }
    .hero {
        border-radius: 18px;
        background: linear-gradient(110deg, #0e7c86 0%, #1696a3 45%, #f59e0b 100%);
        padding: 26px 28px;
        color: #ffffff;
        box-shadow: 0 10px 26px rgba(11, 74, 80, 0.23);
        margin-bottom: 14px;
    }
    .hero h1 {
        margin: 0;
        font-size: 2rem;
        line-height: 1.1;
    }
    .hero p {
        margin: 8px 0 0 0;
        opacity: 0.92;
        font-size: 1rem;
    }
    .small-note {
        color: #9ca3af;
        font-size: 0.9rem;
    }
</style>
""",
    unsafe_allow_html=True,
)

st.markdown(
    """
<div class="hero">
  <h1>Transit Planner Studio</h1>
  <p>Визуальный интерфейс для маршрутов, изохрон, полигонов и полного пайплайна без ручного ввода длинных CLI-команд.</p>
</div>
""",
    unsafe_allow_html=True,
)


def parse_time_s(raw: str) -> int:
    value = raw.strip()
    if value.isdigit():
        return int(value)
    parts = value.split(":")
    if len(parts) not in {2, 3}:
        raise ValueError(
            f"Некорректное время '{raw}'. Используйте секунды или HH:MM[:SS], например 07:30."
        )
    h = int(parts[0])
    m = int(parts[1])
    s = int(parts[2]) if len(parts) == 3 else 0
    if not (0 <= m <= 59 and 0 <= s <= 59):
        raise ValueError(f"Некорректное время '{raw}'. Минуты/секунды должны быть в [0, 59].")
    return h * 3600 + m * 60 + s


def parse_optional_time_s(raw: str) -> Optional[int]:
    value = raw.strip()
    if not value:
        return None
    return parse_time_s(value)


def parse_time_thresholds(raw: str | None) -> list[int]:
    if raw is None or raw.strip() == "":
        return [15 * 60, 30 * 60, 45 * 60, 60 * 60]
    tokens = [token.strip() for token in raw.split(",") if token.strip()]
    if not tokens:
        raise ValueError("Список порогов времени пуст.")
    return [parse_time_s(token) for token in tokens]


def format_time_s(value: int | None) -> str | None:
    if value is None:
        return None
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(numeric):
        return None

    total_s = int(round(numeric))
    if total_s < 0:
        return None

    days, rem = divmod(total_s, 24 * 3600)
    h, rem = divmod(rem, 3600)
    m, s = divmod(rem, 60)
    base = f"{h:02d}:{m:02d}:{s:02d}"
    return base if days == 0 else f"{days}d+{base}"


def format_elapsed_s(value: float) -> str:
    if value < 1.0:
        return f"{value * 1000.0:.1f} ms"
    return f"{value:.3f} s"


def parse_node(token: str) -> NodeRef:
    raw = token.strip().lower()
    if raw.startswith("stop:"):
        return NodeRef("stop", int(raw.split(":", 1)[1]))
    if raw.startswith("zone:"):
        return NodeRef("zone", int(raw.split(":", 1)[1]))
    if raw.startswith("s:"):
        return NodeRef("stop", int(raw.split(":", 1)[1]))
    if raw.startswith("z:"):
        return NodeRef("zone", int(raw.split(":", 1)[1]))
    if raw.startswith("s") and raw[1:].isdigit():
        return NodeRef("stop", int(raw[1:]))
    if raw.startswith("z") and raw[1:].isdigit():
        return NodeRef("zone", int(raw[1:]))
    raise ValueError(f"Неподдерживаемый формат узла: '{token}' (нужно stop:<id> или zone:<id>).")


def parse_nodes_list(raw: str) -> list[NodeRef]:
    tokens = [token.strip() for token in raw.split(",") if token.strip()]
    if not tokens:
        raise ValueError("Список узлов пуст.")
    return [parse_node(token) for token in tokens]


def default_data_path() -> str:
    preferred = Path.cwd() / "материалы" / "segments_7064.csv"
    if preferred.exists():
        return str(preferred)
    candidates = list(Path.cwd().rglob("segments_*.csv"))
    if candidates:
        return str(candidates[0])
    any_csv = list(Path.cwd().rglob("*.csv"))
    return str(any_csv[0]) if any_csv else ""


def discover_coords_candidates(data_path: str | None = None) -> list[Path]:
    raw_roots = [Path.cwd()]
    if data_path:
        raw_roots.insert(0, Path(data_path).expanduser().parent)

    roots: list[Path] = []
    seen: set[str] = set()
    for root in raw_roots:
        key = str(root)
        if key in seen or not root.exists():
            continue
        seen.add(key)
        roots.append(root)

    for root in roots:
        preferred = root / "node_coords.csv"
        if preferred.exists():
            return [preferred]
        template = root / "node_coords_template.csv"
        if template.exists():
            return [template]

        node_candidates = sorted(root.glob("node_coords*.csv"))
        if node_candidates:
            return node_candidates

        stop_candidates = sorted({*root.glob("stops*.csv"), *root.glob("*stop*.csv")})
        zone_candidates = sorted({*root.glob("zones*.csv"), *root.glob("*zone*.csv")})
        if stop_candidates or zone_candidates:
            return [*stop_candidates, *zone_candidates]
    return []


def default_coords_path(data_path: str | None = None) -> str:
    candidates = discover_coords_candidates(data_path)
    if candidates:
        return ",".join(str(path) for path in candidates)
    preferred = Path.cwd() / "node_coords.csv"
    if preferred.exists():
        return str(preferred)
    template = Path.cwd() / "node_coords_template.csv"
    if template.exists():
        return str(template)
    return ""


@st.cache_resource(show_spinner=False)
def load_router(data_path: str) -> TransitRouter:
    graph = TransitGraph.from_csv(data_path)
    return TransitRouter(graph)


@st.cache_data(show_spinner=False)
def load_coordinates(coords_path: str) -> dict[str, tuple[float, float]]:
    return load_node_coordinates_csv(coords_path)


def build_map_layers(
    rows: list[IsochroneRow],
    coordinates: dict[str, tuple[float, float]],
    polygon_thresholds_s: list[int] | None = None,
    *,
    cluster_link_distance_m: float = 1200.0,
    min_points: int = 3,
    method: str = "buffer",
    concave_k: int = 4,
    buffer_distance_m: float = 600.0,
    buffer_resolution: int = 16,
) -> tuple[dict[str, object], dict[str, object], dict[str, object] | None, dict[str, object] | None]:
    points_payload, points_summary = build_isochrone_geojson(
        rows=rows,
        coordinates=coordinates,
        format_time_s=format_time_s,
    )

    polygons_payload: dict[str, object] | None = None
    polygons_summary: dict[str, object] | None = None
    if polygon_thresholds_s:
        points = load_isochrone_points_payload(points_payload)
        polygons_payload, polygons_summary = build_isochrone_polygons(
            points=points,
            thresholds_s=polygon_thresholds_s,
            cluster_link_distance_m=cluster_link_distance_m,
            min_points=min_points,
            method=method,
            concave_k=concave_k,
            buffer_distance_m=buffer_distance_m,
            buffer_resolution=buffer_resolution,
        )

    return points_payload, points_summary, polygons_payload, polygons_summary


def render_folium_isochrone_map(
    points_payload: dict[str, object],
    polygons_payload: dict[str, object] | None = None,
    *,
    height: int = 620,
) -> None:
    if folium is None:
        st.info("Для карты с полигонами установите `folium` из `requirements.txt`.")
        return

    features = points_payload.get("features")
    if not isinstance(features, list) or not features:
        st.info("Нет точек для отображения на карте.")
        return

    coords: list[tuple[float, float]] = []
    for feature in features:
        geometry = feature.get("geometry") or {}
        raw_coords = geometry.get("coordinates")
        if isinstance(raw_coords, list) and len(raw_coords) >= 2:
            coords.append((float(raw_coords[1]), float(raw_coords[0])))

    if not coords:
        st.info("В GeoJSON нет валидных координат для карты.")
        return

    center_lat = sum(lat for lat, _ in coords) / len(coords)
    center_lon = sum(lon for _, lon in coords) / len(coords)
    fmap = folium.Map(
        location=[center_lat, center_lon],
        zoom_start=12,
        tiles="CartoDB positron",
        control_scale=True,
    )

    point_bounds = [[lat, lon] for lat, lon in coords]
    polygon_thresholds: list[int] = []
    threshold_colors: dict[int, str] = {}
    palette = [
        "#0ea5e9",
        "#10b981",
        "#f59e0b",
        "#ef4444",
        "#8b5cf6",
        "#14b8a6",
    ]

    if polygons_payload is not None:
        polygon_features = polygons_payload.get("features")
        if isinstance(polygon_features, list) and polygon_features:
            polygon_thresholds = sorted(
                {
                    int(feature.get("properties", {}).get("threshold_s"))
                    for feature in polygon_features
                    if feature.get("properties", {}).get("threshold_s") is not None
                }
            )
            threshold_colors = {
                threshold: palette[idx % len(palette)]
                for idx, threshold in enumerate(polygon_thresholds)
            }

            for threshold in reversed(polygon_thresholds):
                threshold_fc = {
                    "type": "FeatureCollection",
                    "features": [
                        feature
                        for feature in polygon_features
                        if feature.get("properties", {}).get("threshold_s") == threshold
                    ],
                }
                tooltip_specs = [
                    ("threshold_s", "Threshold, s"),
                    ("cluster_points", "Selected points"),
                    ("method", "Method"),
                ]
                threshold_props = [
                    feature.get("properties", {})
                    for feature in threshold_fc["features"]
                    if isinstance(feature.get("properties", {}), dict)
                ]
                tooltip_fields = [
                    field
                    for field, _alias in tooltip_specs
                    if any(field in props for props in threshold_props)
                ]
                tooltip_aliases = [
                    alias
                    for field, alias in tooltip_specs
                    if field in tooltip_fields
                ]
                layer = folium.FeatureGroup(
                    name=f"Изохрона до {format_time_s(threshold) or threshold}",
                    show=True,
                )
                folium.GeoJson(
                    threshold_fc,
                    style_function=lambda _feature, threshold=threshold: {
                        "color": threshold_colors[threshold],
                        "weight": 2,
                        "fillColor": threshold_colors[threshold],
                        "fillOpacity": 0.18,
                    },
                    highlight_function=lambda _feature, threshold=threshold: {
                        "color": threshold_colors[threshold],
                        "weight": 3,
                        "fillOpacity": 0.28,
                    },
                    tooltip=folium.GeoJsonTooltip(
                        fields=tooltip_fields,
                        aliases=tooltip_aliases,
                        localize=True,
                        sticky=False,
                    ),
                ).add_to(layer)
                layer.add_to(fmap)

    zones_layer = folium.FeatureGroup(name="Районы", show=True)
    stops_layer = folium.FeatureGroup(name="Остановки", show=True)
    for feature in features:
        geometry = feature.get("geometry") or {}
        properties = feature.get("properties") or {}
        raw_coords = geometry.get("coordinates")
        if not isinstance(raw_coords, list) or len(raw_coords) < 2:
            continue

        lon = float(raw_coords[0])
        lat = float(raw_coords[1])
        token = str(properties.get("node", ""))
        kind = token.split(":", 1)[0] if ":" in token else "node"
        time_label = format_time_s(properties.get("travel_time_s"))
        popup_lines = [
            f"<b>{token}</b>",
            f"Время: {time_label or '—'}",
            f"Стоимость: {properties.get('generalized_cost', '—')}",
        ]
        marker = folium.CircleMarker(
            location=[lat, lon],
            radius=6 if kind == "zone" else 4,
            color="#ffffff",
            weight=1,
            fill=True,
            fill_color="#f59e0b" if kind == "zone" else "#0ea5e9",
            fill_opacity=0.9,
            tooltip=f"{token} · {time_label or '—'}",
            popup=folium.Popup("<br>".join(popup_lines), max_width=280),
        )
        if kind == "zone":
            marker.add_to(zones_layer)
        else:
            marker.add_to(stops_layer)

    zones_layer.add_to(fmap)
    stops_layer.add_to(fmap)
    folium.LayerControl(collapsed=False).add_to(fmap)

    if point_bounds:
        fmap.fit_bounds(point_bounds, padding=(24, 24))

    if threshold_colors:
        legend_items = "".join(
            (
                "<div style='display:flex;align-items:center;gap:8px;margin-bottom:6px;'>"
                f"<span style='display:inline-block;width:12px;height:12px;border-radius:999px;background:{color};'></span>"
                f"<span>до {format_time_s(threshold) or threshold}</span>"
                "</div>"
            )
            for threshold, color in threshold_colors.items()
        )
        legend_html = (
            "<div style=\"position: fixed; bottom: 20px; left: 20px; z-index: 9999; "
            "background: rgba(255,255,255,0.94); border: 1px solid rgba(0,0,0,0.12); "
            "border-radius: 10px; padding: 12px 14px; box-shadow: 0 8px 24px rgba(0,0,0,0.12); "
            "font-size: 13px; line-height: 1.35;\">"
            "<div style='font-weight: 600; margin-bottom: 8px;'>Пороги изохрон</div>"
            f"{legend_items}"
            "</div>"
        )
        fmap.get_root().html.add_child(folium.Element(legend_html))

    components.html(fmap.get_root().render(), height=height)


def build_params(
    window_start: str,
    window_end: str,
    max_transfers: int,
    max_travel_time: str,
    transfer_penalty: float,
    fare_per_boarding: float,
    allow_start_wait: bool,
    allow_final_wait: bool,
    max_start_wait: str,
    max_final_wait: str,
    waiting_weight: float,
    in_vehicle_weight: float,
    walking_weight: float,
    distance_weight: float,
    fare_weight: float,
) -> SearchParams:
    return SearchParams(
        window_start_s=parse_time_s(window_start),
        window_end_s=parse_time_s(window_end),
        max_transfers=max_transfers,
        max_travel_time_s=parse_optional_time_s(max_travel_time),
        transfer_penalty=transfer_penalty * 60.0,
        fare_per_boarding=fare_per_boarding,
        allow_start_wait=allow_start_wait,
        allow_final_wait=allow_final_wait,
        max_start_wait_s=parse_optional_time_s(max_start_wait),
        max_final_wait_s=parse_optional_time_s(max_final_wait),
        weights=CostWeights(
            waiting_time=waiting_weight,
            in_vehicle_time=in_vehicle_weight,
            walking_time=walking_weight,
            distance=distance_weight,
            fare=fare_weight,
        ),
    )


def sort_iso_rows(rows: list[IsochroneRow], sort_by: str) -> list[IsochroneRow]:
    if sort_by == "cost":
        return sorted(
            rows,
            key=lambda row: (
                not row.reachable,
                float("inf") if row.generalized_cost is None else row.generalized_cost,
                row.node.kind,
                row.node.id,
            ),
        )
    if sort_by == "time":
        return sorted(
            rows,
            key=lambda row: (
                not row.reachable,
                float("inf") if row.travel_time_s is None else row.travel_time_s,
                row.node.kind,
                row.node.id,
            ),
        )
    return sorted(rows, key=lambda row: (row.node.kind, row.node.id))


def filter_iso_rows(
    rows: list[IsochroneRow],
    include_unreachable: bool,
    reachable_within_s: Optional[int],
    max_generalized_cost: Optional[float],
) -> list[IsochroneRow]:
    out: list[IsochroneRow] = []
    for row in rows:
        if not row.reachable:
            if include_unreachable and reachable_within_s is None and max_generalized_cost is None:
                out.append(row)
            continue

        if reachable_within_s is not None:
            if row.travel_time_s is None or row.travel_time_s > reachable_within_s:
                continue
        if max_generalized_cost is not None:
            if row.generalized_cost is None or row.generalized_cost > max_generalized_cost:
                continue
        out.append(row)
    return out


def iso_rows_to_dataframe(rows: list[IsochroneRow]) -> pd.DataFrame:
    records = [serialize_isochrone_row(row, format_time_s) for row in rows]
    if not records:
        return pd.DataFrame()
    df = pd.DataFrame(records)
    split = df["node"].str.split(":", n=1, expand=True)
    df["node_kind"] = split[0]
    df["node_id"] = pd.to_numeric(split[1], errors="coerce").astype("Int64")
    return df


def render_path_charts(segment_df: pd.DataFrame, result) -> None:
    component_df = pd.DataFrame(
        {
            "Компонент": ["Ожидание", "В транспорте", "Пешком"],
            "Секунды": [result.wait_time_s, result.in_vehicle_time_s, result.walk_time_s],
        }
    )
    component_df = component_df[component_df["Секунды"] > 0]
    c1, c2 = st.columns(2)
    with c1:
        if not component_df.empty:
            pie = px.pie(
                component_df,
                names="Компонент",
                values="Секунды",
                hole=0.48,
                color_discrete_sequence=["#f59e0b", "#0ea5e9", "#10b981"],
                title="Структура времени поездки",
            )
            pie.update_layout(margin=dict(l=10, r=10, t=40, b=10))
            st.plotly_chart(pie, use_container_width=True)
    with c2:
        if not segment_df.empty:
            seg = segment_df.copy()
            seg["Шаг"] = range(1, len(seg) + 1)
            seg["Минуты"] = seg["travel_time_s"] / 60.0
            bar = px.bar(
                seg,
                x="Шаг",
                y="Минуты",
                color="mode",
                color_discrete_map={"walk": "#10b981", "transit": "#0ea5e9"},
                title="Длительность сегментов",
            )
            bar.update_layout(margin=dict(l=10, r=10, t=40, b=10))
            st.plotly_chart(bar, use_container_width=True)


def render_iso_charts(df_export: pd.DataFrame) -> None:
    if df_export.empty:
        st.info("Нет данных для визуализации.")
        return

    reachable_df = df_export[df_export["reachable"] == True].copy()  # noqa: E712
    if reachable_df.empty:
        st.info("Нет достижимых объектов при текущих фильтрах.")
        return

    reachable_df["travel_min"] = reachable_df["travel_time_s"] / 60.0

    c1, c2 = st.columns(2)
    with c1:
        hist = px.histogram(
            reachable_df,
            x="travel_min",
            nbins=30,
            color_discrete_sequence=["#0ea5e9"],
            title="Распределение времени поездки (мин)",
        )
        hist.update_layout(margin=dict(l=10, r=10, t=40, b=10))
        st.plotly_chart(hist, use_container_width=True)
    with c2:
        scatter = px.scatter(
            reachable_df,
            x="travel_min",
            y="generalized_cost",
            color="node_kind",
            color_discrete_map={"zone": "#f59e0b", "stop": "#0ea5e9"},
            title="Обобщенная стоимость vs время",
        )
        scatter.update_layout(margin=dict(l=10, r=10, t=40, b=10))
        st.plotly_chart(scatter, use_container_width=True)

    c3, c4 = st.columns(2)
    with c3:
        max_min = int(reachable_df["travel_min"].max()) if not reachable_df.empty else 0
        thresholds = list(range(5, max(5, max_min + 1), 5))
        cumulative = pd.DataFrame(
            {
                "Минуты": thresholds,
                "Достижимо объектов": [(reachable_df["travel_min"] <= m).sum() for m in thresholds],
            }
        )
        line = px.line(
            cumulative,
            x="Минуты",
            y="Достижимо объектов",
            markers=True,
            color_discrete_sequence=["#10b981"],
            title="Кумулятивная доступность",
        )
        line.update_layout(margin=dict(l=10, r=10, t=40, b=10))
        st.plotly_chart(line, use_container_width=True)
    with c4:
        kind_counts = (
            reachable_df.groupby("node_kind", as_index=False)
            .size()
            .rename(columns={"size": "count", "node_kind": "Тип узла"})
        )
        kind_counts["Тип узла"] = kind_counts["Тип узла"].map({"zone": "Районы", "stop": "Остановки"})
        bar = px.bar(
            kind_counts,
            x="Тип узла",
            y="count",
            color="Тип узла",
            color_discrete_map={"Районы": "#f59e0b", "Остановки": "#0ea5e9"},
            title="Достижимые объекты по типу",
        )
        bar.update_layout(showlegend=False, margin=dict(l=10, r=10, t=40, b=10))
        st.plotly_chart(bar, use_container_width=True)


# Sidebar configuration
initial_data_path = default_data_path()
initial_coords_path = default_coords_path(initial_data_path)
with st.sidebar:
    st.header("Настройки данных")
    data_path = st.text_input("CSV сегментов", value=initial_data_path)
    coords_path = st.text_input("CSV координат (для карт/слоев)", value=initial_coords_path)
    st.caption(
        "Можно указать `node_coords.csv`, папку с CSV или несколько файлов через запятую, "
        "например `stops_7064.csv, zones_7064.csv`."
    )

    st.header("Общие параметры поиска")
    preset_name = st.selectbox("Профиль", options=["custom", *preset_names()], index=1)
    mode = st.selectbox("Режим", options=["depart", "arrive"], index=0)
    window_start = st.text_input("Окно: начало", value="07:00")
    window_end = st.text_input("Окно: конец", value="07:30")
    max_travel_time = st.text_input("Лимит времени поездки (опц.)", value="01:30")

    preset = resolve_preset(preset_name)
    with st.expander("Тонкая настройка критерия", expanded=False):
        max_transfers = st.number_input("Макс. пересадок", min_value=0, value=int(preset.max_transfers))
        transfer_penalty = st.number_input("Штраф за пересадку", min_value=0.0, value=float(preset.transfer_penalty))
        fare_per_boarding = st.number_input("Стоимость посадки (база)", min_value=0.0, value=float(preset.fare_per_boarding))
        waiting_weight = st.number_input("Вес ожидания", min_value=0.0, value=float(preset.weights.waiting_time))
        in_vehicle_weight = st.number_input("Вес времени в транспорте", min_value=0.0, value=float(preset.weights.in_vehicle_time))
        walking_weight = st.number_input("Вес пешего времени", min_value=0.0, value=float(preset.weights.walking_time))
        distance_weight = st.number_input("Вес расстояния", min_value=0.0, value=float(preset.weights.distance))
        fare_weight = st.number_input("Вес стоимости", min_value=0.0, value=float(preset.weights.fare))
        allow_start_wait = st.checkbox("Разрешать стартовое ожидание", value=bool(preset.allow_start_wait))
        allow_final_wait = st.checkbox("Разрешать финальное ожидание", value=bool(preset.allow_final_wait))
        max_start_wait = st.text_input("Макс. стартовое ожидание (опц.)", value="")
        max_final_wait = st.text_input("Макс. финальное ожидание (опц.)", value="")


tabs = st.tabs(["Маршрут", "Изохроны", "Пайплайн", "Полигоны", "Справка"])


with tabs[0]:
    st.subheader("Кратчайший путь")
    with st.form("path_form"):
        c1, c2 = st.columns(2)
        with c1:
            origin_raw = st.text_input("Откуда", value="zone:3")
        with c2:
            destination_raw = st.text_input("Куда", value="zone:20")
        submitted = st.form_submit_button("Найти маршрут", use_container_width=True)

    if submitted:
        try:
            router = load_router(data_path)
            params = build_params(
                window_start=window_start,
                window_end=window_end,
                max_transfers=int(max_transfers),
                max_travel_time=max_travel_time,
                transfer_penalty=float(transfer_penalty),
                fare_per_boarding=float(fare_per_boarding),
                allow_start_wait=bool(allow_start_wait),
                allow_final_wait=bool(allow_final_wait),
                max_start_wait=max_start_wait,
                max_final_wait=max_final_wait,
                waiting_weight=float(waiting_weight),
                in_vehicle_weight=float(in_vehicle_weight),
                walking_weight=float(walking_weight),
                distance_weight=float(distance_weight),
                fare_weight=float(fare_weight),
            )
            origin = parse_node(origin_raw)
            destination = parse_node(destination_raw)
            algorithm_started_at = time.perf_counter()
            result = router.shortest_path(origin, destination, params=params, mode=mode)
            algorithm_elapsed_s = time.perf_counter() - algorithm_started_at
            if result is None:
                st.metric("Время алгоритма", format_elapsed_s(algorithm_elapsed_s))
                st.warning("Маршрут не найден при текущих ограничениях.")
            else:
                m1, m2, m3, m4, m_algo = st.columns(5)
                m1.metric("Обобщенная стоимость", f"{result.generalized_cost:.2f}")
                m2.metric("Время в пути", format_time_s(result.travel_time_s))
                m3.metric("Пересадки", str(result.transfers))
                m4.metric("Дистанция", f"{result.distance_km:.2f} км")

                m_algo.metric("Время алгоритма", format_elapsed_s(algorithm_elapsed_s))

                m5, m6, m7, m8 = st.columns(4)
                m5.metric("Отправление", format_time_s(result.departure_time_s) or "—")
                m6.metric("Прибытие", format_time_s(result.arrival_time_s))
                m7.metric("Ожидание", format_time_s(result.wait_time_s))
                m8.metric("В транспорте", format_time_s(result.in_vehicle_time_s))

                segment_df = pd.DataFrame(router.segment_dicts(result.segment_ids))
                if not segment_df.empty:
                    segment_df["step"] = range(1, len(segment_df) + 1)
                    segment_df["dep_hms"] = segment_df["dep_s"].apply(format_time_s)
                    segment_df["arr_hms"] = segment_df["arr_s"].apply(format_time_s)
                    segment_df["duration_hms"] = segment_df["travel_time_s"].apply(format_time_s)
                    st.dataframe(
                        segment_df[
                            [
                                "step",
                                "mode",
                                "line_id",
                                "from",
                                "to",
                                "duration_hms",
                                "dep_hms",
                                "arr_hms",
                                "length_km",
                            ]
                        ],
                        use_container_width=True,
                    )
                render_path_charts(segment_df, result)
        except Exception as exc:
            st.error(f"Ошибка расчета маршрута: {exc}")


with tabs[1]:
    st.subheader("Изохроны и аналитика доступности")
    with st.form("iso_form"):
        c1, c2, c3 = st.columns(3)
        with c1:
            seeds_raw = st.text_input("Опорные узлы (через запятую)", value="zone:3")
        with c2:
            sort_by = st.selectbox("Сортировка", options=["node", "cost", "time"], index=0)
        with c3:
            include_unreachable = st.checkbox("Включать недостижимые", value=False)

        c4, c5 = st.columns(2)
        with c4:
            reachable_within_raw = st.text_input("Фильтр: достижимо за (опц.)", value="01:00")
        with c5:
            max_cost_raw = st.text_input("Фильтр: max generalized cost (опц.)", value="")

        c6, c7 = st.columns(2)
        with c6:
            map_thresholds_raw = st.text_input(
                "Пороги карты/изохрон",
                value="00:10,00:20,00:30,00:45,01:00",
            )
        with c7:
            map_buffer_distance_m = st.number_input(
                "Радиус пешей окрестности, м",
                min_value=10.0,
                value=600.0,
                step=50.0,
            )
            show_map_polygons = st.checkbox("Показывать полигоны на карте", value=True)

        submit_iso = st.form_submit_button("Посчитать изохроны", use_container_width=True)

    if submit_iso:
        try:
            router = load_router(data_path)
            params = build_params(
                window_start=window_start,
                window_end=window_end,
                max_transfers=int(max_transfers),
                max_travel_time=max_travel_time,
                transfer_penalty=float(transfer_penalty),
                fare_per_boarding=float(fare_per_boarding),
                allow_start_wait=bool(allow_start_wait),
                allow_final_wait=bool(allow_final_wait),
                max_start_wait=max_start_wait,
                max_final_wait=max_final_wait,
                waiting_weight=float(waiting_weight),
                in_vehicle_weight=float(in_vehicle_weight),
                walking_weight=float(walking_weight),
                distance_weight=float(distance_weight),
                fare_weight=float(fare_weight),
            )
            seeds = parse_nodes_list(seeds_raw)
            algorithm_started_at = time.perf_counter()
            rows_dict = router.isochrone(seeds=seeds, params=params, mode=mode)
            algorithm_elapsed_s = time.perf_counter() - algorithm_started_at
            sorted_rows = sort_iso_rows(list(rows_dict.values()), sort_by=sort_by)
            reachable_within_s = parse_optional_time_s(reachable_within_raw)
            max_cost = float(max_cost_raw) if max_cost_raw.strip() else None
            export_rows = filter_iso_rows(
                rows=sorted_rows,
                include_unreachable=include_unreachable,
                reachable_within_s=reachable_within_s,
                max_generalized_cost=max_cost,
            )

            reachable_total = sum(1 for row in sorted_rows if row.reachable)
            e1, e2, e3, e4 = st.columns(4)
            e1.metric("Всего объектов", str(len(sorted_rows)))
            e2.metric("Достижимых", str(reachable_total))
            e3.metric("В выгрузке", str(len(export_rows)))

            e4.metric("Время алгоритма", format_elapsed_s(algorithm_elapsed_s))

            df_export = iso_rows_to_dataframe(export_rows)
            render_iso_charts(df_export)

            if not df_export.empty:
                st.dataframe(df_export, use_container_width=True, hide_index=True)

            if coords_path.strip():
                try:
                    coordinates = load_coordinates(coords_path)
                    if not df_export.empty:
                        polygon_thresholds = (
                            parse_time_thresholds(map_thresholds_raw) if show_map_polygons else None
                        )
                        points_payload, points_summary, polygons_payload, polygons_summary = build_map_layers(
                            rows=export_rows,
                            coordinates=coordinates,
                            polygon_thresholds_s=polygon_thresholds,
                            cluster_link_distance_m=1200.0,
                            min_points=3,
                            method="buffer",
                            concave_k=4,
                            buffer_distance_m=float(map_buffer_distance_m),
                        )
                        if points_summary["features_total"] > 0:
                            st.markdown("#### Карта изохрон")
                            render_folium_isochrone_map(points_payload, polygons_payload)
                            if polygons_summary is not None:
                                st.caption(
                                    "На карте: "
                                    f"{points_summary['features_total']} точек и "
                                    f"{polygons_summary['polygons_total']} полигонов."
                                )
                        else:
                            st.info("Карта не построена: нет совпадающих координат для отфильтрованных узлов.")
                except Exception as exc:
                    st.warning(f"Не удалось построить карту: {exc}")
        except Exception as exc:
            st.error(f"Ошибка расчета изохрон: {exc}")


with tabs[2]:
    st.subheader("Полный пайплайн: точки + summary + полигоны")
    with st.form("pipeline_form"):
        p1, p2 = st.columns(2)
        with p1:
            pipeline_seeds_raw = st.text_input("Опорные узлы", value="zone:3")
            out_dir_raw = st.text_input("Папка вывода", value="outputs")
            out_prefix_raw = st.text_input("Префикс файлов", value="iso_layer")
        with p2:
            reachable_within_pipe = st.text_input("Фильтр reachable-within", value="01:00")
            max_cost_pipe = st.text_input("Фильтр max cost", value="")
            summary_thresholds_raw = st.text_input("Пороги summary", value="00:10,00:20,00:30,01:00")
            polygon_thresholds_raw = st.text_input("Пороги полигонов", value="00:10,00:20,00:30,00:45,01:00")

        p3, p4, p5 = st.columns(3)
        with p3:
            poly_method = st.selectbox("Метод полигонов", options=["buffer", "concave", "convex"], index=0)
        with p4:
            pipeline_buffer_distance_m = st.number_input("buffer-distance (m)", min_value=10.0, value=600.0, step=50.0)
        with p5:
            cluster_dist = st.number_input("cluster-link-distance (m)", min_value=100.0, value=1200.0, step=100.0)
        concave_k = st.number_input("concave k", min_value=3, value=4, step=1)
        min_points = st.number_input("min-points", min_value=3, value=3, step=1)
        strict_coords = st.checkbox("Падать при отсутствии координат", value=False)

        run_pipeline = st.form_submit_button("Запустить пайплайн", use_container_width=True)

    if run_pipeline:
        try:
            if not coords_path.strip():
                st.error("Нужно заполнить путь к CSV координат в боковой панели.")
            else:
                router = load_router(data_path)
                params = build_params(
                    window_start=window_start,
                    window_end=window_end,
                    max_transfers=int(max_transfers),
                    max_travel_time=max_travel_time,
                    transfer_penalty=float(transfer_penalty),
                    fare_per_boarding=float(fare_per_boarding),
                    allow_start_wait=bool(allow_start_wait),
                    allow_final_wait=bool(allow_final_wait),
                    max_start_wait=max_start_wait,
                    max_final_wait=max_final_wait,
                    waiting_weight=float(waiting_weight),
                    in_vehicle_weight=float(in_vehicle_weight),
                    walking_weight=float(walking_weight),
                    distance_weight=float(distance_weight),
                    fare_weight=float(fare_weight),
                )
                algorithm_started_at = time.perf_counter()
                rows_dict = router.isochrone(
                    seeds=parse_nodes_list(pipeline_seeds_raw),
                    params=params,
                    mode=mode,
                )
                algorithm_elapsed_s = time.perf_counter() - algorithm_started_at
                sorted_rows = sort_iso_rows(list(rows_dict.values()), sort_by="node")
                export_rows = filter_iso_rows(
                    rows=sorted_rows,
                    include_unreachable=False,
                    reachable_within_s=parse_optional_time_s(reachable_within_pipe),
                    max_generalized_cost=float(max_cost_pipe) if max_cost_pipe.strip() else None,
                )

                out_dir = Path(out_dir_raw)
                out_dir.mkdir(parents=True, exist_ok=True)
                points_output = out_dir / f"{out_prefix_raw}_points.geojson"
                summary_output = out_dir / f"{out_prefix_raw}_summary.csv"
                polygons_output = out_dir / f"{out_prefix_raw}_polygons.geojson"

                coordinates = load_coordinates(coords_path)
                points_payload, points_summary, polygons_payload, polygons_summary = build_map_layers(
                    rows=export_rows,
                    coordinates=coordinates,
                    polygon_thresholds_s=parse_time_thresholds(polygon_thresholds_raw),
                    cluster_link_distance_m=float(cluster_dist),
                    min_points=int(min_points),
                    method=poly_method,
                    concave_k=int(concave_k),
                    buffer_distance_m=float(pipeline_buffer_distance_m),
                )
                if strict_coords and points_summary["missing_coordinates_total"] > 0:
                    raise ValueError(
                        "Отсутствуют координаты для части узлов: "
                        f"{points_summary['missing_coordinates_examples']}"
                    )
                points_output.write_text(
                    json.dumps(points_payload, ensure_ascii=False, indent=2),
                    encoding="utf-8",
                )
                summary_payload = write_isochrone_summary_csv(
                    rows={"all": sorted_rows, "exported": export_rows},
                    output_path=summary_output,
                    thresholds_s=parse_time_thresholds(summary_thresholds_raw),
                    format_time_s=format_time_s,
                )
                if polygons_payload is None or polygons_summary is None:
                    polygons_payload = {"type": "FeatureCollection", "features": [], "metadata": {}}
                    polygons_summary = {
                        "points_total": points_summary["features_total"],
                        "thresholds_total": 0,
                        "polygons_total": 0,
                        "method": poly_method,
                    }
                write_isochrone_polygons_geojson(polygons_payload, polygons_output)

                st.success("Пайплайн завершен.")
                q1, q2, q3, q4, q5 = st.columns(5)
                q1.metric("Точек в GeoJSON", str(points_summary["features_total"]))
                q2.metric("Без координат", str(points_summary["missing_coordinates_total"]))
                q3.metric("Строк summary", str(len(summary_payload)))
                q4.metric("Полигонов", str(polygons_summary["polygons_total"]))
                q5.metric("Время алгоритма", format_elapsed_s(algorithm_elapsed_s))

                st.code(
                    f"Points:   {points_output}\nSummary:  {summary_output}\nPolygons: {polygons_output}",
                    language="text",
                )

                with st.expander("Предпросмотр summary"):
                    st.dataframe(pd.DataFrame(summary_payload), use_container_width=True)

                st.markdown("#### Карта изохрон")
                render_folium_isochrone_map(points_payload, polygons_payload)

                with st.expander("Скачать результаты", expanded=True):
                    st.download_button(
                        "Скачать points.geojson",
                        data=points_output.read_bytes(),
                        file_name=points_output.name,
                        mime="application/geo+json",
                    )
                    st.download_button(
                        "Скачать summary.csv",
                        data=summary_output.read_bytes(),
                        file_name=summary_output.name,
                        mime="text/csv",
                    )
                    st.download_button(
                        "Скачать polygons.geojson",
                        data=polygons_output.read_bytes(),
                        file_name=polygons_output.name,
                        mime="application/geo+json",
                    )
        except Exception as exc:
            st.error(f"Ошибка пайплайна: {exc}")


with tabs[3]:
    st.subheader("Отдельная полигонализация из points GeoJSON")
    with st.form("poly_form"):
        g1, g2 = st.columns(2)
        with g1:
            points_geojson_path = st.text_input("Файл points.geojson", value="outputs/iso_layer_points.geojson")
            polygons_geojson_out = st.text_input("Выход polygons.geojson", value="outputs/iso_layer_polygons.geojson")
        with g2:
            thresholds_poly_raw = st.text_input("Пороги", value="00:10,00:20,00:30,00:45,01:00")
            method_poly = st.selectbox("Метод", options=["buffer", "concave", "convex"], index=0, key="poly_method_tab")
            buffer_distance_tab = st.number_input("buffer distance (m)", min_value=10.0, value=600.0, step=50.0, key="poly_buffer_tab")
            concave_k_tab = st.number_input("concave k", min_value=3, value=4, step=1, key="poly_k_tab")
            cluster_tab = st.number_input("cluster distance (m)", min_value=100.0, value=1200.0, step=100.0, key="poly_dist_tab")
            min_points_tab = st.number_input("min points", min_value=3, value=3, step=1, key="poly_min_tab")
        run_poly = st.form_submit_button("Построить полигоны", use_container_width=True)

    if run_poly:
        try:
            points = load_isochrone_points_geojson(points_geojson_path)
            payload, summary = build_isochrone_polygons(
                points=points,
                thresholds_s=parse_time_thresholds(thresholds_poly_raw),
                cluster_link_distance_m=float(cluster_tab),
                min_points=int(min_points_tab),
                method=method_poly,
                concave_k=int(concave_k_tab),
                buffer_distance_m=float(buffer_distance_tab),
            )
            out_path = Path(polygons_geojson_out)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            write_isochrone_polygons_geojson(payload, out_path)

            st.success(f"Готово: {out_path}")
            s1, s2, s3 = st.columns(3)
            s1.metric("Точек", str(summary["points_total"]))
            s2.metric("Порогов", str(summary["thresholds_total"]))
            s3.metric("Полигонов", str(summary["polygons_total"]))
            st.json(summary)
        except Exception as exc:
            st.error(f"Ошибка полигонализации: {exc}")


with tabs[4]:
    st.subheader("Как запускать")
    st.markdown(
        """
**Запуск приложения**
```powershell
streamlit run .\\app.py
```

**Что внутри интерфейса**
- `Маршрут`: поиск кратчайшего пути и разбивка времени по компонентам.
- `Изохроны`: массовый расчет до всех объектов, графики распределения и доступности.
- `Пайплайн`: один клик для `points.geojson + summary.csv + polygons.geojson`.
- `Полигоны`: отдельный запуск полигонализации из существующего points-слоя.
"""
    )
    st.markdown('<div class="small-note">Подсказка: для карт и полигонов нужен CSV координат узлов.</div>', unsafe_allow_html=True)

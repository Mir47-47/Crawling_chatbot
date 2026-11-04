from __future__ import annotations

import json
import os
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any
from urllib.parse import parse_qsl, quote, urlencode, urlsplit, urlunsplit

from src.tool_types import ToolResultItem
from src.tools.common import compact
from src.web_fetcher import USER_AGENT

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_KEY_FILE = ROOT / "API_KEY.md"
SECRET_QUERY_KEYS = {"servicekey", "apikey", "api_key", "key"}

ROUTE_NO_RE = re.compile(r"(?<![A-Za-z0-9])([A-Za-z]?\d{1,4})(?:\s*번)?(?![A-Za-z0-9])", re.IGNORECASE)

DISPLAY_KEY_LABELS = {
    "routeNo": "노선번호",
    "routeNm": "노선명",
    "busRouteNm": "노선명",
    "routeno": "노선번호",
    "routeno2": "노선번호",
    "ROUTE_NO": "노선번호",
    "ROUTE_NM": "노선명",
    "RTE_NM": "노선명",
    "BUS_STOP_ID": "정류소ID",
    "BUS_NODE_ID": "정류소노드ID",
    "STOP_NAME": "최근 통과 정류소",
    "DESTINATION": "행선지",
    "EXTIME_MIN": "도착예정",
    "EXTIME_SEC": "도착예정초",
    "STATUS_POS": "잔여정류장",
    "INFO_OFFER_TM": "정보생성시각",
    "MSG_TP": "메시지유형",
    "nodeNm": "정류장",
    "stationNm": "정류장",
    "stNm": "정류장",
    "stopName": "정류장",
    "BUSSTOP_NM": "정류장",
    "NODE_NM": "정류장",
    "NODENM": "정류장",
    "arrmsg1": "도착정보1",
    "arrmsg2": "도착정보2",
    "predictTime1": "예상시간1",
    "predictTime2": "예상시간2",
    "vehId1": "차량1",
    "vehId2": "차량2",
    "gpsX": "경도",
    "gpsY": "위도",
    "x": "경도",
    "y": "위도",
}

PREFERRED_KEYS = [
    "routeNo", "routeNm", "busRouteNm", "routeno", "ROUTE_NO", "ROUTE_NM", "RTE_NM",
    "nodeNm", "stationNm", "stNm", "stopName", "BUSSTOP_NM", "NODE_NM", "NODENM",
    "BUS_STOP_ID", "BUS_NODE_ID", "STOP_NAME", "DESTINATION",
    "EXTIME_MIN", "EXTIME_SEC", "STATUS_POS", "INFO_OFFER_TM", "MSG_TP",
    "arrmsg1", "arrmsg2", "predictTime1", "predictTime2", "vehId1", "vehId2",
    "gpsX", "gpsY", "x", "y",
]

ROUTE_FIELD_KEYS = (
    "routeNo",
    "routeNm",
    "busRouteNm",
    "routeno",
    "routeno2",
    "ROUTE_NO",
    "ROUTE_NM",
    "RTE_NM",
)

STATION_NAME_FIELD_KEYS = (
    "BUSSTOP_NM",
    "BUSSTOP_NAME",
    "BUS_STOP_NM",
    "BUS_STOP_NAME",
    "NODE_NM",
    "NODENM",
    "STOP_NAME",
    "STAT_NM",
    "STATION_NM",
    "busStopNm",
    "busStopName",
    "nodeNm",
    "stopName",
    "stationNm",
    "stNm",
    "statNm",
    "정류소명",
    "정류장명",
)

STATION_ID_FIELD_KEYS = (
    "BUSSTOP_ID",
    "BUSSTOP_NO",
    "BUS_STOP_ID",
    "BUS_NODE_ID",
    "NODEID",
    "BUS_STOP_NO",
    "NODE_ID",
    "STOP_ID",
    "STOP_NO",
    "STAT_ID",
    "STATION_ID",
    "ARS_ID",
    "busStopId",
    "busStopID",
    "busNodeId",
    "nodeId",
    "stopId",
    "stationId",
    "arsId",
    "정류소번호",
    "정류소ID",
)

CNU_STOP_IDS: dict[str, list[str]] = {
    "충남대학교": ["186042600", "186042590", "42600", "42590"],
    "충남대": ["186042600", "186042590", "42600", "42590"],
    "정문": ["186042600", "186042590", "42600", "42590"],
    "서문": ["186042530", "186046400", "42530", "46400"],
    "충대서문": ["186042530", "186046400", "42530", "46400"],
    "농대": ["186042740", "42740"],
    "충대농대": ["186042740", "42740"],
    "충대농대종점": ["186042740", "42740"],
    "한빛아파트": ["186042720", "186042730", "42720", "42730"],
}

CNU_STOP_NAMES_BY_ID = {
    "186042600": "충남대학교",
    "186042590": "충남대학교",
    "42600": "충남대학교",
    "42590": "충남대학교",
    "186042530": "충대서문",
    "186046400": "충대서문",
    "42530": "충대서문",
    "46400": "충대서문",
    "186042740": "충대농대종점",
    "42740": "충대농대종점",
    "186042720": "한빛아파트",
    "186042730": "한빛아파트",
    "42720": "한빛아파트",
    "42730": "한빛아파트",
}


@dataclass(frozen=True)
class PublicBusApiConfig:
    endpoint: str
    service_key: str
    key_file: Path = DEFAULT_KEY_FILE
    enabled: bool = True
    timeout: int = 5
    num_rows: int = 10
    response_type: str = "json"

    @property
    def configured(self) -> bool:
        return bool(self.endpoint.strip() and self.service_key.strip() and self.enabled)


@dataclass(frozen=True)
class PublicBusStationApiConfig:
    endpoint: str
    service_key: str
    key_file: Path = DEFAULT_KEY_FILE
    enabled: bool = True
    timeout: int = 5
    num_rows: int = 1000
    max_pages: int = 10
    response_type: str = "json"
    extra_params: dict[str, str] = field(default_factory=dict)

    @property
    def configured(self) -> bool:
        return bool(self.endpoint.strip() and self.service_key.strip() and self.enabled)


@dataclass(frozen=True)
class PublicBusLocationApiConfig:
    endpoint: str
    service_key: str
    key_file: Path = DEFAULT_KEY_FILE
    enabled: bool = True
    timeout: int = 5
    num_rows: int = 20
    response_type: str = "json"

    @property
    def configured(self) -> bool:
        return bool(self.endpoint.strip() and self.service_key.strip() and self.enabled)


_STATION_ITEMS_CACHE: dict[tuple[str, int, int, str, str, str], tuple[list[dict[str, Any]], str | None]] = {}


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "y", "on"}


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def _parse_params(raw: str | None) -> dict[str, str]:
    text = str(raw or "").strip().strip("`")
    if not text:
        return {}
    if text.startswith("?"):
        text = text[1:]
    params: dict[str, str] = {}
    for key, value in parse_qsl(text, keep_blank_values=True):
        if key and value:
            params[key] = value
    if params:
        return params
    # Also accept comma-separated key=value pairs in API_KEY.md.
    for part in text.split(","):
        if "=" not in part:
            continue
        key, value = part.split("=", 1)
        key = key.strip()
        value = value.strip()
        if key and value:
            params[key] = value
    return params


def _read_key_file(path: Path) -> dict[str, str]:
    if not path.exists():
        return {}
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except Exception:
        return {}
    values: dict[str, str] = {}
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        match = re.match(r"[-*`\s]*([A-Za-z_ -]{2,40})\s*[:=]\s*(.+?)\s*`?$", line)
        if not match:
            continue
        key = re.sub(r"[^A-Za-z0-9]", "", match.group(1)).upper()
        value = match.group(2).strip().strip("`").strip()
        if key in {
            "STATIONENDPOINT", "STATIONENDPOINTURL", "STATIONAPIENDPOINT", "STATIONAPIENDPOINTURL",
            "BUSSTATIONENDPOINT", "BUSSTATIONENDPOINTURL", "BUSSTATIONAPIENDPOINT", "BUSSTATIONAPIENDPOINTURL",
            "DATASTATIONENDPOINT", "DATASTATIONENDPOINTURL",
        }:
            values["station_endpoint"] = value
        elif key in {
            "STATIONKEY", "STATIONSERVICEKEY", "STATIONAPIKEY", "BUSSTATIONKEY",
            "BUSSTATIONSERVICEKEY", "BUSSTATIONAPIKEY", "DATASTATIONKEY",
            "DATASTATIONSERVICEKEY", "DATASTATIONENDKEY",
        }:
            values["station_service_key"] = value
        elif key in {
            "STATIONPARAMS", "STATIONEXTRAPARAMS", "STATIONAPIPARAMS",
            "BUSSTATIONPARAMS", "BUSSTATIONEXTRAPARAMS", "BUSSTATIONAPIPARAMS",
            "DATASTATIONPARAMS", "DATASTATIONEXTRAPARAMS", "DATASTATIONAPIPARAMS",
        }:
            values["station_params"] = value
        elif key in {
            "ENDPOINT", "ENDPOINTURL", "URL", "BUSAPIENDPOINT",
            "DATAPORTALENDPOINT", "DATAPORTALENDPOINTURL",
            "DATAPOTALENDPOINT", "DATAPOTALENDPOINTURL",
        }:
            values["endpoint"] = value
        elif key in {
            "KEY", "APIKEY", "SERVICEKEY", "BUSAPIKEY",
            "DATAPORTALKEY", "DATAPORTALSERVICEKEY",
            "DATAPOTALKEY", "DATAPOTALSERVICEKEY",
        }:
            values["service_key"] = value
        elif key in {
            "LOCATIONENDPOINT", "LOCATIONENDPOINTURL", "LOCATIONAPIENDPOINT", "LOCATIONAPIENDPOINTURL",
            "BUSLOCATIONENDPOINT", "BUSLOCATIONENDPOINTURL", "BUSLOCATIONAPIENDPOINT", "BUSLOCATIONAPIENDPOINTURL",
            "DATALOCATIONENDPOINT", "DATALOCATIONENDPOINTURL",
        }:
            values["location_endpoint"] = value
        elif key in {
            "LOCATIONKEY", "LOCATIONSERVICEKEY", "LOCATIONAPIKEY", "BUSLOCATIONKEY",
            "BUSLOCATIONSERVICEKEY", "BUSLOCATIONAPIKEY", "DATALOCATIONKEY", "DATALOCATIONSERVICEKEY",
            "DATALOCATIONENDKEY",
        }:
            values["location_service_key"] = value
    return values


def _extract_key_from_endpoint(endpoint: str) -> tuple[str, str]:
    if not endpoint:
        return "", ""
    split = urlsplit(endpoint)
    if not split.query:
        return endpoint, ""
    pairs = parse_qsl(split.query, keep_blank_values=True)
    kept: list[tuple[str, str]] = []
    service_key = ""
    found_secret = False
    for key, value in pairs:
        if key.lower() in SECRET_QUERY_KEYS and value:
            service_key = value
            found_secret = True
            continue
        kept.append((key, value))
    if not found_secret:
        return endpoint, ""
    clean_query = urlencode(kept, doseq=True)
    clean_endpoint = urlunsplit((split.scheme, split.netloc, split.path, clean_query, split.fragment))
    return clean_endpoint, service_key


def load_public_bus_api_config() -> PublicBusApiConfig:
    key_file = Path(os.getenv("CNU_BUS_API_KEY_FILE", str(DEFAULT_KEY_FILE))).expanduser()
    if not key_file.is_absolute():
        key_file = ROOT / key_file
    file_values = _read_key_file(key_file)
    endpoint = (
        os.getenv("CNU_BUS_API_ENDPOINT")
        or os.getenv("PUBLIC_BUS_API_ENDPOINT")
        or os.getenv("BUS_API_ENDPOINT")
        or file_values.get("endpoint")
        or ""
    ).strip()
    service_key = (
        os.getenv("CNU_BUS_API_KEY")
        or os.getenv("PUBLIC_BUS_API_KEY")
        or os.getenv("BUS_API_SERVICE_KEY")
        or file_values.get("service_key")
        or ""
    ).strip()
    clean_endpoint, extracted_key = _extract_key_from_endpoint(endpoint)
    if extracted_key and not service_key:
        service_key = extracted_key
        endpoint = clean_endpoint
    return PublicBusApiConfig(
        endpoint=endpoint,
        service_key=service_key,
        key_file=key_file,
        enabled=_env_bool("CNU_PUBLIC_BUS_API_ENABLED", True),
        timeout=_env_int("CNU_BUS_API_TIMEOUT", _env_int("CNU_TOOL_TIMEOUT", 5)),
        num_rows=_env_int("CNU_BUS_API_NUM_ROWS", 10),
        response_type=os.getenv("CNU_BUS_API_RESPONSE_TYPE", "json").strip().lower(),
    )


def load_public_bus_station_api_config() -> PublicBusStationApiConfig:
    key_file = Path(os.getenv("CNU_BUS_API_KEY_FILE", str(DEFAULT_KEY_FILE))).expanduser()
    if not key_file.is_absolute():
        key_file = ROOT / key_file
    file_values = _read_key_file(key_file)
    endpoint = (
        os.getenv("CNU_BUS_STATION_API_ENDPOINT")
        or os.getenv("PUBLIC_BUS_STATION_API_ENDPOINT")
        or os.getenv("BUS_STATION_API_ENDPOINT")
        or file_values.get("station_endpoint")
        or ""
    ).strip()
    service_key = (
        os.getenv("CNU_BUS_STATION_API_KEY")
        or os.getenv("PUBLIC_BUS_STATION_API_KEY")
        or os.getenv("BUS_STATION_API_SERVICE_KEY")
        or file_values.get("station_service_key")
        or ""
    ).strip()
    clean_endpoint, extracted_key = _extract_key_from_endpoint(endpoint)
    if extracted_key and not service_key:
        service_key = extracted_key
        endpoint = clean_endpoint
    return PublicBusStationApiConfig(
        endpoint=endpoint,
        service_key=service_key,
        key_file=key_file,
        enabled=_env_bool("CNU_BUS_STATION_API_ENABLED", _env_bool("CNU_PUBLIC_BUS_API_ENABLED", True)),
        timeout=_env_int("CNU_BUS_STATION_API_TIMEOUT", _env_int("CNU_BUS_API_TIMEOUT", _env_int("CNU_TOOL_TIMEOUT", 5))),
        num_rows=_env_int("CNU_BUS_STATION_API_NUM_ROWS", 1000),
        max_pages=_env_int("CNU_BUS_STATION_API_MAX_PAGES", 10),
        response_type=os.getenv("CNU_BUS_STATION_API_RESPONSE_TYPE", os.getenv("CNU_BUS_API_RESPONSE_TYPE", "json")).strip().lower(),
        extra_params=_parse_params(os.getenv("CNU_BUS_STATION_API_EXTRA_PARAMS") or file_values.get("station_params")),
    )


def load_public_bus_location_api_config() -> PublicBusLocationApiConfig:
    key_file = Path(os.getenv("CNU_BUS_API_KEY_FILE", str(DEFAULT_KEY_FILE))).expanduser()
    if not key_file.is_absolute():
        key_file = ROOT / key_file
    file_values = _read_key_file(key_file)
    endpoint = (
        os.getenv("CNU_BUS_LOCATION_API_ENDPOINT")
        or os.getenv("PUBLIC_BUS_LOCATION_API_ENDPOINT")
        or os.getenv("BUS_LOCATION_API_ENDPOINT")
        or file_values.get("location_endpoint")
        or ""
    ).strip()
    service_key = (
        os.getenv("CNU_BUS_LOCATION_API_KEY")
        or os.getenv("PUBLIC_BUS_LOCATION_API_KEY")
        or os.getenv("BUS_LOCATION_API_SERVICE_KEY")
        or file_values.get("location_service_key")
        or ""
    ).strip()
    clean_endpoint, extracted_key = _extract_key_from_endpoint(endpoint)
    if extracted_key and not service_key:
        service_key = extracted_key
        endpoint = clean_endpoint
    return PublicBusLocationApiConfig(
        endpoint=endpoint,
        service_key=service_key,
        key_file=key_file,
        enabled=_env_bool("CNU_BUS_LOCATION_API_ENABLED", _env_bool("CNU_PUBLIC_BUS_API_ENABLED", True)),
        timeout=_env_int("CNU_BUS_LOCATION_API_TIMEOUT", _env_int("CNU_BUS_API_TIMEOUT", _env_int("CNU_TOOL_TIMEOUT", 5))),
        num_rows=_env_int("CNU_BUS_LOCATION_API_NUM_ROWS", 20),
        response_type=os.getenv("CNU_BUS_LOCATION_API_RESPONSE_TYPE", os.getenv("CNU_BUS_API_RESPONSE_TYPE", "json")).strip().lower(),
    )


def redacted_endpoint(endpoint: str) -> str:
    clean, _ = _extract_key_from_endpoint(endpoint)
    return clean or endpoint


def _route_no_from_query(query: str) -> str:
    match = ROUTE_NO_RE.search(query or "")
    return _normalize_route_no(match.group(1)) if match else ""


def _normalize_route_no(value: Any) -> str:
    raw = re.sub(r"\s+", "", str(value or "")).upper().replace("번", "")
    if not raw:
        return ""
    match = re.search(r"(?<![A-Z0-9])([A-Z]?\d{1,4})(?![A-Z0-9])", raw)
    return match.group(1) if match else raw


def _format_route_no(route_no: str) -> str:
    route_no = _normalize_route_no(route_no)
    return f"{route_no}번" if route_no and not route_no.endswith("번") else route_no


def _compact_query(text: str) -> str:
    return re.sub(r"\s+", "", text or "")


def _origin_from_query(query: str) -> str:
    text = re.sub(r"\s+", " ", str(query or "")).strip()
    if not text:
        return ""
    target = r"(?:충남대학교|충남대|충대|학교|캠퍼스)"
    patterns = (
        rf"(.{{1,40}}?)(?:\s*(?:근처|쪽))?에서(?:는|부터)?\s*(?={target})",
        rf"(.{{1,40}}?)(?:\s*(?:근처|쪽))?에서(?:는|부터)?\s*(?:{target})(?:행|까지|로)?",
        r"(.{1,40}?)(?:\s*(?:근처|쪽))?에서(?:는|부터)?\s*(?=(?:[A-Za-z]?\d{1,4})번|버스|시내버스|일반버스|도착|언제|몇시|몇분)",
    )
    for pattern in patterns:
        match = re.search(pattern, text)
        if not match:
            continue
        origin = match.group(1).strip(" ,./?~")
        origin = re.sub(r"^(?:오늘|내일|지금|현재|평일|주말|이번 주|이번주)\s+", "", origin).strip()
        origin_key = _compact_query(origin)
        if origin and origin_key not in {"충남대", "충남대학교", "충대", "학교", "캠퍼스", "버스실시간정보"}:
            return origin
    return ""


def _query_time_text() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M")


def _env_csv(name: str, default: str) -> list[str]:
    raw = os.getenv(name, default)
    return [part.strip() for part in raw.split(",") if part.strip()]


def _stop_ids_from_query(query: str) -> list[str]:
    q = _compact_query(query)
    explicit = re.findall(r"(?<!\d)(\d{5})(?!\d)", q)
    if explicit:
        return list(dict.fromkeys(explicit))
    stop_ids: list[str] = []
    for keyword, ids in CNU_STOP_IDS.items():
        if _compact_query(keyword) in q:
            stop_ids.extend(ids)
    if stop_ids:
        return list(dict.fromkeys(stop_ids))
    # Campus chatbot context: if the user asks a route arrival without naming a
    # stop, check representative CNU-area stops instead of answering from the
    # shuttle page.
    if (
        _route_no_from_query(query)
        or any(term in q for term in ("충남대", "충남대학교", "학교", "캠퍼스"))
        or any(term in q for term in ("버스도착", "도착정보", "도착", "몇시", "몇분", "언제와", "언제도착"))
    ):
        return _env_csv("CNU_BUS_API_DEFAULT_ARS_IDS", "186042600,186042590,186042740,42600,42590,42740")
    return []


def _operation_endpoint(endpoint: str, param_name: str) -> str:
    split = urlsplit(endpoint)
    path = split.path.rstrip("/")
    if path.endswith("/arrive"):
        operation = "getArrInfoByStopID" if param_name == "BusStopID" else "getArrInfoByUid"
        path = f"{path}/{operation}"
        return urlunsplit((split.scheme, split.netloc, path, split.query, split.fragment))
    return endpoint


def _replace_placeholders(endpoint: str, query: str, service_key: str) -> str:
    route_no = _route_no_from_query(query)
    stop_ids = _stop_ids_from_query(query)
    stop_id = stop_ids[0] if stop_ids else ""
    values = {
        "serviceKey": service_key,
        "SERVICE_KEY": service_key,
        "apiKey": service_key,
        "API_KEY": service_key,
        "key": service_key,
        "query": quote(query or ""),
        "keyword": quote(query or ""),
        "routeNo": quote(route_no),
        "route_no": quote(route_no),
        "arsId": quote(stop_id),
        "BusStopID": quote(stop_id),
        "busStopID": quote(stop_id),
        "stopName": quote(query or ""),
        "stationName": quote(query or ""),
    }
    out = endpoint
    for key, value in values.items():
        out = out.replace("{" + key + "}", value)
    return out


def _has_query_key(url: str, key_name: str) -> bool:
    split = urlsplit(url)
    return any(key.lower() == key_name.lower() for key, _ in parse_qsl(split.query, keep_blank_values=True))


def _append_raw_query(url: str, key: str, value: str) -> str:
    if not value:
        return url
    sep = "&" if urlsplit(url).query else "?"
    return f"{url}{sep}{key}={value}"


def _append_encoded_params(url: str, params: dict[str, str]) -> str:
    filtered = {key: value for key, value in params.items() if value and not _has_query_key(url, key)}
    if not filtered:
        return url
    sep = "&" if urlsplit(url).query else "?"
    return f"{url}{sep}{urlencode(filtered)}"


def build_public_bus_api_url(config: PublicBusApiConfig, query: str) -> str:
    urls = build_public_bus_api_urls(config, query)
    return urls[0] if urls else _replace_placeholders(config.endpoint, query, config.service_key)


def build_public_bus_api_urls(config: PublicBusApiConfig, query: str) -> list[str]:
    stop_ids = _stop_ids_from_query(query)
    return build_public_bus_api_urls_for_stop_ids(config, query, stop_ids)


def build_public_bus_api_urls_for_stop_ids(config: PublicBusApiConfig, query: str, stop_ids: list[str]) -> list[str]:
    if stop_ids and urlsplit(config.endpoint).path.rstrip("/").endswith("/arrive"):
        urls: list[str] = []
        for stop_id in stop_ids[: _env_int("CNU_BUS_API_MAX_STOPS", 5)]:
            param_name = "arsId" if len(stop_id) == 5 else "BusStopID"
            url = _replace_placeholders(_operation_endpoint(config.endpoint, param_name), query, config.service_key)
            urls.append(_finalize_api_url(url, config, {param_name: stop_id}))
        return urls
    url = _replace_placeholders(config.endpoint, query, config.service_key)
    return [_finalize_api_url(url, config, {})]


def _station_operation_endpoint(endpoint: str) -> str:
    split = urlsplit(endpoint)
    path = split.path.rstrip("/")
    if path.endswith("/GetStatListService"):
        path = f"{path}/getStatList"
    return urlunsplit((split.scheme, split.netloc, path, split.query, split.fragment))


def build_public_bus_station_api_url(config: PublicBusStationApiConfig, page_no: int = 1, station_name: str = "") -> str:
    url = _station_operation_endpoint(config.endpoint)
    if not _has_query_key(url, "serviceKey"):
        url = _append_raw_query(url, "serviceKey", config.service_key)
    params: dict[str, str] = {
        "pageNo": str(page_no),
        "numOfRows": str(config.num_rows),
    }
    params.update(config.extra_params)
    if station_name and not any(key.lower() == "nodenm" for key in params):
        params["NODENM"] = station_name
    if config.response_type:
        params["type"] = config.response_type
    return _append_encoded_params(url, params)


def _location_operation_endpoint(endpoint: str) -> str:
    split = urlsplit(endpoint)
    path = split.path.rstrip("/")
    if path.endswith("/busposinfo"):
        path = f"{path}/getBusPosByRtid"
    return urlunsplit((split.scheme, split.netloc, path, split.query, split.fragment))


def build_public_bus_location_api_url(config: PublicBusLocationApiConfig, bus_route_id: str) -> str:
    url = _location_operation_endpoint(config.endpoint)
    if not _has_query_key(url, "serviceKey"):
        url = _append_raw_query(url, "serviceKey", config.service_key)
    params: dict[str, str] = {
        "busRouteId": str(bus_route_id or "").strip(),
        "pageNo": "1",
        "numOfRows": str(config.num_rows),
    }
    if config.response_type:
        params["_type"] = config.response_type
    return _append_encoded_params(url, params)


def _finalize_api_url(url: str, config: PublicBusApiConfig, extra_params: dict[str, str]) -> str:
    if not _has_query_key(url, "serviceKey"):
        # Public Data Portal keys are often already URL-encoded. Append the key
        # raw to avoid accidental double-encoding.
        url = _append_raw_query(url, "serviceKey", config.service_key)
    params: dict[str, str] = dict(extra_params)
    if config.num_rows > 0:
        params["numOfRows"] = str(config.num_rows)
    params["pageNo"] = "1"
    if config.response_type:
        params["_type"] = config.response_type
    return _append_encoded_params(url, params)


def _request_text(url: str, timeout: int) -> tuple[str, str | None]:
    try:
        import requests

        response = requests.get(url, headers={"User-Agent": USER_AGENT}, timeout=timeout)
        if response.status_code < 200 or response.status_code >= 400:
            return "", f"public bus api http {response.status_code}"
        return response.text, None
    except Exception as exc:
        return "", str(exc)


def _find_json_items(value: Any) -> list[dict[str, Any]]:
    if isinstance(value, list):
        if all(isinstance(item, dict) for item in value):
            return value  # type: ignore[return-value]
        for item in value:
            found = _find_json_items(item)
            if found:
                return found
    if isinstance(value, dict):
        for key in ("item", "items", "body", "response"):
            if key in value:
                found = _find_json_items(value[key])
                if found:
                    return found
        # Some APIs return a single row as an object.
        if any(k in value for k in PREFERRED_KEYS):
            return [value]
        for child in value.values():
            found = _find_json_items(child)
            if found:
                return found
    return []


def _parse_json_items(text: str) -> tuple[list[dict[str, Any]], str | None]:
    try:
        data = json.loads(text)
    except Exception as exc:
        return [], str(exc)
    if isinstance(data, dict):
        header = data.get("response", {}).get("header", {}) if isinstance(data.get("response"), dict) else data.get("header", {})
        result_code = str(header.get("resultCode") or header.get("resultMsg") or "")
        result_msg = str(header.get("resultMsg") or "")
        if result_code and result_code not in {"00", "0", "NORMAL_CODE"} and not _find_json_items(data):
            return [], result_msg or result_code
    return _find_json_items(data), None


def _parse_xml_items(text: str) -> tuple[list[dict[str, Any]], str | None]:
    try:
        root = ET.fromstring(text.encode("utf-8"))
    except Exception as exc:
        return [], str(exc)
    result_code = (root.findtext(".//resultCode") or "").strip()
    result_msg = (root.findtext(".//resultMsg") or root.findtext(".//returnAuthMsg") or "").strip()
    items: list[dict[str, Any]] = []
    for item in root.findall(".//item"):
        row = {child.tag: (child.text or "").strip() for child in list(item)}
        if row:
            items.append(row)
    for item in root.findall(".//itemList"):
        row = {child.tag: (child.text or "").strip() for child in list(item)}
        if row:
            items.append(row)
    if not items:
        for row_elem in root.findall(".//row"):
            row = {child.tag: (child.text or "").strip() for child in list(row_elem)}
            if row:
                items.append(row)
    if result_code and result_code not in {"00", "0"} and not items:
        return [], result_msg or result_code
    return items, None


def _parse_items(text: str) -> tuple[list[dict[str, Any]], str | None]:
    stripped = (text or "").lstrip()
    if not stripped:
        return [], "empty public bus api response"
    if stripped.startswith("{") or stripped.startswith("["):
        return _parse_json_items(stripped)
    return _parse_xml_items(stripped)


def _fetch_arrival_items(config: PublicBusApiConfig, query: str, stop_ids: list[str] | None = None) -> tuple[list[dict[str, Any]], list[str], list[str], int]:
    request_urls = (
        build_public_bus_api_urls_for_stop_ids(config, query, stop_ids)
        if stop_ids is not None
        else build_public_bus_api_urls(config, query)
    )
    request_errors: list[str] = []
    all_items: list[dict[str, Any]] = []
    parse_errors: list[str] = []
    for request_url in request_urls:
        text, request_error = _request_text(request_url, config.timeout)
        if request_error:
            request_errors.append(request_error)
            continue
        items, parse_error = _parse_items(text or "")
        if parse_error:
            parse_errors.append(parse_error)
        all_items.extend(items)
    return all_items, request_errors, parse_errors, len(request_urls)


def _fetch_station_items(config: PublicBusStationApiConfig, station_name: str = "") -> tuple[list[dict[str, Any]], str | None]:
    if not config.configured:
        return [], "station api not configured"
    cache_key = (config.endpoint, config.num_rows, config.max_pages, config.response_type, urlencode(config.extra_params), station_name)
    if cache_key in _STATION_ITEMS_CACHE:
        return _STATION_ITEMS_CACHE[cache_key]
    all_items: list[dict[str, Any]] = []
    errors: list[str] = []
    for page_no in range(1, max(1, config.max_pages) + 1):
        url = build_public_bus_station_api_url(config, page_no, station_name=station_name)
        text, request_error = _request_text(url, config.timeout)
        if request_error:
            errors.append(request_error)
            if not all_items:
                break
            continue
        items, parse_error = _parse_items(text or "")
        if parse_error:
            errors.append(parse_error)
        if not items:
            break
        all_items.extend(items)
        if len(items) < max(1, config.num_rows):
            break
    error = " / ".join(dict.fromkeys(errors))[:300] if errors else None
    _STATION_ITEMS_CACHE[cache_key] = (all_items, error)
    return all_items, error


def fetch_bus_location_items(bus_route_id: str, config: PublicBusLocationApiConfig | None = None) -> tuple[list[dict[str, Any]], str | None, str]:
    config = config or load_public_bus_location_api_config()
    if not config.configured:
        return [], "location api not configured", ""
    if not str(bus_route_id or "").strip():
        return [], "busRouteId is required", ""
    url = build_public_bus_location_api_url(config, bus_route_id)
    text, request_error = _request_text(url, config.timeout)
    if request_error:
        return [], request_error, redacted_endpoint(config.endpoint)
    items, parse_error = _parse_items(text or "")
    return items, parse_error, redacted_endpoint(config.endpoint)


def _value_for_keys(item: dict[str, Any], keys: tuple[str, ...]) -> str:
    if not item:
        return ""
    lowered = {str(key).lower(): value for key, value in item.items()}
    for key in keys:
        if key in item and str(item.get(key) or "").strip():
            return str(item.get(key) or "").strip()
        value = lowered.get(key.lower())
        if value is not None and str(value or "").strip():
            return str(value or "").strip()
    return ""


def _route_no_from_item(item: dict[str, Any]) -> str:
    value = _value_for_keys(item, ROUTE_FIELD_KEYS)
    if value:
        return _normalize_route_no(value)
    for key, raw in item.items():
        key_text = str(key).lower()
        if any(token in key_text for token in ("route", "rte", "노선")):
            normalized = _normalize_route_no(raw)
            if normalized:
                return normalized
    return ""


def _route_set(items: list[dict[str, Any]]) -> set[str]:
    return {route for route in (_route_no_from_item(item) for item in items) if route}


def _destination_from_item(item: dict[str, Any]) -> str:
    return str(item.get("DESTINATION") or item.get("destination") or item.get("destNm") or "").strip()


def _route_destination_key(item: dict[str, Any]) -> tuple[str, str]:
    route = _route_no_from_item(item)
    destination = re.sub(r"\s+", "", _destination_from_item(item))
    return route, destination


def _all_cnu_stop_ids() -> list[str]:
    values: list[str] = []
    for ids in CNU_STOP_IDS.values():
        values.extend(ids)
    return list(dict.fromkeys(value for value in values if value))


def _same_direction_items(origin_items: list[dict[str, Any]], cnu_items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    cnu_by_key: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for item in cnu_items:
        key = _route_destination_key(item)
        if all(key):
            cnu_by_key.setdefault(key, []).append(item)
    out: list[dict[str, Any]] = []
    for item in origin_items:
        key = _route_destination_key(item)
        if all(key) and key in cnu_by_key:
            origin_minutes = _parse_minutes(item.get("EXTIME_MIN"))
            cnu_minutes = [_parse_minutes(cnu.get("EXTIME_MIN")) for cnu in cnu_by_key[key]]
            cnu_minutes = [value for value in cnu_minutes if value is not None]
            if origin_minutes is None or not cnu_minutes or any(value >= origin_minutes for value in cnu_minutes):
                out.append(item)
            continue
        destination = key[1]
        if destination and any(token in destination for token in ("충남대", "충남대학교", "충대", "농대")):
            out.append(item)
    return out


def _station_name_from_item(item: dict[str, Any]) -> str:
    return _value_for_keys(item, STATION_NAME_FIELD_KEYS)


def _station_ids_from_item(item: dict[str, Any]) -> list[str]:
    values: list[str] = []
    for key in STATION_ID_FIELD_KEYS:
        raw = _value_for_keys(item, (key,))
        values.extend(re.findall(r"(?<!\d)(\d{5}|\d{7}|\d{9})(?!\d)", raw))
    if not values:
        for key, raw in item.items():
            key_text = str(key).lower()
            if not any(token in key_text for token in ("stop", "stat", "station", "node", "ars", "정류")):
                continue
            if any(token in key_text for token in ("name", "nm", "lat", "lon", "lng", "gps", "x", "y", "명")):
                continue
            values.extend(re.findall(r"(?<!\d)(\d{5}|\d{7}|\d{9})(?!\d)", str(raw or "")))
    return list(dict.fromkeys(values))


def _place_terms(place: str) -> list[str]:
    base = re.sub(r"\s+", "", place or "")
    terms = [base]
    if base.startswith("대전") and len(base) > 2:
        terms.append(base[2:])
    if base.endswith("역") and len(base) > 2:
        terms.append(base[:-1])
    for suffix in ("정류장", "정류소", "승강장", "근처", "부근"):
        if base.endswith(suffix):
            terms.append(base[: -len(suffix)])
    return [term for term in dict.fromkeys(terms) if term]


def _fetch_station_items_for_place(config: PublicBusStationApiConfig, place: str) -> tuple[list[dict[str, Any]], str | None, str]:
    errors: list[str] = []
    last_query = ""
    for station_name in _place_terms(place):
        last_query = station_name
        items, error = _fetch_station_items(config, station_name)
        if items:
            return items, None, station_name
        if error:
            errors.append(error)
    return [], (" / ".join(dict.fromkeys(errors))[:300] if errors else "NODATA_ERROR"), last_query


def _station_place_from_query(query: str) -> str:
    text = re.sub(r"\s+", " ", str(query or "")).strip()
    if not text:
        return ""
    patterns = (
        r"(.{1,35}?)(?:정류장|정류소|승강장)\s*(?:이름|명칭|ID|아이디|번호)",
        r"(.{1,35}?)(?:이름|명칭).{0,20}?(?:정류장|정류소|승강장).{0,20}?(?:ID|아이디|번호)",
        r"(.{1,35}?)(?:정류장|정류소|승강장)?\s*(?:ID|아이디|번호)",
    )
    for pattern in patterns:
        match = re.search(pattern, text, flags=re.I)
        if not match:
            continue
        place = match.group(1)
        place = re.sub(r"^(?:충남대|충남대학교|충대|학교)\s*", "", place).strip()
        place = re.sub(r"(?:에서|의|에|근처|주변|버스|시내버스|정류장|정류소|승강장|이름|명칭|아이디|ID|번호|같이|함께|알려줘|알려|확인).*$", "", place, flags=re.I).strip()
        place = place.strip(" ,./?~")
        if place:
            return place
    origin = _origin_from_query(query)
    if origin:
        return origin
    q = _compact_query(query)
    for keyword in CNU_STOP_IDS:
        if _compact_query(keyword) in q:
            return keyword
    return ""


def _reference_station_matches(place: str) -> list[tuple[str, list[str]]]:
    q = _compact_query(place)
    matches: list[tuple[str, list[str]]] = []
    seen: set[tuple[str, tuple[str, ...]]] = set()
    for keyword, ids in CNU_STOP_IDS.items():
        key = _compact_query(keyword)
        if key and (key in q or q in key):
            names = [CNU_STOP_NAMES_BY_ID.get(stop_id, keyword) for stop_id in ids]
            name = list(dict.fromkeys(name for name in names if name))[0] if names else keyword
            deduped_ids = list(dict.fromkeys(ids))
            signature = (name, tuple(deduped_ids))
            if signature in seen:
                continue
            seen.add(signature)
            matches.append((name, deduped_ids))
    return matches


def _reference_station_text(matches: list[tuple[str, list[str]]]) -> str:
    parts: list[str] = []
    for name, ids in matches:
        id_text = ", ".join(list(dict.fromkeys(ids))[:4])
        parts.append(f"{name}(ID {id_text})" if id_text else name)
    return ", ".join(parts)


def public_bus_station_info_item(query: str) -> ToolResultItem:
    place = _station_place_from_query(query)
    checked_at = _query_time_text()
    if not place:
        return ToolResultItem(
            title="정류소 이름/ID 확인 불가",
            url="",
            source_title="공공데이터포털 버스 정류소 조회",
            content_kind="public_bus_station",
            snippet=f"조회 시각 {checked_at} 기준, 질문에서 정류소 위치를 특정하지 못해 정류장 이름과 ID를 확인하지 못했습니다.",
            content=f"조회 시각 {checked_at} 기준, 질문에서 정류소 위치를 특정하지 못해 정류장 이름과 ID를 확인하지 못했습니다.",
            score=0.0,
            confidence="low",
            match_type="station_place_not_found",
            filter_reason="station place not found",
            metadata={"checked_at": checked_at},
        )

    config = load_public_bus_station_api_config()
    lines: list[str] = [f"조회 시각: {checked_at}."]
    station_items: list[dict[str, Any]] = []
    station_error: str | None = None
    station_query = place
    if config.configured:
        station_items, station_error, station_query = _fetch_station_items_for_place(config, place)
        station_items = _match_station_items(station_items, place, limit=5)
        if station_items:
            for item in station_items[:3]:
                name = _station_name_from_item(item)
                ids = _station_ids_from_item(item)
                if name and ids:
                    lines.append(f"정류소명 {name}, 정류장 ID {', '.join(ids)}.")
                elif name:
                    lines.append(f"정류소명 {name}, 정류장 ID는 응답에서 확인되지 않았습니다.")
    if not station_items:
        reference_matches = _reference_station_matches(place)
        for name, ids in reference_matches[:3]:
            lines.append(f"정류소명 {name}, 정류장 ID {', '.join(ids)}.")
        if reference_matches:
            return ToolResultItem(
                title=f"{place} 정류소 이름/ID",
                url=redacted_endpoint(config.endpoint) if config.endpoint else "",
                source_title="충남대 주변 버스 정류소 기준 정보",
                content_kind="public_bus_station",
                snippet=compact(" ".join(lines), 900),
                content=compact(" ".join(lines), 1600),
                score=12.0,
                confidence="medium",
                match_type="station_reference_match",
                filter_reason=station_error,
                metadata={"place": place, "station_query": station_query, "checked_at": checked_at, "station_api_configured": config.configured},
            )
        if config.configured:
            lines.append(f"{place}와 직접 일치하는 정류소 ID를 현재 확인하지 못했습니다.")
            if station_error:
                lines.append(f"정류소 조회 결과: {_human_api_error(station_error)}")
        else:
            lines.append("정류소 조회 API 설정이 없어 정류장 ID를 확인하지 못했습니다.")
        return ToolResultItem(
            title=f"{place} 정류소 이름/ID 확인 불가",
            url=redacted_endpoint(config.endpoint) if config.endpoint else "",
            source_title="공공데이터포털 버스 정류소 조회",
            content_kind="public_bus_station",
            snippet=compact(" ".join(lines), 900),
            content=compact(" ".join(lines), 1600),
            score=0.5,
            confidence="low",
            match_type="station_id_not_found",
            filter_reason=station_error or "station id not found",
            metadata={"place": place, "station_query": station_query, "checked_at": checked_at, "station_api_configured": config.configured},
        )
    return ToolResultItem(
        title=f"{place} 정류소 이름/ID",
        url=redacted_endpoint(config.endpoint),
        source_title="공공데이터포털 버스 정류소 조회",
        content_kind="public_bus_station",
        snippet=compact(" ".join(lines), 900),
        content=compact(" ".join(lines), 1600),
        score=14.0,
        confidence="high",
        match_type="station_api_match",
        metadata={
            "place": place,
            "station_query": station_query,
            "checked_at": checked_at,
            "station_api_configured": config.configured,
            "station_item_count": len(station_items),
        },
    )


def _station_query_notice(origin: str, station_query: str) -> str:
    if not station_query or _compact_query(origin) == _compact_query(station_query):
        return ""
    return f"정류소명 '{origin}' 직접 검색 결과가 없어 '{station_query}'로 재검색했습니다."


def _station_match_score(item: dict[str, Any], place: str) -> float:
    name = re.sub(r"\s+", "", _station_name_from_item(item))
    if not name:
        return 0.0
    score = 0.0
    for term in _place_terms(place):
        if name == term:
            score = max(score, 20.0)
        elif term and term in name:
            score = max(score, 12.0 + min(len(term), 8) / 10)
        elif name and name in term and len(name) >= 2:
            score = max(score, 8.0)
    return score


def _match_station_items(station_items: list[dict[str, Any]], place: str, limit: int | None = None) -> list[dict[str, Any]]:
    limit = limit or _env_int("CNU_BUS_ORIGIN_STOP_LIMIT", 5)
    scored = [(item, _station_match_score(item, place)) for item in station_items]
    matched = [item for item, score in sorted(scored, key=lambda pair: pair[1], reverse=True) if score > 0]
    return matched[: max(1, limit)]


def _station_items_for_stop_ids(station_items: list[dict[str, Any]], stop_ids: list[str]) -> list[dict[str, Any]]:
    targets = set(stop_ids)
    out: list[dict[str, Any]] = []
    for item in station_items:
        if any(stop_id in targets for stop_id in _station_ids_from_item(item)):
            out.append(item)
    return out


def _item_matches_route(item: dict[str, Any], route_no: str) -> bool:
    if not route_no:
        return True
    return _route_no_from_item(item) == _normalize_route_no(route_no)


def _items_for_routes(items: list[dict[str, Any]], routes: set[str]) -> list[dict[str, Any]]:
    if not routes:
        return []
    return [item for item in items if _route_no_from_item(item) in routes]


def _parse_minutes(value: Any) -> int | None:
    raw = str(value or "").strip()
    if not raw:
        return None
    match = re.search(r"-?\d+", raw)
    if not match:
        return None
    try:
        return int(match.group(0))
    except ValueError:
        return None


def _parse_info_time(value: Any) -> datetime | None:
    raw = str(value or "").strip()
    if not raw:
        return None
    raw = re.sub(r"\.\d+$", "", raw)
    formats = (
        "%Y-%m-%d %H:%M:%S",
        "%Y-%m-%d %H:%M",
        "%Y%m%d%H%M%S",
        "%Y%m%d%H%M",
        "%H:%M:%S",
        "%H:%M",
    )
    for fmt in formats:
        try:
            parsed = datetime.strptime(raw, fmt)
        except ValueError:
            continue
        if fmt.startswith("%H"):
            now = datetime.now()
            return now.replace(hour=parsed.hour, minute=parsed.minute, second=parsed.second, microsecond=0)
        return parsed
    return None


def _arrival_clock(minutes: int | None, generated: Any) -> str:
    if minutes is None or minutes < 0:
        return ""
    now = datetime.now()
    base = _parse_info_time(generated) or now
    # Some arrival rows can carry stale per-vehicle info timestamps. EXTIME_MIN
    # is what users ask for, so avoid producing an already-past HH:MM display.
    if abs((now - base).total_seconds()) > 600:
        base = now
    arrival = base + timedelta(minutes=minutes)
    if arrival < now - timedelta(seconds=30):
        arrival = now + timedelta(minutes=minutes)
    return arrival.strftime("%H:%M")


def _summarize_item(item: dict[str, Any]) -> str:
    if item.get("ROUTE_NO") and item.get("EXTIME_MIN"):
        route = str(item.get("ROUTE_NO") or "").strip()
        stop = str(item.get("BUS_STOP_ID") or "").strip()
        stop_name = CNU_STOP_NAMES_BY_ID.get(stop, "학교 주변 정류소")
        minutes = _parse_minutes(item.get("EXTIME_MIN"))
        remain = str(item.get("STATUS_POS") or "").strip()
        generated = str(item.get("INFO_OFFER_TM") or "").strip()
        clock = _arrival_clock(minutes, generated)
        route_label = _format_route_no(route)
        if clock:
            minute_text = "곧 도착" if minutes == 0 else f"{minutes}분 후"
            bits = [f"{route_label}: {stop_name} 정류소 {clock} 도착 예정({minute_text})"]
        else:
            bits = [f"{route_label}: {stop_name} 정류소 도착 예정"]
        if remain:
            bits.append(f"잔여 {remain}개 정류장")
        if generated and not clock:
            bits.append(f"정보시각 {generated}")
        return ", ".join(bits)
    parts: list[str] = []
    used: set[str] = set()
    for key in PREFERRED_KEYS:
        if key not in item:
            continue
        value = str(item.get(key) or "").strip()
        if not value:
            continue
        label = DISPLAY_KEY_LABELS.get(key, key)
        parts.append(f"{label} {value}")
        used.add(key)
    if len(parts) < 4:
        for key, value in item.items():
            if key in used:
                continue
            value_text = str(value or "").strip()
            if not value_text:
                continue
            parts.append(f"{DISPLAY_KEY_LABELS.get(key, key)} {value_text}")
            if len(parts) >= 6:
                break
    return ", ".join(parts)


def _arrival_sort_key(item: dict[str, Any]) -> tuple[bool, int]:
    minutes = _parse_minutes(item.get("EXTIME_MIN"))
    return (minutes is None, minutes if minutes is not None else 9999)


def _route_sort_key(route: str) -> tuple[str, int, str]:
    normalized = _normalize_route_no(route)
    match = re.match(r"([A-Z]*)(\d+)", normalized)
    if not match:
        return (normalized, 99999, normalized)
    prefix, number = match.groups()
    try:
        return (prefix, int(number), normalized)
    except ValueError:
        return (prefix, 99999, normalized)


def _route_list_text(routes: set[str]) -> str:
    return ", ".join(_format_route_no(route) for route in sorted(routes, key=_route_sort_key))


def _human_api_error(error: str | None) -> str:
    raw = str(error or "").strip()
    if not raw:
        return "응답을 확인하지 못했습니다."
    lowered = raw.lower()
    if "nodata" in lowered:
        return "해당 이름으로 검색된 정류소가 없습니다."
    if "no_mandatory" in lowered or "mandatory" in lowered:
        return "정류소 조회 API에 필요한 필수 요청 파라미터가 누락됐습니다."
    if "403" in lowered or "forbidden" in lowered:
        return "API 권한이 없거나 endpoint/key가 맞지 않아 응답이 거부됐습니다."
    if "not well-formed" in lowered or "expecting value" in lowered or "invalid token" in lowered:
        return "API 응답이 JSON/XML 형식이 아니어서 파싱하지 못했습니다."
    if "timed out" in lowered or "timeout" in lowered:
        return "API 응답 시간이 초과됐습니다."
    return raw[:160]


def _summaries_for_items(items: list[dict[str, Any]], limit: int) -> list[str]:
    return list(dict.fromkeys(_summarize_item(item) for item in items[:limit] if _summarize_item(item)))


def _summarize_origin_arrival_item(item: dict[str, Any], stop_label: str) -> str:
    route = _route_no_from_item(item)
    route_label = _format_route_no(route) if route else "버스"
    minutes = _parse_minutes(item.get("EXTIME_MIN"))
    remain = str(item.get("STATUS_POS") or "").strip()
    generated = str(item.get("INFO_OFFER_TM") or "").strip()
    clock = _arrival_clock(minutes, generated)
    bits: list[str] = []
    if clock:
        minute_text = "곧 도착" if minutes == 0 else f"{minutes}분 후"
        bits.append(f"{route_label}: {stop_label} 정류소 {clock} 도착 예정({minute_text})")
    else:
        bits.append(f"{route_label}: {stop_label} 정류소 도착 예정")
    if remain:
        bits.append(f"잔여 {remain}개 정류장")
    return ", ".join(bits)


def _stop_id_candidates_from_station_items(station_items: list[dict[str, Any]]) -> list[str]:
    values: list[str] = []
    for station in station_items:
        for stop_id in _station_ids_from_item(station):
            values.append(stop_id)
            # Daejeon arrival API often expects the 5-digit ARS id even when
            # station lookup returns a 9-digit NODEID.
            if len(stop_id) == 9 and stop_id.startswith("18"):
                values.append(stop_id[-5:])
    return list(dict.fromkeys(value for value in values if value))


def public_bus_origin_route_candidates_item(
    query: str,
    *,
    origin: str,
    official_routes: list[str],
) -> ToolResultItem | None:
    """Find route candidates from an arbitrary origin stop toward CNU.

    This is a pragmatic route-guidance fallback. It checks realtime arrivals at
    the origin station candidates and intersects them with CNU official route
    groups from the prebuilt reference file. It does not consume bus-location
    API quota.
    """
    config = load_public_bus_api_config()
    station_config = load_public_bus_station_api_config()
    if not config.configured or not station_config.configured or not origin:
        return None
    station_items, station_error, station_query = _fetch_station_items_for_place(station_config, origin)
    if not station_items:
        return ToolResultItem(
            title=f"{origin} 출발 정류소 조회 결과 없음",
            url=redacted_endpoint(config.endpoint),
            source_title="공공데이터포털 버스 도착정보 API",
            content_kind="public_bus_api",
            snippet=f"출발지 '{origin}' 주변 정류소를 현재 조회 결과에서 확인하지 못했습니다.",
            content=f"출발지 '{origin}' 주변 정류소를 현재 조회 결과에서 확인하지 못했습니다.",
            score=2.0,
            confidence="low",
            match_type="public_bus_api_origin_station_not_found",
            filter_reason=station_error or "origin station not found",
            metadata={"origin": origin, "station_query": station_query, "api_scope": "origin_route_candidates"},
        )
    origin_station_items = _match_station_items(station_items, origin, limit=_env_int("CNU_BUS_ORIGIN_STOP_LIMIT", 5))
    stop_ids = _stop_id_candidates_from_station_items(origin_station_items)
    if not stop_ids:
        return None
    all_items, request_errors, parse_errors, request_count = _fetch_arrival_items(config, query, stop_ids[: _env_int("CNU_BUS_ORIGIN_STOP_LIMIT", 5) * 2])
    official_set = {_normalize_route_no(route) for route in official_routes if _normalize_route_no(route)}
    route_filtered = [item for item in all_items if _route_no_from_item(item) in official_set]
    cnu_items, cnu_request_errors, cnu_parse_errors, cnu_request_count = _fetch_arrival_items(config, query, _all_cnu_stop_ids())
    filtered = _same_direction_items(route_filtered, cnu_items)
    filtered = sorted(filtered, key=_arrival_sort_key)
    station_names = _station_names_text(origin_station_items)
    if filtered:
        summaries = list(dict.fromkeys(_summarize_origin_arrival_item(item, str(item.get("STOP_NAME") or origin)) for item in filtered[:6]))
        routes = sorted({_route_no_from_item(item) for item in filtered if _route_no_from_item(item)}, key=_route_sort_key)
        route_text = _route_list_text(set(routes))
        lines = [
            f"{origin} 주변 정류소에서 충남대 주변 정류소와 같은 노선/행선지로 확인된 버스는 {route_text}입니다.",
            "현재 탑승 정류소 도착정보: " + " / ".join(summaries),
        ]
        if station_names:
            lines.append(f"조회한 출발지 후보 정류소: {station_names}.")
        lines.append("같은 노선이라도 반대방향이 있을 수 있어 노선/행선지가 충남대 주변 정류소 도착정보와 맞는 경우만 표시했습니다.")
        return ToolResultItem(
            title=f"{origin} 출발 충남대행 버스 후보",
            url=redacted_endpoint(config.endpoint),
            source_title="공공데이터포털 버스 도착정보 API",
            content_kind="public_bus_api",
            snippet=compact(" ".join(lines), 1000),
            content=compact(" ".join(lines), 1800),
            score=16.0,
            confidence="high",
            match_type="public_bus_api_origin_route_candidates",
            metadata={
                "api_configured": True,
                "api_scope": "origin_route_candidates",
                "origin": origin,
                "station_query": station_query,
                "stop_ids": stop_ids,
                "routes": routes,
                "request_count": request_count,
                "cnu_request_count": cnu_request_count,
                "item_count": len(filtered),
                "direction_filter": "route_and_destination_matched_with_cnu_stop_arrivals",
            },
        )
    errors = " / ".join(dict.fromkeys(request_errors + parse_errors + cnu_request_errors + cnu_parse_errors))[:300]
    raw_routes = sorted({_route_no_from_item(item) for item in route_filtered if _route_no_from_item(item)}, key=_route_sort_key)
    raw_route_text = _route_list_text(set(raw_routes)) if raw_routes else ""
    extra = f" 노선번호만 보면 {raw_route_text} 등이 보였지만, 현재 충남대 방면 행선지까지 확인되지는 않았습니다." if raw_route_text else ""
    return ToolResultItem(
        title=f"{origin} 출발 충남대행 버스 후보 없음",
        url=redacted_endpoint(config.endpoint),
        source_title="공공데이터포털 버스 도착정보 API",
        content_kind="public_bus_api",
        snippet=f"{origin} 주변 정류소 도착정보에서 현재 충남대 방면으로 방향 확인되는 버스를 확인하지 못했습니다.{extra}",
        content=f"{origin} 주변 정류소 도착정보에서 현재 충남대 방면으로 방향 확인되는 버스를 확인하지 못했습니다.{extra}",
        score=3.0,
        confidence="low",
        match_type="public_bus_api_origin_route_candidates_empty",
        filter_reason=errors or "no matching origin route candidates",
        metadata={
            "api_configured": True,
            "api_scope": "origin_route_candidates",
            "origin": origin,
            "station_query": station_query,
            "stop_ids": stop_ids,
            "request_count": request_count,
            "cnu_request_count": cnu_request_count,
            "item_count": 0,
            "raw_route_candidates": raw_routes,
            "direction_filter": "route_and_destination_matched_with_cnu_stop_arrivals",
        },
    )


def public_bus_origin_arrival_item(
    query: str,
    *,
    origin: str,
    boarding_stop: str,
    stop_ids: list[str],
    routes: list[str],
    destination_stop: str = "충남대 정문",
) -> ToolResultItem | None:
    """Realtime arrivals for the boarding stop selected by prebuilt route reference.

    This uses the arrival API, not the route-location API, so it does not spend
    the bus-location daily quota. It answers questions such as
    "대전역에서 충남대 가려고 하는데 버스 언제 와?" by checking the referenced
    boarding stop (e.g. 목척교) and route (e.g. 101).
    """
    config = load_public_bus_api_config()
    if not config.configured or not stop_ids or not routes:
        return None
    route_set = {_normalize_route_no(route) for route in routes if _normalize_route_no(route)}
    if not route_set:
        return None
    all_items, request_errors, parse_errors, request_count = _fetch_arrival_items(config, query, stop_ids)
    route_items = [item for item in all_items if _route_no_from_item(item) in route_set]
    cnu_items, cnu_request_errors, cnu_parse_errors, cnu_request_count = _fetch_arrival_items(config, query, _all_cnu_stop_ids())
    items = _same_direction_items(route_items, cnu_items)
    items = sorted(items, key=_arrival_sort_key)
    if items:
        summaries = list(dict.fromkeys(_summarize_origin_arrival_item(item, boarding_stop) for item in items[: config.num_rows]))
        route_text = _route_list_text(route_set)
        lines = [
            f"{origin}에서 충남대학교로 가려면 {boarding_stop} 정류소에서 {route_text} 노선을 타고 {destination_stop}에서 하차하세요.",
            "현재 탑승 정류소 도착정보: " + " / ".join(summaries),
            "노선번호와 행선지가 충남대 주변 정류소 도착정보와 맞는 경우만 표시했습니다.",
        ]
        return ToolResultItem(
            title=f"{boarding_stop} 정류소 {route_text} 도착정보",
            url=redacted_endpoint(config.endpoint),
            source_title="공공데이터포털 버스 도착정보 API",
            content_kind="public_bus_api",
            snippet=compact(" ".join(lines), 900),
            content=compact(" ".join(lines), 1600),
            score=20.0,
            confidence="high",
            match_type="public_bus_api_origin_reference_arrival",
            metadata={
                "api_configured": True,
                "api_scope": "origin_reference_stop_arrival",
                "origin": origin,
                "boarding_stop": boarding_stop,
                "stop_ids": stop_ids,
                "routes": sorted(route_set, key=_route_sort_key),
                "destination_stop": destination_stop,
                "request_count": request_count,
                "cnu_request_count": cnu_request_count,
                "item_count": len(items),
                "direction_filter": "route_and_destination_matched_with_cnu_stop_arrivals",
            },
        )
    errors = " / ".join(dict.fromkeys(request_errors + parse_errors + cnu_request_errors + cnu_parse_errors))[:300]
    route_text = _route_list_text(route_set)
    raw_count = len(route_items)
    direction_note = (
        f" {boarding_stop} 정류소에 {route_text} 도착정보는 {raw_count}건 있었지만, 현재 충남대 방면 행선지까지 확인되지는 않았습니다."
        if raw_count else ""
    )
    return ToolResultItem(
        title=f"{boarding_stop} 정류소 {route_text} 도착정보 없음",
        url=redacted_endpoint(config.endpoint),
        source_title="공공데이터포털 버스 도착정보 API",
        content_kind="public_bus_api",
        snippet=f"{boarding_stop} 정류소의 {route_text} 충남대 방면 실시간 도착정보를 현재 확인하지 못했습니다.{direction_note}",
        content=f"{boarding_stop} 정류소의 {route_text} 충남대 방면 실시간 도착정보를 현재 확인하지 못했습니다.{direction_note}",
        score=4.0,
        confidence="low",
        match_type="public_bus_api_origin_reference_no_arrival",
        filter_reason=errors or "no public bus api items",
        metadata={
            "api_configured": True,
            "api_scope": "origin_reference_stop_arrival",
            "origin": origin,
            "boarding_stop": boarding_stop,
            "stop_ids": stop_ids,
            "routes": sorted(route_set, key=_route_sort_key),
            "destination_stop": destination_stop,
            "request_count": request_count,
            "cnu_request_count": cnu_request_count,
            "item_count": 0,
            "raw_route_item_count": raw_count,
            "direction_filter": "route_and_destination_matched_with_cnu_stop_arrivals",
        },
    )


def _station_names_text(items: list[dict[str, Any]]) -> str:
    names = []
    for item in items:
        name = _station_name_from_item(item)
        ids = _station_ids_from_item(item)
        if name and ids:
            names.append(f"{name}({ids[0]})")
        elif name:
            names.append(name)
    return ", ".join(list(dict.fromkeys(names))[:3])


def public_bus_api_item(query: str) -> ToolResultItem | None:
    config = load_public_bus_api_config()
    if not config.configured:
        return None
    origin = _origin_from_query(query)
    destination_stop_ids = _stop_ids_from_query(query)
    all_items, request_errors, parse_errors, request_count = _fetch_arrival_items(config, query, destination_stop_ids)
    if request_errors and not all_items:
        request_error = " / ".join(dict.fromkeys(request_errors))[:300]
        checked_at = _query_time_text()
        return ToolResultItem(
            title="학교행 버스 도착정보 조회 실패",
            url=redacted_endpoint(config.endpoint),
            source_title="공공데이터포털 버스 API",
            content_kind="public_bus_api",
            snippet=f"조회 시각 {checked_at} 기준, 질문과 바로 연결되는 실시간 버스 도착정보를 현재 확인하지 못했습니다.",
            content=f"조회 시각 {checked_at} 기준, 질문과 바로 연결되는 실시간 버스 도착정보를 현재 확인하지 못했습니다. 조회 실패: {request_error}",
            score=0.2,
            confidence="low",
            match_type="api_error",
            filter_reason=request_error,
            metadata={"api_configured": True, "api_error": request_error, "api_scope": "cnu_stop_arrival_only", "origin": origin, "checked_at": checked_at},
        )
    items = all_items
    route_no = _route_no_from_query(query)
    if route_no:
        filtered = [item for item in items if _item_matches_route(item, route_no)]
        items = filtered
    items = sorted(items, key=_arrival_sort_key)
    origin_lines: list[str] = []
    origin_metadata: dict[str, Any] = {}
    match_type = "public_bus_api"
    confidence = "high"
    if origin:
        station_config = load_public_bus_station_api_config()
        origin_metadata.update(
            {
                "station_api_configured": station_config.configured,
                "station_endpoint": redacted_endpoint(station_config.endpoint) if station_config.endpoint else "",
            }
        )
        if station_config.configured:
            station_items, station_error, station_query = _fetch_station_items_for_place(station_config, origin)
            origin_metadata["station_api_error"] = station_error
            origin_metadata["station_query"] = station_query
            origin_metadata["station_item_count"] = len(station_items)
            if station_items:
                notice = _station_query_notice(origin, station_query)
                if notice:
                    origin_lines.append(notice)
                origin_station_items = _match_station_items(station_items, origin)
                origin_stop_ids = list(dict.fromkeys(stop_id for item in origin_station_items for stop_id in _station_ids_from_item(item)))
                origin_station_routes = _route_set(origin_station_items)
                cnu_station_routes = _route_set(_station_items_for_stop_ids(station_items, destination_stop_ids))
                station_common_routes = origin_station_routes & cnu_station_routes if origin_station_routes and cnu_station_routes else set()
                origin_metadata.update(
                    {
                        "origin_station_count": len(origin_station_items),
                        "origin_stop_ids": origin_stop_ids[:5],
                        "origin_station_routes": sorted(origin_station_routes, key=_route_sort_key)[:20],
                        "cnu_station_routes": sorted(cnu_station_routes, key=_route_sort_key)[:20],
                        "station_common_routes": sorted(station_common_routes, key=_route_sort_key)[:20],
                    }
                )
                if origin_station_items:
                    station_text = _station_names_text(origin_station_items)
                    if station_text:
                        origin_lines.append(f"출발지 '{origin}' 후보 정류소: {station_text}.")
                if origin_stop_ids:
                    origin_arrivals, origin_request_errors, origin_parse_errors, origin_request_count = _fetch_arrival_items(
                        config,
                        query,
                        origin_stop_ids[: _env_int("CNU_BUS_ORIGIN_STOP_LIMIT", 5)],
                    )
                    origin_arrivals = sorted(origin_arrivals, key=_arrival_sort_key)
                    if route_no:
                        route_filter = {_normalize_route_no(route_no)}
                        origin_route_items = _items_for_routes(origin_arrivals, route_filter)
                        checked_at = _query_time_text()
                        origin_metadata.update(
                            {
                                "origin_arrival_error": " / ".join(dict.fromkeys(origin_request_errors + origin_parse_errors))[:300],
                                "origin_arrival_request_count": origin_request_count,
                                "checked_at": checked_at,
                            }
                        )
                        if origin_route_items:
                            summaries = _summaries_for_items(origin_route_items, min(3, config.num_rows))
                            route_text = _route_list_text(route_filter)
                            lines = [
                                f"조회 시각: {checked_at}.",
                                f"출발지 '{origin}' 후보 정류소: {_station_names_text(origin_station_items)}.",
                                f"{origin} 정류소의 {route_text} 실시간 도착정보: " + " / ".join(summaries),
                            ]
                            return ToolResultItem(
                                title=f"{origin} 정류소 {route_text} 도착정보",
                                url=redacted_endpoint(config.endpoint),
                                source_title="공공데이터포털 버스 API",
                                content_kind="public_bus_api",
                                snippet=compact(" ".join(lines), 900),
                                content=compact(" ".join(lines), 1600),
                                score=18.0,
                                confidence="high",
                                match_type="public_bus_api_origin_route_arrival",
                                metadata={
                                    "api_configured": True,
                                    "api_scope": "origin_stop_route_arrival",
                                    "origin": origin,
                                    "origin_specific": True,
                                    "route_no": route_no,
                                    "origin_stop_ids": origin_stop_ids[:5],
                                    "item_count": len(origin_route_items),
                                    **origin_metadata,
                                },
                            )
                        origin_lines.append(
                            f"조회 시각 {checked_at} 기준, 출발지 '{origin}' 후보 정류소에서 {_format_route_no(route_no)} 실시간 도착정보를 현재 확인하지 못했습니다."
                        )
                    origin_arrival_routes = _route_set(origin_arrivals)
                    destination_arrival_routes = _route_set(items)
                    arrival_common_routes = origin_arrival_routes & destination_arrival_routes
                    common_routes = station_common_routes or arrival_common_routes
                    if route_no:
                        route_filter = {_normalize_route_no(route_no)}
                        common_routes = common_routes & route_filter if common_routes else route_filter & origin_arrival_routes & destination_arrival_routes
                    origin_metadata.update(
                        {
                            "origin_arrival_error": " / ".join(dict.fromkeys(origin_request_errors + origin_parse_errors))[:300],
                            "origin_arrival_request_count": origin_request_count,
                            "origin_arrival_routes": sorted(origin_arrival_routes, key=_route_sort_key)[:20],
                            "arrival_common_routes": sorted(arrival_common_routes, key=_route_sort_key)[:20],
                            "common_routes": sorted(common_routes, key=_route_sort_key)[:20],
                        }
                    )
                    if common_routes:
                        match_type = "public_bus_api_origin_common_routes"
                        origin_lines.append(f"출발지 정류소와 충남대학교 주변 정류소에서 함께 확인된 노선: {_route_list_text(common_routes)}.")
                        origin_match_summaries = _summaries_for_items(_items_for_routes(origin_arrivals, common_routes), min(3, config.num_rows))
                        if origin_match_summaries:
                            origin_lines.append("출발지 정류소 도착 예정: " + " / ".join(origin_match_summaries))
                        items = _items_for_routes(items, common_routes)
                    else:
                        match_type = "public_bus_api_origin_no_common"
                        confidence = "low"
                        origin_lines.append(
                            "정류소 조회 API가 반환한 출발지 NODEID로는 도착정보가 조회되지 않아, "
                            "현재 설정된 API만으로 출발지에서 충남대학교로 가는 공통 노선을 계산하지 못했습니다."
                        )
                        items = []
                elif origin_station_items:
                    match_type = "public_bus_api_origin_no_stop_id"
                    confidence = "low"
                    origin_lines.append("출발지 후보 정류소는 찾았지만 도착정보 조회에 사용할 정류소 ID는 확인하지 못했습니다.")
                    items = []
                else:
                    match_type = "public_bus_api_origin_station_not_found"
                    confidence = "low"
                    origin_lines.append(f"정류소 조회 API에서 출발지 '{origin}'와 직접 일치하는 정류소를 찾지 못했습니다.")
                    items = []
            else:
                reference_matches = _reference_station_matches(origin)
                if reference_matches:
                    checked_at = _query_time_text()
                    origin_stop_ids = list(dict.fromkeys(stop_id for _, ids in reference_matches for stop_id in ids))
                    station_text = _reference_station_text(reference_matches)
                    match_type = "public_bus_api_origin_reference_station"
                    confidence = "low"
                    origin_lines.append(f"출발지 '{origin}' 후보 정류소: {station_text}.")
                    origin_metadata.update(
                        {
                            "origin_station_count": len(reference_matches),
                            "origin_stop_ids": origin_stop_ids[:5],
                            "station_reference_used": True,
                            "checked_at": checked_at,
                        }
                    )
                    origin_arrivals, origin_request_errors, origin_parse_errors, origin_request_count = _fetch_arrival_items(
                        config,
                        query,
                        origin_stop_ids[: _env_int("CNU_BUS_ORIGIN_STOP_LIMIT", 5)],
                    )
                    origin_metadata.update(
                        {
                            "origin_arrival_error": " / ".join(dict.fromkeys(origin_request_errors + origin_parse_errors))[:300],
                            "origin_arrival_request_count": origin_request_count,
                        }
                    )
                    if route_no:
                        route_filter = {_normalize_route_no(route_no)}
                        origin_route_items = _items_for_routes(sorted(origin_arrivals, key=_arrival_sort_key), route_filter)
                        if origin_route_items:
                            summaries = _summaries_for_items(origin_route_items, min(3, config.num_rows))
                            route_text = _route_list_text(route_filter)
                            lines = [
                                f"조회 시각: {checked_at}.",
                                f"출발지 '{origin}' 후보 정류소: {station_text}.",
                                f"{origin} 정류소의 {route_text} 실시간 도착정보: " + " / ".join(summaries),
                            ]
                            return ToolResultItem(
                                title=f"{origin} 정류소 {route_text} 도착정보",
                                url=redacted_endpoint(config.endpoint),
                                source_title="공공데이터포털 버스 API",
                                content_kind="public_bus_api",
                                snippet=compact(" ".join(lines), 900),
                                content=compact(" ".join(lines), 1600),
                                score=16.0,
                                confidence="high",
                                match_type="public_bus_api_origin_reference_route_arrival",
                                metadata={
                                    "api_configured": True,
                                    "api_scope": "origin_stop_route_arrival",
                                    "origin": origin,
                                    "origin_specific": True,
                                    "route_no": route_no,
                                    "origin_stop_ids": origin_stop_ids[:5],
                                    "item_count": len(origin_route_items),
                                    **origin_metadata,
                                },
                            )
                        match_type = "public_bus_api_origin_reference_route_empty"
                        origin_lines.append(
                            f"조회 시각 {checked_at} 기준, 출발지 '{origin}' 후보 정류소({station_text})에서 "
                            f"{_format_route_no(route_no)} 실시간 도착정보를 현재 확인하지 못했습니다."
                        )
                    else:
                        origin_arrivals = sorted(origin_arrivals, key=_arrival_sort_key)
                        origin_arrival_summaries = _summaries_for_items(origin_arrivals, min(3, config.num_rows))
                        if origin_arrival_summaries:
                            match_type = "public_bus_api_origin_reference_arrival"
                            confidence = "high"
                            origin_lines.append("출발지 정류소 도착 예정: " + " / ".join(origin_arrival_summaries))
                            items = origin_arrivals
                        else:
                            match_type = "public_bus_api_origin_reference_no_arrival"
                            origin_lines.append(
                                f"조회 시각 {checked_at} 기준, 출발지 '{origin}' 후보 정류소({station_text})의 "
                                "실시간 도착정보를 현재 확인하지 못했습니다."
                            )
                else:
                    checked_at = _query_time_text()
                    origin_metadata["checked_at"] = checked_at
                    match_type = "public_bus_api_station_error"
                    confidence = "low"
                    if station_error and "NODATA" in station_error.upper():
                        origin_lines.append(
                            f"조회 시각 {checked_at} 기준, 정류소 조회 API에서 출발지 '{origin}'와 직접 일치하는 정류소를 찾지 못했습니다."
                        )
                    else:
                        origin_lines.append(f"조회 시각 {checked_at} 기준, 출발지 '{origin}' 정류소 조회 API 호출에 실패했습니다.")
                        if station_error:
                            origin_lines.append(f"정류소 조회 결과: {_human_api_error(station_error)}")
                if not reference_matches or route_no or confidence != "high":
                    items = []
        else:
            reference_matches = _reference_station_matches(origin)
            if reference_matches:
                checked_at = _query_time_text()
                station_text = _reference_station_text(reference_matches)
                origin_metadata.update(
                    {
                        "origin_stop_ids": list(dict.fromkeys(stop_id for _, ids in reference_matches for stop_id in ids))[:5],
                        "station_reference_used": True,
                        "checked_at": checked_at,
                    }
                )
                origin_lines.append(f"출발지 '{origin}' 후보 정류소: {station_text}.")
                origin_lines.append(f"조회 시각 {checked_at} 기준, 정류소 조회 API 설정이 없어 실시간 도착정보를 현재 확인하지 못했습니다.")
            else:
                origin_lines.append(f"출발지 '{origin}' 정류소 조회 API 설정이 없어 출발지 기준 노선은 확인하지 못했습니다.")
            match_type = "public_bus_api_station_not_configured"
            confidence = "low"
            items = []

    summaries = _summaries_for_items(items, config.num_rows)
    if not summaries:
        if origin_lines:
            summary_text = "\n".join(f"- {line}" for line in origin_lines)
            return ToolResultItem(
                title="학교행 버스 출발지 정류소 조회 결과",
                url=redacted_endpoint(config.endpoint),
                source_title="공공데이터포털 버스 API",
                content_kind="public_bus_api",
                snippet=compact(summary_text, 900),
                content=compact(summary_text, 1800),
                score=8.0,
                confidence=confidence,
                match_type=match_type,
                metadata={
                    "api_configured": True,
                    "api_scope": "origin_stop_arrival_and_cnu_stop_arrival",
                    "origin": origin,
                    "origin_specific": True,
                    "route_no": route_no,
                    "item_count": len(items),
                    "request_count": request_count,
                    **origin_metadata,
                },
            )
        checked_at = _query_time_text()
        return ToolResultItem(
            title="학교행 버스 도착정보 조회 결과 없음",
            url=redacted_endpoint(config.endpoint),
            source_title="공공데이터포털 버스 API",
            content_kind="public_bus_api",
            snippet=f"조회 시각 {checked_at} 기준, 질문과 바로 연결되는 실시간 버스 도착정보를 현재 확인하지 못했습니다.",
            content=f"조회 시각 {checked_at} 기준, 질문과 바로 연결되는 실시간 버스 도착정보를 현재 확인하지 못했습니다. parse_error={' / '.join(dict.fromkeys(parse_errors))}".strip(),
            score=0.4,
            confidence="low",
            match_type="api_no_result",
            filter_reason=" / ".join(dict.fromkeys(parse_errors)) or "no public bus api items",
            metadata={
                "api_configured": True,
                "api_scope": "cnu_stop_arrival_only",
                "origin": origin,
                "origin_specific": False if origin else None,
                "route_no": route_no,
                "item_count": len(items),
                "request_count": request_count,
                "checked_at": checked_at,
                **origin_metadata,
            },
        )
    if origin:
        if origin_lines:
            summaries = origin_lines + ["충남대학교 주변 정류소 도착 예정:"] + summaries
        else:
            summaries.insert(
                0,
                f"출발지 '{origin}'에서 탑승 가능한 노선 여부는 현재 도착정보만으로 확인되지 않습니다. "
                "아래는 현재 확인한 충남대학교 주변 정류소 도착 예정 버스입니다.",
            )
    summary_text = "\n".join(f"- {line}" for line in summaries)
    return ToolResultItem(
        title="학교행 버스 도착정보" if origin else "학교 주변 정류소 버스 도착정보",
        url=redacted_endpoint(config.endpoint),
        source_title="공공데이터포털 버스 API",
        content_kind="public_bus_api",
        snippet=compact(summary_text, 700),
        content=compact(summary_text, 1800),
        score=14.0 if summaries else 0.5,
        confidence=confidence,
        match_type=match_type,
        metadata={
            "api_configured": True,
            "api_scope": "origin_stop_arrival_and_cnu_stop_arrival" if origin else "cnu_stop_arrival_only",
            "origin": origin,
            "origin_specific": bool(origin_lines) if origin else None,
            "route_no": route_no,
            "item_count": len(items),
            "shown_count": len(summaries),
            "request_count": request_count,
            **origin_metadata,
        },
    )

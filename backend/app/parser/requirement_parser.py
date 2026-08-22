"""Requirement extraction pipeline from free text to tiered structured output."""

from __future__ import annotations

import json
import re
from os import getenv
from typing import Any

from app.kb.room_types import canonical_room_types
from app.llm.client import LLMClient, LLMClientError, get_llm_client
from app.models import ClarificationNeeded
from app.parser.extractor import apply_field_tiers

FEET_PER_METER = 3.28084

BHK_ROOM_LOOKUP: dict[int, list[dict[str, Any]]] = {
    2: [
        {"room_type": "bedroom", "count": 2},
        {"room_type": "kitchen", "count": 1},
        {"room_type": "toilet", "count": 2},
        {"room_type": "hall", "count": 1},
    ],
    3: [
        {"room_type": "bedroom", "count": 3},
        {"room_type": "kitchen", "count": 1},
        {"room_type": "toilet", "count": 3},
        {"room_type": "hall", "count": 1},
    ],
}

_DIRECTION_MAP: dict[str, str] = {
    "north": "N",
    "south": "S",
    "east": "E",
    "west": "W",
    "northeast": "NE",
    "north-east": "NE",
    "northwest": "NW",
    "north-west": "NW",
    "southeast": "SE",
    "south-east": "SE",
    "southwest": "SW",
    "south-west": "SW",
    "n": "N",
    "s": "S",
    "e": "E",
    "w": "W",
    "ne": "NE",
    "nw": "NW",
    "se": "SE",
    "sw": "SW",
}

_ROOM_TYPE_ALIAS_MAP: dict[str, str] = {
    "bedroom": "bedroom",
    "bed room": "bedroom",
    "master bedroom": "master_bedroom",
    "master bed room": "master_bedroom",
    "children bedroom": "children_bedroom",
    "kids bedroom": "children_bedroom",
    "guest bedroom": "guest_bedroom",
    "living room": "living_room",
    "living hall": "living_room",
    "living_hall": "living_room",
    "hall": "living_room",
    "dining": "dining_room",
    "dining room": "dining_room",
    "pooja": "pooja_room",
    "pooja room": "pooja_room",
    "puja room": "pooja_room",
    "washroom": "bathroom",
    "bath room": "bathroom",
    "bathroom": "bathroom",
    "toilet": "toilet",
    "restroom": "toilet",
    "wc": "toilet",
    "store": "store_room",
    "store room": "store_room",
    "utility room": "utility",
    "stair": "staircase",
    "staircase": "staircase",
    "balcony": "balcony",
    "veranda": "veranda",
    "verandah": "veranda",
    "courtyard": "courtyard",
    "garage": "garage",
    "servant room": "servant_room",
    "study room": "study",
    "home office": "home_office",
}

_DEFAULT_PARSE_ATTEMPTS = 2


def _learned_guidance() -> str:
    """Directives the parser has been taught, or an empty string.

    Swallows every failure on purpose. Learned guidance is an enhancement to
    extraction, not a precondition for it: a store that has been hand-edited
    into invalid JSON must degrade to the fixed prompt, which still works, and
    must never take requirement parsing down with it.
    """
    try:
        from app.parser.prompt_memory import guidance_block, load_memory

        return guidance_block(load_memory())
    except Exception:  # noqa: BLE001 - see docstring
        return ""


def _with_guidance(prompt: str) -> str:
    """Append learned conventions *after* the fixed rules, never before.

    Order is the safety property. The numbered rules -- above all "never invent
    plot dimensions" -- come first and are referred to by the guidance block as
    binding, so no accumulated preference can argue the model out of them.
    """
    guidance = _learned_guidance()
    if not guidance:
        return prompt
    return prompt + "\n\n" + guidance


def _build_prompt(raw_text: str) -> str:
    return _with_guidance(
        "Extract floor-plan requirements from the provided brief. "
        "Return strict JSON only with no markdown, no commentary, and no prose. "
        "Schema:\n"
        "{\n"
        '  "plot": {\n'
        '    "width_ft": number|null,\n'
        '    "depth_ft": number|null,\n'
        '    "total_area_sqft": number|null,\n'
        '    "shape": "rectangle"|"l_shape"|"irregular",\n'
        '    "facing_direction": "N"|"S"|"E"|"W"|"NE"|"NW"|"SE"|"SW"|null,\n'
        '    "corner_plot": boolean,\n'
        '    "secondary_facing_direction": "N"|"S"|"E"|"W"|"NE"|"NW"|"SE"|"SW"|null\n'
        "  },\n"
        '  "rooms": [\n'
        "    {\n"
        '      "room_type": string,\n'
        '      "count": number,\n'
        '      "priority": "must_have"|"nice_to_have",\n'
        '      "target_area_sqft": number|null,\n'
        '      "adjacency_preferences": [string]\n'
        "    }\n"
        "  ],\n"
        '  "floors": number,\n'
        '  "notes": string,\n'
        '  "assumptions_made": [string]\n'
        "}\n"
        "Rules:\n"
        "1) Use only facts explicitly present in the source text.\n"
        "2) If a field is not explicitly stated, set it to null or omit it.\n"
        "3) Never invent plot dimensions, plot area, or facing direction.\n"
        "4) Keep room names concise and standardized.\n"
        f"Source brief:\n{raw_text}"
    )


def _build_repair_prompt(raw_text: str, previous_response: str) -> str:
    return (
        "Your previous response could not be parsed safely as the required schema. "
        "Return strict JSON only, with no markdown fences and no commentary. "
        "Use the exact schema and rules below, and include only explicitly stated facts from the brief.\n"
        "Schema:\n"
        "{\n"
        '  "plot": {\n'
        '    "width_ft": number|null,\n'
        '    "depth_ft": number|null,\n'
        '    "total_area_sqft": number|null,\n'
        '    "shape": "rectangle"|"l_shape"|"irregular",\n'
        '    "facing_direction": "N"|"S"|"E"|"W"|"NE"|"NW"|"SE"|"SW"|null,\n'
        '    "corner_plot": boolean,\n'
        '    "secondary_facing_direction": "N"|"S"|"E"|"W"|"NE"|"NW"|"SE"|"SW"|null\n'
        "  },\n"
        '  "rooms": [\n'
        "    {\n"
        '      "room_type": string,\n'
        '      "count": number,\n'
        '      "priority": "must_have"|"nice_to_have",\n'
        '      "target_area_sqft": number|null,\n'
        '      "adjacency_preferences": [string]\n'
        "    }\n"
        "  ],\n"
        '  "floors": number,\n'
        '  "notes": string,\n'
        '  "assumptions_made": [string]\n'
        "}\n"
        "Rules:\n"
        "1) Use only facts explicitly present in the source text.\n"
        "2) If a field is not explicitly stated, set it to null or omit it.\n"
        "3) Never invent plot dimensions, plot area, or facing direction.\n"
        "4) Keep room names concise and standardized.\n"
        f"Source brief:\n{raw_text}\n\n"
        f"Previous invalid response (for correction only):\n{previous_response}"
    )


def _strip_code_fences(text: str) -> str:
    stripped = text.strip()
    if stripped.startswith("```"):
        stripped = re.sub(r"^```[a-zA-Z0-9_-]*\s*", "", stripped)
        stripped = re.sub(r"\s*```$", "", stripped)
    return stripped.strip()


def _extract_first_json_object(text: str) -> str:
    start = text.find("{")
    if start == -1:
        raise ValueError("No JSON object found in model response")

    depth = 0
    in_string = False
    escape = False
    for idx in range(start, len(text)):
        char = text[idx]
        if in_string:
            if escape:
                escape = False
            elif char == "\\":
                escape = True
            elif char == '"':
                in_string = False
            continue

        if char == '"':
            in_string = True
            continue
        if char == "{":
            depth += 1
            continue
        if char == "}":
            depth -= 1
            if depth == 0:
                return text[start : idx + 1]

    raise ValueError("Incomplete JSON object in model response")


def _parse_llm_json(response_text: str) -> dict[str, Any]:
    normalized = _strip_code_fences(response_text)
    try:
        parsed = json.loads(normalized)
    except json.JSONDecodeError:
        extracted = _extract_first_json_object(normalized)
        parsed = json.loads(extracted)

    if not isinstance(parsed, dict):
        raise ValueError("LLM response JSON must be an object")
    return parsed


def _parse_attempts() -> int:
    raw = getenv("LLM_PARSE_ATTEMPTS", str(_DEFAULT_PARSE_ATTEMPTS)).strip()
    try:
        value = int(raw)
    except ValueError:
        return _DEFAULT_PARSE_ATTEMPTS
    return max(1, min(value, 3))


def _parse_dimension_with_shared_unit(raw_text: str) -> tuple[float, float] | None:
    pattern = re.compile(
        r"(?P<w>\d+(?:\.\d+)?)\s*(?:x|by)\s*(?P<d>\d+(?:\.\d+)?)\s*(?P<unit>meters?|m|feet|foot|ft)\b",
        re.IGNORECASE,
    )
    match = pattern.search(raw_text)
    if match is None:
        return None

    width = float(match.group("w"))
    depth = float(match.group("d"))
    unit = match.group("unit").lower()

    if unit in {"meter", "meters", "m"}:
        return width * FEET_PER_METER, depth * FEET_PER_METER
    return width, depth


def _parse_dimension_with_mixed_units(raw_text: str) -> tuple[float, float] | None:
    pattern = re.compile(
        r"(?P<w>\d+(?:\.\d+)?)\s*(?P<wu>meters?|m|feet|foot|ft)\s*(?:x|by)\s*"
        r"(?P<d>\d+(?:\.\d+)?)\s*(?P<du>meters?|m|feet|foot|ft)",
        re.IGNORECASE,
    )
    match = pattern.search(raw_text)
    if match is None:
        return None

    width = float(match.group("w"))
    depth = float(match.group("d"))
    width_unit = match.group("wu").lower()
    depth_unit = match.group("du").lower()

    if width_unit in {"meter", "meters", "m"}:
        width *= FEET_PER_METER
    if depth_unit in {"meter", "meters", "m"}:
        depth *= FEET_PER_METER

    return width, depth


def _extract_bhk_room_defaults(raw_text: str) -> list[dict[str, Any]] | None:
    match = re.search(r"\b(?P<count>[1-9])\s*bhk\b", raw_text, flags=re.IGNORECASE)
    if match is None:
        return None

    bhk_count = int(match.group("count"))
    defaults = BHK_ROOM_LOOKUP.get(bhk_count)
    if defaults is None:
        return None

    return [dict(item) for item in defaults]


def _extract_directions(raw_text: str) -> list[str]:
    pattern = re.compile(
        r"\b(north|south|east|west|north[-\s]?east|north[-\s]?west|south[-\s]?east|"
        r"south[-\s]?west|n|s|e|w|ne|nw|se|sw)\b",
        re.IGNORECASE,
    )

    found: list[str] = []
    for token in pattern.findall(raw_text):
        normalized = _DIRECTION_MAP[token.lower().replace(" ", "")]
        if normalized not in found:
            found.append(normalized)
    return found


def _ensure_plot_container(parsed: dict[str, Any]) -> dict[str, Any]:
    plot = parsed.get("plot")
    if not isinstance(plot, dict):
        plot = {}
        parsed["plot"] = plot
    return plot


def _normalize_room_key(text: str) -> str:
    token = re.sub(r"[_\-]+", " ", text.strip().lower())
    token = re.sub(r"\s+", " ", token)
    return token


def _canonical_room_type(raw_room_type: str) -> str:
    canonical_types = canonical_room_types()
    cleaned = _normalize_room_key(raw_room_type)
    alias = _ROOM_TYPE_ALIAS_MAP.get(cleaned)
    if alias is not None:
        return alias

    snake = cleaned.replace(" ", "_")
    if snake in canonical_types:
        return snake

    if snake.endswith("s"):
        singular = snake[:-1]
        if singular in canonical_types:
            return singular

    return snake


def _normalize_rooms(parsed: dict[str, Any], assumptions: list[str]) -> None:
    rooms = parsed.get("rooms")
    if not isinstance(rooms, list):
        return

    changed = False
    for room in rooms:
        if not isinstance(room, dict):
            continue

        raw = room.get("room_type")
        if isinstance(raw, str) and raw.strip() != "":
            normalized = _canonical_room_type(raw)
            raw_snake = _normalize_room_key(raw).replace(" ", "_")
            if normalized != raw:
                room["room_type"] = normalized
                if normalized != raw_snake:
                    changed = True

        adjacency = room.get("adjacency_preferences")
        if isinstance(adjacency, list):
            next_adjacency: list[str] = []
            for item in adjacency:
                if isinstance(item, str) and item.strip() != "":
                    next_item = _canonical_room_type(item)
                    next_adjacency.append(next_item)
                    raw_item_snake = _normalize_room_key(item).replace(" ", "_")
                    if next_item != raw_item_snake:
                        changed = True
            if next_adjacency != adjacency:
                room["adjacency_preferences"] = next_adjacency

    if changed:
        assumptions.append("normalized room names to canonical room types")


def _apply_input_normalizations(raw_text: str, parsed: dict[str, Any]) -> dict[str, Any]:
    assumptions = parsed.get("assumptions_made")
    if not isinstance(assumptions, list):
        assumptions = []
        parsed["assumptions_made"] = assumptions

    plot = _ensure_plot_container(parsed)

    dims = _parse_dimension_with_mixed_units(raw_text) or _parse_dimension_with_shared_unit(raw_text)
    if dims is not None:
        width_ft, depth_ft = dims
        plot["width_ft"] = round(width_ft, 2)
        plot["depth_ft"] = round(depth_ft, 2)
        if re.search(r"\b(m|meter|meters)\b", raw_text, flags=re.IGNORECASE):
            assumptions.append(
                "converted metric plot dimensions to feet from source text"
            )

    bhk_defaults = _extract_bhk_room_defaults(raw_text)
    if bhk_defaults is not None and not parsed.get("rooms"):
        parsed["rooms"] = bhk_defaults
        bedroom_count = next(
            (int(item["count"]) for item in bhk_defaults if item.get("room_type") == "bedroom"),
            0,
        )
        assumptions.append(
            f"expanded {bedroom_count}BHK shorthand into explicit room list"
        )

    corner_mentioned = re.search(r"\bcorner\s+plot\b", raw_text, flags=re.IGNORECASE) is not None
    directions = _extract_directions(raw_text)
    if corner_mentioned:
        plot["corner_plot"] = True
        if len(directions) >= 2:
            plot["facing_direction"] = directions[0]
            plot["secondary_facing_direction"] = directions[1]
            assumptions.append(
                "captured two facing directions from corner-plot mention in source text"
            )

    _normalize_rooms(parsed, assumptions)

    return parsed


def extract_requirements_from_text(raw_text: str, client: LLMClient | None = None) -> dict:
    """Extract requirements with LLM JSON output, normalize, then apply field tiers.

    ``client`` is injectable so the API layer can pass the provider it already
    resolved (and a test can pass a double) without this module reaching for the
    environment a second time. Left unset, the configured provider is used.
    """

    if raw_text.strip() == "":
        return ClarificationNeeded(
            questions=["Please provide a project brief so requirements can be extracted."]
        ).model_dump()

    active_client = client or get_llm_client()
    parse_attempts = _parse_attempts()
    prompt = _build_prompt(raw_text)
    previous_response = ""

    for attempt in range(1, parse_attempts + 1):
        try:
            raw_response = active_client.extract_json(prompt)
            parsed = _parse_llm_json(raw_response)
            normalized = _apply_input_normalizations(raw_text, parsed)
            tiered = apply_field_tiers(normalized)
            return tiered.model_dump()
        except (ValueError, json.JSONDecodeError):
            previous_response = raw_response if "raw_response" in locals() else previous_response
            if attempt >= parse_attempts:
                break
            prompt = _build_repair_prompt(raw_text, previous_response)
        except LLMClientError:
            if attempt >= parse_attempts:
                break

    return ClarificationNeeded(
        questions=[
            (
                "Could not safely parse structured requirements from the brief. "
                "Please restate plot size, facing, floors, and room needs explicitly."
            )
        ]
    ).model_dump()

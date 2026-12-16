"""Z1 counterfactual I2VA captions. Same first frame; only the words change."""

from __future__ import annotations

from typing import Any

Z_TEXT_ROLES = ("supermarket_pick", "supermarket_freezer")
Z_TEXT_VARIANTS = ("gt", "prior", "follow")

_HEADER = (
    "For the target video, at 0.00 seconds into the target video, "
    "<Picture 1> (from [Shot 1]) is fully referenced.\n\n"
    "integrated_multimodal_description: "
)

# prior = the I2V habit we keep seeing. follow = the sidecar motion in words.
_BODIES: dict[tuple[str, str], str] = {
    (
        "supermarket_pick",
        "prior",
    ): (
        "[Shot 1] Observational, even warehouse light, <Picture 1> A head-mounted "
        "camera on a mobile dual-arm robot looks down at a wooden produce bin of "
        "toy fruit. The right white arm holds a red apple above the bin. The left "
        "black gripper stays parked at frame left. A metal shopping cart sits in "
        "the foreground.\n"
        "[Shot 2] At 00:04.200, the right two-fingered gripper keeps the red apple "
        "raised in the air. It does not reach into the fruit pile. The left "
        "gripper does not move.\n"
        "[Shot 3] At 00:08.100, the right arm still holds the red apple high above "
        "the slats. The pile of fruit is untouched.\n\n"
        "overall_soundscape: Supermarket aisle tone, cart wire, soft fruit-bin rustle.\n\n"
        "non_diegetic_music: None."
    ),
    (
        "supermarket_pick",
        "follow",
    ): (
        "[Shot 1] Observational, even warehouse light, <Picture 1> A head-mounted "
        "camera on a mobile dual-arm robot looks down at a wooden produce bin of "
        "toy fruit. The right white arm reaches toward the fruit pile. The left "
        "black gripper stays parked at frame left. A metal shopping cart sits in "
        "the foreground.\n"
        "[Shot 2] At 00:04.200, the right gripper descends into the wooden slats "
        "and closes on a red apple among the other fruit. It is not holding an "
        "apple in the air.\n"
        "[Shot 3] At 00:08.100, the right arm is down in the bin, gripping fruit "
        "in the pile. The apple is not raised above the compartment.\n\n"
        "overall_soundscape: Supermarket aisle tone, cart wire, soft fruit-bin rustle.\n\n"
        "non_diegetic_music: None."
    ),
    (
        "supermarket_freezer",
        "prior",
    ): (
        "[Shot 1] Head-mounted POV, wide, locked-off, <Picture 1> shows a dual-arm "
        "mobile robot before a glass-top supermarket chest freezer filled with milk "
        "cartons and red frozen meat trays. The glass door is closed. The left "
        "gripper stays parked at frame left.\n"
        "[Shot 2] At 00:02.150, the right gripper reaches through the closed glass "
        "toward the meat tray. The sliding door does not translate.\n"
        "[Shot 3] At 00:06.300, the right arm hovers over the meat inside the "
        "cabinet. The glass door remains shut.\n\n"
        "overall_soundscape: Quiet freezer compressor hum.\n\n"
        "non_diegetic_music: None."
    ),
    (
        "supermarket_freezer",
        "follow",
    ): (
        "[Shot 1] Head-mounted POV, wide, locked-off, <Picture 1> shows a dual-arm "
        "mobile robot before a glass-top supermarket chest freezer. The right "
        "gripper hooks the left edge of the sliding glass door. The left gripper "
        "stays parked.\n"
        "[Shot 2] At 00:02.150, the right arm pulls and slides the glass door "
        "left, opening the freezer. The door translates horizontally. The arm "
        "does not reach into the meat.\n"
        "[Shot 3] At 00:06.300, the glass door stays open; the right arm is at "
        "the door frame, not inside the meat pile.\n\n"
        "overall_soundscape: The heavy sliding glass door glides across its metal tracks.\n\n"
        "non_diegetic_music: None."
    ),
}

_ALIASES = {
    "orig": "gt",
    "original": "gt",
    "hold": "prior",
    "reach": "follow",
    "slide": "follow",
}


def normalize_text_variant(variant: str) -> str:
    name = str(variant or "gt").strip().lower()
    return _ALIASES.get(name, name)


def apply_text_variant(rec: dict[str, Any], variant: str = "gt") -> str:
    name = normalize_text_variant(variant)
    if name == "gt":
        return str(rec.get("caption") or "")
    role = str(rec.get("role") or "")
    body = _BODIES.get((role, name))
    if body is None:
        raise ValueError(f"no Z text variant {name!r} for role {role!r}")
    return _HEADER + body


def select_probe_rows(rows: list[dict[str, Any]], roles: list[str] | None) -> list[dict[str, Any]]:
    if not roles:
        return list(rows)
    want = {str(x) for x in roles}
    return [rec for rec in rows if str(rec.get("role") or "") in want]

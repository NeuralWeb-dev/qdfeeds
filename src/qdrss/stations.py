"""Who publishes each feed of a collection, for the page that lists a collection's feeds by station.

The manifest (sources.yaml) notes each feed's show and publisher in the comment under it,
"# Fresh Air — NPR; latest 2026-10-07", as Apple's directory gives them. A publisher is named many
ways ("WNYC Studios", "Science Friday and WNYC Studios", "WNYC, WQXR"), so `station` folds those into
the station or network that makes the show: the first rule that matches wins, member stations before
the networks (PRX, Radiotopia) that distribute their shows.
"""

from __future__ import annotations

import re
from pathlib import Path

NOTE = re.compile(r"^\s*#\s*(?P<title>.+?)\s+—\s+(?P<publisher>.+?)(?:;\s*latest\s+\S+)?\s*$")
ITEM = re.compile(r"^\s*-\s*name:\s*(?P<name>\S+)")
SECTION = re.compile(r"^(?P<section>[A-Za-z0-9_]+):\s*$")

# (pattern, station): searched in order, case-insensitive, against the publisher as the manifest gives it.
RULES: list[tuple[str, str]] = [
    (r"^NPR$|^NPR Network$", "NPR"),
    (r"\bWNYC\b|\bWQXR\b", "WNYC"),
    (r"\bGBH\b", "GBH"),
    (r"\bWBEZ\b", "WBEZ"),
    (r"\bWBUR\b", "WBUR"),
    (r"\bWHYY\b", "WHYY"),
    (r"\bWAMU\b", "WAMU"),
    (r"\bWFUV\b", "WFUV"),
    (r"\bWBGO\b", "WBGO"),
    (r"\bWSHU\b", "WSHU"),
    (r"\bKQED\b", "KQED"),
    (r"\bKCRW\b", "KCRW"),
    (r"\bLAist\b", "LAist"),
    (r"\bKUOW\b", "KUOW"),
    (r"\bKERA\b", "KERA"),
    (r"\bKJZZ\b", "KJZZ"),
    (r"\bKCUR\b", "KCUR"),
    (r"\bVPM\b", "VPM"),
    (r"\bWPLN\b|Nashville Public Radio", "WPLN Nashville Public Radio"),
    (r"Texas Public Radio|^David Martin Davies$", "Texas Public Radio"),
    (r"Prairie Public", "Prairie Public"),
    (r"Oregon Public Broadcasting", "Oregon Public Broadcasting"),
    (r"Wisconsin Public Radio|^WPR$", "Wisconsin Public Radio"),
    (r"Marketplace", "Marketplace (APM)"),
    (r"Minnesota Public Radio|\bMPR\b|American Public Media|\bAPM\b", "Minnesota Public Radio and APM"),
    (r"Futuro|My Cultura|Sonoro|Radio Ambulante", "Futuro Media"),
    (r"This American Life", "This American Life"),
    (r"The Moth", "The Moth"),
    (r"Radiotopia|\bPRX\b|Roman Mars|Transom", "PRX and Radiotopia"),
]


def station(publisher: str) -> str:
    for pattern, name in RULES:
        if re.search(pattern, publisher, re.IGNORECASE):
            return name
    return publisher


def notes(manifest: Path, section: str) -> dict[str, tuple[str, str]]:
    """{feed name: (show, publisher)} for the feeds of one manifest section, from each feed's comment."""
    found: dict[str, tuple[str, str]] = {}
    current = None
    inside = False
    for line in manifest.read_text().splitlines():
        if m := SECTION.match(line):
            inside = m["section"] == section
            current = None
        elif not inside:
            continue
        elif m := ITEM.match(line):
            current = m["name"]
        elif current and current not in found and (m := NOTE.match(line)):
            found[current] = (m["title"], m["publisher"])
    return found

from __future__ import annotations

import argparse
import csv
from pathlib import Path
import requests

CSV_URL = "https://raw.githubusercontent.com/karoldvl/ESC-50/master/meta/esc50.csv"
AUDIO_URL = "https://raw.githubusercontent.com/karoldvl/ESC-50/master/audio/{name}"
CATEGORIES = [
    "airplane", "car_horn", "chainsaw", "church_bells", "clock_alarm",
    "crackling_fire", "door_wood_creaks", "door_wood_knock", "engine",
    "fireworks", "footsteps", "glass_breaking", "helicopter", "keyboard_typing",
    "rain", "siren", "thunderstorm", "vacuum_cleaner", "washing_machine", "wind",
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="assets/esc50-noise")
    args = parser.parse_args()
    out = Path(args.output); out.mkdir(parents=True, exist_ok=True)
    rows = list(csv.DictReader(requests.get(CSV_URL, timeout=30).text.splitlines()))
    chosen = {}
    for row in rows:
        cat = row["category"]
        if cat in CATEGORIES and cat not in chosen:
            chosen[cat] = row["filename"]
    for cat, name in chosen.items():
        path = out / f"{cat}__{name}"
        if path.exists() and path.stat().st_size > 1000:
            print(f"exists {path}"); continue
        r = requests.get(AUDIO_URL.format(name=name), timeout=60)
        r.raise_for_status(); path.write_bytes(r.content)
        print(f"downloaded {cat} {path}")


if __name__ == "__main__":
    main()

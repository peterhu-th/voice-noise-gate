from pathlib import Path
import argparse
import requests

URL = "https://raw.githubusercontent.com/alifsemi/alif_ml-embedded-evaluation-kit/main/resources/asr/samples/{name}.wav"
NAMES = ["testing_routine", "another_engineer", "another_door", "i_tell_you"]

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="assets")
    args = parser.parse_args()
    out = Path(args.output); out.mkdir(parents=True, exist_ok=True)
    for name in NAMES:
        path = out / f"{name}.wav"
        if path.exists() and path.stat().st_size > 1000:
            print(f"exists {path}")
            continue
        r = requests.get(URL.format(name=name), timeout=30)
        r.raise_for_status()
        path.write_bytes(r.content)
        print(f"downloaded {path} {len(r.content)} bytes")

if __name__ == "__main__":
    main()

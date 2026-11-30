import json, pathlib, requests
OBJECTS = {
    "2004 GU9": "QS", "2016 HO3": "QS", "2006 FV35": "QS", "2013 LX28": "QS",
    "2014 OL339": "QS", "2023 FW13": "QS", "2025 PN7": "QS",
    "2010 TK7": "Trojan", "2020 XL5": "Trojan",
    "2020 CD3": "minimoon", "2024 PT5": "minimoon",
}
out = pathlib.Path("data/known")
out.mkdir(parents=True, exist_ok=True)
for d in OBJECTS:
    f = out / (d.replace(" ", "_") + ".obs80")
    if f.exists():
        continue
    r = requests.get("https://data.minorplanetcenter.net/api/get-obs",
                     json={"desigs": [d], "output_format": ["OBS80"]}, timeout=120)
    r.raise_for_status()
    f.write_text(r.json()[0]["OBS80"])
    print(d, len(f.read_text().splitlines()))
json.dump(OBJECTS, open(out / "objects.json", "w"), indent=1)

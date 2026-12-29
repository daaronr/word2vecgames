"""Download public research inputs listed in the saved source manifest; verify hashes.

No credentials, uploads, game feedback, image collections, or participant-level THINGS data.
The upstream CSLB aggregate table contains study identifiers; it stays locally ignored.
"""
from pathlib import Path
from urllib.request import urlopen
import hashlib
import json

HERE = Path(__file__).resolve().parent
SRC = HERE / "sources"
manifest = json.loads((SRC / "manifest.json").read_text())
for item in manifest["files"]:
    path = SRC / item["file"]
    if path.exists() and hashlib.sha256(path.read_bytes()).hexdigest() == item["sha256"]:
        print("Verified existing", item["file"])
        continue
    with urlopen(item["url"], timeout=45) as response:
        data = response.read()
    if hashlib.sha256(data).hexdigest() != item["sha256"]:
        raise RuntimeError(f"Upstream input changed: {item['file']}. Original benchmark cannot be reproduced from this URL. Review the new data separately.")
    path.write_bytes(data)
    print("Downloaded and verified", item["file"], len(data))

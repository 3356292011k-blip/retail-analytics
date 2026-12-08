"""从 UCI 下载数据；也支持从已有 ZIP 安装。原始 Excel 不做修改。"""
import argparse
import hashlib
import json
import shutil
import tempfile
import urllib.request
import zipfile
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = "https://archive.ics.uci.edu/dataset/352/online+retail"
URL = "https://archive.ics.uci.edu/static/public/352/online%2Bretail.zip"


def sha256(path):
    with Path(path).open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, help="使用已下载的 UCI ZIP")
    args = parser.parse_args()
    output = ROOT / "data/raw/Online Retail.xlsx"
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        print(f"已有原始数据，保留：{output}")
        return
    with tempfile.TemporaryDirectory() as directory:
        archive = args.archive
        if archive is None:
            archive = Path(directory) / "online-retail.zip"
            print("正在从 UCI 下载公开数据……", flush=True)
            request = urllib.request.Request(URL, headers={"User-Agent": "retail-analytics-learning/1.0"})
            with urllib.request.urlopen(request, timeout=120) as response, archive.open("wb") as target:
                shutil.copyfileobj(response, target)
        with zipfile.ZipFile(archive) as zipped:
            names = [name for name in zipped.namelist() if Path(name).name == "Online Retail.xlsx"]
            if len(names) != 1:
                raise ValueError("压缩包没有唯一的 Online Retail.xlsx，请核对来源。")
            # 只提取指定文件，避免不受控制地解压其他路径。
            temporary = output.with_suffix(".xlsx.part")
            with zipped.open(names[0]) as source, temporary.open("wb") as target:
                shutil.copyfileobj(source, target)
            temporary.replace(output)
        manifest = {
            "title": "Online Retail", "creator": "Daqing Chen",
            "source_url": SOURCE, "download_url": URL,
            "doi": "10.24432/C5BW33", "license": "CC BY 4.0",
            "retrieved_at_utc": datetime.now(timezone.utc).isoformat(),
            "archive_sha256": sha256(archive), "xlsx_sha256": sha256(output),
        }
        (ROOT / "data/source_manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
    print(f"原始数据已就绪：{output}")


if __name__ == "__main__":
    main()

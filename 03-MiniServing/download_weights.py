"""从 OpenAI 的公开存储下载本练习使用的 GPT-2 124M checkpoint。"""

import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen


BASE_URL = "https://openaipublic.blob.core.windows.net/gpt-2/models/124M"
DESTINATION = Path(__file__).resolve().parent / "weights" / "124M"
SHA256 = {
    "checkpoint": "dd1b025d2e155283f5e300ce95bf6d5b6bc0f7fe010db73daa6975eb896ab9cb",
    "encoder.json": "196139668be63f3b5d6574427317ae82f612a97c5d1cdaf36ed2256dbf636783",
    "hparams.json": "d9d56e4121c427164e0c55c6f03c08e1daf9002b9b672825112d19097b680318",
    "model.ckpt.data-00000-of-00001": "2060c885360cc0cf41d7a6dbc4d24b5127aae20260c8b5ae521b5a6578407118",
    "model.ckpt.index": "71916f763f9746f9b2a06b12d91996cf1084ae008d0424543d39391c5f2dc687",
    "model.ckpt.meta": "4668c448fa11531fd6700460487f73e82d3272960cea942252f8744bf225c77b",
    "vocab.bpe": "1ce1664773c50f3e0cc8842619a93edc4624525b728b188a9e0be33b7726adc5",
}


def checksum(stream, output=None):
    digest = hashlib.sha256()
    for chunk in iter(lambda: stream.read(1024 * 1024), b""):
        digest.update(chunk)
        if output is not None:
            output.write(chunk)
    return digest.hexdigest()


def main():
    DESTINATION.mkdir(parents=True, exist_ok=True)
    for name, expected in SHA256.items():
        target = DESTINATION / name
        if target.is_file():
            with target.open("rb") as source:
                valid = checksum(source) == expected
            if valid:
                print(f"已校验 {name}")
                continue
        print(f"正在下载 {name} ...", flush=True)
        with TemporaryDirectory(dir=DESTINATION) as staging:
            temporary = Path(staging) / name
            with urlopen(f"{BASE_URL}/{name}", timeout=60) as response, temporary.open("wb") as output:
                actual = checksum(response, output)
            if actual != expected:
                raise ValueError(f"{name} 的 SHA-256 校验失败，请重新运行下载脚本")
            temporary.replace(target)
    print(f"权重已就绪：{DESTINATION}")


if __name__ == "__main__":
    main()

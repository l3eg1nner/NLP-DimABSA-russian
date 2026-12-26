"""Fetches the ST2 files that are needed and verifies their hashes. Existing files are not overwritten."""
from hashlib import sha1
from urllib.request import urlopen

from .data import EXTERNAL

REVISION = "bdc93be1224106ae7d3eb95739c02a76ed4ae8a1"
FILES = {
    "metrics_subtask_1_2_3.py": "507035b4e0a79c1ae9925131674229c8cf2d9ef4",
    "eng_laptop_train_alltasks.jsonl": "10308df6e45a6162029f645927a07b5bbc8fca47",
    "jpn_hotel_train_alltasks.jsonl": "252c716997306bdbe4cfc995b768c14433e8adeb",
    "zho_laptop_train_alltasks.jsonl": "7fb81cb7c316a15ef215d56f0ce79b192c536b9a",
    "zho_restaurant_train_alltasks.jsonl": "45f600b4dfffc144274323d233cdfe7be0901ef3",
    "eng_restaurant_train_alltasks.jsonl": "3bbd2e383aed960577ced566edcf5351d3ad2f1b",
    "rus_restaurant_dev_task2.jsonl": "84a380b081063307a5d27adb4049b10d553fb3ac",
    "rus_restaurant_test_task2.jsonl": "aa64f0ea6efd959837f4f8a2080e47826e54d4fa",
    "rus_restaurant_train_alltasks.jsonl": "3ddb425f36cc9622c744c421c973fe62ffe5745a",
    "tat_restaurant_dev_task2.jsonl": "1f67a9cbad2ae627e67c2b3d7132597437ff68e1",
    "tat_restaurant_test_task2.jsonl": "85fc2f80e8dec9c4bcb496e7c9a1e3e3013e3cdd",
    "tat_restaurant_train_alltasks.jsonl": "4d88c253fa841fd5c7dd2488d19c4b3eb82a38c5",
    "ukr_restaurant_dev_task2.jsonl": "2afb888040bea07b5cbd58ddd8b92c2c3468db48",
    "ukr_restaurant_test_task2.jsonl": "fb52d98799d26d6a141eac25d6f8f1d986f80787",
    "ukr_restaurant_train_alltasks.jsonl": "cdde9b303c2fabf81c1a34be334008c406ebd32d",
}


def setup():
    for name, expected in FILES.items():
        folder = "evaluation_script" if name.endswith(".py") else f"task-dataset/track_a/subtask_2/{name[:3]}"
        path = EXTERNAL / folder / name
        if path.exists():
            data = path.read_bytes()
        else:
            url = f"https://raw.githubusercontent.com/DimABSA/DimABSA2026/{REVISION}/{folder}/{name}"
            with urlopen(url, timeout=90) as response:
                data = response.read()
        if sha1(f"blob {len(data)}\0".encode() + data).hexdigest() != expected:
            raise ValueError(f"File differs from {REVISION}: {path}")
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
    print(f"ST2: {len(FILES)} files verified, {REVISION[:8]}")


if __name__ == "__main__":
    setup()

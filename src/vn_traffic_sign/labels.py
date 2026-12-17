"""QCVN 41:2019/BGTVT traffic sign label catalog and color utilities."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple


GROUP_COLORS_BGR: Dict[str, Tuple[int, int, int]] = {
    "prohibition": (48, 59, 255),   # Red
    "warning": (0, 193, 255),       # Amber/Yellow
    "mandatory": (255, 132, 31),    # Blue
    "unknown": (180, 180, 180),     # Gray
}


@dataclass(frozen=True)
class SignInfo:
    key: str
    code: str
    vi: str
    en: str
    group: str

    @property
    def color_bgr(self) -> Tuple[int, int, int]:
        return GROUP_COLORS_BGR.get(self.group, GROUP_COLORS_BGR["unknown"])


class SignCatalog:
    def __init__(self, catalog_path: Path | str = "configs/vn_signs_qcvn41.json") -> None:
        path = Path(catalog_path)
        data = json.loads(path.read_text(encoding="utf-8"))
        self.standard: str = data.get("standard", "QCVN 41:2019/BGTVT")
        self._by_key: Dict[str, SignInfo] = {}
        for key, meta in data["classes"].items():
            self._by_key[key] = SignInfo(
                key=key,
                code=meta["code"],
                vi=meta["vi"],
                en=meta["en"],
                group=meta["group"],
            )
        self.ordered_keys: List[str] = sorted(self._by_key.keys())

    def get_by_id(self, class_id: int) -> SignInfo:
        if 0 <= class_id < len(self.ordered_keys):
            return self._by_key[self.ordered_keys[class_id]]
        return SignInfo(
            key=f"cls_{class_id}",
            code=f"CLS.{class_id}",
            vi=f"Biển báo #{class_id}",
            en=f"Sign #{class_id}",
            group="unknown",
        )

    def get_by_key(self, key: str) -> SignInfo:
        return self._by_key.get(
            key.lower(),
            SignInfo(key=key, code=key.upper(), vi=key, en=key, group="unknown"),
        )

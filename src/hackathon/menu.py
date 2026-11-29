"""Kopitiam menu loading (`configs/menu.json`).

A menu item is a name, the cup the operator sets out first (water for tea, empty for coffee),
the robot steps that make it (steep_tea_bag, pour_milk_until with the milk or coffee jug), and a
few ways customers say it; the ways are shown to the speech models as examples, not matched.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path

DEFAULT_MENU_PATH = Path(__file__).resolve().parents[2] / "configs" / "menu.json"


@dataclass(frozen=True)
class MenuItem:
    id: str
    name: str
    description: str
    target_fill_ratio: float | None
    aliases: tuple[str, ...]
    base: str = "tea"        # "tea" | "coffee"
    milk: str = "normal"     # "none" | "less" | "normal" | "more"
    cup: str = "water"       # what the operator puts under the arm first: "water" (tea) | "empty" (coffee)
    steps: tuple[dict, ...] = ()  # [{"tool": "steep_tea_bag", "args": {...}}, ...] run in order

    def public(self) -> dict:
        return {
            "id": self.id,
            "name": self.name,
            "description": self.description,
            "target_fill_ratio": self.target_fill_ratio,
            "base": self.base,
            "milk": self.milk,
            "cup": self.cup,
        }


@dataclass(frozen=True)
class Menu:
    items: tuple[MenuItem, ...]
    asr_hotwords: tuple[str, ...]

    def get(self, item_id: str) -> MenuItem | None:
        return next((i for i in self.items if i.id == item_id), None)

    def find(self, base: str, milk: str) -> MenuItem | None:
        return next((i for i in self.items if i.base == base and i.milk == milk), None)


def load_menu(path: Path = DEFAULT_MENU_PATH) -> Menu:
    raw = json.loads(Path(path).read_text())
    items = tuple(
        MenuItem(
            id=it["id"],
            name=it["name"],
            description=it.get("description", ""),
            target_fill_ratio=it.get("target_fill_ratio"),
            aliases=tuple(a.lower() for a in [it["name"], *it.get("aliases", [])]),
            base=it.get("base", "tea"),
            milk=it.get("milk", "normal"),
            cup=it.get("cup", "water"),
            steps=tuple(it.get("steps") or (
                [{"tool": "pour_milk_until", "args": {"target_fill_ratio": it["target_fill_ratio"]}}]
                if it.get("target_fill_ratio") is not None else [])),
        )
        for it in raw["items"]
    )
    return Menu(items=items, asr_hotwords=tuple(raw.get("asr_hotwords", [])))

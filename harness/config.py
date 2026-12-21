"""The active dataset card (L1) and policy (L2).

A card holds facts about one sequence: where it is, what was measured (harness.profile --write-card writes these)
and what a person stated (does it divide, is there debris ...). A policy holds every tunable choice. Lengths
in a policy are written "<x> px" or "<x> d" (cell diameters), durations "<n> frames" or "<x> tau" (frames a
cell needs to move one diameter at the median step); the card turns them into pixels and frames.

Commands call use(card, policy) once; code reads card() and policy() when it runs. Without use(), the 04_G8z
card and the default policy are loaded (or those named by $HARNESS_CARD and $HARNESS_POLICY).
"""
import os, re, sys
from pathlib import Path
import yaml

from . import ROOT

DEFAULT_CARD = Path(os.environ.get("HARNESS_CARD", ROOT / "cards" / "complexeye" / "04_G8z.yaml"))
DEFAULT_POLICY = Path(os.environ.get("HARNESS_POLICY", ROOT / "policies" / "default.yaml"))
_active = {}


class Card:
    def __init__(self, path):
        self.path = Path(path)
        self.raw = yaml.safe_load(self.path.read_text())
        p = self.raw["paths"]
        self.name, self.dataset = self.raw["name"], self.raw["dataset"]
        self.data_dir = ROOT / p["data"]
        self.sequence, self.reference = p["sequence"], p.get("reference")
        self.images_dir = self.data_dir / p.get("images", p["sequence"])   # raw frames t###.tif
        self.workspace = ROOT / p["workspace"]
        self.render_root = ROOT / p["render_root"]
        self.measured = self.raw.get("measured") or {}
        self.human = self.raw.get("human") or {}
        self.legacy = self.raw.get("legacy") or {}

    @property
    def n_frames(self):
        return self.measured["n_frames"]

    @property
    def diameter(self):
        return self.measured["diameter_px"]

    @property
    def tau(self):
        return self.measured["frames_per_diameter"]

    def gt(self, seq=None):
        return self.data_dir / f"{seq or self.sequence}_GT"


def find_card(name):
    """The card file of a sequence by its name: cards/complexeye/<name>.yaml, else cards/<set>/<name>.yaml of another
    collection (the first set in alphabetical order that has it), else the card of a later round over a composed
    tracking, work/rounds/<name>/card.yaml (scripts/run/round2.py prep). Before all of these: the folders in the
    environment variable HARNESS_CARDS (colon-separated), each looked into for <name>.yaml and <name>/card.yaml. That is
    for a collection whose cards, data and rounds lie outside the project (experiments/complexeye_full: on a local disk)."""
    for d in filter(None, os.environ.get("HARNESS_CARDS", "").split(":")):
        for q in (Path(d) / f"{name}.yaml", Path(d) / name / "card.yaml"):
            if q.exists():
                return q
    p = ROOT / "cards" / "complexeye" / f"{name}.yaml"
    if p.exists():
        return p
    found = sorted((ROOT / "cards").glob(f"*/{name}.yaml"))
    if found:
        return found[0]
    r = ROOT / "work" / "rounds" / name / "card.yaml"
    if r.exists():
        return r
    raise FileNotFoundError(f"no card for {name} (cards/*/{name}.yaml, work/rounds/{name}/card.yaml)")


_UNIT = re.compile(r"^\s*([-+]?\d+(?:\.\d+)?)\s*(px|d|frames?|tau)?\s*$")


class Policy:
    def __init__(self, path):
        self.path = Path(path)
        self.raw = yaml.safe_load(self.path.read_text())

    def get(self, key, default=KeyError):
        node = self.raw
        for part in key.split("."):
            if not isinstance(node, dict) or part not in node:
                if default is KeyError:
                    raise KeyError(f"{self.path.name}: no {key}")
                return default
            node = node[part]
        return node

    def _parse(self, key):
        v = self.get(key)
        m = _UNIT.match(str(v))
        if not m:
            raise ValueError(f"{self.path.name}: {key} = {v!r} is not '<number> <unit>'")
        num = float(m.group(1)) if "." in m.group(1) else int(m.group(1))
        return num, m.group(2)

    def px(self, key):
        """A length in pixels: '25 px' -> 25, '2.0 d' -> 2.0 x the card's cell diameter."""
        num, unit = self._parse(key)
        if unit == "d":
            return num * card().diameter
        if unit in (None, "px"):
            return num
        raise ValueError(f"{key}: {unit} is not a length")

    def frames(self, key):
        """A duration in whole frames: '3 frames' -> 3, '1.0 tau' -> the card's frames per diameter, rounded."""
        num, unit = self._parse(key)
        if unit == "tau":
            return max(1, round(num * card().tau))
        if unit in (None, "frame", "frames"):
            return int(num)
        raise ValueError(f"{key}: {unit} is not a duration")


def use(card_path=None, policy_path=None):
    _active["card"] = Card(card_path or DEFAULT_CARD)
    _active["policy"] = Policy(policy_path or DEFAULT_POLICY)


def use_argv(argv=None):
    """Every command accepts --card and --policy: take them out of the argument list and load them."""
    argv = sys.argv if argv is None else argv
    paths = {}
    for flag in ("--card", "--policy"):
        if flag in argv:
            k = argv.index(flag)
            paths[flag] = argv[k + 1]
            del argv[k:k + 2]
    use(paths.get("--card"), paths.get("--policy"))


def card():
    if "card" not in _active:
        use()
    return _active["card"]


def policy():
    if "policy" not in _active:
        use()
    return _active["policy"]

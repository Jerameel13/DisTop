import gc
import hashlib
import io
import os
import re
import sqlite3
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import pandas as pd

MODEL_REPO = os.getenv("HF_MODEL_REPO", "Jerameel13/finale")
MODEL_SUBFOLDER = os.getenv(
    "HF_MODEL_SUBFOLDER",
    "context_enhanced_distilbert_absa_model-20261206T082649Z-1-001/context_enhanced_distilbert_absa_model",
)

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
DATASET_PATH = Path(os.getenv("DATASET_PATH", str(DATA_DIR / "preprocessed_laptops_dataset.csv")))
CACHE_DB_PATH = Path(os.getenv("ABSA_CACHE_DB", str(DATA_DIR / "absa_cache.sqlite")))

ASPECTS = [
    "Battery Life",
    "Performance",
    "Gaming Capability",
    "Display Quality",
    "Portability",
    "Durability",
]

ASPECT_KEYWORDS: Dict[str, List[str]] = {
    "Battery Life": [
        "battery", "battery life", "battery backup", "backup", "charge", "charging",
        "charger", "power backup", "power adapter", "mah", "drain", "draining",
        "drains", "adapter", "unplugged", "standby", "endurance", "watt",
        "type-c charging", "screen on time", "sot",
    ],
    "Performance": [
        "performance", "speed", "lag", "lagging", "laggy", "processor", "cpu", "ram",
        "ssd", "coding", "programming", "multitasking", "boot", "booting", "hangs",
        "hanging", "freeze", "freezing", "thermal", "thermals", "overheating",
        "ryzen", "intel", "core i3", "core i5", "core i7", "core i9", "core ultra",
        "celeron", "pentium", "m1", "m2", "m3", "m4", "snappy", "responsive",
        "rendering", "compiling", "benchmark", "throttling", "heavy workload",
        "heavy workloads", "video editing",
    ],
    "Gaming Capability": [
        "gaming", "game", "games", "gamer", "gpu", "graphics", "graphic", "fps",
        "rtx", "gtx", "nvidia", "radeon", "valorant", "gta", "pubg", "bgmi",
        "cyberpunk", "frame rate", "frame rates", "frame drop", "frame drops",
        "dlss", "ray tracing", "vram",
    ],
    "Display Quality": [
        "display", "display quality", "screen", "screen quality", "ips", "oled",
        "amoled", "brightness", "nits", "resolution", "fhd", "full hd", "qhd",
        "uhd", "4k", "color accuracy", "colors", "colours", "bezel", "bezels",
        "anti-glare", "glare", "refresh rate", "120hz", "144hz", "165hz", "240hz",
        "panel", "viewing angle", "viewing angles", "retina", "lcd", "tn",
        "backlight bleed", "screen bleed", "touchscreen",
    ],
    "Portability": [
        "portable", "portability", "weight", "lightweight", "light weight",
        "light-weight", "heavy", "heavier", "slim", "slimmer", "thin", "thinner",
        "compact", "travel", "travelling", "traveling", "carry", "carrying",
        "backpack", "bag", "sleek", "handy", "bulky", "form factor", "ultrabook",
        "featherlight", "compact size", "portable size", "travel size", "small size",
    ],
    "Durability": [
        "durable", "durability", "build quality", "built quality", "construction quality",
        "material quality", "chassis quality", "body quality", "chassis", "hinge",
        "hinges", "plastic", "metal", "metallic", "aluminum", "aluminium", "sturdy",
        "flex", "flimsy", "rugged", "tough", "reliable", "reliability",
        "long lasting", "long-lasting", "wear and tear", "solid build", "solid body",
        "solid chassis", "feels solid", "metal body", "plastic body", "aluminum body",
        "aluminium body", "laptop body", "well built", "well-built", "poorly built",
        "poorly-built",
    ],
}

ASPECT_REGEXES: Dict[str, re.Pattern] = {
    aspect: re.compile(r"\b(?:" + "|".join(re.escape(w) for w in words) + r")\b", re.IGNORECASE)
    for aspect, words in ASPECT_KEYWORDS.items()
}

# Context-aware supplemental matchers & false-positive exclusion guards
_BATTERY_CTX_RE = re.compile(
    r"\b(?:battery|charge|charging|charger|drain|drains|draining|backup|adapter|mah|unplugged)\b",
    re.IGNORECASE,
)
_BATTERY_HOURS_RE = re.compile(
    r"\b(?:lasts?|lasted|gives?|runs?)\s+(?:up\s+to\s+|around\s+|about\s+|only\s+)?(?:\d+(?:\.\d+)?\s*(?:hours?|hrs?)|all\s+day)\b",
    re.IGNORECASE,
)
_SHIPPING_CTX_RE = re.compile(
    r"\b(?:delivery|delivered|shipping|shipped|seller|packaging)\b",
    re.IGNORECASE,
)
_PERF_FAST_SLOW_RE = re.compile(
    r"\b(?:fast|faster|fastest|slow|slower|slowest|sluggish|smooth|responsive)\b",
    re.IGNORECASE,
)
_PERF_FAST_PHRASE_RE = re.compile(
    r"\b(?:fast|slow|sluggish)\s+(?:processor|cpu|ssd|ram|memory|boot|loading|laptop|machine|system|performance|multitasking|rendering)\b"
    r"|\b(?:laptop|machine|system|processor|cpu|ssd|boot|boots|runs|performs|multitasking)\s+"
    r"(?:is|are|was|feels?|very|super|so|quite|extremely|pretty|really)?\s*(?:fast|slow|sluggish)\b",
    re.IGNORECASE,
)
_PERF_NON_COMPUTE_NOUN_RE = re.compile(
    r"\b(?:screen|display|hinge|keyboard|backlight|touchpad|trackpad|speaker|camera|webcam|shipping|delivery|build)\b",
    re.IGNORECASE,
)
_PORTABILITY_LIGHT_RE = re.compile(
    r"\b(?:(?:very|so|super|ultra|extremely|quite|remarkably|surprisingly|feather)\s+)?light\b",
    re.IGNORECASE,
)
_LIGHT_FALSE_POS_RE = re.compile(
    r"\b(?:keyboard\s+(?:back\s*)?light|back\s*light|backlight|rgb\s+light|indicator\s+light|led\s+light|"
    r"light\s+bleed|light\s+(?:gaming|use|usage|tasks?|work|browsing))\b",
    re.IGNORECASE,
)
_PORTABILITY_NON_WEIGHT_RE = re.compile(
    r"\b(?:keyboard|screen|display|color|colour|bleed|gaming)\b",
    re.IGNORECASE,
)

SENTENCE_BOUNDARY_RE = re.compile(r"(?<!\d)[.!?]+(?!\d)|[;\n]+")
CONTRAST_BOUNDARY_RE = re.compile(
    r"\b(?:but|however|though|although|whereas|yet|while|despite|except)\b",
    re.IGNORECASE,
)
SUBCLAUSE_SPLIT_RE = re.compile(r",|\b(?:and|plus|also)\b", re.IGNORECASE)
CLAUSE_SPLIT_RE = re.compile(
    r"(?<!\d)[.!?;,\n]+(?!\d)|\b(?:but|however|though|although|whereas|yet|while|despite|except|and|plus|also)\b",
    re.IGNORECASE,
)

_SENTIMENT_OR_PREDICATE_RE = re.compile(
    r"\b(?:good|great|bad|poor|terrible|horrible|awful|awesome|excellent|superb|amazing|"
    r"decent|nice|fine|okay|ok|mediocre|weak|strong|solid|flimsy|sturdy|rugged|tough|"
    r"cheap|premium|bright|dim|sharp|vivid|dull|blurry|crisp|clear|fast|slow|sluggish|"
    r"smooth|snappy|responsive|laggy|heavy|light|lightweight|slim|thin|compact|bulky|portable|"
    r"best|worst|better|worse|love|loved|hate|hated|like|liked|disappointing|impressive|"
    r"satisfactory|satisfied|unusable|broken|stopped|fails?|failed|drains?|lasts?|heats?|"
    r"overheats?|lags?|freezes?|hangs?|works?|working|is|are|was|were|feels?|looks?|has|have|had|"
    r"not|no|never|without|lack|lacks|lacking|enough|minimal|zero|dead)\b",
    re.IGNORECASE,
)


def text_hash(text: str) -> str:
    return hashlib.sha1(text.strip().encode("utf-8")).hexdigest()


def _matches_aspect(aspect: str, clause: str) -> bool:
    if ASPECT_REGEXES[aspect].search(clause):
        return True
    if aspect == "Battery Life":
        return bool(_BATTERY_HOURS_RE.search(clause))
    if aspect == "Performance":
        if _PERF_FAST_PHRASE_RE.search(clause):
            return True
        if (
            _PERF_FAST_SLOW_RE.search(clause)
            and not _BATTERY_CTX_RE.search(clause)
            and not _SHIPPING_CTX_RE.search(clause)
            and not _PERF_NON_COMPUTE_NOUN_RE.search(clause)
        ):
            return True
    if aspect == "Portability":
        stripped = _LIGHT_FALSE_POS_RE.sub(" ", clause)
        if _PORTABILITY_LIGHT_RE.search(stripped) and not _PORTABILITY_NON_WEIGHT_RE.search(stripped):
            return True
    return False


def _split_clauses(text: str) -> List[str]:
    cleaned = str(text or "").strip()
    if not cleaned:
        return []

    major_parts: List[str] = []
    for sent in SENTENCE_BOUNDARY_RE.split(cleaned):
        sent = sent.strip()
        if not sent:
            continue
        for cpart in CONTRAST_BOUNDARY_RE.split(sent):
            cpart = cpart.strip(" ,")
            if cpart:
                major_parts.append(cpart)

    clauses: List[str] = []
    for part in major_parts:
        subs = [s.strip(" ,") for s in SUBCLAUSE_SPLIT_RE.split(part) if s and s.strip(" ,")]
        if len(subs) <= 1:
            if subs:
                clauses.append(subs[0])
            continue

        merged: List[str] = []
        idx = 0
        while idx < len(subs):
            cur = subs[idx]
            if not _SENTIMENT_OR_PREDICATE_RE.search(cur):
                if merged:
                    merged[-1] = f"{merged[-1]}, {cur}"
                elif idx + 1 < len(subs):
                    subs[idx + 1] = f"{cur} and {subs[idx + 1]}"
                else:
                    merged.append(cur)
            else:
                merged.append(cur)
            idx += 1
        clauses.extend(merged)

    return clauses or [cleaned]


def extract_aspect_clauses(text: str) -> Dict[str, str]:
    """Splits review text into isolated clauses and returns relevant clauses per aspect."""
    clauses = _split_clauses(text)
    if not clauses:
        return {}
    matched_by_aspect: Dict[str, str] = {}
    for aspect in ASPECTS:
        hits = [c for c in clauses if _matches_aspect(aspect, c)]
        if hits:
            matched_by_aspect[aspect] = ". ".join(hits)[:512]
    return matched_by_aspect


def slugify_id(name: str) -> str:
    h = hashlib.md5(name.encode("utf-8")).hexdigest()[:8]
    base = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")[:48]
    return f"{base}-{h}"


def parse_laptop_specs(product_name: str, review_texts: Optional[List[str]] = None) -> Dict:
    raw = str(product_name or "").strip()
    tokens = raw.split()
    brand_raw = tokens[0] if tokens else "Unknown"
    brand_map = {
        "HP": "HP",
        "LENOVO": "Lenovo",
        "ACER": "Acer",
        "ASUS": "ASUS",
        "MSI": "MSI",
        "DELL": "Dell",
        "INFINIX": "Infinix",
        "SAMSUNG": "Samsung",
        "CHUWI": "CHUWI",
        "ULTIMUS": "Ultimus",
        "APPLE": "Apple",
        "COLORFUL": "Colorful",
        "PRIMEBOOK": "Primebook",
        "ZEBRONICS": "Zebronics",
        "WALKER": "Walker",
        "GIGABYTE": "Gigabyte",
        "REALME": "realme",
        "AXL": "AXL",
        "AVITA": "Avita",
        "THOMSON": "Thomson",
        "MICROSOFT": "Microsoft",
        "LG": "LG",
        "HONOR": "HONOR",
    }
    brand = brand_map.get(brand_raw.upper(), brand_raw.title())

    # Extract RAM / Storage / OS from parenthesis block if present
    ram = "8 GB"
    storage = "512 GB SSD"
    os_name = "Windows 11"
    cpu = "Standard Processor"

    ram_m = re.search(r"\b(\d+\s*GB)\b", raw, re.I)
    if ram_m:
        ram = ram_m.group(1).upper().replace("GB", " GB").replace("  ", " ")

    stor_m = re.search(r"\b(\d+\s*(?:GB|TB)\s*(?:SSD|HDD|EMMC|NVMe)(?:\s*Storage)?)\b", raw, re.I)
    if stor_m:
        storage = stor_m.group(1).strip()

    if "mac os" in raw.lower() or "macbook" in raw.lower():
        os_name = "macOS"
    elif "chrome" in raw.lower():
        os_name = "ChromeOS"
    elif "primeos" in raw.lower() or "primebook" in raw.lower():
        os_name = "PrimeOS"
    elif "dos" in raw.lower():
        os_name = "DOS"
    elif "windows 10" in raw.lower():
        os_name = "Windows 10"
    elif "windows 11" in raw.lower() or "win" in raw.lower():
        os_name = "Windows 11"

    cpu_patterns = [
        r"(Apple\s+M[123](?:\s+(?:Pro|Max))?)",
        r"(Intel\s+Core\s+i[3579](?:\s+\d+(?:th|rd|nd|st)\s+Gen)?(?:\s+[A-Z0-9]+)?)",
        r"(Intel\s+(?:Celeron|Pentium|Core\s+Ultra\s+\d+|Core\s+i\d)[^-\(]*)",
        r"(AMD\s+Ryzen\s+[3579][^-\(]*)",
        r"(MediaTek\s+[A-Za-z0-9\s]+?)(?:\s*-|\s*\(|$)",
    ]
    for pat in cpu_patterns:
        cm = re.search(pat, raw, re.I)
        if cm:
            cpu = re.sub(r"\s+", " ", cm.group(1)).strip().rstrip(".-")[:48]
            break

    short_model = re.sub(r"\s*-\s*\(.*$", "", raw).strip()
    if len(short_model) > 72:
        short_model = short_model[:69] + "..."

    return {
        "brand": brand,
        "model": short_model,
        "cpu": cpu,
        "ram": ram,
        "storage": storage,
        "os": os_name,
    }


class ABSAPredictor:
    """Singleton wrapper around Jerameel13/finale DistilBERT model + SQLite cache."""

    _instance = None
    _lock = threading.Lock()

    def __init__(self):
        self.tokenizer: Any = None
        self.model: Any = None
        self._torch: Any = None
        self.id2label = {0: "Negative", 1: "Neutral", 2: "Positive"}
        self.loaded = False
        self.load_error: Optional[str] = None
        self.device = "cpu"
        self._db_lock = threading.Lock()
        self.cache_conn = self._init_cache_db()
        self._mem_cache: Dict[str, Dict] = self._load_mem_cache()

    @classmethod
    def get_instance(cls) -> "ABSAPredictor":
        with cls._lock:
            if cls._instance is None:
                cls._instance = cls()
            return cls._instance

    def _init_cache_db(self) -> sqlite3.Connection:
        CACHE_DB_PATH.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(CACHE_DB_PATH), check_same_thread=False)
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
        conn.execute("PRAGMA temp_store=MEMORY")
        conn.execute("PRAGMA cache_size=-16000")
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS predictions (
                text_hash TEXT PRIMARY KEY,
                label TEXT NOT NULL,
                negative REAL NOT NULL,
                neutral REAL NOT NULL,
                positive REAL NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS cache_meta (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            )
            """
        )
        active_model_key = f"{MODEL_REPO}::{MODEL_SUBFOLDER}"
        row = conn.execute(
            "SELECT value FROM cache_meta WHERE key = 'model_key'"
        ).fetchone()
        if row is None or row[0] != active_model_key:
            conn.execute("DELETE FROM predictions")
            conn.execute(
                "INSERT OR REPLACE INTO cache_meta (key, value) VALUES ('model_key', ?)",
                (active_model_key,),
            )
        conn.commit()
        return conn

    def _load_mem_cache(self) -> Dict[str, Dict]:
        cache: Dict[str, Dict] = {}
        with self._db_lock:
            rows = self.cache_conn.execute(
                "SELECT text_hash, label, negative, neutral, positive FROM predictions"
            ).fetchall()
        for h, lbl, neg, neu, pos in rows:
            cache[h] = {
                "label": lbl,
                "scores": {"Negative": neg, "Neutral": neu, "Positive": pos},
                "confidence": max(neg, neu, pos),
            }
        return cache

    def load_model(self) -> None:
        if self.loaded:
            return
        with self._lock:
            if self.loaded:
                return
            try:
                import torch
                from transformers import AutoModelForSequenceClassification, AutoTokenizer

                self._torch = torch
                torch.set_num_threads(1)
                try:
                    self.tokenizer = AutoTokenizer.from_pretrained(
                        MODEL_REPO, subfolder=MODEL_SUBFOLDER, local_files_only=True
                    )
                    self.model = AutoModelForSequenceClassification.from_pretrained(
                        MODEL_REPO, subfolder=MODEL_SUBFOLDER, local_files_only=True
                    )
                except Exception:
                    self.tokenizer = AutoTokenizer.from_pretrained(
                        MODEL_REPO, subfolder=MODEL_SUBFOLDER
                    )
                    self.model = AutoModelForSequenceClassification.from_pretrained(
                        MODEL_REPO, subfolder=MODEL_SUBFOLDER
                    )
                self.model.eval()
                if hasattr(self.model.config, "id2label") and self.model.config.id2label:
                    self.id2label = {
                        int(k): str(v).capitalize() for k, v in self.model.config.id2label.items()
                    }
                self.loaded = True
                self.load_error = None
            except Exception as exc:
                self.load_error = str(exc)
                raise

    def get_cached_by_hashes(self, hashes: List[str]) -> Dict[str, Dict]:
        if not hashes:
            return {}
        mem = self._mem_cache
        return {h: mem[h] for h in hashes if h in mem}

    def get_cached(self, texts: List[str]) -> Dict[str, Dict]:
        if not texts:
            return {}
        mem = self._mem_cache
        result: Dict[str, Dict] = {}
        for t in texts:
            h = text_hash(t)
            entry = mem.get(h)
            if entry is not None:
                result[h] = entry
        return result

    def save_cached(self, items: List[Tuple[str, str, float, float, float]]) -> None:
        if not items:
            return
        with self._db_lock:
            self.cache_conn.executemany(
                "INSERT OR REPLACE INTO predictions (text_hash, label, negative, neutral, positive) VALUES (?, ?, ?, ?, ?)",
                items,
            )
            self.cache_conn.commit()
            for h, lbl, neg, neu, pos in items:
                self._mem_cache[h] = {
                    "label": lbl,
                    "scores": {"Negative": neg, "Neutral": neu, "Positive": pos},
                    "confidence": max(neg, neu, pos),
                }

    def predict_texts(self, texts: List[str], batch_size: int = 32) -> List[Dict]:
        cleaned = [str(t or "").strip() for t in texts]
        mem = self._mem_cache
        missing_map: Dict[str, str] = {}
        hashes_for_texts: List[str] = []
        for t in cleaned:
            h = text_hash(t)
            hashes_for_texts.append(h)
            if t and h not in mem and h not in missing_map:
                missing_map[h] = t

        if missing_map:
            self.load_model()
            torch = self._torch
            ordered_items = sorted(missing_map.items(), key=lambda kv: len(kv[1]))
            new_rows: List[Tuple[str, str, float, float, float]] = []
            with torch.inference_mode():
                for i in range(0, len(ordered_items), batch_size):
                    batch = ordered_items[i : i + batch_size]
                    batch_texts = [kv[1] for kv in batch]
                    enc = self.tokenizer(
                        batch_texts,
                        return_tensors="pt",
                        padding=True,
                        truncation=True,
                        max_length=512,
                    )
                    logits = self.model(**enc).logits
                    probs = torch.softmax(logits, dim=-1).cpu().tolist()
                    for (h, _), p in zip(batch, probs):
                        neg, neu, pos = float(p[0]), float(p[1]), float(p[2])
                        best_idx = max(range(3), key=lambda idx: p[idx])
                        lbl = self.id2label.get(best_idx, ["Negative", "Neutral", "Positive"][best_idx])
                        new_rows.append((h, lbl, round(neg, 4), round(neu, 4), round(pos, 4)))
            self.save_cached(new_rows)

        out: List[Dict] = []
        for h in hashes_for_texts:
            out.append(
                mem.get(
                    h,
                    {
                        "label": "Neutral",
                        "scores": {"Negative": 0.0, "Neutral": 1.0, "Positive": 0.0},
                        "confidence": 1.0,
                    },
                )
            )
        return out

    def analyze_review_absa(self, title: str, review: str) -> Dict:
        clean_title = str(title or "").strip()
        clean_review = str(review or "").strip()
        if clean_title and clean_review:
            sep = " " if clean_title[-1] in ".!?" else ". "
            full_text = f"{clean_title}{sep}{clean_review}"
        else:
            full_text = clean_review or clean_title

        # Extract aspect clauses primarily from the review body so headlines cannot
        # contaminate or override aspect-specific sentiments.
        clauses = extract_aspect_clauses(clean_review) if clean_review else {}
        if clean_title:
            title_clauses = extract_aspect_clauses(clean_title)
            for asp, snippet in title_clauses.items():
                if asp not in clauses:
                    clauses[asp] = snippet

        texts_to_infer = [full_text]
        aspect_order = list(clauses.keys())
        for asp in aspect_order:
            texts_to_infer.append(clauses[asp])

        preds = self.predict_texts(texts_to_infer)
        overall_pred = preds[0]

        aspects_result = {}
        aspect_preds = dict(zip(aspect_order, preds[1:]))
        for asp in ASPECTS:
            if asp in aspect_preds:
                p = aspect_preds[asp]
                aspects_result[asp] = {
                    "mentioned": True,
                    "snippet": clauses[asp],
                    "label": p["label"],
                    "scores": p["scores"],
                    "confidence": p["confidence"],
                }
            else:
                aspects_result[asp] = {
                    "mentioned": False,
                    "snippet": None,
                    "label": "Not Mentioned",
                    "scores": None,
                    "confidence": None,
                }

        return {
            "text": full_text,
            "overall": overall_pred,
            "aspects": aspects_result,
        }


def read_dataset_csv(source: Any) -> pd.DataFrame:
    if isinstance(source, io.BytesIO):
        raw_bytes = source.getvalue()
    elif isinstance(source, (bytes, bytearray)):
        raw_bytes = bytes(source)
    else:
        raw_bytes = Path(source).read_bytes()

    try:
        text = raw_bytes.decode("utf-8-sig")
    except UnicodeDecodeError:
        has_utf8_multibyte = bool(
            re.search(
                rb"[\xc2-\xdf][\x80-\xbf]|[\xe0-\xef][\x80-\xbf]{2}|[\xf0-\xf4][\x80-\xbf]{3}",
                raw_bytes,
            )
        )
        if has_utf8_multibyte:
            text = raw_bytes.decode("utf-8-sig", errors="replace")
        else:
            try:
                text = raw_bytes.decode("cp1252")
            except UnicodeDecodeError:
                text = raw_bytes.decode("utf-8-sig", errors="replace")
    return pd.read_csv(io.StringIO(text))


def load_clean_dataset() -> pd.DataFrame:
    df = read_dataset_csv(DATASET_PATH)
    for col in ["product_name", "title", "review", "original_title", "original_review", "clean_title", "clean_review", "combined_text"]:
        if col in df.columns:
            df[col] = df[col].fillna("").astype(str).str.strip()
    df["overall_rating"] = pd.to_numeric(df["overall_rating"], errors="coerce").fillna(0.0)
    df["rating"] = pd.to_numeric(df["rating"], errors="coerce").fillna(3).astype(int)
    df["no_ratings"] = pd.to_numeric(df["no_ratings"], errors="coerce").fillna(0).astype(int)
    df["no_reviews"] = pd.to_numeric(df["no_reviews"], errors="coerce").fillna(0).astype(int)
    df["word_count"] = pd.to_numeric(df["word_count"], errors="coerce").fillna(0).astype(int)
    df = df[df["product_name"].str.len() > 0]
    df = df[df["combined_text"].str.len() > 0]
    df = df.drop_duplicates(subset=["product_name", "original_title", "original_review"]).reset_index(drop=True)
    df["laptop_id"] = df["product_name"].map(slugify_id)
    df["review_id"] = [f"rev-{i}" for i in range(len(df))]
    return df

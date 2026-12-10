"""
XGBoost + Zero-Shot Travel Intelligence & Anti-Drift Engine.
Trains on osunlp/TravelPlanner (bundled seed + optional live Hugging Face sync + user CSVs),
evaluates real Stratified CV Accuracy, Precision, Recall, and F1-Score, and enforces
Champion-Challenger drift protection so query classification does not degrade over time.
"""

from __future__ import annotations

import io
import re
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.preprocessing import LabelEncoder

try:
    from xgboost import XGBClassifier

    HAS_XGBOOST = True
except ImportError:
    from sklearn.ensemble import GradientBoostingClassifier as XGBClassifier  # fallback

    HAS_XGBOOST = False

BASE_DIR = Path(__file__).resolve().parent
SEED_CSV_PATH = BASE_DIR / "data" / "travelplanner_seed.csv"

TRAVEL_CATEGORIES: List[str] = [
    "Itinerary & Trip Planning",
    "Budget & Cost Estimation",
    "Pros & Cons / Comparison",
    "Health, Safety & Sickness",
    "Accommodation & Hotels",
    "Flights & Transportation",
    "Food & Dining",
    "Attractions & Activities",
]

# Rich natural-language Zero-Shot prototypes for each category
ZERO_SHOT_HYPOTHESES: Dict[str, str] = {
    "Itinerary & Trip Planning": (
        "plan a multi-day travel itinerary day by day trip schedule vacation route "
        "origin destination sightseeing timeline family solo couple days trip plan"
    ),
    "Budget & Cost Estimation": (
        "travel budget cost estimate price breakdown expenses daily spending cheap "
        "expensive money dollars currency how much does a trip cost total price"
    ),
    "Pros & Cons / Comparison": (
        "pros and cons compare comparison versus vs advantages disadvantages tradeoffs "
        "which is better difference between choosing option A or option B"
    ),
    "Health, Safety & Sickness": (
        "travel sickness health medical illness symptoms how to deal with remedy treatment "
        "motion sickness seasickness altitude sickness traveler diarrhea bali belly food poisoning "
        "jet lag fever dengue mosquito heat exhaustion first aid kit safety emergency passport lost"
    ),
    "Accommodation & Hotels": (
        "hotels resorts hostels airbnb villas where to stay best neighborhood district "
        "arrondissement room type check-in private room boutique hotel lodging"
    ),
    "Flights & Transportation": (
        "flights airlines airport transfer train shinkansen bullet train rail pass bus ferry "
        "metro subway rental car how to get from to commute luggage rules transit tickets"
    ),
    "Food & Dining": (
        "local food restaurants street food night markets dishes cuisine dining breakfast "
        "ramen tapas tacos halal vegetarian vegan cafes coffee must try eat"
    ),
    "Attractions & Activities": (
        "top attractions landmarks museums temples beaches waterfalls hiking hidden gems "
        "things to do sightseeing photo spots tickets tours adventure desert safari"
    ),
}

# Structured Markdown table blueprints for each category
TABLE_BLUEPRINTS: Dict[str, Dict[str, str]] = {
    "Itinerary & Trip Planning": {
        "label": "Day-by-Day Itinerary Table",
        "columns": "| Day | Morning | Afternoon | Evening | Est. Cost & Transport Tip |",
        "instruction": (
            "Present the trip plan as a clean Markdown table with columns: "
            "| Day | Morning | Afternoon | Evening | Est. Cost & Transport Tip |. "
            "Follow with 3 concise bullet tips."
        ),
    },
    "Budget & Cost Estimation": {
        "label": "Travel Budget Breakdown Table",
        "columns": "| Expense Category | Budget Tier | Mid-Range | Comfort/Luxury | Money-Saving Tip |",
        "instruction": (
            "Present the cost estimate as a clean Markdown table with columns: "
            "| Expense Category | Budget Tier | Mid-Range | Comfort/Luxury | Money-Saving Tip | "
            "including a Total row at the bottom."
        ),
    },
    "Pros & Cons / Comparison": {
        "label": "Pros & Cons Comparison Table",
        "columns": "| Aspect | Pros | Cons | Best For / Verdict |",
        "instruction": (
            "Present the comparison as a clean Markdown table with columns: "
            "| Aspect | Pros | Cons | Best For / Verdict | "
            "and add a clear final recommendation summary underneath."
        ),
    },
    "Health, Safety & Sickness": {
        "label": "Travel Sickness & Remedy Guide Table",
        "columns": "| Sickness / Risk | Key Symptoms | Prevention | How to Deal With It (Actionable Steps) | When to Seek Medical Care |",
        "instruction": (
            "Present the health/sickness guidance as a clean Markdown table with columns: "
            "| Sickness / Risk | Key Symptoms | Prevention | How to Deal With It (Actionable Steps) | When to Seek Medical Care |. "
            "Include a brief reminder that this is general travel guidance, not a substitute for emergency medical care."
        ),
    },
    "Accommodation & Hotels": {
        "label": "Neighborhood & Hotel Comparison Table",
        "columns": "| Area / Hotel | Vibe & Best For | Approx. Nightly Rate | Pros | Cons |",
        "instruction": (
            "Present accommodation recommendations as a clean Markdown table with columns: "
            "| Area / Hotel | Vibe & Best For | Approx. Nightly Rate | Pros | Cons |."
        ),
    },
    "Flights & Transportation": {
        "label": "Transport Options Comparison Table",
        "columns": "| Option / Route | Duration | Approx. Cost | Pros | Practical Tip |",
        "instruction": (
            "Present transport options as a clean Markdown table with columns: "
            "| Option / Route | Duration | Approx. Cost | Pros | Practical Tip |."
        ),
    },
    "Food & Dining": {
        "label": "Local Food & Dining Table",
        "columns": "| Dish / Spot | Neighborhood / Market | Flavor & Dietary Notes | Approx. Price | Must-Know Tip |",
        "instruction": (
            "Present food and dining recommendations as a clean Markdown table with columns: "
            "| Dish / Spot | Neighborhood / Market | Flavor & Dietary Notes | Approx. Price | Must-Know Tip |."
        ),
    },
    "Attractions & Activities": {
        "label": "Top Attractions & Activities Table",
        "columns": "| Attraction / Activity | Best Time to Visit | Ticket / Cost | Duration | Insider Tip |",
        "instruction": (
            "Present attractions and activities as a clean Markdown table with columns: "
            "| Attraction / Activity | Best Time to Visit | Ticket / Cost | Duration | Insider Tip |."
        ),
    },
}


def _extract_domain_features(texts: List[str]) -> np.ndarray:
    """Handcrafted domain signals that help XGBoost stay sharp & resistant to drift."""
    feats = []
    for raw in texts:
        t = (raw or "").lower()
        has_pros_cons = float(
            bool(re.search(r"\b(pros|cons|versus|vs\.?|compare|comparison|tradeoff|better)\b", t))
        )
        has_sickness = float(
            bool(
                re.search(
                    r"\b(sick|sickness|illness|diarrhea|bali belly|nausea|vomit|fever|dengue|"
                    r"altitude|soroche|motion|seasick|jet lag|poisoning|heat|sunburn|medicine|"
                    r"remedy|first aid|doctor|hospital|safety|scam|passport|deal with|dealt with)\b",
                    t,
                )
            )
        )
        has_budget = float(
            bool(
                re.search(
                    r"(\$\d+|\bbudget\b|\bcost\b|\bprice\b|\bcheap\b|\bexpense|\bhow much\b|\bspend)",
                    t,
                )
            )
        )
        has_itinerary = float(
            bool(re.search(r"\b(\d+\s*-?\s*day|itinerary|schedule|plan a|trip from|vacation)\b", t))
        )
        has_hotel = float(
            bool(re.search(r"\b(hotel|hostel|resort|villa|airbnb|stay|neighborhood|arrondissement)\b", t))
        )
        has_transport = float(
            bool(
                re.search(
                    r"\b(flight|airline|airport|train|shinkansen|eurostar|rail|bus|ferry|metro|subway|car rental|luggage)\b",
                    t,
                )
            )
        )
        has_food = float(
            bool(
                re.search(
                    r"\b(food|eat|dining|restaurant|street food|market|dish|cuisine|ramen|taco|halal|vegetarian|breakfast)\b",
                    t,
                )
            )
        )
        has_attraction = float(
            bool(
                re.search(
                    r"\b(attraction|landmark|museum|temple|waterfall|beach|hidden gem|sightseeing|things to do|photo spot|safari)\b",
                    t,
                )
            )
        )
        word_count = min(len(t.split()) / 50.0, 2.0)
        has_number = float(bool(re.search(r"\d+", t)))
        feats.append(
            [
                has_pros_cons,
                has_sickness,
                has_budget,
                has_itinerary,
                has_hotel,
                has_transport,
                has_food,
                has_attraction,
                word_count,
                has_number,
            ]
        )
    return np.asarray(feats, dtype=np.float32)


class ZeroShotScorer:
    """
    Dual-mode Zero-Shot Classifier:
    - 'semantic': Ultra-fast TF-IDF + prototype cosine Zero-Shot scorer (instant startup, offline-ready).
    - 'transformer': Hugging Face transformers zero-shot-classification pipeline (distilbart-mnli).
    """

    def __init__(self) -> None:
        self.mode: str = "semantic"
        self.model_name: str = "Semantic Prototype Zero-Shot (Fast)"
        self._hf_pipeline: Any = None
        self._proto_vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            sublinear_tf=True,
            stop_words="english",
            min_df=1,
        )
        proto_corpus = [
            f"{cat} {ZERO_SHOT_HYPOTHESES[cat]}" for cat in TRAVEL_CATEGORIES
        ]
        self._proto_matrix = self._proto_vectorizer.fit_transform(proto_corpus)

    def enable_transformer_mode(
        self, model_name: str = "valhalla/distilbart-mnli-12-3"
    ) -> Tuple[bool, str]:
        """Attempt to load a Hugging Face Zero-Shot NLI model."""
        try:
            from transformers import pipeline

            self._hf_pipeline = pipeline(
                "zero-shot-classification",
                model=model_name,
                device=-1,
            )
            self.mode = "transformer"
            self.model_name = model_name
            return True, f"Transformer Zero-Shot active ({model_name})."
        except Exception as exc:
            self.mode = "semantic"
            return (
                False,
                f"Could not load Transformer Zero-Shot ({exc}). "
                "Using Fast Semantic Zero-Shot. (To enable NLI Transformer Zero-Shot, run: "
                "pip install -r requirements-nli-optional.txt inside your .venv)",
            )

    def disable_transformer_mode(self) -> None:
        self._hf_pipeline = None
        self.mode = "semantic"
        self.model_name = "Semantic Prototype Zero-Shot (Fast)"

    def score_batch(self, texts: List[str], use_transformer: bool = False) -> np.ndarray:
        """Return (N, len(TRAVEL_CATEGORIES)) probability matrix summing to 1 per row."""
        if use_transformer and self._hf_pipeline is not None and len(texts) <= 25:
            probs = []
            for txt in texts:
                res = self._hf_pipeline(
                    txt or "travel query",
                    candidate_labels=TRAVEL_CATEGORIES,
                    multi_label=False,
                )
                label_to_score = dict(zip(res["labels"], res["scores"]))
                row = [float(label_to_score.get(c, 0.0)) for c in TRAVEL_CATEGORIES]
                s = sum(row) or 1.0
                probs.append([v / s for v in row])
            return np.asarray(probs, dtype=np.float32)

        # Semantic Prototype Zero-Shot (always available & blazingly fast for batch training)
        vec = self._proto_vectorizer.transform([t or "" for t in texts])
        sims = cosine_similarity(vec, self._proto_matrix)  # (N, C)
        domain = _extract_domain_features(texts)[:, : len(TRAVEL_CATEGORIES)]
        # Map domain columns into TRAVEL_CATEGORIES order:
        # domain cols: 0=pros_cons,1=sickness,2=budget,3=itinerary,4=hotel,5=transport,6=food,7=attraction
        aligned_domain = np.column_stack(
            [
                domain[:, 3],  # Itinerary
                domain[:, 2],  # Budget
                domain[:, 0],  # Pros & Cons
                domain[:, 1],  # Health/Sickness
                domain[:, 4],  # Hotels
                domain[:, 5],  # Flights/Transport
                domain[:, 6],  # Food
                domain[:, 7],  # Attractions
            ]
        )
        logits = (sims * 6.5) + (aligned_domain * 1.8)
        # Softmax
        logits = logits - np.max(logits, axis=1, keepdims=True)
        exp_l = np.exp(logits)
        probs = exp_l / np.sum(exp_l, axis=1, keepdims=True)
        return probs.astype(np.float32)


class TravelMLEngine:
    """
    Manages the TravelPlanner dataset, Zero-Shot + XGBoost stacked model,
    Accuracy/Precision/Recall evaluation, Drift Guard, and CSV/RAG retrieval.
    """

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self.zero_shot = ZeroShotScorer()
        self.df: pd.DataFrame = pd.DataFrame()
        self.user_csv_df: Optional[pd.DataFrame] = None
        self.user_csv_name: str = ""
        self.dataset_source: str = "TravelPlanner Seed CSV"

        self.tfidf: Optional[TfidfVectorizer] = None
        self.rag_tfidf: Optional[TfidfVectorizer] = None
        self.rag_matrix: Any = None
        self.label_encoder = LabelEncoder()
        self.label_encoder.fit(TRAVEL_CATEGORIES)
        self.xgb_model: Any = None

        self.metrics: Dict[str, Any] = {}
        self.metric_history: List[Dict[str, Any]] = []
        self.drift_status: str = "Healthy (Initial Champion Trained)"
        self.drift_tolerance: float = 0.03
        self.ensemble_xgb_weight: float = 0.68

        self._load_seed_and_train()

    def _load_seed_and_train(self) -> None:
        if SEED_CSV_PATH.exists():
            self.df = pd.read_csv(SEED_CSV_PATH)
        else:
            self.df = pd.DataFrame(
                [
                    {
                        "idx": 1,
                        "org": "New York",
                        "dest": "Tokyo",
                        "days": 5,
                        "budget": 2500,
                        "query": "Plan a 5-day trip to Tokyo under $2500",
                        "reference_information": "Hotels in Shinjuku, Senso-ji, Shibuya.",
                        "category": "Itinerary & Trip Planning",
                    }
                ]
            )
        self.df["query"] = self.df["query"].fillna("").astype(str)
        self.df["reference_information"] = (
            self.df.get("reference_information", pd.Series([""] * len(self.df)))
            .fillna("")
            .astype(str)
        )
        self.df["category"] = self.df["category"].fillna("Itinerary & Trip Planning").astype(str)
        self.train_and_evaluate(force_promote=True, reason="Initial seed training")

    def _build_feature_matrix(
        self, texts: List[str], fit_vectorizer: bool = False
    ) -> csr_matrix:
        if fit_vectorizer or self.tfidf is None:
            self.tfidf = TfidfVectorizer(
                ngram_range=(1, 2),
                max_features=2200,
                sublinear_tf=True,
                stop_words="english",
            )
            X_tfidf = self.tfidf.fit_transform(texts)
        else:
            X_tfidf = self.tfidf.transform(texts)

        zs_probs = self.zero_shot.score_batch(texts, use_transformer=False)
        dom_feats = _extract_domain_features(texts)
        return hstack([X_tfidf, csr_matrix(zs_probs), csr_matrix(dom_feats)]).tocsr()

    def _rebuild_rag_index(self) -> None:
        corpus = (
            self.df["query"].fillna("").astype(str)
            + " "
            + self.df.get("dest", pd.Series([""] * len(self.df))).fillna("").astype(str)
            + " "
            + self.df["reference_information"].fillna("").astype(str)
        ).tolist()
        self.rag_tfidf = TfidfVectorizer(
            ngram_range=(1, 2), sublinear_tf=True, stop_words="english"
        )
        self.rag_matrix = self.rag_tfidf.fit_transform(corpus)

    def _make_xgb_classifier(self, n_classes: int) -> Any:
        if HAS_XGBOOST:
            return XGBClassifier(
                n_estimators=140,
                max_depth=4,
                learning_rate=0.08,
                subsample=0.85,
                colsample_bytree=0.85,
                reg_lambda=1.5,
                objective="multi:softprob",
                num_class=n_classes,
                eval_metric="mlogloss",
                random_state=42,
                n_jobs=2,
            )
        return XGBClassifier(n_estimators=100, max_depth=3, random_state=42)

    def train_and_evaluate(
        self,
        candidate_df: Optional[pd.DataFrame] = None,
        force_promote: bool = False,
        reason: str = "Retrain",
    ) -> Dict[str, Any]:
        """
        Train stacked Zero-Shot + XGBoost classifier with Stratified K-Fold CV.
        Computes Accuracy, Precision, Recall, F1, and applies Champion-Challenger Drift Guard.
        """
        with self._lock:
            df_work = (candidate_df if candidate_df is not None else self.df).copy()
            df_work = df_work[df_work["query"].astype(str).str.strip() != ""].reset_index(drop=True)
            df_work = df_work[df_work["category"].isin(TRAVEL_CATEGORIES)].reset_index(drop=True)

            texts = df_work["query"].astype(str).tolist()
            y_labels = df_work["category"].astype(str).tolist()

            le = LabelEncoder()
            y = le.fit_transform(y_labels)
            n_classes = len(le.classes_)

            # Build candidate vectorizer + feature matrix
            cand_tfidf = TfidfVectorizer(
                ngram_range=(1, 2),
                max_features=2200,
                sublinear_tf=True,
                stop_words="english",
            )
            X_tfidf = cand_tfidf.fit_transform(texts)
            zs_probs = self.zero_shot.score_batch(texts, use_transformer=False)
            dom_feats = _extract_domain_features(texts)
            X = hstack([X_tfidf, csr_matrix(zs_probs), csr_matrix(dom_feats)]).tocsr()

            # Choose safe CV folds based on smallest class count
            class_counts = np.bincount(y)
            min_class_count = int(class_counts.min()) if len(class_counts) else 2
            n_splits = max(2, min(5, min_class_count))

            cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
            cv_model = self._make_xgb_classifier(n_classes)
            y_pred_cv = cross_val_predict(cv_model, X, y, cv=cv, method="predict")

            acc = float(accuracy_score(y, y_pred_cv))
            prec_w = float(precision_score(y, y_pred_cv, average="weighted", zero_division=0))
            rec_w = float(recall_score(y, y_pred_cv, average="weighted", zero_division=0))
            f1_w = float(f1_score(y, y_pred_cv, average="weighted", zero_division=0))
            prec_m = float(precision_score(y, y_pred_cv, average="macro", zero_division=0))
            rec_m = float(recall_score(y, y_pred_cv, average="macro", zero_division=0))

            report_dict = classification_report(
                y,
                y_pred_cv,
                target_names=list(le.classes_),
                output_dict=True,
                zero_division=0,
            )
            cm = confusion_matrix(y, y_pred_cv).tolist()

            # Champion-Challenger Anti-Drift Check
            promoted = True
            drift_msg = "Healthy — Model promoted"
            if self.metrics and not force_promote:
                prev_acc = float(self.metrics.get("accuracy", 0.0))
                prev_prec = float(self.metrics.get("precision_weighted", 0.0))
                prev_rec = float(self.metrics.get("recall_weighted", 0.0))
                if (
                    (prev_acc - acc) > self.drift_tolerance
                    or (prev_prec - prec_w) > self.drift_tolerance
                    or (prev_rec - rec_w) > self.drift_tolerance
                ):
                    promoted = False
                    drift_msg = (
                        f"Drift Guard Blocked Rollout: Challenger (Acc {acc:.1%}, Prec {prec_w:.1%}, "
                        f"Rec {rec_w:.1%}) fell below Champion (Acc {prev_acc:.1%}, "
                        f"Prec {prev_prec:.1%}, Rec {prev_rec:.1%}). Keeping Champion."
                    )

            new_metrics = {
                "accuracy": round(acc, 4),
                "precision_weighted": round(prec_w, 4),
                "recall_weighted": round(rec_w, 4),
                "f1_weighted": round(f1_w, 4),
                "precision_macro": round(prec_m, 4),
                "recall_macro": round(rec_m, 4),
                "cv_folds": n_splits,
                "num_samples": len(df_work),
                "num_classes": n_classes,
                "classes": list(le.classes_),
                "confusion_matrix": cm,
                "per_class_report": report_dict,
                "xgboost_backend": "XGBoost" if HAS_XGBOOST else "GradientBoosting (Fallback)",
                "zero_shot_backend": self.zero_shot.model_name,
                "promoted": promoted,
                "reason": reason,
                "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
            }

            if promoted or self.xgb_model is None:
                final_model = self._make_xgb_classifier(n_classes)
                final_model.fit(X, y)
                self.df = df_work
                self.tfidf = cand_tfidf
                self.label_encoder = le
                self.xgb_model = final_model
                self.metrics = new_metrics
                self._rebuild_rag_index()

            self.drift_status = drift_msg
            self.metric_history.append(
                {
                    "round": len(self.metric_history) + 1,
                    "reason": reason,
                    "promoted": promoted,
                    "accuracy": new_metrics["accuracy"],
                    "precision": new_metrics["precision_weighted"],
                    "recall": new_metrics["recall_weighted"],
                    "f1": new_metrics["f1_weighted"],
                    "samples": new_metrics["num_samples"],
                    "timestamp": new_metrics["timestamp"],
                }
            )
            return {
                "promoted": promoted,
                "drift_status": drift_msg,
                "metrics": new_metrics,
            }

    def sync_huggingface_travelplanner(
        self, split: str = "train", max_rows: int = 80
    ) -> Tuple[bool, str, Dict[str, Any]]:
        """
        Download osunlp/TravelPlanner from Hugging Face, label queries via Zero-Shot,
        merge with curated multi-category seed, and retrain XGBoost through Drift Guard.
        """
        try:
            from datasets import load_dataset

            ds = load_dataset("osunlp/TravelPlanner", split)
            if isinstance(ds, dict) or hasattr(ds, "keys"):
                # DatasetDict: pick matching split or first available
                split_key = split if split in ds else list(ds.keys())[0]
                ds = ds[split_key]

            take_n = min(int(max_rows), len(ds))
            subset = ds.select(range(take_n))
            hf_rows = []
            queries = [str(row.get("query", "")).strip() for row in subset]
            zs_probs = self.zero_shot.score_batch(
                queries, use_transformer=(self.zero_shot.mode == "transformer")
            )

            for i, row in enumerate(subset):
                q = queries[i]
                if not q:
                    continue
                best_idx = int(np.argmax(zs_probs[i]))
                pred_cat = TRAVEL_CATEGORIES[best_idx]
                ref_info = str(row.get("reference_information", ""))[:1200]
                hf_rows.append(
                    {
                        "idx": 1000 + i,
                        "org": str(row.get("org", "")),
                        "dest": str(row.get("dest", "")),
                        "days": row.get("days", 3),
                        "visiting_city_number": row.get("visiting_city_number", 1),
                        "date": str(row.get("date", "")),
                        "people_number": row.get("people_number", 1),
                        "local_constraint": str(row.get("local_constraint", "")),
                        "budget": row.get("budget", 1500),
                        "query": q,
                        "level": str(row.get("level", "medium")),
                        "reference_information": ref_info,
                        "category": pred_cat,
                    }
                )

            if not hf_rows:
                return False, "No valid rows found in osunlp/TravelPlanner.", {}

            hf_df = pd.DataFrame(hf_rows)
            combined = pd.concat([self.df, hf_df], ignore_index=True)
            combined = combined.drop_duplicates(subset=["query"]).reset_index(drop=True)
            res = self.train_and_evaluate(
                candidate_df=combined,
                force_promote=False,
                reason=f"HuggingFace osunlp/TravelPlanner ({split}, +{len(hf_df)} rows)",
            )
            if res["promoted"]:
                self.dataset_source = f"Seed + HuggingFace osunlp/TravelPlanner ({split})"
            return True, f"Loaded {len(hf_df)} TravelPlanner rows. {res['drift_status']}", res
        except Exception as exc:
            return (
                False,
                f"Failed to load osunlp/TravelPlanner from Hugging Face: {exc}",
                {},
            )

    def ingest_uploaded_csv(
        self,
        csv_text: str,
        filename: str = "uploaded.csv",
        retrain: bool = False,
        related_media_names: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """
        Parse user-uploaded CSV (TravelPlanner format or custom travel CSV),
        correlate with uploaded photos/media names if present, and optionally retrain XGBoost.
        """
        df_csv = pd.read_csv(io.StringIO(csv_text))
        if df_csv.empty:
            raise ValueError("Uploaded CSV file is empty.")

        with self._lock:
            self.user_csv_df = df_csv
            self.user_csv_name = filename

        cols = list(df_csv.columns)
        # Find likely text/query column
        query_col = None
        for candidate in ["query", "question", "prompt", "description", "notes", "itinerary", "dest", "destination"]:
            for col in cols:
                if col.lower() == candidate or candidate in col.lower():
                    query_col = col
                    break
            if query_col:
                break

        # Detect any media/image matches inside CSV values
        media_matches: List[Dict[str, Any]] = []
        if related_media_names:
            lower_media = [m.lower() for m in related_media_names]
            for row_idx, row in df_csv.head(300).iterrows():
                row_str = " ".join(str(v) for v in row.values).lower()
                for orig_m, lm in zip(related_media_names, lower_media):
                    stem = Path(lm).stem
                    if lm in row_str or (len(stem) >= 3 and stem in row_str):
                        media_matches.append(
                            {
                                "media": orig_m,
                                "row_index": int(row_idx),
                                "row_preview": {str(k): str(v)[:140] for k, v in row.items()},
                            }
                        )

        retrain_result = None
        if retrain and query_col:
            queries = df_csv[query_col].fillna("").astype(str).tolist()
            has_cat = "category" in [c.lower() for c in cols]
            cat_col = next((c for c in cols if c.lower() == "category"), None) if has_cat else None

            if cat_col:
                cats = [
                    c if c in TRAVEL_CATEGORIES else TRAVEL_CATEGORIES[int(np.argmax(self.zero_shot.score_batch([q])[0]))]
                    for q, c in zip(queries, df_csv[cat_col].fillna("").astype(str).tolist())
                ]
            else:
                zs_p = self.zero_shot.score_batch(queries, use_transformer=False)
                cats = [TRAVEL_CATEGORIES[int(np.argmax(p))] for p in zs_p]

            new_rows = pd.DataFrame(
                {
                    "idx": range(5000, 5000 + len(queries)),
                    "org": df_csv["org"].astype(str) if "org" in cols else "UserCSV",
                    "dest": df_csv["dest"].astype(str) if "dest" in cols else filename,
                    "days": df_csv["days"] if "days" in cols else 3,
                    "budget": df_csv["budget"] if "budget" in cols else 1000,
                    "query": queries,
                    "reference_information": [
                        " | ".join(f"{c}: {str(r[c])[:120]}" for c in cols[:6])
                        for _, r in df_csv.iterrows()
                    ],
                    "category": cats,
                }
            )
            combined = pd.concat([self.df, new_rows], ignore_index=True)
            combined = combined.drop_duplicates(subset=["query"]).reset_index(drop=True)
            retrain_result = self.train_and_evaluate(
                candidate_df=combined,
                force_promote=False,
                reason=f"User CSV Upload ({filename}, {len(new_rows)} rows)",
            )

        preview_rows = df_csv.head(8).fillna("").astype(str).to_dict(orient="records")
        return {
            "filename": filename,
            "rows": int(len(df_csv)),
            "columns": cols,
            "query_column": query_col or cols[0],
            "preview": preview_rows,
            "media_matches": media_matches[:10],
            "retrain_result": retrain_result,
        }

    def incorporate_feedback(
        self, feedback_rows: List[Dict[str, Any]], force_promote: bool = False
    ) -> Dict[str, Any]:
        """Retrain XGBoost safely using verified user feedback corrections via Drift Guard."""
        valid_rows = [
            r
            for r in feedback_rows
            if r.get("query") and r.get("corrected_intent") in TRAVEL_CATEGORIES
        ]
        if not valid_rows:
            return {
                "promoted": False,
                "drift_status": "No verified feedback rows available yet.",
                "metrics": self.metrics,
            }

        fb_df = pd.DataFrame(
            [
                {
                    "idx": 9000 + i,
                    "org": "Feedback",
                    "dest": "Verified",
                    "days": 3,
                    "budget": 1000,
                    "query": str(r["query"]),
                    "reference_information": "User-verified intent label for anti-drift calibration.",
                    "category": str(r["corrected_intent"]),
                }
                for i, r in enumerate(valid_rows)
            ]
        )
        combined = pd.concat([self.df, fb_df], ignore_index=True)
        combined = combined.drop_duplicates(subset=["query"], keep="last").reset_index(drop=True)
        return self.train_and_evaluate(
            candidate_df=combined,
            force_promote=force_promote,
            reason=f"Feedback Anti-Drift Calibration ({len(fb_df)} corrections)",
        )

    def retrieve_context(self, query: str, top_k: int = 3) -> List[Dict[str, Any]]:
        """Retrieve top relevant TravelPlanner rows + matching uploaded CSV rows."""
        results: List[Dict[str, Any]] = []
        with self._lock:
            if self.rag_tfidf is not None and self.rag_matrix is not None and len(self.df) > 0:
                q_vec = self.rag_tfidf.transform([query])
                sims = cosine_similarity(q_vec, self.rag_matrix).ravel()
                top_idx = np.argsort(sims)[::-1][:top_k]
                for idx in top_idx:
                    score = float(sims[idx])
                    if score > 0.05:
                        row = self.df.iloc[int(idx)]
                        results.append(
                            {
                                "source": "TravelPlanner",
                                "similarity": round(score, 3),
                                "category": str(row.get("category", "")),
                                "dest": str(row.get("dest", "")),
                                "budget": str(row.get("budget", "")),
                                "query": str(row.get("query", ""))[:220],
                                "reference": str(row.get("reference_information", ""))[:420],
                            }
                        )

            # Also search user's uploaded CSV if loaded
            if self.user_csv_df is not None and not self.user_csv_df.empty:
                csv_rows_text = [
                    " ".join(f"{c}:{str(v)}" for c, v in row.items())
                    for _, row in self.user_csv_df.head(500).iterrows()
                ]
                try:
                    vec = TfidfVectorizer(stop_words="english", min_df=1)
                    mat = vec.fit_transform(csv_rows_text)
                    q_v = vec.transform([query])
                    sims = cosine_similarity(q_v, mat).ravel()
                    best_csv = np.argsort(sims)[::-1][:3]
                    for idx in best_csv:
                        if float(sims[idx]) > 0.04 or len(results) < 2:
                            results.append(
                                {
                                    "source": f"Uploaded CSV ({self.user_csv_name})",
                                    "similarity": round(float(sims[idx]), 3),
                                    "category": "Uploaded CSV Data",
                                    "dest": "",
                                    "budget": "",
                                    "query": "",
                                    "reference": csv_rows_text[int(idx)][:500],
                                }
                            )
                except Exception:
                    pass
        return results

    def analyze_query(
        self,
        query: str,
        requested_format: str = "auto",
        csv_snippet: str = "",
        media_names: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """
        Run XGBoost + Zero-Shot calibrated ensemble on a live user query.
        Returns intent, confidence, breakdown probabilities, TravelPlanner context,
        and a structured system prompt enforcing table formatting when appropriate.
        """
        clean_q = (query or "").strip()
        if not clean_q:
            clean_q = "General travel assistance with uploaded media"

        with self._lock:
            zs_probs_full = self.zero_shot.score_batch(
                [clean_q], use_transformer=(self.zero_shot.mode == "transformer")
            )[0]

            X_live = self._build_feature_matrix([clean_q], fit_vectorizer=False)
            xgb_raw = self.xgb_model.predict_proba(X_live)[0]

            # Align XGBoost probabilities onto canonical TRAVEL_CATEGORIES order
            xgb_probs_full = np.zeros(len(TRAVEL_CATEGORIES), dtype=np.float32)
            for idx, cls_name in enumerate(self.label_encoder.classes_):
                if cls_name in TRAVEL_CATEGORIES:
                    xgb_probs_full[TRAVEL_CATEGORIES.index(cls_name)] = float(xgb_raw[idx])

            # Calibrated Ensemble (prevents single-model mistakes / drift)
            w = self.ensemble_xgb_weight
            combined_probs = (w * xgb_probs_full) + ((1.0 - w) * zs_probs_full)
            combined_probs = combined_probs / (float(combined_probs.sum()) or 1.0)

            top_idx = int(np.argmax(combined_probs))
            intent = TRAVEL_CATEGORIES[top_idx]
            confidence = float(combined_probs[top_idx])

            # Override table blueprint if user explicitly picked one in the HUD
            format_map = {
                "pros_cons": "Pros & Cons / Comparison",
                "sickness": "Health, Safety & Sickness",
                "itinerary": "Itinerary & Trip Planning",
                "budget": "Budget & Cost Estimation",
                "hotels": "Accommodation & Hotels",
                "transport": "Flights & Transportation",
                "food": "Food & Dining",
            }
            effective_blueprint_cat = format_map.get(requested_format, intent)
            blueprint = TABLE_BLUEPRINTS.get(
                effective_blueprint_cat, TABLE_BLUEPRINTS["Itinerary & Trip Planning"]
            )

            contexts = self.retrieve_context(clean_q, top_k=3)

            # Build grounded system prompt for Puter.js
            context_lines = []
            for i, c in enumerate(contexts, start=1):
                context_lines.append(
                    f"[Ref {i} | {c['source']} | {c['category']}] {c['reference']}"
                )
            context_block = "\n".join(context_lines) if context_lines else "No exact local match; use best verified travel knowledge."

            csv_block = f"\nUploaded CSV Data Context:\n{csv_snippet[:2400]}\n" if csv_snippet else ""
            media_block = (
                f"\nUser Attached Media/Photos: {', '.join(media_names)}. "
                "Carefully inspect every uploaded image/media and connect it to the travel question and CSV data if relevant.\n"
                if media_names
                else ""
            )

            if requested_format == "freeform":
                format_rule = "Respond clearly with clean Markdown headings, bullet points, and tables wherever helpful."
            else:
                format_rule = (
                    f"Output Formatting Requirement ({blueprint['label']}): {blueprint['instruction']} "
                    "Always use valid GitHub-Flavored Markdown tables with proper header separator lines (| --- | --- |)."
                )

            system_prompt = (
                "You are T-800 Travel AI, a hyper-accurate Personal Travel Assistant powered by "
                "the osunlp/TravelPlanner dataset and an XGBoost + Zero-Shot intent ensemble.\n"
                f"Classified User Intent: {intent} (Ensemble Confidence: {confidence:.1%})\n"
                f"Model Quality Guard: Accuracy={self.metrics.get('accuracy', 0):.1%}, "
                f"Precision={self.metrics.get('precision_weighted', 0):.1%}, "
                f"Recall={self.metrics.get('recall_weighted', 0):.1%}\n\n"
                f"{format_rule}\n\n"
                "Reference Context from osunlp/TravelPlanner & User CSV:\n"
                f"{context_block}\n"
                f"{csv_block}"
                f"{media_block}"
                "Be accurate, practical, and consistent. Never invent contradictory prices or unsafe medical advice."
            )

            top3 = sorted(
                [
                    {
                        "category": TRAVEL_CATEGORIES[i],
                        "ensemble": round(float(combined_probs[i]), 4),
                        "xgboost": round(float(xgb_probs_full[i]), 4),
                        "zero_shot": round(float(zs_probs_full[i]), 4),
                    }
                    for i in range(len(TRAVEL_CATEGORIES))
                ],
                key=lambda x: x["ensemble"],
                reverse=True,
            )[:3]

            return {
                "intent": intent,
                "confidence": round(confidence, 4),
                "table_label": blueprint["label"],
                "table_columns": blueprint["columns"],
                "system_prompt": system_prompt,
                "contexts": contexts,
                "top_predictions": top3,
                "metrics_summary": {
                    "accuracy": self.metrics.get("accuracy", 0.0),
                    "precision": self.metrics.get("precision_weighted", 0.0),
                    "recall": self.metrics.get("recall_weighted", 0.0),
                    "f1": self.metrics.get("f1_weighted", 0.0),
                },
            }


_ENGINE_SINGLETON: Optional[TravelMLEngine] = None
_ENGINE_LOCK = threading.Lock()


def get_ml_engine() -> TravelMLEngine:
    global _ENGINE_SINGLETON
    with _ENGINE_LOCK:
        if _ENGINE_SINGLETON is None:
            _ENGINE_SINGLETON = TravelMLEngine()
        return _ENGINE_SINGLETON

import re
from difflib import get_close_matches

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# ==========================================================
# 1. NLP INTENT RECOGNITION
# ==========================================================

INTENTS = {
    "overview": [
        "analyse this player",
        "give me an overall performance summary",
        "how is this player performing",
        "tell me about this player's performance",
        "show player performance",
        "give me a player report",
    ],
    "weaknesses": [
        "what are the biggest weaknesses",
        "which stats have declined",
        "what is the weakest performance metric",
        "what is going wrong",
        "where is the player struggling",
        "what has deteriorated",
    ],
    "metric": [
        "analyse ACS",
        "how has ADR changed",
        "explain the KAST statistics",
        "what happened to his deaths",
        "show the kill death ratio",
        "analyse first death rate",
        "how are multikills changing",
    ],
    "gti": [
        "explain the GTI score",
        "why is GTI high",
        "what contributes to the tilt index",
        "how is the GameSense Tilt Index calculated",
        "explain this deterioration score",
    ],
    "paber": [
        "explain PABER",
        "what does PABER mean",
        "why is PABER different from GTI",
        "explain the player adaptive baseline",
        "explain the GTI and PABER scores",
    ],
    "trend": [
        "is the player improving",
        "is performance getting worse",
        "show performance trends",
        "how has performance changed over time",
        "is the player becoming consistent",
    ],
    "map": [
        "which map is the player weakest on",
        "analyse map performance",
        "which map has the highest GTI",
        "compare performance across maps",
    ],
    "role": [
        "analyse role performance",
        "how does this player perform in their role",
        "compare player role statistics",
    ],
    "recommendations": [
        "what should this player improve",
        "give performance recommendations",
        "how can this player improve",
        "suggest areas to work on",
        "what should the player focus on",
    ],
    "comparison": [
        "compare two players",
        "compare this player with another player",
        "who has better statistics",
        "which player performs better",
    ],
    "next_risk": [
        "what is the next map risk",
        "what does the prediction model say",
        "predict poor performance on the next map",
        "what is the next map prediction",
        "will this player struggle next map",
    ],
    "methodology": [
        "how does GameSense AI work",
        "explain the project methodology",
        "explain the dataset",
        "how was GTI calculated",
        "what are the limitations",
        "how was the model evaluated",
    ],
}


METRIC_ALIASES = {
    "ACS": ["acs", "combat score", "combat scoring"],
    "ADR": ["adr", "damage per round", "damage"],
    "KAST": ["kast"],
    "K/D Ratio": ["k/d", "kd ratio", "kill death ratio"],
    "Deaths": ["deaths", "death count"],
    "First Death Rate": [
        "first death",
        "first deaths",
        "opening deaths",
    ],
    "Multikills": ["multikill", "multikills", "multi kills"],
}


class GameSenseNLP:

    def __init__(self):
        self.labels = []
        self.examples = []

        for intent, questions in INTENTS.items():
            for question in questions:
                self.labels.append(intent)
                self.examples.append(question)

        self.vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            analyzer="word",
            stop_words="english",
            sublinear_tf=True,
        )

        self.char_vectorizer = TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(3, 5),
        )

        self.word_matrix = self.vectorizer.fit_transform(self.examples)
        self.char_matrix = self.char_vectorizer.fit_transform(self.examples)

    def detect(self, question):
        q = question.lower().strip()
        if not q:
            return "unknown", 0.0

        if "compare" in q or "versus" in q or " vs " in f" {q} ":
            return "comparison", 1.0

        word_vec = self.vectorizer.transform([q])
        char_vec = self.char_vectorizer.transform([q])

        word_scores = cosine_similarity(word_vec, self.word_matrix)[0]
        char_scores = cosine_similarity(char_vec, self.char_matrix)[0]

        scores = (0.65 * word_scores) + (0.35 * char_scores)

        intent_scores = {}
        for index, intent in enumerate(self.labels):
            intent_scores[intent] = max(intent_scores.get(intent, 0), scores[index])

        best_intent = max(intent_scores, key=intent_scores.get)
        confidence = float(intent_scores[best_intent])

        if confidence < 0.12:
            return "unknown", confidence

        return best_intent, confidence

    def detect_metric(self, question):
        q = question.lower()
        for metric, aliases in METRIC_ALIASES.items():
            if any(alias in q for alias in aliases):
                return metric
        return None


# ==========================================================
# 2. ANALYTICS ENGINE
# ==========================================================

def analyse_metric(report, metric_name):
    if not report.get("ready"):
        return report.get("message", "Insufficient history.")

    matches = [item for item in report["metrics"] if item["metric"] == metric_name]
    if not matches:
        return f"{metric_name} is unavailable for this player."

    item = matches[0]
    pct = item["change_pct"]
    change = (
        f"{pct:+.2f}%"
        if np.isfinite(pct)
        else f"{item['deterioration']:+.2f} absolute change"
    )

    if item["deterioration"] > 0:
        status = "moved in an unfavourable direction"
    elif item["deterioration"] < 0:
        status = "improved relative to the baseline"
    else:
        status = "remained unchanged"

    return (
        f"**{metric_name} analysis**\n\n"
        f"- Historical baseline: {item['baseline']:.2f}\n"
        f"- Recent 3-map average: {item['recent']:.2f}\n"
        f"- Deterioration delta: {change}\n\n"
        f"This metric {status} compared with the earlier player baseline."
    )


def analyse_weaknesses(player, report):
    if not report.get("ready"):
        return report.get("message", "Insufficient history.")

    weak = sorted(
        [m for m in report["metrics"] if m["deterioration"] > 0],
        key=lambda x: x["rank_score"],
        reverse=True,
    )

    if not weak:
        return (
            f"No deterioration was identified across the tracked metrics for **{player}**."
        )

    lines = []
    for item in weak[:4]:
        pct = item["change_pct"]
        change = (
            f"{pct:.2f}%"
            if np.isfinite(pct)
            else f"{item['deterioration']:.2f}"
        )
        lines.append(
            f"- **{item['metric']}**: {change} deterioration relative to baseline "
            f"({item['baseline']:.2f} → {item['recent']:.2f})."
        )

    return f"### Main areas to review for {player}\n\n" + "\n".join(lines)


def analyse_map_role(player_df, group_column, score_column, label):
    if not group_column or group_column not in player_df.columns or not score_column:
        return f"{label} information is unavailable."

    result = player_df.copy()
    result[score_column] = pd.to_numeric(result[score_column], errors="coerce")

    grouped = (
        result.groupby(group_column)[score_column]
        .agg(["mean", "count"])
        .dropna()
        .sort_values("mean", ascending=False)
    )

    if grouped.empty:
        return f"No usable {label.lower()} records found."

    lines = [
        f"- **{name}**: average GTI {row['mean']:.2f} across {int(row['count'])} records."
        for name, row in grouped.iterrows()
    ]
    return f"### {label} analysis\n\n" + "\n".join(lines)


def analyse_map_stats(question, full_data, map_column, score_column, paber_column=None):
    if (
        full_data.empty
        or not map_column
        or map_column not in full_data.columns
        or score_column not in full_data.columns
    ):
        return "Map analysis data is unavailable."

    df = full_data.copy()
    df[score_column] = pd.to_numeric(df[score_column], errors="coerce")

    if paber_column and paber_column in df.columns:
        df[paber_column] = pd.to_numeric(df[paber_column], errors="coerce")

    maps = df[map_column].dropna().astype(str).unique()
    selected_map = next((m for m in maps if m.lower() in question.lower()), None)

    if selected_map:
        df = df[df[map_column].astype(str).str.lower() == selected_map.lower()]

    grouped = df.groupby(map_column)
    summary = grouped[score_column].agg(["mean", "count"]).rename(
        columns={"mean": "avg_gti", "count": "records"}
    )

    if paber_column and paber_column in df.columns:
        summary["avg_paber"] = grouped[paber_column].mean()

    if "map_result" in df.columns:
        results = df.pivot_table(
            index=map_column,
            columns="map_result",
            values=score_column,
            aggfunc="count",
            fill_value=0,
        )
        summary["wins"] = results.get("Win", 0)
        summary["losses"] = results.get("Loss", 0)
        total = summary["wins"] + summary["losses"]
        summary["win_rate"] = summary["wins"] / total.replace(0, np.nan) * 100

    if summary.empty:
        return "No map records found."

    lines = []
    for name, row in summary.iterrows():
        line = f"- **{name}**: Avg GTI {row['avg_gti']:.2f} ({int(row['records'])} records)"
        if "avg_paber" in summary.columns and pd.notna(row["avg_paber"]):
            line += f", Avg PABER {row['avg_paber']:.2f}"
        if "win_rate" in summary.columns and pd.notna(row["win_rate"]):
            line += f", Win rate {row['win_rate']:.1f}% ({int(row['wins'])}W-{int(row['losses'])}L)"
        lines.append(line)

    heading = f"### Analysis for {selected_map}" if selected_map else "### Overall Map Analysis"
    return heading + "\n\n" + "\n".join(lines)


def compare_players(question, full_data, player_column, score_column, paber_column=None, active_player=None):
    if full_data.empty or not player_column or player_column not in full_data.columns:
        return "Player comparison data is unavailable."

    names = full_data[player_column].dropna().astype(str).unique().tolist()
    lower_map = {n.lower(): n for n in names}
    q = question.lower()

    found = [name for name in names if re.search(rf"\b{re.escape(name.lower())}\b", q)]

    # Fuzzy fallback for tokens like "compare tenz and aspas"
    if len(found) < 2:
        tokens = re.findall(r"[a-zA-Z0-9_]{3,}", q)
        for tok in tokens:
            if tok in {"compare", "versus", "with", "player", "stats", "better", "who"}:
                continue
            matches = get_close_matches(tok, list(lower_map.keys()), n=1, cutoff=0.82)
            if matches and lower_map[matches[0]] not in found:
                found.append(lower_map[matches[0]])

    # If user says "compare this player with X", include the currently selected player
    if len(found) == 1 and active_player and active_player not in found:
        found.insert(0, active_player)

    if len(found) < 2:
        return (
            "Please mention both player names in your question. "
            "For example: *Compare TenZ and aspas*."
        )

    selected = found[:2]
    lines = []

    for name in selected:
        subset = full_data[full_data[player_column].astype(str) == name]
        gti_avg = pd.to_numeric(subset[score_column], errors="coerce").mean()
        paber_avg = (
            pd.to_numeric(subset[paber_column], errors="coerce").mean()
            if paber_column and paber_column in subset.columns
            else np.nan
        )
        paber_text = f"{paber_avg:.2f}" if pd.notna(paber_avg) else "Unavailable"
        lines.append(
            f"**{name}** ({len(subset)} records)\n"
            f"- Average GTI: {gti_avg:.2f}/100\n"
            f"- Average PABER: {paber_text}/100"
        )

    return (
        "### Player Comparison\n\n"
        + "\n\n".join(lines)
        + "\n\n*Lower GTI/PABER indicates fewer recorded deterioration signals, not overall player skill.*"
    )


def analyse_next_map_risk(player, predictions_df, player_column):
    if predictions_df is None or predictions_df.empty:
        return (
            "Saved next-map model predictions (`gamesense_paber_predictions.csv`) "
            "were not found in `data/features/`."
        )

    pred_player_col = next(
        (c for c in [player_column, "player_name", "player", "name"] if c and c in predictions_df.columns),
        None,
    )
    prob_col = next(
        (
            c
            for c in predictions_df.columns
            if any(k in c.lower() for k in ["prob", "pred", "risk", "score"])
            and pd.api.types.is_numeric_dtype(predictions_df[c])
        ),
        None,
    )

    if not pred_player_col or not prob_col:
        return "Next-map prediction columns could not be matched automatically."

    sub = predictions_df[
        predictions_df[pred_player_col].astype(str).str.lower() == str(player).lower()
    ].copy()

    if sub.empty:
        return (
            f"**{player}** does not appear in the chronological holdout test split "
            f"(`gamesense_paber_predictions.csv` covers the 23 test-set series)."
        )

    probs = pd.to_numeric(sub[prob_col], errors="coerce").dropna()
    if probs.empty:
        return f"No valid next-map risk probabilities recorded for **{player}**."

    latest_prob = float(probs.iloc[-1])
    avg_prob = float(probs.mean())
    pct_display = latest_prob * 100 if latest_prob <= 1.0 else latest_prob
    avg_display = avg_prob * 100 if avg_prob <= 1.0 else avg_prob

    tier = (
        "Elevated Risk" if pct_display >= 55 else
        "Moderate Watch" if pct_display >= 42 else
        "Low Risk"
    )

    return (
        f"### Next-Map Risk Forecast: {player}\n\n"
        f"- **Latest holdout risk probability:** {pct_display:.1f}% ({tier})\n"
        f"- **Holdout series average:** {avg_display:.1f}% across {len(probs)} test observations\n\n"
        "Generated by the combined **GTI + PABER** chronological holdout classifier. "
        "Treat as an early-warning statistical signal rather than a deterministic outcome."
    )


# ==========================================================
# 3. RECOMMENDATION ENGINE
# ==========================================================

def generate_recommendations(report):
    if not report.get("ready"):
        return report.get("message", "Insufficient history.")

    weak = sorted(
        [item for item in report["metrics"] if item["deterioration"] > 0],
        key=lambda x: x["rank_score"],
        reverse=True,
    )

    if not weak:
        return (
            "No specific deterioration-based recommendation was triggered by the available metrics. "
            "Continue monitoring future maps."
        )

    output = [f"**{item['metric']}**\n{item['advice']}" for item in weak[:3]]

    return (
        "### Suggested performance-review priorities\n\n"
        + "\n\n".join(output)
        + "\n\n*Statistical review suggestions only—not proof of the underlying cause.*"
    )


# ==========================================================
# 4. MAIN CONVERSATION ENGINE
# ==========================================================

class GameSenseChatbot:

    def __init__(self):
        self.nlp = GameSenseNLP()

    def answer(
        self,
        question,
        player,
        player_df,
        report,
        current_gti,
        current_paber,
        full_data,
        player_column,
        score_column,
        map_column=None,
        role_column=None,
        paber_column=None,
        predictions_df=None,
        history=None,
    ):
        q = question.lower().strip()

        previous_intent = None
        if history:
            for message in reversed(history):
                if message.get("role") == "user":
                    previous_intent, _ = self.nlp.detect(message.get("content", ""))
                    break

        intent, _ = self.nlp.detect(question)

        # Recognise a map name typed on its own
        if full_data is not None and not full_data.empty and map_column in full_data.columns:
            available_maps = full_data[map_column].dropna().astype(str).unique()
            if q in [m.lower().strip() for m in available_maps]:
                intent = "map"

        # Follow-up context
        follow_up = any(
            phrase in q
            for phrase in [
                "what about",
                "and his",
                "and her",
                "explain that",
                "tell me more",
                "why is that",
                "what else",
            ]
        )

        if follow_up and previous_intent not in [None, "unknown"] and intent == "unknown":
            intent = previous_intent

        metric = self.nlp.detect_metric(question)
        if metric:
            return analyse_metric(report, metric)

        if intent == "overview":
            if not report.get("ready"):
                return report.get("message", "Insufficient data.")

            weak_count = sum(m["deterioration"] > 0 for m in report["metrics"])
            improving_count = sum(m["deterioration"] < 0 for m in report["metrics"])

            header = f"### Performance overview: {player}\n\n"
            gti_line = f"- Recent GTI: **{current_gti:.2f}/100**\n" if pd.notna(current_gti) else ""
            paber_line = (
                f"- Recent PABER: **{current_paber:.2f}/100**\n"
                if pd.notna(current_paber)
                else "- Recent PABER: unavailable\n"
            )
            return (
                header
                + gti_line
                + paber_line
                + f"- Metrics moving unfavourably: {weak_count}\n"
                + f"- Metrics improving: {improving_count}\n\n"
                + f"{report['message']}"
            )

        if intent == "weaknesses":
            return analyse_weaknesses(player, report)

        if intent == "gti":
            if pd.isna(current_gti):
                return "A recent GTI score is unavailable."

            band = (
                "Stable" if current_gti <= 25 else
                "Mild Signs" if current_gti <= 50 else
                "Elevated" if current_gti <= 75 else
                "Strong Potential Tilt"
            )
            return (
                f"**{player}'s recent average GTI: {current_gti:.2f}/100 ({band}).**\n\n"
                "GTI is a rule-based indicator using changes in recorded performance metrics. "
                "It is not a measurement of actual psychological tilt."
            )

        if intent == "paber":
            paber_text = (
                f"**{player}'s recent average PABER: {current_paber:.2f}/100.**"
                if pd.notna(current_paber)
                else f"PABER is unavailable for **{player}**'s recent maps (insufficient baseline history)."
            )
            gti_text = (
                f" Recent average GTI is **{current_gti:.2f}/100**."
                if pd.notna(current_gti)
                else ""
            )
            return (
                f"{paber_text}{gti_text}\n\n"
                "PABER compares recent performance against a player-adaptive historical baseline, "
                "complementing the rule-based GTI indicator."
            )

        if intent == "trend":
            if not report.get("ready"):
                return report.get("message", "Insufficient history.")

            weak = sum(m["deterioration"] > 0 for m in report["metrics"])
            improving = sum(m["deterioration"] < 0 for m in report["metrics"])

            if weak > improving:
                trend = "More tracked metrics are deteriorating than improving."
            elif improving > weak:
                trend = "More tracked metrics are improving than deteriorating."
            else:
                trend = "The tracked metrics show a mixed pattern."

            return (
                f"### Recent trend for {player}\n\n"
                f"{trend}\n\n"
                f"{report['message']}\n\n"
                "This compares the latest three maps against earlier available history."
            )

        if intent == "map":
            return analyse_map_stats(question, full_data, map_column, score_column, paber_column)

        if intent == "role":
            return analyse_map_role(player_df, role_column, score_column, "Role")

        if intent == "recommendations":
            return generate_recommendations(report)

        if intent == "comparison":
            return compare_players(
                question, full_data, player_column, score_column, paber_column, active_player=player
            )

        if intent == "next_risk":
            return analyse_next_map_risk(player, predictions_df, player_column)

        if intent == "methodology":
            return (
                "### GameSense AI Methodology\n\n"
                "1. Historical VCT player-map data is extracted and standardized.\n"
                "2. Map, role, and death-contribution features are engineered.\n"
                "3. **GTI** computes a rule-based performance deterioration score (0–100).\n"
                "4. **PABER** measures deviation against a player-adaptive historical baseline.\n"
                "5. Chronological holdout evaluation (67 train series / 23 test series) validates "
                "next-map deterioration risk with 3,000-resample bootstrap confidence intervals.\n\n"
                "*Analyses observable match statistics only—never psychological state.*"
            )

        return (
            f"I'm analysing **{player}**. I can help with:\n\n"
            "- Overall performance & recent trends\n"
            "- Biggest weaknesses & metric changes (ACS, ADR, KAST, K/D, First Deaths)\n"
            "- GTI, PABER, and Next-Map Risk forecasts\n"
            "- Map and role breakdowns\n"
            "- Player-to-player comparisons (e.g., *Compare TenZ and aspas*)\n"
            "- Performance-review recommendations"
        )
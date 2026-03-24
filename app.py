"""
Capture Pool Best Bets — Flask App
Run: python app.py   →  open http://localhost:5000
"""
import json
import os
from flask import Flask, render_template, request, jsonify
from model import (analyze_all_matchups, portfolio_summary, calculate_hedge_strategy,
                   team_value, ROUND_LABELS, ROUND_ORDER)

app = Flask(__name__)

DATA_DIR   = os.path.join(os.path.dirname(__file__), "data")
STATE_FILE = os.path.join(DATA_DIR, "state.json")


# ── State helpers ──────────────────────────────────────────────────────────────

def _default_state():
    return {
        "pool": {
            "entry_fee":     1500,
            "prizes":        [14000, 7000, 1500],
            "pool_size":     20,
            "current_round": "R32"
        },
        # Current teams in portfolio
        "portfolio": [
            {"name": "St. John's", "seed": 7,  "region": "East",    "custom_win_prob": None},
            {"name": "Purdue",     "seed": 3,  "region": "Midwest", "custom_win_prob": None},
        ],
        # Matchups: one entry per portfolio team this round
        # Each entry: { matchup_id, my_team:{name,seed}, opponent:{name,seed}, spread }
        "matchups": [],
        "history":  [
            {
                "round":       "R64",
                "round_label": "Round of 64",
                "portfolio_before": [
                    {"name": "Purdue",      "seed": 3,  "region": "Midwest"},
                    {"name": "Cal Baptist", "seed": 16, "region": "East"},
                    {"name": "Idaho",       "seed": 14, "region": "West"},
                    {"name": "Akron",       "seed": 13, "region": "South"},
                ],
                "portfolio_after": [
                    {"name": "Purdue",     "seed": 3, "region": "Midwest"},
                    {"name": "St. John's", "seed": 7, "region": "East"},
                ],
                "notes": "Purdue kept (covered as favorite). Cal Baptist captured St. John's chain. Idaho and Akron eliminated."
            }
        ]
    }


def load_state():
    if os.path.exists(STATE_FILE):
        with open(STATE_FILE) as f:
            return json.load(f)
    s = _default_state()
    save_state(s)
    return s


def save_state(state):
    os.makedirs(DATA_DIR, exist_ok=True)
    with open(STATE_FILE, "w") as f:
        json.dump(state, f, indent=2)


# ── Routes ─────────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    state = load_state()
    round_options = [
        {"key": k, "label": ROUND_LABELS.get(k, k)}
        for k in ROUND_ORDER if k != "Win"
    ]
    return render_template("index.html", state=state, round_options=round_options)


@app.route("/api/state", methods=["GET"])
def get_state():
    return jsonify(load_state())


@app.route("/api/state", methods=["POST"])
def update_state():
    data = request.get_json(force=True)
    if not data:
        return jsonify({"error": "No data"}), 400
    save_state(data)
    return jsonify({"status": "ok"})


@app.route("/api/analyze", methods=["POST"])
def analyze():
    data          = request.get_json(force=True)
    portfolio     = data.get("portfolio", [])
    matchups      = data.get("matchups",  [])
    pool_info     = data.get("pool", {})
    current_round = pool_info.get("current_round", "R32")

    valid = [m for m in matchups
             if m.get("my_team", {}).get("name")
             and m.get("opponent", {}).get("name")
             and m.get("spread") is not None]

    analysis     = analyze_all_matchups(valid, current_round, pool_info)
    port_summary = portfolio_summary(portfolio, current_round, pool_info)

    # Also compute hedge strategy if we have valid matchups
    hedge = None
    if analysis:
        hedge_pct = float(data.get("hedge_pct", 1.0))
        hedge_odds = int(data.get("hedge_odds", -110))
        hedge = calculate_hedge_strategy(analysis, pool_info, hedge_pct, hedge_odds)

    return jsonify({
        "analysis":      analysis,
        "portfolio":     port_summary,
        "hedge":         hedge,
        "current_round": current_round,
        "round_label":   ROUND_LABELS.get(current_round, current_round),
    })


@app.route("/api/team_value", methods=["POST"])
def get_team_value():
    data = request.get_json(force=True)
    return jsonify(team_value(
        data.get("team", {}),
        data.get("current_round", "R32"),
        data.get("pool", {})
    ))


@app.route("/api/advance_round", methods=["POST"])
def advance_round():
    """Archive current round, update portfolio, move to next round."""
    data  = request.get_json(force=True)
    state = load_state()

    new_portfolio  = data.get("new_portfolio", state["portfolio"])
    archived_matchups = data.get("archived_matchups", state["matchups"])

    state["history"].append({
        "round":            state["pool"]["current_round"],
        "round_label":      ROUND_LABELS.get(state["pool"]["current_round"], ""),
        "portfolio_before": state["portfolio"],
        "portfolio_after":  new_portfolio,
        "matchups":         archived_matchups,
    })

    idx = ROUND_ORDER.index(state["pool"]["current_round"]) if state["pool"]["current_round"] in ROUND_ORDER else 0
    if idx + 1 < len(ROUND_ORDER):
        state["pool"]["current_round"] = ROUND_ORDER[idx + 1]

    state["portfolio"] = new_portfolio
    state["matchups"]  = []
    save_state(state)

    return jsonify({
        "status":          "ok",
        "new_round":       state["pool"]["current_round"],
        "new_round_label": ROUND_LABELS.get(state["pool"]["current_round"], "")
    })


@app.route("/api/reset", methods=["POST"])
def reset():
    save_state(_default_state())
    return jsonify({"status": "ok"})


if __name__ == "__main__":
    os.makedirs(DATA_DIR, exist_ok=True)
    if not os.path.exists(STATE_FILE):
        save_state(_default_state())
    print("\n🏀  Capture Pool Best Bets  →  http://localhost:5000\n")
    app.run(debug=True, port=5000)

"""
Capture Pool EV Model
---------------------
Pool rules:
  - Each player is assigned N teams at the start.
  - Every round, each of your teams plays its scheduled bracket game.
  - Your team covers as FAVORITE  → you KEEP that team next round.
  - Your team covers as UNDERDOG  → you CAPTURE the FAVORITE
      (the team that actually won and advances in the tournament).
      Special case: upset (underdog wins outright) → you keep YOUR team
      (they ARE the winner who advances).
  - Your team does NOT cover → that slot is ELIMINATED.

Spread modeled with σ=11 pts (college basketball historical std dev).
"""

from scipy import stats

# ── Historical seed priors ────────────────────────────────────────────────────
# P(team reaches each round) — 40-year NCAA historical averages
SEED_ROUND_PROBS = {
    1:  {"R32": 0.993, "S16": 0.854, "E8": 0.537, "F4": 0.396, "NCG": 0.220, "Win": 0.180},
    2:  {"R32": 0.947, "S16": 0.708, "E8": 0.458, "F4": 0.275, "NCG": 0.138, "Win": 0.090},
    3:  {"R32": 0.854, "S16": 0.563, "E8": 0.330, "F4": 0.183, "NCG": 0.080, "Win": 0.050},
    4:  {"R32": 0.793, "S16": 0.469, "E8": 0.244, "F4": 0.128, "NCG": 0.051, "Win": 0.030},
    5:  {"R32": 0.642, "S16": 0.356, "E8": 0.179, "F4": 0.079, "NCG": 0.028, "Win": 0.015},
    6:  {"R32": 0.631, "S16": 0.348, "E8": 0.162, "F4": 0.068, "NCG": 0.026, "Win": 0.014},
    7:  {"R32": 0.607, "S16": 0.299, "E8": 0.136, "F4": 0.056, "NCG": 0.019, "Win": 0.010},
    8:  {"R32": 0.493, "S16": 0.218, "E8": 0.099, "F4": 0.039, "NCG": 0.013, "Win": 0.006},
    9:  {"R32": 0.507, "S16": 0.226, "E8": 0.103, "F4": 0.041, "NCG": 0.014, "Win": 0.006},
    10: {"R32": 0.393, "S16": 0.183, "E8": 0.088, "F4": 0.034, "NCG": 0.010, "Win": 0.005},
    11: {"R32": 0.369, "S16": 0.173, "E8": 0.079, "F4": 0.030, "NCG": 0.009, "Win": 0.004},
    12: {"R32": 0.358, "S16": 0.151, "E8": 0.059, "F4": 0.021, "NCG": 0.005, "Win": 0.002},
    13: {"R32": 0.207, "S16": 0.076, "E8": 0.026, "F4": 0.008, "NCG": 0.002, "Win": 0.001},
    14: {"R32": 0.147, "S16": 0.049, "E8": 0.015, "F4": 0.004, "NCG": 0.001, "Win": 0.0005},
    15: {"R32": 0.058, "S16": 0.016, "E8": 0.004, "F4": 0.001, "NCG": 0.0002, "Win": 0.0001},
    16: {"R32": 0.012, "S16": 0.003, "E8": 0.001, "F4": 0.0002, "NCG": 0.00005, "Win": 0.00002},
}

ROUND_ORDER  = ["R64", "R32", "S16", "E8", "F4", "NCG", "Win"]
ROUND_LABELS = {
    "R64": "Round of 64",  "R32": "Round of 32",
    "S16": "Sweet 16",     "E8":  "Elite Eight",
    "F4":  "Final Four",   "NCG": "Championship", "Win": "Champion"
}

# Conditional round keys: given a team is alive entering a round, which key to condition on
ENTERING_ROUND_SURVIVAL = {
    "R64": None,   # starts here
    "R32": "R32",  # survived to R32 means they won R64
    "S16": "S16",
    "E8":  "E8",
    "F4":  "F4",
    "NCG": "NCG",
}

SIGMA = 11.0  # points std dev for college basketball


# ── Core probability math ─────────────────────────────────────────────────────

def _cdf(x, mu):
    return stats.norm.cdf(x, loc=mu, scale=SIGMA)


def spread_probabilities(my_team_spread: float) -> dict:
    """
    my_team_spread < 0  → my team is the FAVORITE (e.g. -5.5)
    my_team_spread > 0  → my team is the UNDERDOG  (e.g. +7)
    my_team_spread == 0 → pick'em

    Returns:
      p_my_team_covers   — P(my team covers the spread)
      p_my_team_wins     — P(my team wins the actual game)
      p_i_am_favorite    — True if spread < 0

      Scenario probs (mutually exclusive, sum to ~1):
        p_keep_my_team   — cover as fav (my team wins AND covers)
        p_capture_fav    — cover as dog AND fav still wins the game
        p_upset_keep_me  — cover as dog AND my team wins outright (upset)
        p_no_cover       — my team does not cover (slot eliminated)
    """
    expected_margin = -my_team_spread  # positive = my team expected to win by this many
    i_am_fav = my_team_spread <= 0

    # P(my team covers): margin > -my_team_spread = expected_margin → cdf(expected_margin) ≈ 0.5
    p_my_covers = 1.0 - _cdf(expected_margin, expected_margin)   # ≈ 0.50

    # P(my team wins outright)
    p_my_wins = 1.0 - _cdf(0, expected_margin)

    # Opponent is whoever wins in the end
    p_opp_wins = 1.0 - p_my_wins

    if i_am_fav:
        # Cover as favorite: I win AND I cover (my margin > expected_margin)
        p_keep_my_team  = p_my_covers          # I covered → I'm the winner
        p_capture_fav   = 0.0                  # N/A — I AM the favorite
        p_upset_keep_me = 0.0                  # N/A — upsets don't apply here
        p_no_cover      = 1.0 - p_my_covers    # didn't cover → slot gone
    else:
        # I am the underdog
        # Scenario A: I cover AND favorite wins the game → I capture the favorite
        #   Capture: opponent wins but by LESS than the spread
        #   margin is between expected_margin (= -spread) and 0
        #   e.g., spread=+6.5 → expected_margin=-6.5 → capture when -6.5 < margin < 0
        p_capture_fav   = max(0.0, _cdf(0, expected_margin) - _cdf(expected_margin, expected_margin))

        # Scenario B: I cover AND I win outright (upset) → I keep myself (I'm the winner)
        #   margin > 0 means I won outright, which always means I covered (margin > 0 > expected_margin)
        p_upset_keep_me = p_my_wins

        p_keep_my_team  = 0.0                  # can't "keep" as favorite if I'm the dog
        p_no_cover      = 1.0 - p_my_covers    # P(I didn't cover at all)

    # Sanity normalize
    total = p_keep_my_team + p_capture_fav + p_upset_keep_me + p_no_cover
    if abs(total - 1.0) > 0.01:
        # floating point rounding — re-derive no_cover
        p_no_cover = max(0.0, 1.0 - p_keep_my_team - p_capture_fav - p_upset_keep_me)

    return {
        "i_am_fav":        i_am_fav,
        "p_my_covers":     round(p_my_covers,    4),
        "p_my_wins":       round(p_my_wins,       4),
        "p_opp_wins":      round(p_opp_wins,      4),
        # scenarios
        "p_keep_my_team":  round(p_keep_my_team,  4),
        "p_capture_fav":   round(p_capture_fav,   4),
        "p_upset_keep_me": round(p_upset_keep_me, 4),
        "p_no_cover":      round(p_no_cover,       4),
    }


# ── Team value ────────────────────────────────────────────────────────────────

def _seed(team):
    s = int(team.get("seed", 8))
    return max(1, min(16, s))


def _round_probs(team):
    """Return round-by-round advancement probabilities for a team."""
    if team.get("custom_win_prob") is not None:
        seed    = _seed(team)
        base    = SEED_ROUND_PROBS[seed]
        base_wp = base["Win"] or 1e-6
        scale   = float(team["custom_win_prob"]) / base_wp
        return {k: min(1.0, v * scale) for k, v in base.items()}
    return SEED_ROUND_PROBS[_seed(team)]


def team_value(team: dict, current_round_key: str, pool_info: dict) -> dict:
    """
    Expected monetary value of holding this team RIGHT NOW
    (conditional on them being alive entering current_round_key).

    EV = P(win | alive now) × prize1 / pool_size
       + P(reach NCG | alive) × prize2 × 0.35 / pool_size
       + P(reach F4  | alive) × prize3 × 0.20 / pool_size
       + P(reach E8  | alive) × prize3 × 0.05 / pool_size
    """
    prizes    = pool_info.get("prizes", [14000, 7000, 1500])
    pool_size = max(1, pool_info.get("pool_size", 20))
    rp        = _round_probs(team)

    # Survival probability to condition on
    survival = rp.get(current_round_key, 1.0) if current_round_key in rp else 1.0
    if survival <= 0:
        survival = 1e-6

    def cond(key):
        return min(1.0, rp.get(key, 0.0) / survival)

    p_win = cond("Win")
    p_ncg = cond("NCG")
    p_f4  = cond("F4")
    p_e8  = cond("E8")

    ev = (
        p_win * prizes[0]         / pool_size +
        p_ncg * prizes[1] * 0.35  / pool_size +
        p_f4  * prizes[2] * 0.20  / pool_size +
        p_e8  * prizes[2] * 0.05  / pool_size
    )

    return {
        "name":           team["name"],
        "seed":           _seed(team),
        "p_win_champ":    round(p_win, 4),
        "p_reach_ncg":    round(p_ncg, 4),
        "p_reach_f4":     round(p_f4,  4),
        "p_reach_e8":     round(p_e8,  4),
        "ev":             round(ev,     2),
    }


# ── Team matchup analysis (main output) ───────────────────────────────────────

def analyze_team_matchup(my_team: dict, opponent: dict, my_team_spread: float,
                         current_round_key: str, pool_info: dict) -> dict:
    """
    Full analysis of what happens when one of YOUR teams plays this round.

    my_team_spread: from MY team's perspective.
        Negative → my team is the favorite.
        Positive → my team is the underdog.

    Returns dict with:
      - scenario probabilities
      - EV for each outcome
      - expected slot EV (probability-weighted)
      - recommendation text
    """
    sp       = spread_probabilities(my_team_spread)
    my_val   = team_value(my_team,  current_round_key, pool_info)
    opp_val  = team_value(opponent, current_round_key, pool_info)

    # Next-round key (for value of teams AFTER they survive this round)
    next_round = _next_round(current_round_key)
    my_val_next  = team_value(my_team,  next_round, pool_info) if next_round else {"ev": 0.0}
    opp_val_next = team_value(opponent, next_round, pool_info) if next_round else {"ev": 0.0}

    # ── EV per scenario ──────────────────────────────────────────────────────
    # Scenario 1: keep my team (I'm fav and covered)
    ev_keep   = sp["p_keep_my_team"]  * my_val_next["ev"]

    # Scenario 2: capture the favorite (I'm dog, fav won but I covered)
    #   I capture the OPPONENT (who is the favorite and won)
    ev_capture = sp["p_capture_fav"]  * opp_val_next["ev"]

    # Scenario 3: upset — I win outright, I keep myself
    ev_upset  = sp["p_upset_keep_me"] * my_val_next["ev"]

    # Scenario 4: didn't cover — slot gone
    ev_no_cover = 0.0

    slot_ev = round(ev_keep + ev_capture + ev_upset + ev_no_cover, 2)

    # ── Human-readable role labels ───────────────────────────────────────────
    abs_spread = abs(my_team_spread)
    if sp["i_am_fav"]:
        role_label = f"{my_team['name']} is the -{abs_spread} FAVORITE"
        cover_outcome = f"Cover → Keep {my_team['name']} (${my_val_next['ev']:.0f} EV)"
        miss_outcome  = f"Don't cover → Slot eliminated"
    else:
        role_label = f"{my_team['name']} is the +{abs_spread} UNDERDOG"
        cover_outcome = (
            f"Cover + fav wins ({sp['p_capture_fav']*100:.1f}%) "
            f"→ Capture {opponent['name']} (${opp_val_next['ev']:.0f} EV)  |  "
            f"Upset ({sp['p_upset_keep_me']*100:.1f}%) → Keep {my_team['name']} (${my_val_next['ev']:.0f} EV)"
        )
        miss_outcome = f"Don't cover → Slot eliminated"

    # ── Upside / downside framing ─────────────────────────────────────────────
    if sp["i_am_fav"]:
        best_case_ev  = my_val_next["ev"]
        best_case_pct = sp["p_keep_my_team"] * 100
        best_case_lbl = f"Keep {my_team['name']}"
    else:
        if opp_val_next["ev"] >= my_val_next["ev"]:
            best_case_ev  = opp_val_next["ev"]
            best_case_pct = sp["p_capture_fav"] * 100
            best_case_lbl = f"Capture {opponent['name']}"
        else:
            best_case_ev  = my_val_next["ev"]
            best_case_pct = sp["p_upset_keep_me"] * 100
            best_case_lbl = f"Keep {my_team['name']} (upset)"

    # ── Insight text ──────────────────────────────────────────────────────────
    if sp["i_am_fav"]:
        insight = (
            f"{my_team['name']} is favored by {abs_spread} pts. "
            f"~50% chance to cover and keep them (EV ${my_val_next['ev']:.0f}). "
            f"If they don't cover, this slot is gone."
        )
    else:
        upgrade = opp_val_next["ev"] > my_val_next["ev"]
        if upgrade:
            insight = (
                f"{my_team['name']} is a +{abs_spread} underdog. "
                f"If they cover ({sp['p_my_covers']*100:.0f}% chance), "
                f"you're most likely capturing {opponent['name']} "
                f"(${opp_val_next['ev']:.0f} EV vs your current ${my_val_next['ev']:.0f}). "
                f"This is an UPGRADE opportunity."
            )
        else:
            insight = (
                f"{my_team['name']} is a +{abs_spread} underdog. "
                f"Covering gives you the {opponent['name']} (usually), "
                f"but your own team has similar or better long-term value."
            )

    return {
        "my_team":       {**my_team,   **my_val},
        "opponent":      {**opponent,  **opp_val},
        "spread":        my_team_spread,
        "abs_spread":    abs_spread,
        "role_label":    role_label,
        "i_am_fav":      sp["i_am_fav"],
        "probs":         sp,
        "ev_scenarios": {
            "keep":    round(ev_keep,    2),
            "capture": round(ev_capture, 2),
            "upset":   round(ev_upset,   2),
            "no_cover": 0.0,
        },
        "slot_ev":       slot_ev,
        "cover_outcome": cover_outcome,
        "miss_outcome":  miss_outcome,
        "best_case_ev":  round(best_case_ev,  2),
        "best_case_pct": round(best_case_pct, 1),
        "best_case_lbl": best_case_lbl,
        "insight":       insight,
        "my_val_next":   my_val_next,
        "opp_val_next":  opp_val_next,
    }


def analyze_all_matchups(matchups: list, current_round_key: str, pool_info: dict) -> list:
    """Analyze all team matchups, sorted by slot EV descending."""
    results = []
    for m in matchups:
        my_team  = m.get("my_team", {})
        opponent = m.get("opponent", {})
        spread   = float(m.get("spread", 0))
        if not my_team.get("name") or not opponent.get("name"):
            continue
        r = analyze_team_matchup(my_team, opponent, spread, current_round_key, pool_info)
        r["matchup_id"] = m.get("matchup_id", "")
        results.append(r)
    results.sort(key=lambda r: r["slot_ev"], reverse=True)
    return results


def portfolio_summary(portfolio: list, current_round_key: str, pool_info: dict) -> dict:
    prizes    = pool_info.get("prizes", [14000, 7000, 1500])
    pool_size = max(1, pool_info.get("pool_size", 20))
    total_ev  = 0.0
    details   = []
    for team in portfolio:
        tv = team_value(team, current_round_key, pool_info)
        total_ev += tv["ev"]
        details.append(tv)

    total_win_prob = sum(t["p_win_champ"] for t in details)

    return {
        "teams":            details,
        "total_ev":         round(total_ev,       2),
        "total_win_prob":   round(total_win_prob,  4),
        "entry_fee":        pool_info.get("entry_fee", 1500),
        "prizes":           prizes,
        "pool_size":        pool_size,
        "current_round":    ROUND_LABELS.get(current_round_key, current_round_key),
    }


def _next_round(current_round_key: str) -> str:
    idx = ROUND_ORDER.index(current_round_key) if current_round_key in ROUND_ORDER else 0
    if idx + 1 < len(ROUND_ORDER):
        return ROUND_ORDER[idx + 1]
    return current_round_key


# ── Position value (for hedging — NOT divided by pool_size) ───────────────────

def position_value(team: dict, round_key: str, prizes: list) -> float:
    """
    Raw expected prize money from holding this team in the pool.
    In a capture pool each team belongs to exactly one player,
    so P(you win) = P(your team wins championship).

    Returns dollar value (not divided by pool_size).
    """
    rp       = _round_probs(team)
    survival = rp.get(round_key, 1.0) or 1e-6

    p_win = min(1.0, rp.get("Win", 0) / survival)
    p_ncg = min(1.0, rp.get("NCG", 0) / survival)
    p_f4  = min(1.0, rp.get("F4",  0) / survival)

    # Model: champion → 1st prize, NCG loser → ~50% shot at 2nd, F4 → ~30% shot at 3rd
    ev = (
        p_win                * prizes[0] +
        max(0, p_ncg - p_win) * prizes[1] * 0.50 +
        max(0, p_f4 - p_ncg)  * prizes[2] * 0.30
    )
    return round(max(0, ev), 2)


# ── Hedge strategy calculator ─────────────────────────────────────────────────

def calculate_hedge_strategy(matchups_analysis: list, pool_info: dict,
                             hedge_pct: float = 1.0,
                             odds: int = -110) -> dict:
    """
    Calculate optimal hedging bets for all matchups.

    Parameters
    ----------
    matchups_analysis : list
        Output from analyze_all_matchups().
    pool_info : dict
        Pool settings including entry_fee, prizes, pool_size.
    hedge_pct : float  (0.0 – 1.0)
        0 = no hedge, 1 = full hedge (equalize all outcomes).
    odds : int
        American odds for hedge bets (default -110).

    Returns
    -------
    dict with scenarios, hedge_bets, and summary.
    """
    entry_fee = pool_info.get("entry_fee", 1500)
    prizes    = pool_info.get("prizes", [14000, 7000, 1500])
    current_round = pool_info.get("current_round", "R32")
    next_round    = _next_round(current_round)
    n = len(matchups_analysis)

    # Payout ratio from American odds
    if odds < 0:
        payout_ratio = 100.0 / abs(odds)   # -110 → 0.909
    else:
        payout_ratio = odds / 100.0         # +150 → 1.5

    # ── Build 2^N scenario matrix ─────────────────────────────────────────────
    # For each combination of cover/miss across all games,
    # compute the portfolio's total position value.
    scenarios = []
    for mask in range(2 ** n):
        games_detail = []
        portfolio_val = 0.0

        for i, ma in enumerate(matchups_analysis):
            covers = bool(mask & (1 << i))
            my_team  = ma["my_team"]
            opponent = ma["opponent"]
            sp       = ma["probs"]

            if covers:
                if ma["i_am_fav"]:
                    # Favorite covers → keep my team
                    slot_val = position_value(my_team, next_round, prizes)
                    result   = f"Keep {my_team['name']}"
                    team_kept = my_team["name"]
                else:
                    # Underdog covers → weighted capture/upset
                    p_cap = sp["p_capture_fav"]
                    p_ups = sp["p_upset_keep_me"]
                    p_tot = p_cap + p_ups or 1e-6
                    opp_pv = position_value(opponent, next_round, prizes)
                    my_pv  = position_value(my_team,  next_round, prizes)
                    slot_val = (p_cap * opp_pv + p_ups * my_pv) / p_tot
                    if p_cap >= p_ups:
                        result   = f"Capture {opponent['name']}"
                        team_kept = opponent["name"]
                    else:
                        result   = f"Keep {my_team['name']} (upset)"
                        team_kept = my_team["name"]

                portfolio_val += slot_val
            else:
                slot_val  = 0.0
                result    = "Eliminated"
                team_kept = None

            games_detail.append({
                "team":      my_team["name"],
                "covers":    covers,
                "result":    result,
                "team_kept": team_kept,
                "slot_val":  round(slot_val, 2),
            })

        # Probability of this exact scenario (each game ≈ 50/50)
        p_scenario = 1.0
        for i, ma in enumerate(matchups_analysis):
            covers = bool(mask & (1 << i))
            if covers:
                p_scenario *= ma["probs"]["p_my_covers"]
            else:
                p_scenario *= ma["probs"]["p_no_cover"]

        scenarios.append({
            "mask":           mask,
            "games":          games_detail,
            "portfolio_val":  round(portfolio_val, 2),
            "net_unhedged":   round(portfolio_val - entry_fee, 2),
            "probability":    round(p_scenario, 4),
        })

    # ── Calculate optimal hedge bet amounts ──────────────────────────────────
    # Marginal value of game i covering (averaged over all other game outcomes):
    #   mv_i = E[ V(covers_i=True) - V(covers_i=False) ]
    # Optimal full-hedge bet: h_i = mv_i / (1 + payout_ratio)

    marginal_values = []
    for i in range(n):
        # Average value when game i covers vs doesn't, over all other games
        val_if_covers = 0.0
        val_if_misses = 0.0
        count = 0
        for mask in range(2 ** n):
            # Only look at the dimension of game i
            partner_mask = mask & ~(1 << i)  # other games' state
            if mask & (1 << i):
                val_if_covers += scenarios[mask]["portfolio_val"]
            else:
                val_if_misses += scenarios[mask]["portfolio_val"]
            count += 1
        num_partners = 2 ** (n - 1)
        mv = (val_if_covers - val_if_misses) / num_partners
        marginal_values.append(round(mv, 2))

    hedge_bets = []
    for i, ma in enumerate(matchups_analysis):
        mv = marginal_values[i]
        h_full = max(0.0, mv / (1.0 + payout_ratio))
        h = h_full * hedge_pct

        # Hedge bet direction: bet AGAINST your pool interest
        if ma["i_am_fav"]:
            # Pool wants my team (favorite) to cover → hedge by betting the OPPONENT (underdog)
            hedge_team = ma["opponent"]["name"]
            hedge_line = f"{ma['opponent']['name']} +{ma['abs_spread']}"
        else:
            # Pool wants my team (underdog) to cover → hedge by betting the OPPONENT (favorite)
            hedge_team = ma["opponent"]["name"]
            hedge_line = f"{ma['opponent']['name']} -{ma['abs_spread']}"

        hedge_bets.append({
            "game_label":     f"{ma['my_team']['name']} vs {ma['opponent']['name']}",
            "my_team":        ma["my_team"]["name"],
            "hedge_team":     hedge_team,
            "hedge_line":     hedge_line,
            "bet_amount":     round(h, 2),
            "potential_win":  round(h * payout_ratio, 2),
            "full_bet":       round(h_full, 2),
            "marginal_value": mv,
        })

    # ── Calculate hedged P&L for each scenario ──────────────────────────────
    for s in scenarios:
        hedge_pnl = 0.0
        for i in range(n):
            h = hedge_bets[i]["bet_amount"]
            if s["games"][i]["covers"]:
                # My team covered → pool good, hedge bet LOST
                hedge_pnl -= h
            else:
                # My team didn't cover → pool bad, hedge bet WON
                hedge_pnl += h * payout_ratio
        s["hedge_pnl"]  = round(hedge_pnl, 2)
        s["net_hedged"]  = round(s["portfolio_val"] - entry_fee + hedge_pnl, 2)

    total_outlay = round(sum(hb["bet_amount"] for hb in hedge_bets), 2)

    # ── Summary stats ────────────────────────────────────────────────────────
    best_unhedged  = max(s["net_unhedged"]  for s in scenarios)
    worst_unhedged = min(s["net_unhedged"]  for s in scenarios)
    best_hedged    = max(s["net_hedged"]    for s in scenarios)
    worst_hedged   = min(s["net_hedged"]    for s in scenarios)
    ev_unhedged    = sum(s["net_unhedged"] * s["probability"] for s in scenarios)
    ev_hedged      = sum(s["net_hedged"]   * s["probability"] for s in scenarios)

    return {
        "scenarios":       scenarios,
        "hedge_bets":      hedge_bets,
        "total_outlay":    total_outlay,
        "payout_ratio":    round(payout_ratio, 4),
        "odds":            odds,
        "hedge_pct":       hedge_pct,
        "entry_fee":       entry_fee,
        "summary": {
            "best_unhedged":  round(best_unhedged,  2),
            "worst_unhedged": round(worst_unhedged,  2),
            "best_hedged":    round(best_hedged,     2),
            "worst_hedged":   round(worst_hedged,    2),
            "ev_unhedged":    round(ev_unhedged,     2),
            "ev_hedged":      round(ev_hedged,       2),
        },
    }

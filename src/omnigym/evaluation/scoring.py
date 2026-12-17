"""Three-valued score derivation for a single evaluated episode."""

METRICS = ("task_success", "final_intent_correct", "interaction_correct")
COMMON = ("required_response_fulfillment", "ordinary_turn_nonoverlap")


def boolean(value):
    if value is not None and type(value) is not bool:
        raise ValueError(f"Expected a Boolean or null, received {value!r}")
    return value


def conjunction(values):
    values = [boolean(v) for v in values]
    if False in values:
        return False
    if not values or None in values:
        return None
    return True


def derive_scores(technical, intent, common, checks):
    """`checks` contains applicable and unresolved checks, excluding explicit N/As."""
    primitive = {key: boolean(common[key]) for key in COMMON}
    common_score = conjunction(primitive.values())
    scenario = conjunction(checks.values())
    interaction = conjunction([common_score, scenario]) if checks else common_score
    return {
        "technical_completed": boolean(technical),
        "final_intent_correct": boolean(intent), **primitive, "scenario_checks": checks,
        "scenario_interaction_status": "applicable" if checks else "not_applicable",
        "scenario_interaction_correct": scenario, "common_interaction_correct": common_score,
        "interaction_correct": interaction, "task_success": conjunction([technical, intent, interaction]),
    }

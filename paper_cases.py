"""Configurations used in the final manuscript (excludes discarded studies)."""
from engine import cases
PAPER_CASES = ('proposed', 'minimum_cost', 'posted_4h', 'posted_24h', 'limited_1', 'limited_2', 'limited_3', 'floor_clip', 'floor_clip_limited', 'floor_none', 'floor_none_limited', 'bess_50', 'bess_150', 'bess_200', 'step_0.025', 'step_0.1', 'equal_step_0.025', 'equal_step_0.05', 'equal_step_0.1', 'demand_0.65_full', 'demand_0.65_limited', 'demand_1.35_full', 'demand_1.35_limited', 'demand_1.65_full', 'demand_1.65_limited', 'long_proposed', 'long_limited')
def selected_cases():
    result = [c for c in cases() if c.name in PAPER_CASES]
    assert set(c.name for c in result) == set(PAPER_CASES)
    return result

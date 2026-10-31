"""Predeclared exploratory paired estimators; no independent-incident fallback."""
from collections import defaultdict
import math
import random

BOOTSTRAP_SEED = 731029
BOOTSTRAP_REPLICATES = 10000

LIMITATIONS = [
    'Exact McNemar assumes independent discordant incident pairs; related variations violate this assumption. '
    'Its p-value is exploratory and is not a family-adjusted significance test.',
    'The family percentile bootstrap assumes exchangeable independent families and preserves dependence within families. '
    'Only 15 families in each validation/test split limit interval precision and coverage.',
    'A degenerate empirical interval (including zero discordance) does not establish absence of uncertainty in a population.',
    'Single training-seed exploratory pilot; no evidence of repeatability across training seeds.',
    'Synthetic policy-derived preferred calls; no independent expert or real-world validation.',
    'Prior dataset-author review included two frozen-test incidents (INC-249 and INC-264).',
]


def paired_uncertainty(paired: list[dict], *, seed: int = BOOTSTRAP_SEED,
                       replicates: int = BOOTSTRAP_REPLICATES) -> dict:
    """Two-sided exact binomial McNemar and family-cluster percentile interval.

    Sample F families with replacement per replicate, retaining both arms and
    every one of the five variations. Quantiles use linear interpolation at
    (B - 1) * q, q in {0.025, 0.975}; effects are tuned minus base in pp.
    """
    if type(seed) is not int or type(replicates) is not int or replicates < 100:
        raise ValueError('bootstrap requires integer seed and at least 100 replicates')
    groups = defaultdict(list)
    for row in paired:
        family = row['family_id']
        if not isinstance(family, str) or not family:
            raise ValueError('complete family metadata required')
        groups[family].append(int(row['finetuned_correct']) - int(row['baseline_correct']))
    if not groups or any(len(values) != 5 for values in groups.values()):
        raise ValueError('family clustering requires all five variations per family')
    corrected = sum(r['category'] == 'corrected' for r in paired)
    regressed = sum(r['category'] == 'regressed' for r in paired)
    discordant = corrected + regressed
    # Integer arithmetic keeps the exact binomial tail stable for bounded data.
    p_value = min(1.0, 2 * sum(math.comb(discordant, k) for k in range(min(corrected, regressed) + 1)) / 2**discordant)
    rng = random.Random(seed)
    family_sums = [sum(groups[name]) for name in sorted(groups)]
    distribution = sorted(100 * sum(rng.choice(family_sums) for _ in family_sums) / len(paired)
                          for _ in range(replicates))
    def quantile(q):
        position = (replicates - 1) * q
        lower = math.floor(position)
        upper = math.ceil(position)
        return distribution[lower] + (distribution[upper] - distribution[lower]) * (position - lower)
    return dict(mcnemar=dict(test='exact two-sided McNemar (binomial p=0.5)', corrected=corrected,
                            regressed=regressed, discordant=discordant, p_value=p_value,
                            interpretation='exploratory, not family-adjusted'),
                confidence_level=0.95, confidence_interval_pp=[quantile(0.025), quantile(0.975)],
                estimator='paired family-cluster percentile bootstrap', seed=seed, replicates=replicates,
                quantile_definition='linear interpolation at (replicates - 1) * q',
                random_generator='Python random.Random (MT19937), sorted family IDs',
                family_count=len(groups), family_clustering_policy='resample F whole families with replacement; both arms and all five incidents retained',
                assumptions_and_limitations=LIMITATIONS)

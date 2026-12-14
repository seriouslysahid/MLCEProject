"""Label normalisation for the corrected CIC-IDS2017 release."""

import pandas as pd

BENIGN = 'BENIGN'
ATTEMPTED = ' - Attempted'
OTHER = 'Other'

FAMILIES = (
    ('DDoS', 'DDoS'),
    ('DoS ', 'DoS'),
    ('PortScan', 'PortScan'),
    ('Web Attack', 'WebAttack'),
    ('FTP-Patator', 'BruteForce'),
    ('SSH-Patator', 'BruteForce'),
    ('Bot', 'Bot'),
    ('Infiltration', 'Infiltration'),
    ('Heartbleed', 'Heartbleed'),
)


def is_benign(labels: pd.Series) -> pd.Series:
    """Mark plain benign labels and attempted flows as benign.

    Engelen et al. relabel ``X - Attempted`` flows as benign in their
    evaluation, because the attack payload never reached the target.
    """
    plain = labels.eq(BENIGN)
    attempted = labels.str.endswith(ATTEMPTED, na=False)
    return plain | attempted


def to_binary(labels: pd.Series) -> pd.Series:
    """Map every label to 0 for benign and 1 for attack."""
    return (~is_benign(labels)).astype('int8')


def attack_family(label: str) -> str:
    """Collapse a fine grained label into its attack family.

    Attempted flows are benign by the project convention, so they carry the
    BENIGN family even when the raw label names an attack.
    """
    if label == BENIGN or label.endswith(ATTEMPTED):
        return BENIGN
    name = label
    for prefix, family in FAMILIES:
        if name.startswith(prefix):
            return family
    return OTHER


def with_targets(frame: pd.DataFrame) -> pd.DataFrame:
    """Add binary and family columns next to the raw label."""
    enriched = frame.copy()
    enriched['attack'] = to_binary(frame['Label'])
    enriched['family'] = frame['Label'].map(attack_family)
    return enriched

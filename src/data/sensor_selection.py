"""Auswahl von Sensoren nach Gebäudenutzung (location_usage aus den OpenMeter-Metadaten)."""
from pathlib import Path

import pandas as pd

METADATA_PATH = Path("data/raw/openmeter/meta_data/meta_data_all_sensors.csv")


def sensors_with_usage(location_usage: list[str], metadata_path: Path = METADATA_PATH) -> set[str]:
    """
    IDs aller Sensoren, deren location_usage in der Liste enthalten ist (z.B. ["Haushalt"]).
    Enger als die Kategorie "Wohnen", die auch Mehrfamilienhäuser und Unterkünfte enthält.
    """
    metadata = pd.read_csv(metadata_path, usecols=["id", "location_usage"])
    unknown = set(location_usage) - set(metadata["location_usage"].dropna())
    if unknown:
        raise ValueError(f"location_usage {sorted(unknown)} kommt in {metadata_path} nicht vor.")
    return set(metadata.loc[metadata["location_usage"].isin(location_usage), "id"])

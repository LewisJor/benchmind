"""Data ingestion clients for NHL data sources."""

from benchmind.ingestion.big_data_cup import BigDataCupClient
from benchmind.ingestion.edge_stats import EdgeStatsClient
from benchmind.ingestion.moneypuck import MoneyPuckClient
from benchmind.ingestion.natural_stat_trick import NaturalStatTrickClient
from benchmind.ingestion.nhl_api import NHLApiClient

__all__ = [
    "BigDataCupClient",
    "EdgeStatsClient",
    "MoneyPuckClient",
    "NaturalStatTrickClient",
    "NHLApiClient",
]

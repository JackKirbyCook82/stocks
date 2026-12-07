# -*- coding: utf-8 -*-
"""
Created on Sun Jul 5 2026
@name:   Stock Objects
@author: Jack Kirby Cook
@file:   stocks/__init__.py

"""

import pandas as pd

from finance.variables import Collection, Variables
from finance.console import LoggingDecorators
from support.equations import DataframeEquation
from support.mixins import LoggingMixin
from support.pipeline import Pipelines

__version__ = "1.0.0"
__author__ = "Jack Kirby Cook"
__all__ = ["StockCalculator"]
__copyright__ = "Copyright 2026, Jack Kirby Cook"
__license__ = "MIT License"


class StockCalculator(DataframeEquation, LoggingMixin):
    @Pipelines.Function(locator=0)
    @LoggingDecorators.Function(Collection[Variables.Ticker], title="Calculated")
    def __call__(self, stocks, /, **kwargs):
        if stocks is None: return None
        assert isinstance(stocks, pd.DataFrame)
        if stocks.empty: return None
        calculated = self.execute(stocks, **kwargs)
        stocks = pd.concat([stocks, calculated], axis=1)
        return stocks


class MarketCalculator(DataframeEquation, LoggingMixin, variables=["mean", "median", "gap"]):
    mean = lambda bid, ask, supply, demand: ((bid * demand) + (ask * supply)) / max(demand + supply).clip(lower=1e-10)
    median = lambda bid, ask: (bid + ask) / 2
    gap = lambda bid, ask: ask - bid




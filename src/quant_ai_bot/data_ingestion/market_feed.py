import os
from datetime import UTC, datetime, timedelta
from decimal import Decimal

import pandas as pd
from alpaca.data.enums import DataFeed
from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.requests import StockBarsRequest, StockLatestQuoteRequest
from alpaca.data.timeframe import TimeFrame, TimeFrameUnit

# from dotenv import load_dotenv

# load_dotenv()


class AlpacaMarketFeed:
    """Fetches intraday OHLCV bars and latest bid/ask spread from Alpaca."""

    def __init__(
        self,
        *,
        api_key: str | None = None,
        secret_key: str | None = None,
        feed: DataFeed = DataFeed.IEX,  # Free tier uses IEX; paid SIP plan can use DataFeed.SIP
    ) -> None:
        key = api_key or os.environ.get("APCA_API_KEY_ID")
        secret = secret_key or os.environ.get("APCA_API_SECRET_KEY")
        if not key or not secret:
            raise OSError("Missing APCA_API_KEY_ID or APCA_API_SECRET_KEY")

        self.feed = feed
        self.client = StockHistoricalDataClient(api_key=key, secret_key=secret)

    def get_intraday_bars(
        self,
        ticker: str,
        *,
        minutes_per_bar: int = 1,
        lookback_minutes: int = 180,
    ) -> pd.DataFrame:
        """Return UTC-indexed DataFrame with ['open', 'high', 'low', 'close', 'volume']."""
        symbol = ticker.strip().upper()
        end_dt = datetime.now(UTC)
        start_dt = end_dt - timedelta(minutes=lookback_minutes)

        req = StockBarsRequest(
            symbol_or_symbols=symbol,
            timeframe=TimeFrame(minutes_per_bar, TimeFrameUnit.Minute),
            start=start_dt,
            end=end_dt,
            feed=self.feed,
        )
        bar_set = self.client.get_stock_bars(req)
        df = bar_set.df

        if df.empty:
            return pd.DataFrame(columns=["open", "high", "low", "close", "volume"])

        # MultiIndex (symbol, timestamp) -> single timestamp index
        if isinstance(df.index, pd.MultiIndex):
            df = df.xs(symbol, level="symbol")

        df.index = pd.to_datetime(df.index, utc=True)
        df = df.sort_index()
        return df[["open", "high", "low", "close", "volume"]].copy()

    def get_spread_bps(self, ticker: str) -> Decimal:
        """Compute current bid-ask spread in basis points (1 bps = 0.01%)."""
        symbol = ticker.strip().upper()
        req = StockLatestQuoteRequest(symbol_or_symbols=symbol, feed=self.feed)
        quotes = self.client.get_stock_latest_quote(req)
        quote = quotes.get(symbol)
        if quote is None:
            return Decimal("999.0")

        bid = Decimal(str(quote.bid_price or 0))
        ask = Decimal(str(quote.ask_price or 0))
        if bid <= Decimal("0") or ask <= Decimal("0") or ask < bid:
            return Decimal("999.0")

        mid = (bid + ask) / Decimal("2")
        spread_bps = ((ask - bid) / mid) * Decimal("10000")
        return spread_bps.quantize(Decimal("0.01"))

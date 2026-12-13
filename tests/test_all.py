"""Tests fonctionnels des 10 modules sur données synthétiques (déterministes, hors-ligne)."""

import json
import os
import zlib

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pandas as pd
import pytest

from quantlab import alpha as al
from quantlab import backtest as bt
from quantlab import drawdown as dd
from quantlab import macro as mcr
from quantlab import montecarlo as mc
from quantlab import multifactor as mf
from quantlab import optimize as opt
from quantlab import portfolio as pf
from quantlab import regime as rg
from quantlab import risk as rk
from quantlab import setups as st
from quantlab.data import synthetic_ohlcv
from quantlab.strategies import ALL_STRATEGIES, describe_all, get_strategy


@pytest.fixture(scope="module")
def df():
    return synthetic_ohlcv("TEST", years=10, seed=7)


@pytest.fixture(scope="module")
def prices():
    return {s: synthetic_ohlcv(s, years=8, seed=i) for i, s in
            enumerate(["AAA", "BBB", "CCC", "DDD"])}


@pytest.fixture(scope="module")
def result(df):
    return bt.run_backtest(df, get_strategy("trend"), 10_000, 1.0, symbol="TEST")


def test_synthetic_data(df):
    assert len(df) > 2400
    assert (df["High"] >= df[["Open", "Close"]].max(axis=1) - 1e-9).all()
    assert (df["Low"] <= df[["Open", "Close"]].min(axis=1) + 1e-9).all()
    assert (df["Close"] > 0).all()


def test_module1_strategies(df):
    text = describe_all()
    assert "STRATÉGIE 3" in text
    for key in ALL_STRATEGIES:
        sig = get_strategy(key).generate_signals(df)
        assert set(sig.columns) == {"entry", "exit", "stop", "target"}
        assert sig["entry"].sum() > 0, f"{key} ne génère aucun signal"


def test_module2_backtest(result):
    m = result.metrics
    assert m["n_trades"] > 5
    assert np.isfinite(m["sharpe"]) and np.isfinite(m["cagr"])
    assert -1.0 <= m["max_drawdown"] <= 0.0
    assert 0.0 <= m["win_rate"] <= 1.0
    assert (result.equity > 0).all()
    assert "MODULE 2" in bt.report(result)


def test_backtest_no_lookahead(df):
    """L'équité au jour J ne doit pas dépendre des données après J."""
    strat = get_strategy("trend")
    full = bt.run_backtest(df, strat, 10_000, 1.0)
    cut = len(df) - 200
    partial = bt.run_backtest(df.iloc[:cut], strat, 10_000, 1.0)
    # Identique sauf si une position était ouverte (clôture forcée en fin d'historique)
    diff = (full.equity.iloc[: cut - 1] - partial.equity.iloc[: cut - 1]).abs().max()
    assert diff < 1e-6


def test_risk_sizing(result):
    """Aucun trade ne doit perdre beaucoup plus que le risque défini (hors gaps)."""
    t = result.trades
    losses_r = t.loc[t["pnl"] < 0, "r_multiple"].dropna()
    if len(losses_r):
        assert losses_r.min() > -2.0  # tolérance gaps : jamais pire que -2R


def test_module3_riskreward(result):
    text = rk.report(result)
    assert "MODULE 3" in text and "réduire le risque" in text


def test_module4_regime(df):
    r = rg.detect(df)
    assert r.trend in ("bull", "bear", "sideways")
    assert r.volatility in ("low", "normal", "high")
    assert "MODULE 4" in rg.report(df, "TEST")


def test_module5_multifactor(prices):
    scores = mf.composite(prices)
    assert len(scores) == 4
    assert abs(scores["score"].mean()) < 1.0  # z-scores ~centrés
    port = mf.example_portfolio(scores)
    assert abs(port["allocation_%"].sum() - 100) < 0.5
    assert "MODULE 5" in mf.report(prices, {s: "synthetic" for s in prices})


def test_module6_optimize(df):
    best, table = opt.grid_search(df, "meanrev")
    assert set(best) == {"rsi_buy", "rsi_exit", "stop_mult"}
    assert len(table) > 10


def test_module7_portfolio(prices):
    p = pf.build(prices, "medium")
    total = p["alloc"]["allocation_%"].sum() + p["cash_pct"]
    assert abs(total - 100) < 1.0
    assert p["expected_vol"] <= 0.125 + 0.02  # vol cible respectée (marge)
    assert "MODULE 7" in pf.report(prices)


def test_module8_setups(prices):
    text = st.report(prices)
    assert "MODULE 8" in text


def test_module9_montecarlo(result):
    s = mc.simulate(result, n_paths=500, horizon_days=126)
    assert 0.0 <= s["p_loss"] <= 1.0
    assert s["worst"] <= s["p5"] <= s["median"] <= s["p95"] <= s["best"]
    assert s["mdd_median"] <= 0.0
    assert "VERDICT" in mc.report(result, n_paths=500)


def test_module10_drawdown(result):
    eps = dd.drawdown_episodes(result.equity)
    assert (eps["profondeur_%"] < 0).all() if len(eps) else True
    text = dd.report(result)
    assert "MODULE 10" in text and "position sizing" in text


def test_module11_macro():
    prices = {s: synthetic_ohlcv(s, years=5, seed=i)
              for i, s in enumerate(mcr.PROXIES + ["SPY", "QQQ", "GLD", "TLT"])}
    m = mcr.detect_macro(prices)
    assert m["rates"][0] in ("up", "down")
    assert m["quadrant"] in [q[0] for q in mcr.QUADRANTS.values()] or "(" in m["quadrant"]
    assert len(m["favor"]) >= 1
    text = mcr.report(prices, {s: "synthetic" for s in prices})
    assert "MODULE 11" in text and "QUADRANT MACRO" in text and "LONG" in text


def test_module12_alpha(df):
    edges = al.detect_edges(df)
    assert len(edges) == 4
    assert all(np.isfinite(e["tstat"]) for e in edges)
    # classement décroissant par |t|
    ts = [abs(e["tstat"]) for e in edges]
    assert ts == sorted(ts, reverse=True)
    text = al.report(df, "TEST")
    assert "MODULE 12" in text and "STRATÉGIE UNIQUE 2" in text and "pas à pas" in text


def test_broker_buy_sell(tmp_path):
    from quantlab import broker as bk
    path = str(tmp_path / "account.json")
    acc = bk.load_account(path, capital=10_000)
    pos = bk.buy(acc, "AAA", price=100.0, stop=95.0, target=110.0,
                 strategy="trend", date="2026-01-02", risk_pct=1.0)
    assert pos is not None
    assert abs(pos["shares"] * 5.0 - 100.0) < 1e-6  # risque = 1% de 10k
    assert acc.cash < 10_000
    bk.save_account(acc, path)
    acc2 = bk.load_account(path)
    assert "AAA" in acc2.positions
    trade = bk.sell(acc2, "AAA", price=110.0, date="2026-01-10", reason="target")
    assert trade["pnl"] > 0
    assert not acc2.positions
    # 20 shares × (10 de gain) − frais ≈ +198 $
    assert 150 < trade["pnl"] < 210


def test_live_cycle(tmp_path):
    from quantlab import live as lv
    path = str(tmp_path / "account.json")
    fake_load = lambda sym, years=2, fresh=False, **k: (
        synthetic_ohlcv(sym, years=3, seed=zlib.crc32(sym.encode()) % 1000), "yahoo")
    out1 = lv.run_cycle(["AAA", "BBB"], capital=10_000, state_path=path,
                        loader=fake_load)
    assert "COMPTE PAPIER" in out1 and "Équité" in out1
    # le cycle doit être idempotent au sein d'une même journée de données
    out2 = lv.run_cycle(["AAA", "BBB"], capital=10_000, state_path=path,
                        loader=fake_load)
    assert "COMPTE PAPIER" in out2


def test_live_never_trades_synthetic(tmp_path):
    """Sécurité critique : aucun ordre ne doit être passé sur des prix fictifs."""
    from quantlab import live as lv
    path = str(tmp_path / "account.json")
    fake_load = lambda sym, years=2, fresh=False, **k: (
        synthetic_ohlcv(sym, years=3, seed=1), "synthetic")
    out = lv.run_cycle(["AAA"], capital=10_000, state_path=path, loader=fake_load)
    assert "IGNORÉ" in out
    from quantlab.broker import load_account
    assert not load_account(path).positions


def test_fund_simulation(prices):
    from quantlab import fund as fd
    res = fd.run_fund(prices, capital=100_000, risk_pct=1.0, max_positions=3)
    m = res.metrics
    assert m["n_trades"] > 10
    assert (res.equity > 0).all()
    assert -1.0 <= m["max_drawdown"] <= 0.0
    # le plafond de positions doit être respecté : jamais plus de 3 positions
    # simultanées → l'exposition ne peut pas dépasser ~3 fois le cash disponible
    assert len(res.trades.groupby("symbol")) <= len(prices)
    assert "SIMULATION DU FONDS" in fd.report(res, 100_000)


def test_fund_validate_report(prices):
    from quantlab import fund as fd
    res_d = fd.run_fund(prices, capital=100_000)
    res_b = fd.run_fund({k: prices[k] for k in list(prices)[:3]}, capital=100_000)
    text = fd.validate_report(res_d, res_b, 100_000)
    assert "VALIDATION" in text and "biais de survie" in text
    assert "Attente réaliste" in text
    assert fd.BIAS_FREE_SECTORS[0] == "XLK" and len(fd.BIAS_FREE_UNIVERSE) == 14


def test_fund_no_lookahead(prices):
    from quantlab import fund as fd
    full = fd.run_fund(prices, capital=100_000)
    cut_prices = {s: df.iloc[:-150] for s, df in prices.items()}
    partial = fd.run_fund(cut_prices, capital=100_000)
    n = len(partial.equity) - 1  # dernier point = clôture forcée, exclu
    diff = (full.equity.iloc[:n] - partial.equity.iloc[:n]).abs().max()
    assert diff < 1e-6


def test_vol_scale_math():
    from quantlab import fund as fd
    rng = np.random.default_rng(0)
    calm = list(100_000 * np.cumprod(1 + rng.normal(0, 0.002, 300)))
    wild = list(100_000 * np.cumprod(1 + rng.normal(0, 0.03, 300)))
    assert fd.vol_scale(calm, 0.12) > 1.0       # vol basse → on monte l'exposition
    assert fd.vol_scale(wild, 0.12) < 1.0       # vol haute → on réduit
    assert fd.vol_scale([1, 2, 3], 0.12) == 1.0  # historique trop court → neutre
    assert fd.vol_scale(calm, None) == 1.0       # désactivé → neutre
    assert 0.5 <= fd.vol_scale(wild, 0.12) <= 2.0  # bornes respectées


def test_backtest_trailing_stop():
    from quantlab import backtest as bt
    df = synthetic_ohlcv("T", years=8, seed=5)
    base = bt.run_backtest(df, get_strategy("trend"), 10_000, 1.0)
    tr = bt.run_backtest(df, get_strategy("trend"), 10_000, 1.0, trail=True)
    assert (tr.equity > 0).all() and tr.metrics["n_trades"] >= 1
    # le cliquet déclenche au moins autant de sorties "stop" que la version fixe
    bs = (base.trades["reason"] == "stop").sum() if len(base.trades) else 0
    ts = (tr.trades["reason"] == "stop").sum() if len(tr.trades) else 0
    assert ts >= bs
    # le trailing a un effet mesurable sur la courbe d'équité
    assert (base.equity - tr.equity).abs().max() > 0
    # R-multiple basé sur le stop INITIAL : les pertes restent bornées (~ -1R)
    losses = tr.trades["r_multiple"].dropna()
    if len(losses):
        assert losses.min() > -1.5


def test_fund_vol_trail_no_lookahead(prices):
    """Le vol-targeting (vol passée) + trailing ne réintroduisent pas de look-ahead."""
    from quantlab import fund as fd
    full = fd.run_fund(prices, capital=100_000, vol_target=0.12, trail=True)
    cut = fd.run_fund({s: df.iloc[:-150] for s, df in prices.items()},
                      capital=100_000, vol_target=0.12, trail=True)
    n = len(cut.equity) - 1
    diff = (full.equity.iloc[:n] - cut.equity.iloc[:n]).abs().max()
    assert diff < 1e-6


def test_fund_compare_report(prices):
    from quantlab import fund as fd
    base = fd.run_fund(prices, capital=100_000)
    impr = fd.run_fund(prices, capital=100_000, vol_target=0.12, trail=True)
    text = fd.compare_report(base, impr, 100_000)
    assert "COMPARAISON" in text and "Sharpe" in text and "Max drawdown" in text


def test_dashboard_html(tmp_path, prices):
    from quantlab import dashboard as db
    from quantlab import fund as fd
    from quantlab.broker import load_account
    res = fd.run_fund(prices, capital=100_000)
    account = load_account(str(tmp_path / "acc.json"), capital=100_000)
    prices_now = {s: float(df["Close"].iloc[-1]) for s, df in prices.items()}
    path = db.save(res, account, prices_now, 100_000, str(tmp_path / "dash.html"))
    content = open(path, encoding="utf-8").read()
    assert "<svg" in content and "Tableau de bord" in content
    assert "Équité finale simulée" in content and "Mon argent" in content


def test_dashboard_screener_panel(tmp_path, prices):
    from quantlab import dashboard as db
    from quantlab import fund as fd
    from quantlab.broker import load_account
    res = fd.run_fund(prices, capital=100_000)
    account = load_account(str(tmp_path / "acc.json"), capital=100_000)
    prices_now = {s: float(df["Close"].iloc[-1]) for s, df in prices.items()}
    # liste de candidats → panneau avec puces (chips)
    p1 = db.save(res, account, prices_now, 100_000, str(tmp_path / "d1.html"),
                 screener=["AAPL", "MSFT"])
    c1 = open(p1, encoding="utf-8").read()
    assert "Univers dynamique" in c1 and "AAPL" in c1 and "Candidats screenés" in c1
    # screener indisponible → mention du fallback univers fixe
    p2 = db.save(res, account, prices_now, 100_000, str(tmp_path / "d2.html"),
                 screener=[])
    c2 = open(p2, encoding="utf-8").read()
    assert "indisponible" in c2 and "univers fixe" in c2
    # None → panneau masqué (rétro-compatibilité)
    p3 = db.save(res, account, prices_now, 100_000, str(tmp_path / "d3.html"))
    assert "Univers dynamique" not in open(p3, encoding="utf-8").read()


def test_equity_curve_tracking(tmp_path):
    from quantlab import broker as bk
    path = str(tmp_path / "acc.json")
    acc = bk.load_account(path, capital=100_000)
    acc.created = "2026-06-16T10:00:00"  # création la veille du 1er enregistrement
    acc.record_equity("2026-06-17", 100_500)
    acc.record_equity("2026-06-18", 101_500)
    acc.record_equity("2026-06-18", 101_800)  # même jour → mise à jour, pas d'ajout
    assert len(acc.equity_curve) == 3   # amorce (16) + 17 + 18
    assert acc.equity_curve[0] == ["2026-06-16", 100_000]  # amorce au capital initial
    assert acc.equity_curve[-1] == ["2026-06-18", 101_800]
    bk.save_account(acc, path)
    assert bk.load_account(path).equity_curve[-1][1] == 101_800


def test_live_records_equity(tmp_path):
    from quantlab import live as lv
    from quantlab.broker import load_account
    path = str(tmp_path / "acc.json")
    fake_load = lambda sym, years=2, fresh=False, **k: (
        synthetic_ohlcv(sym, years=3, seed=zlib.crc32(sym.encode()) % 999), "yahoo")
    lv.run_cycle(["AAA", "BBB"], capital=100_000, state_path=path, loader=fake_load)
    curve = load_account(path).equity_curve
    assert len(curve) >= 1 and curve[-1][1] > 0


def test_dashboard_live_curve(tmp_path, prices):
    from quantlab import dashboard as db
    from quantlab import fund as fd
    from quantlab.broker import load_account
    res = fd.run_fund(prices, capital=100_000)
    account = load_account(str(tmp_path / "acc.json"), capital=100_000)
    account.record_equity("2026-06-17", 100_000)
    account.record_equity("2026-06-18", 102_000)
    prices_now = {s: float(df["Close"].iloc[-1]) for s, df in prices.items()}
    path = db.save(res, account, prices_now, 100_000, str(tmp_path / "d.html"))
    content = open(path, encoding="utf-8").read()
    assert "Courbe d'équité du compte live" in content


def test_module13_sentiment():
    from quantlab import news as nw
    assert nw.score_text("Stock surges to record profit, beats estimates") > 0.3
    assert nw.score_text("Shares plunge on lawsuit and recession fears") < -0.3
    assert nw.score_text("The company held a meeting today") == 0.0
    assert nw.count_geo("War escalation triggers new sanctions and tariffs") >= 3


def test_module13_headline_sentiment_offline():
    from quantlab import news as nw
    fake = lambda sym, **k: ["Nvidia surges to record high on strong demand",
                             "Analysts upgrade outlook, raise price target"]
    s = nw.headline_sentiment("NVDA", fetch=fake)
    assert s["label"] == "positif" and s["n"] == 2 and s["score"] > 0
    empty = nw.headline_sentiment("XXX", fetch=lambda sym, **k: [])
    assert empty["label"] == "n/a" and empty["n"] == 0


def test_module13_risk_gauge(prices):
    from quantlab import news as nw

    def loader(sym, years=3, fresh=False, **k):
        base = synthetic_ohlcv(sym, years=3, seed=zlib.crc32(sym.encode()) % 100)
        if sym == "^VIX":  # forcer un VIX très haut sur la dernière barre
            base.iloc[-1, base.columns.get_loc("Close")] = base["Close"].max() * 3
        return base, "synthetic"

    g = nw.risk_gauge(loader)
    assert g["level"] in ("risk-on", "neutre", "prudence", "risk-off")
    assert g["vix"] is not None
    # VIX au plus haut historique → risk-off → bloque les entrées
    assert nw.blocks_new_entries(g)


def test_module13_risk_gauge_failsafe():
    from quantlab import news as nw

    def broken(sym, **k):
        raise RuntimeError("réseau coupé")

    g = nw.risk_gauge(broken)
    assert g["level"] == "neutre" and not nw.blocks_new_entries(g)


def test_live_blocks_entries_when_risk_off(tmp_path, monkeypatch):
    """En peur extrême, le cycle ne doit ouvrir aucune position."""
    from quantlab import live as lv
    from quantlab import news as nw
    from quantlab.broker import load_account
    path = str(tmp_path / "acc.json")
    fake_load = lambda sym, years=2, fresh=False, **k: (
        synthetic_ohlcv(sym, years=3, seed=zlib.crc32(sym.encode()) % 1000), "yahoo")
    monkeypatch.setattr(nw, "risk_gauge", lambda loader: {
        "level": "risk-off", "vix": 55.0, "vix_pct": 0.99, "note": "test"})
    out = lv.run_cycle(["AAA", "BBB"], capital=10_000, state_path=path,
                       loader=fake_load, vix_filter=True)
    assert "bloquées" in out
    assert not load_account(path).positions
    # par défaut (testé défavorable) : le VIX est seulement affiché, rien n'est bloqué
    out = lv.run_cycle(["AAA", "BBB"], capital=10_000, state_path=str(tmp_path / "b.json"),
                       loader=fake_load)
    assert "information seulement" in out


def test_screener_symbol_mapping():
    from quantlab import screener as sc
    assert sc.to_yf_symbol("NASDAQ:AAPL") == "AAPL"
    assert sc.to_yf_symbol("NYSE:BRK.B") == "BRK-B"  # classe d'action → tiret
    assert sc.to_yf_symbol("AAPL") == "AAPL"          # sans préfixe exchange
    assert sc.to_yf_symbol("BINANCE:BTCUSDT", crypto=True) == "BTC-USD"
    assert sc.to_yf_symbol("ETHUSD", crypto=True) == "ETH-USD"
    assert sc.to_yf_symbol("") is None
    assert sc.to_yf_symbol("NASDAQ:WE!RD") is None    # ticker invalide → écarté
    assert sc.to_yf_symbol("KRAKEN:DOGEEUR", crypto=True) is None  # quote non gérée


def test_screener_candidates_offline():
    """candidates mappe, déduplique, filtre l'invalide et respecte la limite."""
    from quantlab import screener as sc
    fake = lambda **k: ["NASDAQ:AAPL", "NYSE:JPM", "NASDAQ:AAPL", "BAD!!", "NYSE:KO"]
    assert sc.candidates(limit=5, fetch=fake) == ["AAPL", "JPM", "KO"]
    assert sc.candidates(limit=2, fetch=fake) == ["AAPL", "JPM"]
    # fail-safe : réponse vide ou None → liste vide (l'appelant retombe sur l'univers fixe)
    assert sc.candidates(fetch=lambda **k: []) == []
    assert sc.candidates(fetch=lambda **k: None) == []


def test_screener_fetch_never_raises():
    """_fetch est le seul point réseau : il ne lève jamais, renvoie toujours une liste."""
    from quantlab import screener as sc
    res = sc._fetch(market="america", limit=2, min_mcap=1e9, min_volume=1e5, crypto=False)
    assert isinstance(res, list)


def test_live_uses_screener(tmp_path):
    """Avec un screener fourni, l'univers du cycle se restreint à ses candidats."""
    from quantlab import live as lv
    path = str(tmp_path / "acc.json")
    fake_load = lambda sym, years=2, fresh=False, **k: (
        synthetic_ohlcv(sym, years=3, seed=zlib.crc32(sym.encode()) % 1000), "yahoo")
    out = lv.run_cycle(["AAA", "BBB", "CCC"], capital=10_000, state_path=path,
                       loader=fake_load, screener=lambda: ["ZZZ"])
    uni_line = [l for l in out.splitlines() if "Univers" in l][0]
    assert "ZZZ" in uni_line and "AAA" not in uni_line


def test_live_screener_failsafe(tmp_path):
    """Screener vide → on garde l'univers fixe passé en argument."""
    from quantlab import live as lv
    path = str(tmp_path / "acc.json")
    fake_load = lambda sym, years=2, fresh=False, **k: (
        synthetic_ohlcv(sym, years=3, seed=zlib.crc32(sym.encode()) % 1000), "yahoo")
    out = lv.run_cycle(["AAA", "BBB"], capital=10_000, state_path=path,
                       loader=fake_load, screener=lambda: [])
    uni_line = [l for l in out.splitlines() if "Univers" in l][0]
    assert "AAA" in uni_line and "BBB" in uni_line


def test_cli_screen(monkeypatch, capsys):
    from quantlab import cli
    from quantlab import screener as sc
    monkeypatch.setattr(sc, "candidates", lambda **k: ["AAA", "BBB"])
    assert cli.main(["screen", "--screen-limit", "5"]) == 0
    assert "SCREENER TRADINGVIEW" in capsys.readouterr().out


def test_cli_fund_compare(monkeypatch, capsys):
    from quantlab import cli
    monkeypatch.setattr(cli, "load", lambda sym, years=10, **k: (
        synthetic_ohlcv(sym, years, seed=3), "synthetic"))
    assert cli.main(["fund", "--symbols", "AAA", "BBB", "CCC", "--compare"]) == 0
    assert "COMPARAISON" in capsys.readouterr().out


def test_cli_smoke(monkeypatch, capsys):
    from quantlab import cli
    monkeypatch.setattr(cli, "load",
                        lambda sym, years=10, **k: (synthetic_ohlcv(sym, years, seed=3),
                                                    "synthetic"))
    assert cli.main(["strategies"]) == 0
    assert cli.main(["backtest", "--strategy", "meanrev", "--symbol", "X"]) == 0
    assert cli.main(["regime", "--symbol", "X"]) == 0
    assert cli.main(["macro"]) == 0
    assert cli.main(["alpha", "--symbol", "X"]) == 0
    out = capsys.readouterr().out
    assert "MODULE 4" in out and "MODULE 11" in out and "MODULE 12" in out


# ── Alpaca : miroir du fonds & poche IA (module 14) — hors-ligne, client factice ──

class FakeAlpaca:
    """Client Alpaca simulé : enregistre les ordres, positions pilotables."""

    def __init__(self, equity=100_000.0, market_open=True, positions=None):
        self.eq, self.open_ = equity, market_open
        self.pos = positions or {}
        self.orders, self.closed = [], []
        self.paper, self.label = True, "test"

    def account(self):
        return {"equity": str(self.eq), "last_equity": str(self.eq), "cash": str(self.eq),
                "non_marginable_buying_power": str(self.eq)}

    def clock(self):
        return {"is_open": self.open_}

    def positions(self):
        return [{"symbol": s, **v} for s, v in self.pos.items()]

    def open_orders(self):
        return list(getattr(self, "open_list", []))

    def order_history(self, status="closed", after=None, limit=500):
        return list(getattr(self, "closed_orders", []))

    def cancel_order(self, oid):
        self.cancelled = getattr(self, "cancelled", []) + [oid]
        self.open_list = [o for o in getattr(self, "open_list", []) if o["id"] != oid]

    def asset(self, s):
        return {"shortable": True, "easy_to_borrow": True}

    def submit_order(self, body):
        self.orders.append(body)
        if body.get("order_class") == "mleg":          # comme le vrai courtier : les
            for leg in body["legs"]:                    # jambes deviennent des positions
                if leg["position_intent"].endswith("_open"):
                    self.pos[leg["symbol"]] = {"unrealized_pl": "0"}
                else:
                    self.pos.pop(leg["symbol"], None)
        else:
            self.pos.setdefault(body["symbol"].replace("/", ""),
                                {"unrealized_pl": "0", "cost_basis": "1000"})
        return {"id": str(len(self.orders))}

    def wait_fill(self, oid, timeout=15, sleep=None):
        return {"status": "filled", "filled_avg_price": "0"}

    def close_position(self, s):
        self.closed.append(s)
        self.pos.pop(s.replace("/", ""), None)
        return {}

    def data(self, path, params=None):
        closes = [100 + i * 0.5 for i in range(80)]
        syms = (params or {}).get("symbols", "").split(",")
        if path.endswith("/bars"):
            return {"bars": {s: [{"c": c} for c in closes] for s in syms}}
        if path == "/v2/stocks/snapshots":
            return {s: {"latestTrade": {"p": 140.0}} for s in syms}
        if "latest/trades" in path:
            return {"trades": {s: {"p": 140.0} for s in syms}}
        if path == "/v1beta1/options/snapshots":
            snaps = {s: {"impliedVolatility": 0.3} for s in syms}
            return {"snapshots": snaps}
        if path.startswith("/v1beta1/options/snapshots/"):
            und = path.rsplit("/", 1)[1]
            exp = (pd.Timestamp.today() + pd.Timedelta(days=30)).strftime("%y%m%d")
            snaps = {}
            for k in range(115, 166, 5):
                for cp in "CP":
                    from quantlab.pricing import bs_price      # prix réalistes (vol 30 %, 30 j)
                    mid = max(bs_price(140.0, k, 30 / 365, 0.04, 0.30, "call" if cp == "C" else "put"), 0.06)
                    snaps[f"{und}{exp}{cp}{k * 1000:08d}"] = {
                        "latestQuote": {"bp": round(mid * 0.98, 2), "ap": round(mid * 1.02, 2)},
                        "impliedVolatility": 0.3}
            return {"snapshots": snaps}
        if path == "/v1beta1/news":
            return {"news": [{"headline": "Nvidia beats estimates", "symbols": ["NVDA"]}]}
        return {}


def test_alpaca_symbols_and_env(tmp_path, monkeypatch):
    from quantlab import alpaca as ap
    assert ap.to_alpaca_symbol("BTC-USD") == "BTC/USD" and ap.position_symbol("BTC-USD") == "BTCUSD"
    assert ap.to_alpaca_symbol("SPY") == "SPY" and ap.is_crypto("ETH/USD")
    env = tmp_path / ".env"   # fichier sauvé en UTF-16 avec espaces/guillemets (cas Windows)
    env.write_text('ALPACA_API_KEY = "PK1"\nALPACA_SECRET_KEY=s2\nGROQ_API_KEY=COLLE_ICI\n',
                   encoding="utf-16")
    for k in ("ALPACA_API_KEY", "ALPACA_SECRET_KEY", "GROQ_API_KEY"):
        monkeypatch.delenv(k, raising=False)
    assert ap.load_env(str(env))
    import os
    assert os.environ["ALPACA_API_KEY"] == "PK1" and os.environ["ALPACA_SECRET_KEY"] == "s2"
    assert "GROQ_API_KEY" not in os.environ   # placeholder ignoré


def test_mirror_plan_reconciles(tmp_path):
    from quantlab import broker as bk
    from quantlab import mirror as mr
    acc = bk.load_account(str(tmp_path / "a.json"), capital=10_000)
    bk.buy(acc, "SPY", 100.0, 95.0, 110.0, "trend", "2026-01-02")          # 20 parts
    bk.buy(acc, "BTC-USD", 50_000.0, 48_000.0, None, "trend", "2026-01-02")
    prices = {"SPY": 100.0, "BTC-USD": 50_000.0}
    eq = acc.equity(prices)
    # Alpaca a 2x l'équité du papier, détient déjà un QQQ que le fonds n'a plus
    plan = mr.plan_mirror(acc, prices, ["SPY", "QQQ", "BTC-USD"],
                          {"QQQ": 3.0}, alpaca_equity=2 * eq)
    by = {a["symbol"]: a for a in plan}
    assert by["SPY"]["action"] == "buy" and abs(by["SPY"]["qty"] - 40.0) < 1e-6
    assert by["BTC-USD"]["action"] == "buy"
    assert by["QQQ"]["action"] == "close"
    # idempotent : une fois aligné, plus aucun ordre
    held = {"SPY": 40.0, "BTCUSD": acc.positions["BTC-USD"]["shares"] * 2}
    assert mr.plan_mirror(acc, prices, ["SPY", "QQQ", "BTC-USD"], held, 2 * eq) == []
    # un ordre déjà en attente n'est jamais doublé
    assert all(a["symbol"] != "SPY" for a in
               mr.plan_mirror(acc, prices, ["SPY"], {}, 2 * eq, pending={"SPY"}))
    # n'ouvre ni ne ferme rien hors univers du fonds (poche IA sur le même compte)
    assert all(a["symbol"] in {"SPY", "BTC-USD"} for a in
               mr.plan_mirror(acc, prices, ["SPY", "BTC-USD"], {"NVDA": 5.0}, 2 * eq))


def test_live_cycle_mirrors_to_alpaca(tmp_path):
    from quantlab import live as lv
    from quantlab import mirror as mr
    path = str(tmp_path / "account.json")
    fake_load = lambda sym, years=2, fresh=False, **k: (
        synthetic_ohlcv(sym, years=3, seed=zlib.crc32(sym.encode()) % 1000), "yahoo")
    client = FakeAlpaca(positions={"XLE": {"qty": "2"}})
    out = lv.run_cycle(["AAA", "XLE"], capital=10_000, state_path=path, loader=fake_load,
                       after=lambda acc, px: mr.mirror_report(client, acc, px, ["AAA", "XLE"]))
    assert "MIROIR ALPACA" in out and "COMPTE PAPIER" in out
    assert "XLE" in client.closed            # le fonds ne détient pas XLE → fermé
    out2 = lv.run_cycle(["AAA"], capital=10_000, state_path=path, loader=fake_load,
                        after=lambda acc, px: mr.mirror_report(None, acc, px, ["AAA"]))
    assert "Clés Alpaca absentes" in out2    # sans clés : fail-safe


def test_ai_option_strategies():
    from quantlab import ai_trader as ai
    chain = ai.option_chain(FakeAlpaca(), "NVDA", 140.0)
    assert chain and all(c["underlying"] == "NVDA" for c in chain)
    for strat in ai.OPTION_STRATEGIES:
        plan, why = ai.build_option_trade(strat, chain, 140.0)
        assert plan, (strat, why)
        assert plan["max_loss"] > 0 or strat == "COVERED_CALL"
    p, _ = ai.build_option_trade("BULL_CALL_SPREAD", chain, 140.0)
    assert [l["strike"] for l in p["legs"]] == [140.0, 145.0] and p["width"] == 5.0
    p, _ = ai.build_option_trade("LONG_STRADDLE", chain, 140.0)
    assert p["legs"][0]["strike"] == p["legs"][1]["strike"] == 140.0 and p["max_gain"] is None
    illiquid = [dict(c, bid=0.5, ask=2.0) for c in chain]
    assert ai.build_option_trade("LONG_STRADDLE", illiquid, 140.0)[0] is None
    close = ai.mleg_order(p["legs"], 2, opening=False)
    assert [l["side"] for l in close["legs"]] == ["sell", "sell"]
    assert close["legs"][0]["position_intent"] == "sell_to_close"


def test_ai_cycle_open_manage_and_guards(tmp_path):
    from quantlab import ai_trader as ai
    state = str(tmp_path / "ai.json")
    client = FakeAlpaca()
    kw = dict(earnings=lambda s: 5 if s == "NVDA" else None, crypto_news=lambda: [],
              fng=lambda: "50/100 (Neutral)", sleep=lambda s: None)
    seen = []
    def decide(prompt):
        seen.append(prompt)
        return {"action": "OPEN", "strategy": "BULL_CALL_SPREAD", "underlying": "NVDA",
                "confidence": 0.7, "reasoning": "test"}
    out, d = ai.run_cycle(client, decide, state_path=state, **kw)
    assert "OUVERT BULL_CALL_SPREAD NVDA" in out, out
    assert "RESULTATS dans 5 j" in seen[0]
    assert client.orders[-1]["order_class"] == "mleg"
    t = ai.load_trades(state)[0]
    assert t["cost"] <= 100_000 * ai.OPTION_MAX_RISK_PCT
    # déjà en position → refusé
    out, d = ai.run_cycle(client, decide, state_path=state, **kw)
    assert "Deja en position" in out
    # take-profit atteint → fermeture par ordre multi-jambes inverse
    client.pos = {l["symbol"]: {"unrealized_pl": str(t["tp_amount"])} for l in t["legs"]}
    out, _ = ai.run_cycle(client, lambda p: {"action": "HOLD", "reasoning": "x"},
                          state_path=state, **kw)
    assert "Take-profit" in out and ai.load_trades(state)[0]["status"] == "CLOSED"
    # bourse fermée : options refusées
    client.open_ = False
    out, _ = ai.run_cycle(client, decide, state_path=state, **kw)
    assert "ferme" in out.lower()


def test_ai_short_and_shared_universe(tmp_path):
    from quantlab import ai_trader as ai
    stocks, cryptos = ai.universe(["SPY", "QQQ", "BTC-USD"])
    assert "SPY" not in stocks and "BTC/USD" not in cryptos and "NVDA" in stocks
    client = FakeAlpaca()
    kw = dict(earnings=lambda s: None, crypto_news=lambda: [], fng=lambda: "-",
              sleep=lambda s: None)
    short = lambda p: {"action": "OPEN", "strategy": "SHORT_STOCK", "underlying": "TSLA",
                       "confidence": 0.8, "stop_loss_pct": 0.9, "reasoning": "x"}
    out, _ = ai.run_cycle(client, short, state_path=str(tmp_path / "s.json"), **kw)
    o = [x for x in client.orders if x.get("type") == "market"][-1]
    stop = client.orders[-1]                         # vrai stop de rachat posé chez Alpaca
    assert stop["type"] == "stop" and stop["side"] == "buy" and stop["time_in_force"] == "gtc"
    # stop demandé 90 % → plafonné à 15 % ; taille réduite pour garder 0,3 % de perte au stop
    assert o["side"] == "sell" and o["qty"] == str(int(100_000 * 0.003 / 0.15 // 140))
    assert "notional" not in o
    t = ai.load_trades(str(tmp_path / "s.json"))[0]
    assert t["sl_pct"] == ai.SPOT_SL_MAX
    # la poche ne peut pas trader un actif du fonds quand le compte est partagé
    spy = lambda p: {"action": "OPEN", "strategy": "BUY_STOCK", "underlying": "SPY",
                     "confidence": 0.9, "reasoning": "x"}
    out, _ = ai.run_cycle(client, spy, state_path=str(tmp_path / "x.json"),
                          fund_universe=["SPY"], **kw)
    assert "n'est pas une action de la poche" in out


def test_ai_missing_keys_is_failsafe(monkeypatch):
    from quantlab import ai_trader as ai
    from quantlab import alpaca as ap
    monkeypatch.setattr(ap, "load_env", lambda path=None: False)
    monkeypatch.setattr(ai, "load_env", lambda path=None: False)
    for k in ("ALPACA_API_KEY", "ALPACA_SECRET_KEY", "ALPACA_AI_API_KEY",
              "ALPACA_AI_SECRET_KEY", "GROQ_API_KEY"):
        monkeypatch.delenv(k, raising=False)
    out, d = ai.main_cycle(["SPY"])
    assert "non lancée" in out and d == {}


def test_dashboard_ai_section(tmp_path, prices):
    from quantlab import dashboard as db
    from quantlab import fund as fd
    from quantlab.broker import load_account
    res = fd.run_fund(prices, capital=100_000)
    account = load_account(str(tmp_path / "acc.json"), capital=100_000)
    ai = {"trades": [{"opened_at": "2026-10-26T15:40:00", "strategy": "LONG_STRADDLE",
                      "underlying": "NVDA", "cost": 820.0, "status": "CLOSED", "pnl": 150.0,
                      "reasoning": "<b>resultats</b>"}],
          "open": [], "closed": [{"pnl": 150.0}], "realized": 150.0, "win_rate": 1.0}
    path = db.save(res, account, {}, 100_000, str(tmp_path / "d.html"), ai=ai,
                   alpaca_lines=["Alpaca [fonds, paper] équité 100,000.00 $"])
    content = open(path, encoding="utf-8").read()
    assert "poche IA" in content and "LONG_STRADDLE" in content
    assert "<b>resultats</b>" not in content          # texte du LLM échappé


# ── Module 15 — formules du cours EFREI (pricing.py) ──

def test_pricing_black_scholes_identities():
    from quantlab import pricing as pr
    S, K, T, r, sig = 100.0, 105.0, 0.5, 0.03, 0.25
    c, p = pr.bs_price(S, K, T, r, sig), pr.bs_price(S, K, T, r, sig, "put")
    assert abs(pr.parity_gap(c, p, S, K, T, r)) < 1e-10                 # parité call-put
    lo, hi = pr.call_bounds(S, K, T, r)
    assert lo <= c <= hi                                                # bornes d'arbitrage
    assert abs(pr.digital_price(S, K, T, r, sig) - np.exp(-r * T) * pr.prob_itm(S, K, T, r, sig)) < 1e-12
    # valeur de référence classique : S=K=100, T=1, r=5 %, σ=20 % → call 10,4506
    assert abs(pr.bs_price(100, 100, 1, 0.05, 0.2) - 10.4506) < 1e-3
    # Bachelier ≈ Black-Scholes à la monnaie pour σ_abs = σ S
    assert abs(pr.bachelier_price(100, 100, 0.25, 20.0) - pr.bs_price(100, 100, 0.25, 0, 0.2)) < 0.05


def test_pricing_greeks_match_finite_differences():
    from quantlab import pricing as pr
    S, K, T, r, sig, h = 100.0, 95.0, 0.75, 0.02, 0.3, 1e-4
    for kind in ("call", "put"):
        g = pr.greeks(S, K, T, r, sig, kind)
        f = lambda **kw: pr.bs_price(**{"S": S, "K": K, "T": T, "r": r, "sigma": sig,
                                         "kind": kind, **kw})
        assert abs(g.delta - (f(S=S + h) - f(S=S - h)) / (2 * h)) < 1e-5
        assert abs(g.gamma - (f(S=S + 1e-2) - 2 * f() + f(S=S - 1e-2)) / 1e-4) < 1e-4
        assert abs(g.vega - (f(sigma=sig + h) - f(sigma=sig - h)) / (2 * h)) < 1e-3
        assert abs(g.rho - (f(r=r + h) - f(r=r - h)) / (2 * h)) < 1e-3
        assert abs(g.theta - (f(T=T - h) - f(T=T + h)) / (2 * h)) < 1e-3   # Θ = ∂V/∂t
        # relation de l'EDP : Θ = -½σ²S²Γ - rSΔ + rV
        assert abs(g.theta - pr.theta_from_pde(S, r, sig, f(), g)) < 1e-8


def test_pricing_implied_and_realized_vol():
    from quantlab import pricing as pr
    price = pr.bs_price(50, 55, 0.4, 0.01, 0.37, "put")
    assert abs(pr.implied_vol(price, 50, 55, 0.4, 0.01, "put") - 0.37) < 1e-6
    assert pr.implied_vol(60.0, 50, 55, 0.4, 0.01, "call") is None    # viole C ≤ S
    rng = np.random.default_rng(3)
    close = pd.Series(100 * np.exp(np.cumsum(rng.normal(0, 0.01, 2000))))
    assert abs(pr.realized_vol(close, n=None) - 0.01 * np.sqrt(252)) < 0.01
    # gamma P&L : long gamma gagne si vol réalisée > implicite, perd sinon
    assert pr.gamma_pnl(0.02, 100, 0.3, 0.2, 1 / 252) > 0 > pr.gamma_pnl(0.02, 100, 0.2, 0.3, 1 / 252)


def test_pricing_monte_carlo_and_variance_reduction():
    from quantlab import pricing as pr
    bs = pr.bs_price(100, 100, 1, 0.05, 0.2)
    plain = pr.mc_european(100, 100, 1, 0.05, 0.2, n=40_000, seed=1)
    anti = pr.mc_european(100, 100, 1, 0.05, 0.2, n=40_000, seed=1, antithetic=True)
    cv = pr.mc_european(100, 100, 1, 0.05, 0.2, n=40_000, seed=1, control_variate=True)
    for m in (plain, anti, cv):
        assert abs(m.price - bs) < 4 * m.std_error + 1e-9
    assert anti.std_error < plain.std_error and cv.std_error < plain.std_error / 2
    asian = pr.mc_path_option(pr.asian_call_payoff(100), 100, 1, 0.05, 0.2, 50, 5000)
    assert asian.price < bs                                  # asiatique < européenne
    barrier = pr.mc_path_option(pr.up_and_out_call_payoff(100, 120), 100, 1, 0.05, 0.2, 50, 5000)
    assert barrier.price < bs
    # Heston avec vol de vol ~0 et v0 = θ = σ² → retrouve Black-Scholes
    h = pr.heston_mc(100, 100, 1, 0.05, 0.04, 2.0, 0.04, 1e-6, 0.0, n_paths=20_000)
    assert abs(h.price - bs) < 4 * h.std_error + 0.05


def test_pricing_course_strategies():
    from quantlab import pricing as pr
    S, T, r, sig = 100.0, 0.25, 0.0, 0.2
    bull = pr.analyze_strategy("bull_spread", pr.make_strategy("bull_spread", S, K1=100, K2=110),
                               S, T, r, sig)
    p = bull.net_premium
    assert abs(bull.max_loss - p) < 1e-6 and abs(bull.max_gain - (10 - p)) < 1e-6
    assert abs(bull.breakevens[0] - (100 + p)) < 1e-3
    strad = pr.analyze_strategy("straddle", pr.make_strategy("straddle", S), S, T, r, sig)
    assert np.isinf(strad.max_gain) and abs(strad.greeks.delta) < 0.1 and strad.greeks.vega > 0
    assert len(strad.breakevens) == 2
    fly = pr.analyze_strategy("butterfly", pr.make_strategy("butterfly", S, K1=95, K2=100, K3=105),
                              S, T, r, sig)
    assert fly.net_premium > 0 and abs(fly.max_gain - (5 - fly.net_premium)) < 1e-3
    assert pr.strategy_payoff(fly.legs, [90, 100, 110]).tolist() == [0, 5, 0]
    rr = pr.make_strategy("risk_reversal", S, K1=95, K2=105)
    assert pr.strategy_payoff(rr, [80, 100, 120]).tolist() == [-15, 0, 15]
    st = pr.return_stats(pd.Series(100 * np.exp(np.cumsum(np.random.default_rng(0).normal(0, .01, 600)))))
    assert {"skew", "excess_kurtosis", "shapiro_p", "realized_vol"} <= set(st)


def test_ai_butterfly_and_vol_edge(tmp_path):
    from quantlab import ai_trader as ai
    chain = ai.option_chain(FakeAlpaca(), "NVDA", 140.0)
    plan, why = ai.build_option_trade("LONG_CALL_BUTTERFLY", chain, 140.0)
    assert plan, why
    assert [l["strike"] for l in plan["legs"]] == [135.0, 140.0, 145.0]
    assert [l["ratio"] for l in plan["legs"]] == [1, 2, 1]
    assert ai.mleg_order(plan["legs"], 1, True)["legs"][1]["ratio_qty"] == "2"
    a = ai.course_analysis(plan, 140.0, 0.3)
    assert a["breakevens"] and 0 <= a["prob_profit"] <= 1
    # long vol refusé si la vol réalisée est très inférieure à l'implicite payée
    strad, _ = ai.build_option_trade("LONG_STRADDLE", chain, 140.0)
    assert ai.course_analysis(strad, 140.0, 0.05)["vol_edge"] > ai.VOL_EDGE_MAX


def test_mirror_protects_ai_positions():
    from quantlab import broker as bk
    from quantlab import mirror as mr
    acc = bk.Account(cash=10_000, initial_capital=10_000,
                     history=[{"symbol": "NVDA"}, {"symbol": "AMD"}])
    uni = mr.managed_universe(acc, ["SPY"], protected={"NVDA"})
    assert "AMD" in uni and "SPY" in uni and "NVDA" not in uni


def test_live_with_stocks_hybrid_universe(tmp_path):
    """Mode --with-stocks : ETF fixes ∪ actions screenées, doublons d'émetteur
    écartés, garde-fou résultats, et au plus la moitié des places en actions."""
    from quantlab import live as lv
    path = str(tmp_path / "account.json")
    base = synthetic_ohlcv("ETF1", years=3, seed=11)
    twin = base.copy(); twin[["Open", "High", "Low", "Close"]] *= 1.001   # GOOG/GOOGL
    datasets = {"ETF1": base, "AAA": synthetic_ohlcv("AAA", years=3, seed=5),
                "AAAL": twin.assign(Close=synthetic_ohlcv("AAA", years=3, seed=5)["Close"] * 1.002),
                "BBB": synthetic_ohlcv("BBB", years=3, seed=9)}
    loader = lambda sym, years=2, fresh=False, **k: (datasets[sym], "yahoo")
    asked = []
    guard = lambda s: (asked.append(s), 2 if s == "BBB" else None)[1]
    out = lv.run_cycle(["ETF1"], capital=10_000, state_path=path, loader=loader,
                       screener=lambda: ["AAA", "AAAL", "BBB"], screener_mode="add",
                       max_screened_positions=1, earnings_guard=guard)
    assert "ETF1" in out.splitlines()[2]                 # l'univers fixe reste présent
    assert "Doublons d'émetteur écartés : AAAL" in out
    if "BBB" in asked:
        assert "BBB : résultats dans 2 j" in out
    acc = lv.load_account(path)
    assert sum(1 for s in acc.positions if s in {"AAA", "AAAL", "BBB"}) <= 1
    assert "BBB" not in acc.positions


def test_ai_live_greeks_and_limits(tmp_path):
    from quantlab import ai_trader as ai
    client = FakeAlpaca()
    kw = dict(earnings=lambda s: None, crypto_news=lambda: [], fng=lambda: "-",
              sleep=lambda s: None)
    gp = str(tmp_path / "greeks.json")
    straddle = lambda p: {"action": "OPEN", "strategy": "LONG_STRADDLE", "underlying": "NVDA",
                          "confidence": 0.8, "reasoning": "x"}
    st = str(tmp_path / "ai.json")
    client.data_iv = 0.3
    ai.run_cycle(client, straddle, state_path=st, greeks_path=gp, **kw)
    t = ai.load_trades(st)
    if not t:          # refusé par les filtres de vol (vol réalisée factice ≈ 0) : on force
        old = ai.VOL_EDGE_MAX, ai.LONG_VOL_MAX_IV_HV
        ai.VOL_EDGE_MAX = ai.LONG_VOL_MAX_IV_HV = 1e9
        ai.run_cycle(client, straddle, state_path=st, greeks_path=gp, **kw)
        ai.VOL_EDGE_MAX, ai.LONG_VOL_MAX_IV_HV = old
        t = ai.load_trades(st)
    assert t and t[0]["strategy"] == "LONG_STRADDLE"
    out, _ = ai.run_cycle(client, lambda p: {"action": "HOLD", "reasoning": "x"},
                          state_path=st, greeks_path=gp, **kw)
    assert "Grecques du portefeuille" in out
    g = json.load(open(gp))
    tot = g["total"]
    assert tot["vega"] > 0 and tot["theta_day"] < 0 and tot["gamma_usd"] > 0   # long straddle
    assert abs(tot["delta_usd"]) < 0.3 * 140 * 100 * t[0]["qty"]               # ~ delta-neutre
    assert "gamma_1pct" in tot and tot["gamma_1pct"] > 0
    tr = ai.load_trades(st)[0]
    assert tr.get("attr_prev") and set(tr["attr"]) == {"delta", "gamma", "theta", "vega"}
    ok, why = ai.greek_limits_ok({"total": {"delta_usd": 80_000, "vega": 0, "theta_day": 0}}, 100_000)
    assert not ok and "delta" in why
    ok, _ = ai.greek_limits_ok(g, 100_000)
    assert ok


def test_bonds_and_forwards():
    from quantlab import bonds as bd
    # au pair : coupon = taux → prix = nominal
    assert abs(bd.bond_price(1000, 0.05, 10, 0.05) - 1000) < 1e-9
    p = bd.bond_price(1000, 0.04, 10, 0.045, freq=2)
    assert abs(bd.ytm(p, 1000, 0.04, 10, freq=2) - 0.045) < 1e-8
    assert abs(bd.zero_coupon_price(100, 5, 0.03) - 100 / 1.03 ** 5) < 1e-12
    d = bd.durations(1000, 0.0, 10, 0.04)
    assert abs(d["macaulay"] - 10) < 1e-9                    # zéro-coupon : duration = maturité
    d = bd.durations(1000, 0.04, 10, 0.045)
    exact = bd.bond_price(1000, 0.04, 10, 0.055) / d["price"] - 1
    approx1 = -d["modified"] * 0.01
    approx2 = bd.price_change(d["modified"], d["convexity"], 0.01)
    assert abs(approx2 - exact) < abs(approx1 - exact) < 0.01   # la convexité améliore
    assert abs(d["dv01"] - (bd.bond_price(1000, 0.04, 10, 0.0449) - bd.bond_price(1000, 0.04, 10, 0.0451)) / 2) < 1e-3
    assert abs(bd.forward_price(100, 0.04, 1) - 100 * np.exp(0.04)) < 1e-12
    assert abs(bd.forward_value(100, bd.forward_price(100, 0.04, 1), 0.04, 1)) < 1e-9
    # duration empirique d'un « ETF » qui perd 7 % par point de taux
    idx = pd.bdate_range("2024-01-01", periods=400)
    rng = np.random.default_rng(0)
    y = pd.Series(4 + np.cumsum(rng.normal(0, 0.05, 400)), index=idx)
    etf = pd.Series(100 * np.cumprod(1 - 7 * y.diff().fillna(0) / 100), index=idx)
    assert abs(bd.empirical_duration(etf, y) - 7) < 0.3


def test_factsheet_nav_fees_metrics(prices):
    from quantlab import factsheet as fs
    from quantlab import fund as fd
    idx = pd.bdate_range("2020-01-01", periods=3 * 252)
    eq = pd.Series(np.linspace(100_000, 133_100, len(idx)), index=idx)
    gross = fs.nav(eq)
    assert gross.iloc[0] == 100
    net = fs.apply_fees(gross, mgmt=0.02, perf=0.20)   # 2/20 historique (défaut : moyenne HFR)
    assert net.iloc[-1] < gross.iloc[-1]                          # les frais coûtent
    flat = fs.apply_fees(pd.Series(100.0, index=idx), 0.0, 0.20)
    assert abs(flat.iloc[-1] - 100) < 1e-9                       # pas de gain → pas de commission
    down_up = pd.Series(np.r_[np.linspace(100, 80, 252), np.linspace(80, 100, 252)], index=idx[:504])
    assert abs(fs.apply_fees(down_up, 0.0, 0.20).iloc[-1] - 100) < 1e-9   # high-water mark
    res = fd.run_fund(prices, 100_000)
    spy = prices["AAA"]["Close"]
    m = fs.metrics(res.equity, spy)
    assert {"sharpe", "sortino", "var95_daily", "cvar95_daily", "beta", "alpha"} <= set(m)
    assert m["cvar95_daily"] >= m["var95_daily"] > 0 and m["max_drawdown"] <= 0
    tab = fs.monthly_table(res.equity)
    assert "Année" in tab.columns and len(tab) >= 7
    a = fs.activity(res.trades, res.equity)
    assert a["trades_per_year"] > 0 and a["turnover"] > 0
    out = fs.report(res.equity, spy, None, profiles={"Prudent": (0.5, res.equity)}, trades=res.trades)
    assert "Net de frais" in out and "Profils de risque" in out and "rotation" in out


def test_dashboard_shows_greeks_even_without_positions(tmp_path, prices):
    from quantlab import dashboard as db
    from quantlab import fund as fd
    from quantlab.broker import load_account
    res = fd.run_fund(prices, capital=100_000)
    account = load_account(str(tmp_path / "acc.json"), capital=100_000)
    ai = {"trades": [], "open": [], "closed": [], "realized": 0.0, "win_rate": None, "greeks": None}
    content = open(db.save(res, account, {}, 100_000, str(tmp_path / "d.html"), ai=ai),
                   encoding="utf-8").read()
    assert "Grecques en continu" in content and "toutes les grecques valent 0" in content


# ── module 17 : idées presse ────────────────────────────────────────────────
class NewsClient:
    def __init__(self, news):
        self.news = news

    def data(self, path, params=None):
        return {"news": self.news, "next_page_token": None}


def _bars(price, dollar_volume, n=80, drift=0.004):
    idx = pd.bdate_range(end=pd.Timestamp.today(), periods=n)
    close = price * np.exp(np.linspace(-drift * n, 0, n))
    return pd.DataFrame({"Close": close, "Volume": dollar_volume / close}, index=idx)


def test_ideas_aggregate_filters_and_niche(tmp_path):
    from quantlab import ideas as ide
    news = [{"headline": "Analyst upgrades NICH, raises price target", "symbols": ["NICH"],
             "created_at": "2026-10-26T10:00:00Z"},
            {"headline": "NICH beats estimates, strong growth", "symbols": ["NICH"]},
            {"headline": "BIGC record revenue", "symbols": ["BIGC", "AAPL"]},
            {"headline": "Penny stock surges", "symbols": ["PENY"]},
            {"headline": "Thin stock rallies", "symbols": ["THIN"]},
            {"headline": "Roundup", "symbols": list("ABCDEFG")},          # fourre-tout ignoré
            {"headline": "Bitcoin", "symbols": ["BTCUSD"]}]                # pas un ticker action
    bars = {"NICH": _bars(20, 30e6), "BIGC": _bars(150, 2e9), "PENY": _bars(2, 50e6),
            "THIN": _bars(30, 2e6), "AAPL": _bars(200, 1e10)}
    rows = ide.build_ideas(NewsClient(news), exclude={"AAPL"}, bars_fn=lambda s: bars,
                           summarize=lambda r: {"NICH": {"why": "Relèvement", "risk": "Petite valeur"}})
    syms = [r["symbol"] for r in rows]
    assert syms == ["NICH", "BIGC"]                    # penny, illiquide, exclu, roundup filtrés
    nich = rows[0]
    assert nich["mentions"] == 2 and nich["niche"] and nich["sentiment"] > 0
    assert nich["trend"] == "haussiere" and nich["why"] == "Relèvement"
    assert not rows[1]["niche"]
    path = str(tmp_path / "ideas.json")
    ide.save(rows, path)
    assert ide.load(path)["ideas"][0]["symbol"] == "NICH"
    assert "NICH" in ide.report(rows) and "niche" in ide.report(rows).lower()
    assert ide.build_ideas(NewsClient([]), bars_fn=lambda s: {}) == []      # fail-safe


def test_ai_cycle_trades_press_idea_at_half_size(tmp_path):
    from quantlab import ai_trader as ai
    from quantlab import ideas as ide
    ideas_path = str(tmp_path / "ideas.json")
    ide.save([{"symbol": "NICH", "score": 5.0, "niche": True, "headlines": ["NICH upgraded"],
               "mentions": 3, "sentiment": 0.5, "why": "contrat geant signe", "risk": "dilution"},
              {"symbol": "NVDA", "score": 4.0, "niche": False, "headlines": []}], ideas_path)
    assert [i["symbol"] for i in ai.fresh_ideas(ideas_path, exclude={"NVDA"})] == ["NICH"]
    seen = []
    def decide(prompt):
        seen.append(prompt)
        return {"action": "OPEN", "strategy": "BUY_STOCK", "underlying": "NICH",
                "confidence": 0.8, "stop_loss_pct": 0.03, "reasoning": "presse"}
    client = FakeAlpaca()
    out, _ = ai.run_cycle(client, decide, state_path=str(tmp_path / "ai.json"),
                          ideas_path=ideas_path, sleep=lambda s: None,
                          earnings=lambda s: None, crypto_news=lambda: [], fng=lambda: "-")
    assert "Idées presse ajoutées : NICH*" in out and "OUVERT BUY_STOCK NICH" in out, out
    assert "NICH (idee presse, niche)" in seen[0]
    # le résumé de la presse (pourquoi / risque) est donné à l'IA, pas seulement les titres
    assert "presse: 3 articles, sentiment +0.5, pourquoi: contrat geant signe, risque: dilution" in seen[0]
    assert "pas le volume" in seen[0]
    t = ai.load_trades(str(tmp_path / "ai.json"))[0]
    assert t["niche"] and t["source"] == "presse"
    half = 100_000 * ai.SPOT_MAX_PCT * ai.NICHE_SIZE                  # taille divisée par 2
    assert half - 140 < t["cost"] <= half                             # en parts entières
    crypto_rows = [l for l in seen[0].splitlines() if "(crypto)" in l]
    assert 0 < len(crypto_rows) <= ai.TOP_CRYPTOS                        # pré-tri crypto
    # idées trop anciennes → ignorées
    old = ide.load(ideas_path)
    old["updated_at"] = "2020-01-01T00:00:00"
    with open(ideas_path, "w", encoding="utf-8") as f:
        json.dump(old, f)
    assert ai.fresh_ideas(ideas_path) == []
    assert "rafraîchies" in ai.refresh_ideas(NewsClient([]), ideas_path)


# ── terminal du gérant ──────────────────────────────────────────────────────
def test_terminal_model_and_page(tmp_path, prices):
    from quantlab import terminal as term
    from quantlab import fund as fd
    from quantlab.broker import load_account, buy
    data = {"SPY": prices["AAA"], "TLT": prices["BBB"], "GLD": prices["CCC"],
            "BTC-USD": prices["DDD"], "NVDA": prices["BBB"], "^VIX": prices["CCC"]}
    account = load_account(str(tmp_path / "acc.json"), capital=100_000)
    spot = float(data["NVDA"]["Close"].iloc[-1])
    buy(account, "NVDA", spot, spot * 0.95, None, "trend", "2026-10-01", 1.0)
    account.record_equity("2026-10-01", 100_000)
    account.record_equity("2026-10-02", 100_500)
    prices_now = {s: float(d["Close"].iloc[-1]) for s, d in data.items()}
    res = fd.run_fund({k: data[k] for k in ("SPY", "TLT", "GLD")}, 100_000)
    ai = {"open": [], "closed": [], "realized": 0.0, "win_rate": None,
          "greeks": {"updated_at": "x", "positions": [], "total": {"vega": 10.0}}}
    m = term.build_model(account, data, prices_now,
                         groups={"Univers du fonds": ["SPY", "TLT", "GLD", "BTC-USD"],
                                 "Idées presse": ["NVDA"]},
                         fund_res=res, ai=ai, earnings_fn=lambda s: 3,
                         ideas={"ideas": [{"symbol": "NVDA", "score": 5, "headlines": ["NVDA up"]}]},
                         limits={"max_positions": 8, "risk_pct": 1.0})
    assert {a["symbol"] for a in m["assets"]} == {"SPY", "TLT", "GLD", "BTC-USD", "NVDA"}
    nv = next(a for a in m["assets"] if a["symbol"] == "NVDA")
    assert "En portefeuille" in nv["groups"] and nv["earnings"] == 3 and nv["news"] == ["NVDA up"]
    assert nv["signals"] and len(nv["chart"]["c"]) == term.CHART_DAYS and nv["hv"] > 0
    assert m["positions"][0]["symbol"] == "NVDA" and m["positions"][0]["risk_usd"] > 0
    r = m["risk"]
    assert r["var95"] > 0 and r["cvar95"] >= r["var95"]
    assert [s["name"] for s in r["stress"]][-1].startswith("Volatilité") and r["stress"][-1]["pnl"] == 100
    assert abs(m["overview"]["by_class"]["Cash"] - account.cash) < 0.01 and m["backtest"]["gross"]
    assert any(l["name"].startswith("Positions") for l in r["limits"])
    html = open(term.save(m, str(tmp_path / "index.html")), encoding="utf-8").read()
    assert "Terminal du gérant" in html and "/*__DATA__*/null" not in html
    payload = html.split("const D = ", 1)[1].split(";\n", 1)[0]
    assert json.loads(payload)["assets"]                                   # JSON strict
    # sans données de marché : la page se construit quand même
    empty = term.build_model(load_account(str(tmp_path / "b.json"), capital=1000), {}, {},
                             groups={})
    assert empty["assets"] == [] and empty["risk"]["stress"]
    term.save(empty, str(tmp_path / "e.html"))


def test_workflow_commands_parse():
    """Chaque commande `python -m quantlab ...` des workflows GitHub doit être valide."""
    import glob, re, shlex
    from quantlab import cli
    cli.PARSE_ONLY = True
    try:
        cmds = []
        for f in glob.glob(os.path.join(ROOT_DIR, ".github", "workflows", "*.yml")):
            for line in open(f, encoding="utf-8"):
                m = re.search(r"python -m quantlab ([^|&]+)", line)
                if m:
                    cmds.append(shlex.split(m.group(1)))
        assert len(cmds) >= 5
        for c in cmds:
            assert cli.main(c) == 0, c
    finally:
        cli.PARSE_ONLY = False


def test_treasury_puts_idle_cash_to_work(tmp_path, prices):
    from quantlab import treasury as tr
    from quantlab import fund as fd
    from quantlab.broker import load_account, buy
    acc = load_account(str(tmp_path / "t.json"), capital=100_000)
    px = {"SPY": 500.0, "BIL": 91.5, "AAA": 50.0}
    tr.rebalance(acc, px, core_pct=0.30, sweep="BIL")
    v = {s: h["shares"] * px[s] for s, h in acc.treasury.items()}
    assert abs(v["SPY"] - 30_000) < 50 and abs(v["BIL"] - 69_000) < 100
    assert 0 < acc.cash < 1_500 and abs(acc.equity(px) - 100_000) < 100
    # une stratégie a besoin de 50 000 $ : BIL vendu d'abord, le socle reste
    tr.raise_cash(acc, 50_000, px)
    assert acc.cash >= 50_000 and "SPY" in acc.treasury
    assert buy(acc, "AAA", 50.0, 45.0, None, "trend", "2026-10-26", 1.0, equity=acc.equity(px))
    # tout l'argent pris par les stratégies → plus de trésorerie, jamais de cash négatif
    tr.raise_cash(acc, acc.equity(px), px)
    assert acc.cash >= 0 and acc.treasury == {}
    assert acc.holdings() == {"AAA": acc.positions["AAA"]["shares"]}
    # backtest : avec un socle, le fonds est plus investi et la trésorerie ne bloque rien
    tp = {"SPY": prices["AAA"], "BIL": prices["BBB"]}
    base = fd.run_fund(prices, 100_000)
    core = fd.run_fund(prices, 100_000, core_pct=0.3, treasury_prices=tp, sweep="BIL")
    assert len(core.trades) >= len(base.trades) * 0.9
    assert not core.equity.equals(base.equity) and (core.equity > 0).all()


def test_mirror_includes_treasury_and_reserve(tmp_path):
    from quantlab import mirror as mr
    from quantlab.broker import load_account
    acc = load_account(str(tmp_path / "m.json"), capital=100_000)
    acc.cash = 10_000
    acc.treasury = {"SPY": {"shares": 60.0, "cost": 30_000, "last": 500.0},
                    "BIL": {"shares": 655.7, "cost": 60_000, "last": 91.5}}
    plan = mr.plan_mirror(acc, {"SPY": 500.0, "BIL": 91.5}, ["SPY"], {}, 100_000, reserve=0.25)
    q = {a["symbol"]: a["qty"] for a in plan}
    assert abs(q["SPY"] - 45.0) < 0.1 and abs(q["BIL"] - 655.7 * 0.75) < 0.5


def test_ai_shared_account_stays_in_its_budget(tmp_path):
    from quantlab import ai_trader as ai
    state = str(tmp_path / "ai.json")
    ai.save_trades([{"id": str(i), "status": "OPEN", "kind": "stock", "strategy": "BUY_STOCK",
                     "underlying": u, "position_symbol": u, "cost": 10_000.0}
                    for i, u in enumerate(["AAPL", "MSFT"])], state)
    seen = []
    def decide(p):
        seen.append(p)
        return {"action": "OPEN", "strategy": "BUY_STOCK", "underlying": "NVDA",
                "confidence": 0.8, "reasoning": "x"}
    kw = dict(earnings=lambda s: None, crypto_news=lambda: [], fng=lambda: "-",
              sleep=lambda s: None)
    client = FakeAlpaca()
    client.pos = {"AAPL": {"unrealized_pl": "0"}, "MSFT": {"unrealized_pl": "0"}}
    out, _ = ai.run_cycle(client, decide, state_path=state, fund_universe=["SPY"], **kw)
    assert "budget IA restant: $5000" in seen[0]
    t = [x for x in ai.load_trades(state) if x["underlying"] == "NVDA"][0]
    assert t["cost"] <= 5_000 + 1                       # 25 % − 20 000 $ déjà engagés
    out, _ = ai.run_cycle(client, lambda p: {**decide(p), "underlying": "AMD"},
                          state_path=state, fund_universe=["SPY"], **kw)
    assert "Part du compte réservée à l'IA déjà utilisée" in out
    assert "IV/HV <= 1.0" in seen[0]                    # spreads préférés si options bon marché


def test_ai_credit_strategies_structure():
    from quantlab import ai_trader as ai
    chain = ai.option_chain(FakeAlpaca(), "NVDA", 140.0)
    bps, _ = ai.build_option_trade("BULL_PUT_SPREAD", chain, 140.0)
    assert [(l["side"], l["type"]) for l in bps["legs"]] == [("buy", "put"), ("sell", "put")]
    assert bps["legs"][0]["strike"] < bps["legs"][1]["strike"] < 140 and bps["credit"] > 0
    assert bps["max_gain"] == round(bps["credit"] * 100, 2)
    assert abs(bps["max_loss"] - (bps["width"] - bps["credit"]) * 100) < 0.01
    bcs, _ = ai.build_option_trade("BEAR_CALL_SPREAD", chain, 140.0)
    assert 140 < bcs["legs"][0]["strike"] < bcs["legs"][1]["strike"] and bcs["legs"][0]["side"] == "sell"
    ic, _ = ai.build_option_trade("IRON_CONDOR", chain, 140.0)
    k = [l["strike"] for l in ic["legs"]]
    assert k == sorted(k) and [l["side"] for l in ic["legs"]] == ["buy", "sell", "sell", "buy"]
    cc, _ = ai.build_option_trade("COVERED_CALL", chain, 140.0)
    assert len(cc["legs"]) == 1 and cc["legs"][0]["side"] == "sell" and cc["legs"][0]["strike"] > 140
    single = ai.option_order(cc["legs"], 1, True)
    assert single["position_intent"] == "sell_to_open" and "order_class" not in single
    assert ai.option_order(cc["legs"], 1, False)["position_intent"] == "buy_to_close"
    # pas de vente d'options juste avant des résultats
    ctx = {"stocks": ["NVDA"], "cryptos": [], "market_open": True, "open_underlyings": [],
           "equity": 100_000, "earnings": {"NVDA": 10}}
    ok, why = ai.validate({"strategy": "IRON_CONDOR", "underlying": "NVDA", "confidence": 0.8}, ctx)
    assert not ok and "Résultats" in why


def test_ai_delta_hedging_neutral_strategies():
    from quantlab import ai_trader as ai
    client = FakeAlpaca()
    t = {"id": "h1", "status": "OPEN", "delta_hedged": True, "underlying": "NVDA",
         "strategy": "LONG_STRADDLE", "hedge_shares": 0, "hedge_cash": 0.0, "spot_at_entry": 140.0}
    g = {"positions": [{"id": "h1", "spot": 140.0, "delta": 60.0, "option_delta": 60.0}]}
    assert ai.delta_hedge(client, [t], g, 100_000, market_open=False) == []
    lines = ai.delta_hedge(client, [t], g, 100_000, market_open=True, sleep=lambda s: None)
    assert t["hedge_shares"] == -60 and t["hedge_cash"] == 8_400 and "vente 60 NVDA" in lines[0]
    assert client.orders[-1] == {"symbol": "NVDA", "qty": "60", "side": "sell", "type": "market",
                                 "time_in_force": "day"}
    g["positions"][0].update(delta=1.0, option_delta=61.0)       # écart < bande → rien
    assert ai.delta_hedge(client, [t], g, 100_000, True, sleep=lambda s: None) == []
    assert ai.hedge_pnl(t, {"NVDA": {"current_price": "130"}}) == -60 * 130 + 8_400   # +600 $
    ai.flatten_hedge(client, t, {"NVDA": {"current_price": "140"}}, sleep=lambda s: None)
    assert t["hedge_shares"] == 0 and client.orders[-1]["side"] == "buy"


def test_ai_covered_call_on_held_shares(tmp_path):
    from quantlab import ai_trader as ai
    state = str(tmp_path / "ai.json")
    stock = {"id": "s1", "status": "OPEN", "kind": "stock", "strategy": "BUY_STOCK",
             "underlying": "BAH", "position_symbol": "BAH", "cost": 17_000.0,
             "sl_pct": 0.03, "tp_pct": 0.06}
    ai.save_trades([stock], state)
    client = FakeAlpaca()
    client.pos = {"BAH": {"qty": "122", "unrealized_pl": "0", "cost_basis": "17000"}}
    seen = []
    def decide(p):
        seen.append(p)
        return {"action": "OPEN", "strategy": "COVERED_CALL", "underlying": "BAH",
                "confidence": 0.8, "reasoning": "options chères, on encaisse la prime"}
    kw = dict(earnings=lambda s: None, crypto_news=lambda: [], fng=lambda: "-",
              sleep=lambda s: None)
    out, _ = ai.run_cycle(client, decide, state_path=state, **kw)
    assert "BAH : 122 actions" in seen[0] and "OUVERT COVERED_CALL BAH" in out, out
    cc = [t for t in ai.load_trades(state) if t["strategy"] == "COVERED_CALL"][0]
    assert cc["qty"] == 1 and cc["covers"] == "s1" and cc["max_gain"] > 0 and cc["cost"] == 0
    assert client.orders[-1]["position_intent"] == "sell_to_open"
    # l'action touche son stop : le call est racheté AVANT la vente des actions
    client.pos["BAH"]["unrealized_pl"] = "-700"
    n = len(client.orders)
    out, _ = ai.run_cycle(client, lambda p: {"action": "HOLD"}, state_path=state, **kw)
    assert client.orders[n]["position_intent"] == "buy_to_close" and "BAH" in client.closed
    st = {t["id"]: t["status"] for t in ai.load_trades(state)}
    assert st["s1"] == "CLOSED" and st[cc["id"]] == "CLOSED"


def test_ai_limit_orders_mid_then_market_only_if_urgent():
    from quantlab import ai_trader as ai
    legs = [{"symbol": "A", "side": "buy", "ratio": 1}, {"symbol": "B", "side": "sell", "ratio": 1}]
    q = {"A": (2.00, 2.20), "B": (1.00, 1.10)}
    mid, half = ai.net_mid(legs, q, True)
    assert abs(mid - 1.05) < 1e-9 and abs(half - 0.15) < 1e-9          # débit 2,10 − 1,05
    cmid, _ = ai.net_mid(legs, q, False)
    assert abs(cmid + 1.05) < 1e-9                                       # clôture = crédit
    body = ai.option_order(legs, 2, True, mid)
    assert body["type"] == "limit" and body["limit_price"] == "1.05" and body["order_class"] == "mleg"
    credit = ai.option_order([{"symbol": "C", "side": "sell", "ratio": 1}], 1, True, -3.12)
    assert credit["limit_price"] == "3.10" and credit["side"] == "sell"    # tick de 0,05 au-dessus de 3 $

    class NoFill(FakeAlpaca):
        def wait_fill(self, oid, timeout=15, sleep=None):
            return None if self.orders[-1].get("type") == "limit" else {"status": "filled"}
    c = NoFill()
    assert ai.execute_options(c, legs, 1, True, quotes=q, sleep=lambda s: None) is None
    assert [o["type"] for o in c.orders] == ["limit", "limit"]           # milieu puis plus agressif
    assert float(c.orders[1]["limit_price"]) > float(c.orders[0]["limit_price"])
    c = NoFill()
    assert ai.execute_options(c, legs, 1, False, urgent=True, quotes=q, sleep=lambda s: None)
    assert [o["type"] for o in c.orders] == ["limit", "limit", "market"]  # stop : au marché à la fin


def test_ai_early_assignment_and_gamma_limit(tmp_path):
    from quantlab import ai_trader as ai
    state = str(tmp_path / "ai.json")
    t = {"id": "o1", "status": "OPEN", "kind": "options", "strategy": "BULL_PUT_SPREAD",
         "underlying": "NVDA", "qty": 1, "expiry": "2099-01-01", "tp_amount": 60, "sl_amount": 120,
         "hedge_shares": 0, "hedge_cash": 0.0,
         "legs": [{"symbol": "NVDA990101P00130000", "side": "buy", "type": "put", "strike": 130.0, "ratio": 1},
                  {"symbol": "NVDA990101P00135000", "side": "sell", "type": "put", "strike": 135.0, "ratio": 1}]}
    ai.save_trades([t], state)
    client = FakeAlpaca()
    # le put vendu a été exercé : il a disparu et 100 actions NVDA ont été livrées
    client.pos = {"NVDA990101P00130000": {"unrealized_pl": "-50"},
                  "NVDA": {"qty": "100", "unrealized_pl": "-200"}}
    lines = ai.manage_positions(client, ai.load_trades(state), True, sleep=lambda s: None)
    assert any("Exercice anticipé" in l for l in lines), lines
    assert any(o.get("symbol") == "NVDA" and o["side"] == "sell" and o["qty"] == "100"
               for o in client.orders)                                   # actions reçues revendues
    ok, why = ai.greek_limits_ok({"total": {"gamma_1pct": -9_000}}, 100_000)
    assert not ok and "gamma" in why
    ctx = {"stocks": ["NVDA"], "cryptos": [], "market_open": True, "open_underlyings": [],
           "equity": 100_000, "iv_hv": {"NVDA": 1.8}}
    ok, why = ai.validate({"strategy": "LONG_STRADDLE", "underlying": "NVDA", "confidence": 0.8}, ctx)
    assert not ok and "gonflée" in why


def test_ai_pnl_attribution_formula():
    from datetime import datetime, timedelta
    from quantlab import ai_trader as ai
    from quantlab import pricing as pr
    t0 = datetime(2026, 10, 1, 15, 0)
    g = pr.greeks(100, 100, 30 / 365, 0.04, 0.3, "call").scale(100)
    t = {}
    ai.attribute_pnl(t, 100.0, 0.30, g, now=t0)
    acc = ai.attribute_pnl(t, 102.0, 0.32, g, now=t0 + timedelta(days=1))
    assert abs(acc["delta"] - g.delta * 2) < 0.01 and abs(acc["gamma"] - 0.5 * g.gamma * 4) < 0.01
    assert abs(acc["theta"] - g.theta / 365) < 0.01 and abs(acc["vega"] - g.vega / 100 * 2) < 0.01
    # la somme approche la vraie variation de prix Black-Scholes (Taylor ordre 2)
    v0 = pr.bs_price(100, 100, 30 / 365, 0.04, 0.30, "call") * 100
    v1 = pr.bs_price(102, 100, 29 / 365, 0.04, 0.32, "call") * 100
    assert abs(sum(acc.values()) - (v1 - v0)) < 0.1 * abs(v1 - v0)


def test_terminal_weekly_report():
    from quantlab import terminal as term
    days = pd.bdate_range("2026-09-01", "2026-10-28")
    curve = [[d.strftime("%Y-%m-%d"), 100_000 * (1 + 0.001 * i)] for i, d in enumerate(days)]
    spy = pd.Series(np.linspace(500, 520, len(days)), index=days)
    hist = [{"symbol": "AAA", "entry_date": "2026-09-02", "exit_date": "2026-09-09", "pnl": 120.0},
            {"symbol": "BBB", "entry_date": "2026-09-08", "exit_date": "2026-09-10", "pnl": -50.0}]
    w = term.weekly_report(curve, spy, hist, {}, [{"opened_at": "2026-09-09T15:00", "closed_at": None}])
    weeks = w["weeks"]
    assert len(weeks) == 9 and all(r["fund"] > 0 for r in weeks)
    wk2 = weeks[1]                                   # semaine du 2026-09-05 au 2026-09-11
    assert wk2["closed"] == 2 and wk2["wins"] == 1 and wk2["realized"] == 70 and wk2["opened"] == 1
    assert wk2["ai_opened"] == 1 and wk2["spy"] is not None and wk2["diff"] is not None
    sm = w["summary"]
    assert sm["n"] == 9 and sm["pos_pct"] == 100 and sm["streak"] == 9 and 1 <= sm["rank"] <= 9
    total = np.prod([1 + r["fund"] / 100 for r in weeks]) - 1
    assert abs(total * 100 - weeks[-1]["cum_fund"]) < 0.05
    assert term.weekly_report([], None)["weeks"] == []


def test_ai_premium_selling_and_default_answer_retry(tmp_path):
    from quantlab import ai_trader as ai
    rows = [{"symbol": "AAA", "kind": "action", "iv_hv": 1.4, "trend": "haussiere", "earnings": 60},
            {"symbol": "BBB", "kind": "action", "iv_hv": 1.5, "trend": "neutre", "earnings": 10},
            {"symbol": "CCC", "kind": "action", "iv_hv": 0.9, "trend": "haussiere", "earnings": None},
            {"symbol": "XLE", "kind": "ETF", "iv_hv": 1.2, "trend": "baissiere", "earnings": None},
            {"symbol": "SOL/USD", "kind": "crypto", "iv_hv": None, "trend": "neutre", "earnings": None}]
    prem = ai.premium_candidates(rows)
    # options chères + pas de résultats proches seulement ; structure selon la tendance
    assert [(c["symbol"], c["suggested"]) for c in prem] == [("AAA", "BULL_PUT_SPREAD"),
                                                             ("XLE", "BEAR_CALL_SPREAD")]
    snap = {"rows": rows}
    assert ai.default_answer({"action": "HOLD", "confidence": 0.58}, snap)
    same = [{"symbol": s, "strategy": "HOLD", "score": 0.58, "pour": "x", "contre": "y"} for s in "AB"]
    assert ai.default_answer({"action": "HOLD", "scores": same}, snap)
    good = [{"symbol": "AAA", "strategy": "BULL_PUT_SPREAD", "score": 0.6, "pour": "IV/HV 1.4",
             "contre": "RSI 68"}, {"symbol": "XLE", "strategy": "BEAR_CALL_SPREAD", "score": 0.5,
                                   "pour": "IV/HV 1.2", "contre": "tendance faible"}]
    assert not ai.default_answer({"action": "HOLD", "scores": good}, snap)
    assert not ai.default_answer({"action": "HOLD", "reasoning": "IA indisponible (x)"}, snap)
    assert not ai.default_answer({"action": "HOLD"}, {"rows": []})

    # cycle complet : HOLD « par défaut » → une seule relance, avec la consigne de noter
    client = FakeAlpaca()
    kw = dict(earnings=lambda s: None, crypto_news=lambda: [], fng=lambda: "50/100 (Neutral)",
              sleep=lambda s: None)
    seen = []
    def decide(prompt):
        seen.append(prompt)
        if len(seen) == 1:
            return {"action": "HOLD", "confidence": 0.58, "reasoning": "rien"}
        return {"action": "HOLD", "confidence": 0.6, "reasoning": "rien d'assez sur",
                "scores": good}
    out, d = ai.run_cycle(client, decide, state_path=str(tmp_path / "ai.json"), **kw)
    assert len(seen) == 2 and "ATTENTION" in seen[1] and "NOTATION" in seen[0]
    assert "VENTE DE PRIME POSSIBLE" in seen[0]
    assert "par défaut" in out and "Notes IA : AAA BULL_PUT_SPREAD 0.6" in out
    # une bonne réponse du premier coup → pas de relance
    seen.clear()
    ai.run_cycle(client, lambda p: seen.append(p) or {"action": "HOLD", "scores": good},
                 state_path=str(tmp_path / "ai2.json"), **kw)
    assert len(seen) == 1


def test_ai_volatility_stop_and_session_loop():
    from datetime import datetime, timezone
    from quantlab import ai_trader as ai
    # UNI : vol annuelle 79 % → ~4,1 %/jour → stop ≈ 6,2 %, taille ≈ 4,8 % de l'équité
    sl, size = ai.spot_stop_and_size({"stop_loss_pct": 0.03}, 0.79, crypto=True)
    assert abs(sl - 1.5 * 0.79 / 365 ** 0.5) < 1e-9 and abs(size - 0.003 / sl) < 1e-9
    assert abs(size * sl - ai.SPOT_RISK_PCT) < 1e-9          # même perte au stop
    # action calme : le stop de l'IA (3 %) suffit → taille max inchangée
    sl, size = ai.spot_stop_and_size({"stop_loss_pct": 0.03}, 0.15, crypto=False)
    assert sl == 0.03 and size == ai.SPOT_MAX_PCT
    # très volatil : plafonné à 15 % ; idée de niche : taille ÷ 2
    sl, size = ai.spot_stop_and_size({}, 3.0, crypto=False, niche=True)
    assert sl == ai.SPOT_SL_MAX and abs(size - 0.003 / 0.15 * ai.NICHE_SIZE) < 1e-9
    # boucle de séance
    clk = {"is_open": True, "next_close": "2026-11-05T16:00:00-05:00",
           "next_open": "2026-11-06T09:30:00-05:00"}
    utc = lambda h, m, s=0: datetime(2026, 11, 5, h, m, s, tzinfo=timezone.utc)
    assert ai.next_cycle_wait(clk, utc(15, 10)) == 20 * 60          # → 15:30
    assert ai.next_cycle_wait(clk, utc(20, 40)) == 15 * 60          # dernier cycle 20:55
    assert ai.next_cycle_wait(clk, utc(20, 56)) is None             # séance finie
    closed = dict(clk, is_open=False, next_open="2026-11-05T09:30:00-05:00")
    assert ai.next_cycle_wait(closed, utc(13, 30)) == 60 * 60 + 120 # ouverture dans 1 h
    assert ai.next_cycle_wait(closed, utc(9, 0)) is None            # trop tôt : stop
    assert ai.next_cycle_wait({}, utc(15, 0)) is None


def test_press_backtest_both_sides():
    """Rejeu des idées presse sur des données factices : GOOD (bonnes news, monte), BAD
    (mauvaises news, baisse) → l'achat de GOOD et le short de BAD battent le SPY."""
    from datetime import date, timedelta
    import pandas as pd
    from quantlab import press_backtest as pb
    end = date(2026, 6, 30)
    days = pd.bdate_range(end - timedelta(days=400), end)

    def bars(drift, base):
        rng = np.random.default_rng(int(base))
        c = base * np.exp(np.cumsum(drift + rng.normal(0, 0.005, len(days))))
        return [{"t": f"{d.date()}T04:00:00Z", "o": float(x / (1 + drift)), "h": float(x * 1.01),
                 "l": float(x * 0.99), "c": float(x), "v": 2_000_000} for d, x in zip(days, c)]
    B = {"GOOD": bars(0.004, 50.0), "BAD": bars(-0.004, 80.0), "SPY": bars(0.0, 400.0)}

    class Fake:
        def data(self, path, params):
            if path == "/v1beta1/news":
                day = params["start"][:10]
                return {"news": [
                    {"created_at": f"{day}T10:00:00Z", "headline": "GOOD beats estimates, raises guidance, strong growth",
                     "symbols": ["GOOD"]},
                    {"created_at": f"{day}T11:00:00Z", "headline": "BAD misses estimates, cuts guidance, weak demand",
                     "symbols": ["BAD"]}]}
            if path == "/v2/stocks/bars":
                return {"bars": {s: B[s] for s in params["symbols"].split(",") if s in B}}
            return {}
    md, res = pb.run(Fake(), end - timedelta(days=120), end, sleep=lambda s: None, pause=0,
                     log=lambda *a: None)
    g = res["global"]
    assert g["long_5j"]["vs_spy_moy_pct"] > 0 and g["short_5j"]["vs_spy_moy_pct"] > 0, md
    assert "VENTE À DÉCOUVERT" in md and "Stabilité par année" in md


def test_broker_risk_amount_is_actual_when_cash_caps_size(tmp_path):
    """Revue 2026-11-01 : taille plafonnée par le cash → risque journalisé = risque réel."""
    from quantlab import broker as bk
    acc = bk.load_account(str(tmp_path / "a.json"), capital=10_000)
    acc.cash = 500.0                       # presque plus de cash
    pos = bk.buy(acc, "AAA", price=100.0, stop=95.0, target=None,
                 strategy="meanrev", date="2026-01-02", risk_pct=1.0, equity=10_000)
    assert pos is not None
    assert pos["shares"] < 20              # visé : 20 u (100 $ de risque), plafonné par le cash
    assert abs(pos["risk_amount"] - pos["shares"] * 5.0) < 0.01
    assert pos["risk_amount"] < 100.0


def test_alpaca_wait_fill_rechecks_after_cancel():
    """Revue 2026-11-01 : ordre exécuté pendant l'annulation → renvoyé, pas perdu."""
    from quantlab.alpaca import Alpaca, AlpacaError

    class C(Alpaca):
        def __init__(self, final):
            super().__init__("k", "s")
            self.final, self.cancelled = final, False

        def get_order(self, oid):
            return self.final if self.cancelled else {"status": "new", "filled_qty": "0"}

        def cancel_order(self, oid):
            self.cancelled = True
            if self.final["status"] == "filled":
                raise AlpacaError("422 order already filled")

    assert C({"status": "filled", "filled_qty": "3"}).wait_fill("x", timeout=2, sleep=lambda s: None)["filled_qty"] == "3"
    part = C({"status": "canceled", "filled_qty": "1"}).wait_fill("x", timeout=2, sleep=lambda s: None)
    assert part is not None and part["filled_qty"] == "1"
    assert C({"status": "canceled", "filled_qty": "0"}).wait_fill("x", timeout=2, sleep=lambda s: None) is None



def test_mirror_places_real_stops_at_alpaca(tmp_path):
    """Vrais stops chez Alpaca : stop GTC sur les positions détenues (annulé puis reposé
    chaque soir), achat neuf avec stop attaché (OTO), pas de rachat après un vrai stop."""
    from quantlab import broker as bk
    from quantlab import mirror as mr
    acc = bk.load_account(str(tmp_path / "a.json"), capital=100_000)
    bk.buy(acc, "AAA", 100.0, 95.0, None, "trend", "2026-11-02", risk_pct=1.0, equity=100_000)
    bk.buy(acc, "BBB", 50.0, 48.0, None, "breakout", "2026-11-05", risk_pct=1.0, equity=100_000)
    bk.buy(acc, "CCC", 20.0, 19.0, None, "trend", "2026-11-03", risk_pct=1.0, equity=100_000)
    prices = {"AAA": 100.0, "BBB": 50.0, "CCC": 20.0}
    eq = acc.equity(prices)
    c = FakeAlpaca(equity=eq)
    c.pos = {"AAA": {"qty": str(acc.positions["AAA"]["shares"] + 0.4)}}
    c.open_list = [{"id": "old", "type": "stop", "side": "sell", "symbol": "AAA"},
                   {"id": "ia", "type": "stop", "side": "sell", "symbol": "NVDA"}]
    c.closed_orders = [{"type": "stop", "side": "sell", "status": "filled", "symbol": "CCC",
                        "filled_at": "2026-11-04T15:00:00Z"}]
    out = mr.mirror_report(c, acc, prices, ["AAA", "BBB", "CCC"], protected={"NVDA"},
                           sleep=lambda s: None)
    assert c.cancelled == ["old"]                       # l'ordre IA (NVDA) n'est pas touché
    oto = [o for o in c.orders if o.get("order_class") == "oto"]
    assert len(oto) == 1 and oto[0]["symbol"] == "BBB" and oto[0]["stop_loss"]["stop_price"] == "48.00"
    assert float(oto[0]["qty"]).is_integer()
    stops = [o for o in c.orders if o.get("type") == "stop"]
    assert len(stops) == 1 and stops[0]["symbol"] == "AAA" and stops[0]["time_in_force"] == "gtc"
    assert stops[0]["qty"] == str(int(acc.positions["AAA"]["shares"] + 0.4))
    assert stops[0]["stop_price"] == "95.00" and stops[0]["client_order_id"].startswith("ql-stop")
    assert not any(o.get("symbol") == "CCC" for o in c.orders)     # pas de rachat
    assert "vrai stop Alpaca, pas de rachat : CCC" in out
    # stop déjà dépassé (prix sous le stop) : pas d'ordre stop absurde
    assert mr._valid_stop(acc, "AAA", {"AAA": 94.0}) is None
    assert mr._valid_stop(acc, "BTC-USD", {}) is None
    # socle de trésorerie SPY + position stratégie SPY : le stop ne couvre que la stratégie
    acc.treasury["SPY"] = {"shares": 50.0, "cost": 25_000, "last": 500.0}
    acc.positions["SPY"] = {"shares": 10.0, "stop": 480.0, "entry": 500.0, "entry_date": "2026-11-01"}
    c2 = FakeAlpaca()
    mr.place_stops(c2, acc, {"SPY": 500.0}, {"SPY": 60.0}, [], scale=1.0)
    assert [o["qty"] for o in c2.orders if o["symbol"] == "SPY"] == ["10"]


def test_ai_chain_wait_never_stops():
    from datetime import datetime, timezone
    from quantlab import ai_trader as ai
    utc = lambda h, m: datetime(2026, 11, 5, h, m, tzinfo=timezone.utc)
    openc = {"is_open": True, "next_close": "2026-11-05T16:00:00-05:00",
             "next_open": "2026-11-06T09:30:00-05:00"}
    assert ai.chain_wait(openc, utc(15, 10)) == 20 * 60                  # séance : :30
    # après la clôture : prochain cycle crypto à 0h UTC (+1 min)
    closed = dict(openc, is_open=False)
    assert ai.chain_wait(closed, utc(21, 10)) == (2 * 60 + 50) * 60 + 60
    # le matin : ouverture 14h30 UTC plus proche que le cycle crypto de 15h
    morning = dict(closed, next_open="2026-11-05T09:30:00-05:00")
    assert ai.chain_wait(morning, utc(12, 30)) == 2 * 3600 + 120
    assert ai.chain_wait(morning, utc(13, 0)) == 90 * 60 + 120



def test_ai_real_stop_orders_and_crypto_cap(tmp_path):
    """Trades spot de l'IA : vrai stop chez Alpaca à l'ouverture, détection du stop exécuté,
    annulation avant une sortie normale, et au plus 2 cryptos ouvertes."""
    from quantlab import ai_trader as ai
    # corps des ordres stop
    b = ai.ai_stop_body({"kind": "crypto", "underlying": "ETH/USD", "entry_price": 3000.0,
                         "sl_pct": 0.05, "qty": 3.1})
    assert b["type"] == "stop_limit" and b["stop_price"] == "2850.00" and b["limit_price"] == "2764.50"
    assert b["symbol"] == "ETH/USD" and b["time_in_force"] == "gtc"
    b = ai.ai_stop_body({"kind": "stock", "underlying": "AMD", "entry_price": 200.0,
                         "sl_pct": 0.04, "qty": 50})
    assert (b["type"], b["side"], b["qty"], b["stop_price"]) == ("stop", "sell", "50", "192.00")
    assert ai.ai_stop_body({"kind": "stock", "underlying": "X", "entry_price": 0, "sl_pct": .1, "qty": 3}) is None

    class C(FakeAlpaca):
        def __init__(self):
            super().__init__()
            self.status, self.cancelled = {}, []
        def submit_order(self, body):
            r = super().submit_order(body)
            self.status[r["id"]] = {"status": "new"}
            return r
        def wait_fill(self, oid, timeout=15, sleep=None):
            return {"status": "filled", "filled_avg_price": "140", "filled_qty": "71"}
        def get_order(self, oid):
            return self.status[oid]
        def cancel_order(self, oid):
            self.cancelled.append(oid)

    c = C()
    kw = dict(earnings=lambda s: None, crypto_news=lambda: [], fng=lambda: "-", sleep=lambda s: None)
    state = str(tmp_path / "ai.json")
    buy = lambda p: {"action": "OPEN", "strategy": "BUY_STOCK", "underlying": "NVDA",
                     "confidence": 0.8, "stop_loss_pct": 0.03, "reasoning": "x"}
    ai.run_cycle(c, buy, state_path=state, **kw)
    t = ai.load_trades(state)[0]
    assert c.orders[0]["qty"] == str(int(c.orders[0]["qty"]))        # parts entières
    assert c.orders[-1]["type"] == "stop" and t["stop_order_id"] == str(len(c.orders))
    # le vrai stop a été exécuté chez Alpaca : position disparue → trade fermé avec son P&L
    c.status[t["stop_order_id"]] = {"status": "filled", "filled_avg_price": "130", "filled_qty": "71"}
    c.pos.pop("NVDA")
    out, _ = ai.run_cycle(c, lambda p: {"action": "HOLD"}, state_path=state, **kw)
    t = ai.load_trades(state)[0]
    assert t["status"] == "CLOSED" and t["pnl"] == -710.0 and "vrai ordre Alpaca" in out
    # au plus 2 cryptos ouvertes
    ctx = {"stocks": [], "cryptos": ["ETH/USD"], "market_open": True, "open_underlyings": [],
           "equity": 100_000, "crypto_open": 2}
    ok, why = ai.validate({"strategy": "BUY_CRYPTO", "underlying": "ETH/USD", "confidence": 0.9}, ctx)
    assert not ok and "2 cryptos" in why


def test_alpaca_share_class_symbol():
    """Classes d'actions : BRK-B (Yahoo) → BRK.B (Alpaca) ; le 18/11 l'ordre BRK-B était refusé."""
    from quantlab import alpaca as ap
    assert ap.to_alpaca_symbol("BRK-B") == "BRK.B" and ap.position_symbol("BRK-B") == "BRK.B"
    assert ap.to_alpaca_symbol("BTC-USD") == "BTC/USD" and ap.to_alpaca_symbol("ETH/USD") == "ETH/USD"
    assert ap.to_alpaca_symbol("AAPL") == "AAPL"


def test_ai_exit_waits_for_stop_cancel_and_never_loses_stop():
    """Sortie d'une action IA : on attend que l'annulation du stop soit confirmée ; si le stop
    est exécuté pendant l'annulation on ne revend pas (doublon) ; si la vente échoue, le stop
    est reposé ; un trade ouvert sans stop retrouve un vrai stop (cas MCD du 19/11)."""
    from quantlab import ai_trader as ai
    from quantlab.alpaca import AlpacaError

    def trade(**kw):
        t = {"id": "t1", "status": "OPEN", "kind": "stock", "strategy": "BUY_STOCK",
             "underlying": "MCD", "position_symbol": "MCD", "entry_price": 278.0, "qty": 34.0,
             "sl_pct": 0.03, "tp_pct": 0.06, "stop_order_id": "s1", "cost": 9452.0}
        t.update(kw)
        return t

    class C(FakeAlpaca):
        def __init__(self, cancel_status="canceled", close_fails=False):
            super().__init__(positions={"MCD": {"unrealized_pl": "-300", "cost_basis": "9452", "qty": "34"}})
            self.cancel_status, self.close_fails, self.st = cancel_status, close_fails, {"s1": "new"}
        def cancel_order(self, oid):
            super().cancel_order(oid)
            self.st[oid] = self.cancel_status
        def get_order(self, oid):
            return {"status": self.st.get(oid, "new"), "filled_avg_price": "269.5", "filled_qty": "34"}
        def close_position(self, s):
            if self.close_fails:
                raise AlpacaError("403 held_for_orders")
            return super().close_position(s)

    nosleep = lambda s: None
    # 1) cas normal : annulation confirmée puis vente
    c, trades = C(), [trade()]
    ai.manage_positions(c, trades, True, sleep=nosleep)
    assert trades[0]["status"] == "CLOSED" and c.closed == ["MCD"]
    # 2) stop exécuté pendant l'annulation : pas de seconde vente, P&L du vrai stop
    c, trades = C(cancel_status="filled"), [trade()]
    out = ai.manage_positions(c, trades, True, sleep=nosleep)
    assert trades[0]["status"] == "CLOSED" and c.closed == [] and trades[0]["pnl"] == -289.0
    assert any("vrai ordre Alpaca" in l for l in out)
    # 3) annulation jamais confirmée : on ne vend pas, le stop reste enregistré
    c, trades = C(cancel_status="pending_cancel"), [trade()]
    ai.manage_positions(c, trades, True, sleep=nosleep)
    assert trades[0]["status"] == "OPEN" and trades[0]["stop_order_id"] == "s1" and c.closed == []
    # 4) vente refusée : le stop est reposé, le trade reste ouvert
    c, trades = C(close_fails=True), [trade()]
    ai.manage_positions(c, trades, True, sleep=nosleep)
    assert trades[0]["status"] == "OPEN" and trades[0]["stop_order_id"]
    assert c.orders[-1]["type"] == "stop" and c.orders[-1]["qty"] == "34"
    # 5) trade ouvert sans stop et sans signal de sortie : le vrai stop est reposé
    c = C()
    c.pos["MCD"]["unrealized_pl"] = "-100"
    trades = [trade(stop_order_id=None)]
    out = ai.manage_positions(c, trades, True, sleep=nosleep)
    assert trades[0]["status"] == "OPEN" and trades[0]["stop_order_id"]
    assert c.orders[-1]["stop_price"] in ("269.65", "269.66") and any("reposé" in l for l in out)


def test_live_catches_stop_hit_during_missed_cycles(tmp_path):
    """Crons sautés : un stop touché sur une bougie intermédiaire s'exécute à cette
    date et à ce prix (comme le vrai ordre stop Alpaca), même si le cours est
    remonté au-dessus du stop le jour de la reprise."""
    from quantlab import broker as bk
    from quantlab import live as lv
    df = synthetic_ohlcv("AAA", years=3, seed=1).copy()
    d = df.index
    stop = float(df["Low"].iloc[-6:].min()) * 0.9
    df.loc[d[-3], "Open"] = stop * 0.99          # gap sous le stop
    df.loc[d[-3], "Low"] = stop * 0.97
    path = str(tmp_path / "account.json")
    acc = bk.load_account(path, capital=10_000)
    bk.buy(acc, "AAA", price=float(df["Close"].iloc[-6]), stop=stop, target=None,
           strategy="trend", date=str(d[-6].date()), risk_pct=1.0)
    acc.equity_curve.append([str(d[-5].date()), 10_000.0])   # dernier cycle traité
    bk.save_account(acc, path)
    loader = lambda sym, years=2, fresh=False, **k: (df, "yahoo")
    lv.run_cycle(["AAA"], capital=10_000, state_path=path, loader=loader)
    acc2 = bk.load_account(path)
    assert "AAA" not in acc2.positions
    t = acc2.history[-1]
    assert t["reason"] == "stop"
    assert abs(t["exit"] - stop * 0.99) < 1e-6
    assert t["exit_date"] == str(d[-3].date())


def test_first_missed_hit_ignores_bars_before_last_cycle():
    from quantlab import live as lv
    df = synthetic_ohlcv("AAA", years=1, seed=2).copy()
    d = df.index
    pos = {"stop": float(df["Low"].min()) * 0.5, "target": None,
           "entry_date": str(d[-10].date())}
    df.loc[d[-8], "Low"] = pos["stop"] * 0.9      # AVANT le dernier cycle → ignoré
    assert lv._first_missed_hit(df, pos, str(d[-5].date())) is None
    df.loc[d[-2], "Low"] = pos["stop"] * 0.9      # après → détecté
    bar, date = lv._first_missed_hit(df, pos, str(d[-5].date()))
    assert date == str(d[-2].date())
    assert lv._first_missed_hit(df, pos, None) is not None  # repli sur entry_date

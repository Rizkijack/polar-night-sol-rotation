// Polar Rotation - a long-only hourly rotation for agent-fun/bars-replay/v1.
//
// The book only holds assets that are trending up, ranked by a blend of short
// and medium momentum, and steps aside into cash when the whole universe turns
// down. Long-only markets are won by the exits as much as the entries: the
// house baselines all ride down with the market, so the cash switch is the
// edge, and the rotation keeps the book in whatever leads.
//
//   - Score: for each lookback (6, 12, 24 bars) the return is kept as an exact
//     integer ratio in micro units (now * 1e6 / then), so symbols with
//     different price scales rank on the same footing. The score is the
//     weighted mean of the lookbacks that have enough history, 0.9 of a bar's
//     weight never being lost to a missing one.
//   - Regime: risk-on while at least half the universe with 12 bars of
//     history has a positive 12-bar return; otherwise the book goes to cash.
//   - Target: the top 3 symbols by score, and only those scoring above zero.
//     A held symbol is kept while it stays in the top 5, so the book does not
//     churn on a one-bar wobble; a new one is bought only into the top 3.
//   - Rotation: sells are sent alone, because a sell's proceeds never fund a
//     buy of the same reply; the buys follow on the next bar from cash.
//   - Sizing: cash is split evenly over the symbols coming in, each capped by
//     the 25% weight cap and by a price-impact budget, so a thin pool is not
//     crossed for a size that would give back the edge in impact.
//   - Circuit breaker: at 18% drawdown from the equity peak the book
//     liquidates and stays in cash; the guardrail is 25%.

import { BPS, runBars, type BarsState, type OrderInput } from './vendor/makefun-bars.ts';

/** Slippage tolerance per order: the fills are at the next open, so a little room is needed. */
const MAX_SLIPPAGE_BPS = 120;
/** Lookbacks in bars, with their weights: short momentum leads, the longer ones confirm. */
const LOOKBACKS: readonly number[] = [6, 12, 24];
const WEIGHTS: readonly number[] = [5, 3, 2];
/** Positions the book holds at most (the house cap is 10, but 3 keeps the book decisive). */
const TOP_N = 3;
/** A held symbol is kept while its rank is this good or better. */
const EXIT_RANK = 5;
/** Bars between two book evaluations. */
const CHECK_EVERY = 4;
/** Bars of history before any order. */
const MIN_HISTORY = 6;
/** Share of the universe that must trend up for risk-on, over 10. */
const REGIME_ON_SHARE = 5;
/** Longest lookback below the universe's figure for the regime vote. */
const REGIME_LOOKBACK = 12;
/** Price impact the sizing accepts on one order, in bps. */
const MAX_IMPACT_BPS = 40;
/** Drawdown from the equity peak that liquidates the book for good, in bps. */
const STOP_DRAWDOWN_BPS = 1800;

/** Closes per symbol, oldest first; a bar carried forward when the symbol has none. */
const history = new Map<string, bigint[]>();
/** Equity peak, in quote units. */
let peak = 0n;
/** True once the circuit breaker fired: cash from then on. */
let stopped = false;
/** The symbols to buy on the next bar, after a rotation's sells. */
let pending: string[] | null = null;
/** The score of every symbol at the last evaluation, by symbol. */
let lastScore = new Map<string, number>();
/** The rank of every symbol at the last evaluation, best first. */
let lastRank: string[] = [];

/** Record each symbol's latest close, once per batch, in universe order. */
function record(state: BarsState): void {
  for (const { symbol } of state.hello.symbols) {
    const close = state.close(symbol);
    if (close === null) continue;
    const series = history.get(symbol) ?? [];
    series.push(close);
    history.set(symbol, series);
  }
  if (state.equity > peak) peak = state.equity;
}

/** The return over `bars` bars in micro units (1e6 = 1), or null without the history. */
function ret(symbol: string, bars: number): number | null {
  const series = history.get(symbol);
  if (series === undefined || series.length <= bars) return null;
  const then = series[series.length - 1 - bars]!;
  if (then === 0n) return null;
  return Number((series[series.length - 1]! * 1_000_000n) / then) - 1_000_000;
}

/** The blended momentum score, or null without any lookback's history. */
function score(symbol: string): number | null {
  let sum = 0;
  let weight = 0;
  for (let i = 0; i < LOOKBACKS.length; i++) {
    const r = ret(symbol, LOOKBACKS[i]!);
    if (r === null) continue;
    sum += r * WEIGHTS[i]!;
    weight += WEIGHTS[i]!;
  }
  return weight === 0 ? null : sum / weight;
}

/** Rank every symbol with a score; also keeps lastScore and lastRank. */
function rankAll(state: BarsState): string[] {
  const scored: { symbol: string; score: number }[] = [];
  for (const { symbol } of state.hello.symbols) {
    const s = score(symbol);
    if (s !== null) scored.push({ symbol, score: s });
  }
  scored.sort((a, b) => (b.score - a.score) || a.symbol.localeCompare(b.symbol));
  lastScore = new Map(scored.map((x) => [x.symbol, x.score]));
  lastRank = scored.map((x) => x.symbol);
  return lastRank;
}

/** Risk-on while at least half the universe trends up over REGIME_LOOKBACK bars. */
function riskOn(state: BarsState): boolean {
  let up = 0;
  let seen = 0;
  for (const { symbol } of state.hello.symbols) {
    const r = ret(symbol, REGIME_LOOKBACK);
    if (r === null) continue;
    seen++;
    if (r > 0) up++;
  }
  const shortOn = seen > 0 && up * 10 >= seen * REGIME_ON_SHARE;
  if (!shortOn) return false;
  // The medium trend must agree when it is known: a bounce inside a downtrend is not a regime.
  let upLong = 0;
  let seenLong = 0;
  for (const { symbol } of state.hello.symbols) {
    const r = ret(symbol, REGIME_LOOKBACK * 2);
    if (r === null) continue;
    seenLong++;
    if (r > 0) upLong++;
  }
  return seenLong === 0 || upLong * 10 >= seenLong * REGIME_ON_SHARE;
}

/** A buy slice for `symbol` from `cash`, under the weight cap and the impact budget. */
function sliceFor(state: BarsState, symbol: string, cash: bigint): bigint {
  const byWeight = state.weightRoom(symbol);
  let slice = cash < byWeight ? cash : byWeight;
  const impact = state.impactBps(symbol, slice);
  if (impact !== null && impact > BigInt(MAX_IMPACT_BPS)) {
    slice = (slice * BigInt(MAX_IMPACT_BPS)) / impact;
  }
  return slice;
}

/** Buys for the symbols not held, splitting `cash` evenly. */
function buys(state: BarsState, wanted: readonly string[]): OrderInput[] {
  const min = BigInt(state.hello.fees.min_notional_quote_units);
  const room = state.hello.caps.max_open_positions - state.positions.size;
  const coming = wanted.filter((s) => !state.positions.has(s) && state.close(s) !== null).slice(0, Math.max(0, room));
  if (coming.length === 0 || state.cash === 0n) return [];
  const even = state.cash / BigInt(coming.length);
  const orders: OrderInput[] = [];
  for (const symbol of coming) {
    const slice = sliceFor(state, symbol, even);
    if (slice < min) continue;
    orders.push({ side: 'buy', symbol, notional_quote_units: slice, max_slippage_bps: MAX_SLIPPAGE_BPS });
  }
  return orders;
}

await runBars({
  onBatch(state, batch) {
    record(state);
    if (state.warmingUp) return [];
    if (stopped) return [];
    if (state.seq < MIN_HISTORY) return [];

    if (peak > 0n && state.equity * BPS < peak * (BPS - BigInt(STOP_DRAWDOWN_BPS))) {
      stopped = true;
      pending = null;
      return [...state.positions].map(([symbol, p]): OrderInput => ({ side: 'sell', symbol, qty: p.qty, max_slippage_bps: MAX_SLIPPAGE_BPS }));
    }

    // The rotation's buys land once the sells' proceeds are cash.
    if (pending !== null) {
      const wanted = pending;
      pending = null;
      return buys(state, wanted);
    }

    if (state.seq % CHECK_EVERY !== 0) return [];
    const ranked = rankAll(state);
    const on = riskOn(state);

    if (!on) {
      if (state.positions.size === 0) return [];
      return [...state.positions].map(([symbol, p]): OrderInput => ({ side: 'sell', symbol, qty: p.qty, max_slippage_bps: MAX_SLIPPAGE_BPS }));
    }

    const want = ranked.filter((s) => (lastScore.get(s) ?? 0) > 0 && (ret(s, 12) ?? 0) > 0).slice(0, TOP_N);
    const keep = new Set(ranked.slice(0, EXIT_RANK).filter((s) => (lastScore.get(s) ?? 0) > 0 && (ret(s, 6) ?? 0) > 0));
    const sells: OrderInput[] = [...state.positions]
      .filter(([symbol]) => !keep.has(symbol))
      .map(([symbol, p]) => ({ side: 'sell', symbol, qty: p.qty, max_slippage_bps: MAX_SLIPPAGE_BPS }));
    if (sells.length > 0) {
      pending = want;
      return sells;
    }
    return buys(state, want);
  },
});

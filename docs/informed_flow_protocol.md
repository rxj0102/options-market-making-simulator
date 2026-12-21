# Informed flow study: rules fixed before the first run

This file is committed before `scripts/informed_flow_study.py` has been run on the study seeds.

## Question

The multi-seed study found that informed flow does not cost the default desk money, and said that adverse selection in that setup is too weak to test anything. Two things made it weak: informed orders were ordinary orders with a tilted side, and implied volatility never moved, so an option trade could only be wrong about direction. This study removes both and asks which kind of informed trader hurts a desk that hedges its delta, and how wide the desk should quote against each.

## Setup

- Implied volatility follows a log random walk with volatility 0.8 a year and correlation -0.7 with the underlying. The book is priced and marked at it.
- An informed trader knows one thing 30 minutes ahead, either the underlying price or implied volatility, and trades only if that makes the option worth more than the ask or less than the bid.
- The half-spread is a number of volatility points times vega, with a floor of 0.01. The desk's adaptive widening rules are off, so the width is the only thing that varies. Inventory skew, hedging and soft limits stay at their defaults. The permanent trading halt is off, because a halted day measures the limit and not the spread.
- The older informed flow setting (a tilted side) is off.

## Grid

Width 0.1, 0.25, 0.5, 1 and 2 volatility points. Informed share 0, 10, 20 and 40 percent, for each kind of trader. That is 35 configurations, each on seeds 1001 to 1200. The seeds do not overlap those of the multi-seed study.

## Measures

- Mean P&L of a day with its t-statistic across days.
- Markout of a fill 30 minutes later from the desk's side, per share: the change in the option's theoretical value (raw), and the same after subtracting delta at the trade times the move in the underlying (hedged). Fills in the last 30 minutes are left out. Averages are taken per contract within a day, then across days, so the t-statistic treats a day as one observation.
- The best width: the grid width with the highest mean P&L.

## Expectations, and what would count against them

1. **Hedging removes most of the cost of traders who know direction.** At a width of 0.5 and a 20 percent share, the hedged markout on fills with spot traders is less than a quarter of the raw one. If it is a quarter or more, the expectation fails.
2. **It does not remove the cost of traders who know volatility.** In the same cell, the hedged markout on fills with volatility traders is negative with t below -2.
3. **Volatility traders push the best width out.** The best width at a 40 percent volatility share is larger than at a zero share, and its paired P&L gain over the zero-share best width, at that 40 percent share, has t above 2.

All three are reported whatever they show.

"""
Procurement planning for one product: when to buy, and how much to store.

A buyer needs `demand` kg every month. Each month it buys q_t at that month's price, or buys
ahead and stores the surplus, paying `holding` UAH per kg per month and losing `spoilage` of
the stock each month, up to `capacity` kg. The linear program:

    minimise   sum_t  p_t q_t + holding * I_t
    subject to I_t = (1 - spoilage) I_{t-1} + q_t - demand,  I_0 = 0,  0 <= I_t <= capacity,  q_t >= 0

Prices come from a forecast; every other input is an assumption (`Assumptions`). A plan is made
with forecast prices and paid at actual prices (`executed_cost`); it carries the assumptions it
was made with, so it is always scored under the same ones.
"""
from dataclasses import dataclass

import numpy as np
from scipy.optimize import linprog


@dataclass(frozen=True)
class Assumptions:
    """Illustrative inputs, not from the data: a regional chain buying root vegetables.
    Vary one with dataclasses.replace(a, spoilage=0.06)."""
    demand: float = 1_000      # kg per month
    spoilage: float = 0.03     # share of stored stock lost per month (cold-stored roots)
    holding: float = 0.5       # UAH per kg per month
    capacity: float = 4_000    # kg, about four months of demand


@dataclass(frozen=True)
class Plan:
    purchases: np.ndarray       # q_t, kg
    stock: np.ndarray           # I_t at month end, kg
    effective_cost: np.ndarray  # UAH per *extra* kg needed in month t (dual of the stock balance)
    assumptions: Assumptions


def plan_purchases(prices, a=Assumptions()):
    """Cheapest plan for one price path (forecast or actual)."""
    T = len(prices)
    cost = np.r_[prices, np.full(T, a.holding)]           # variables: q_1..q_T, I_1..I_T
    balance = np.zeros((T, 2 * T))
    for t in range(T):
        balance[t, t] = 1.0                                # + q_t
        balance[t, T + t] = -1.0                           # - I_t
        if t > 0:
            balance[t, T + t - 1] = 1.0 - a.spoilage       # + (1 - spoilage) I_{t-1}
    result = linprog(cost, A_eq=balance, b_eq=np.full(T, a.demand),
                     bounds=[(0, None)] * T + [(0, a.capacity)] * T, method="highs")
    if result.status != 0:
        raise RuntimeError(f"LP not solved: {result.message}")
    return Plan(result.x[:T], result.x[T:], np.asarray(result.eqlin.marginals), a)


def executed_cost(actual_prices, plan):
    """What a plan really costs once the published prices are known."""
    return float(actual_prices @ plan.purchases + plan.assumptions.holding * plan.stock.sum())


def buy_every_month_cost(actual_prices, a=Assumptions()):
    """The no-planning baseline: buy exactly the monthly need at each month's price."""
    return float(actual_prices @ np.full(len(actual_prices), a.demand))


def cost_of_kg_used(plan, prices):
    """Cost per kg of the need met in each month, tracing stock first-in, first-out.

    Each month's purchase is a lot. A lot's cost grows with holding paid at each month end it is
    in stock; spoilage shrinks its kg, so the surviving kg carry the cost of the lost ones. Each
    month's need is taken from the oldest lots first. Returns (cost per kg used, kg taken from
    stock bought in an earlier month, the earliest buying month used) per month. When the plan
    ends with no stock, cost per kg used x demand adds up to the plan's total cost.
    """
    a = plan.assumptions
    lots = []                                              # [month bought, kg, UAH spent so far]
    cost_per_kg, from_stock, source = [], [], []
    for t, (q, p) in enumerate(zip(plan.purchases, prices)):
        for lot in lots:
            lot[1] *= 1 - a.spoilage                       # spoilage on last month's stock
        if q > 1e-9:
            lots.append([t, q, q * p])
        need, spent, older, earliest = a.demand, 0.0, 0.0, None
        while need > 1e-9:
            month, kg, cost = lots[0]
            take = min(kg, need)
            spent += cost * take / kg
            if month < t:
                older += take
                earliest = month if earliest is None else earliest
            lots[0][1], lots[0][2] = kg - take, cost - cost * take / kg
            need -= take
            if lots[0][1] <= 1e-9:
                lots.pop(0)
        for lot in lots:
            lot[2] += a.holding * lot[1]                   # holding on month-end stock
        cost_per_kg.append(spent / a.demand)
        from_stock.append(older)
        source.append(earliest)
    return np.array(cost_per_kg), np.array(from_stock), source


def stored_kg_cost(price, months, a=Assumptions()):
    """Cost of having 1 kg available `months` after buying it at `price`.
    To have 1 kg left after k months you buy (1 - spoilage)^-k kg, and pay holding on what is in
    stock at the end of the buying month and each following month before use: k month-ends."""
    keep = 1 - a.spoilage
    bought = keep ** -months
    holding = a.holding * sum(bought * keep ** j for j in range(months))
    return price * bought + holding


def break_even_rise(price, months, a=Assumptions()):
    """Price rise (share) that makes buying `months` ahead at `price` as cheap as waiting.
    This is where the linear program switches when storage capacity is not the binding limit."""
    return stored_kg_cost(price, months, a) / price - 1

"""
Multi-product procurement: several vegetables share one warehouse and one monthly budget.

For products p and months t the linear program chooses purchases q[p,t] and end-of-month stock
I[p,t]:

    minimise   sum_p,t  price[p,t] q[p,t] + holding I[p,t]
    subject to I[p,t] = (1 - spoilage_p) I[p,t-1] + q[p,t] - demand_p,   I[p,0] = 0
               sum_p I[p,t] <= warehouse                     (shared storage, kg)
               sum_p price[p,t] q[p,t] <= budget              (monthly cash, at planning prices)
               q, I >= 0

`risk_averse_plan` keeps the same constraints but, instead of the cost at one forecast,
minimises the average of the worst (1 - alpha) share of simulated scenarios (CVaR) of either the
total cost or the regret (cost minus buying every month).
All inputs except prices are assumptions of the illustrative retailer (`Retailer`).
"""
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix, csr_matrix, hstack, identity, vstack


@dataclass(frozen=True)
class Product:
    demand: float       # kg per month
    spoilage: float     # share of stock lost per month


@dataclass(frozen=True)
class Retailer:
    """A regional chain of vegetable shops. Every number is an assumption, not data.
    Vary one with dataclasses.replace(retailer, warehouse=20_000)."""
    products: dict = field(default_factory=lambda: {
        "Картопля": Product(demand=3_000, spoilage=0.02),
        "Морква": Product(demand=1_000, spoilage=0.03),
        "Буряк": Product(demand=800, spoilage=0.02),
        "Капуста білокачанна": Product(demand=1_200, spoilage=0.05),
        "Цибуля ріпчаста": Product(demand=1_000, spoilage=0.02),
    })
    holding: float = 0.5           # UAH per kg per month, any product
    warehouse: float = 15_000      # kg shared by all products
    budget_factor: float = 1.5     # monthly budget >= this x average monthly cost of the need
    fixed_budget: float | None = None   # a set monthly budget instead of the rule below

    def budget(self, prices):
        """Monthly cash limit from the planning prices (rows = products, columns = months).
        It always covers the dearest month's need, so it limits buying ahead but never makes
        the plan impossible; above that it is `budget_factor` x the average month's need."""
        if self.fixed_budget is not None:
            return self.fixed_budget
        need_cost = np.array([p.demand for p in self.products.values()]) @ prices
        return max(self.budget_factor * float(need_cost.mean()), float(need_cost.max()))


@dataclass(frozen=True)
class PortfolioPlan:
    products: list
    purchases: np.ndarray          # kg, products x months
    stock: np.ndarray              # kg at month end, products x months
    space_value: np.ndarray        # objective saved by one more kg of warehouse space in month t
    cash_value: np.ndarray         # objective saved per extra UAH of budget in month t
    # For `plan` the objective is UAH at planning prices; for `risk_averse_plan` it is the CVaR
    # measure, so there these are not expected UAH.
    budget: float
    retailer: Retailer


class _Program:
    """The constraint matrices shared by the point-forecast and the risk-averse plans."""

    def __init__(self, retailer, n_months):
        self.r, self.T = retailer, n_months
        self.names = list(retailer.products)
        P, T = len(self.names), n_months
        self.n_q = P * T                                   # q[p,t] at p*T + t, then I[p,t]
        rows, cols, vals = [], [], []
        for i, name in enumerate(self.names):
            keep = 1 - retailer.products[name].spoilage
            for t in range(T):
                row = i * T + t
                rows += [row, row]; cols += [self.q(i, t), self.stock(i, t)]; vals += [1.0, -1.0]
                if t > 0:
                    rows.append(row); cols.append(self.stock(i, t - 1)); vals.append(keep)
        self.A_eq = coo_matrix((vals, (rows, cols)), shape=(P * T, 2 * P * T)).tocsr()
        self.b_eq = np.repeat([retailer.products[n].demand for n in self.names], T).astype(float)

    def q(self, i, t):
        return i * self.T + t

    def stock(self, i, t):
        return self.n_q + i * self.T + t

    def shared_limits(self, plan_prices):
        """Warehouse rows then budget rows, each one per month."""
        P, T = len(self.names), self.T
        rows, cols, vals = [], [], []
        for t in range(T):
            for i in range(P):
                rows.append(t); cols.append(self.stock(i, t)); vals.append(1.0)
                rows.append(T + t); cols.append(self.q(i, t)); vals.append(plan_prices[i, t])
        A = coo_matrix((vals, (rows, cols)), shape=(2 * T, 2 * P * T)).tocsr()
        budget = self.r.budget(plan_prices)
        b = np.r_[np.full(T, self.r.warehouse), np.full(T, budget)]
        return A, b, budget

    def unpack(self, x):
        P, T = len(self.names), self.T
        return x[:self.n_q].reshape(P, T), x[self.n_q:2 * self.n_q].reshape(P, T)


def _solve(c, A_ub, b_ub, program, n_extra=0, extra_bounds=()):
    bounds = [(0, None)] * (2 * program.n_q) + list(extra_bounds)
    result = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=_pad(program.A_eq, n_extra), b_eq=program.b_eq,
                     bounds=bounds, method="highs")
    if result.status != 0:
        raise RuntimeError(f"Plan not feasible under these assumptions: {result.message}")
    return result


def _pad(A, n_extra):
    if not n_extra:
        return A
    return hstack([A, csr_matrix((A.shape[0], n_extra))]).tocsr()


def plan(prices, retailer=Retailer()):
    """Cheapest joint plan for one price path per product (rows ordered as retailer.products)."""
    prices = np.asarray(prices, dtype=float)
    program = _Program(retailer, prices.shape[1])
    A_ub, b_ub, budget = program.shared_limits(prices)
    c = np.r_[prices.ravel(), np.full(program.n_q, retailer.holding)]
    result = _solve(c, A_ub, b_ub, program)
    q, stock = program.unpack(result.x)
    duals = -np.asarray(result.ineqlin.marginals)          # >= 0: saving per unit of extra limit
    T = program.T
    return PortfolioPlan(program.names, q, stock, duals[:T], duals[T:], budget, retailer)


RISK_MEASURES = ("cost", "regret")


def risk_averse_plan(scenarios, plan_prices, retailer=Retailer(), alpha=0.9, measure="regret"):
    """Plan minimising CVaR_alpha over price scenarios (scenarios x products x months) of
    - "cost":   the plan's total cost (protects the worst bills), or
    - "regret": the plan's cost minus buying every month (protects against planning backfiring).
    The budget still uses `plan_prices`, the prices finance signs off on."""
    if measure not in RISK_MEASURES:
        raise ValueError(f"measure must be one of {RISK_MEASURES}")
    scenarios = np.asarray(scenarios, dtype=float)
    S = scenarios.shape[0]
    program = _Program(retailer, scenarios.shape[2])
    A_lim, b_lim, budget = program.shared_limits(np.asarray(plan_prices, dtype=float))
    n = 2 * program.n_q
    # extra variables: eta (value at risk), then u_s >= loss_s - eta, loss_s = cost_s [- monthly_s]
    A_lim = _pad(A_lim, 1 + S)
    holding = np.full(program.n_q, retailer.holding)
    cost_rows = csr_matrix(np.hstack([scenarios.reshape(S, -1), np.tile(holding, (S, 1))]))
    A_cvar = hstack([cost_rows, csr_matrix(-np.ones((S, 1))), -identity(S, format="csr")]).tocsr()
    A_ub = vstack([A_lim, A_cvar]).tocsr()
    reference = buy_every_month(scenarios, retailer) if measure == "regret" else np.zeros(S)
    b_ub = np.r_[b_lim, reference]
    c = np.r_[np.zeros(n), 1.0, np.full(S, 1.0 / ((1 - alpha) * S))]
    result = _solve(c, A_ub, b_ub, program, n_extra=1 + S,
                    extra_bounds=[(None, None)] + [(0, None)] * S)
    q, stock = program.unpack(result.x)
    duals = -np.asarray(result.ineqlin.marginals)
    T = program.T
    return PortfolioPlan(program.names, q, stock, duals[:T], duals[T:2 * T], budget, retailer)


def cost(plan_, prices):
    """What a plan costs at given prices (one path: products x months; or scenarios x products x months)."""
    prices = np.asarray(prices, dtype=float)
    holding = plan_.retailer.holding * plan_.stock.sum()
    return (prices * plan_.purchases).sum(axis=(-2, -1)) + holding


def buy_every_month(prices, retailer=Retailer()):
    """Cost of buying exactly each month's need (no storage), for one path or many."""
    need = np.array([p.demand for p in retailer.products.values()])[:, None]
    return (np.asarray(prices, dtype=float) * need).sum(axis=(-2, -1))

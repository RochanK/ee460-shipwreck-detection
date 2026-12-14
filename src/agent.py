"""The survey agent: decides, one object at a time, what to look at next and when it has seen enough.

Running every model on every object is wasteful, most seabed is obviously seabed. The agent starts with only
the detector's measurements, then loops:

    observe   the evidence it has so far and its current belief P(wreck)
    think     for each tool it has not used: is the expected drop in decision cost worth the price of the tool?
    act       call that tool (an ML model), or stop and decide: FLAG, DISMISS or send to a HUMAN
    update    new belief from the new evidence, go again

Tools:   context (trees on the neighbourhood), shape (trees on the outline), cnn (the image model)
Policy:  learned, not hand written. It is an optimal stopping problem with 8 evidence states, solved backwards from
         "all tools used" (dynamic programming). The expected future cost is a regression fitted on development legs.
It is not a language model and it needs no internet or API key.

  python src/agent.py --train     fit the tools and the policy on the development legs
  python src/agent.py             evaluate on the test legs and compare with fixed strategies
"""
import argparse
from itertools import combinations

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold

from data import MODELS, RESULTS, load, test_mask
from features import CONTEXT, GEOMETRY, SHAPE
from models import CNN, boosted, predict_cnn

# Costs are in units of "one human review". These are my choices, not measurements: change them and retrain.
MISS, FALSE_FLAG, REVIEW = 20.0, 5.0, 1.0
TOOL_COST = {"context": 0.01, "shape": 0.02, "cnn": 0.05}
TOOLS = list(TOOL_COST)
STATES = [frozenset(c) for k in range(len(TOOLS), -1, -1) for c in combinations(TOOLS, k)]  # most evidence first
COLUMNS = {"geometry": GEOMETRY, "context": CONTEXT, "shape": SHAPE}


def logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def stop_costs(p):
    """Expected cost of stopping now, for each final decision (the human is assumed to get it right)."""
    return np.stack([FALSE_FLAG * (1 - p), MISS * p, np.full_like(p, REVIEW)], axis=-1)


DECISIONS = ["FLAG", "DISMISS", "HUMAN"]


class SurveyAgent:
    def __init__(self):
        self.tool_models, self.belief, self.future = {}, {}, {}

    # ---------- learning ----------
    def fit(self, table, y, legs, cnn_oof):
        folds = list(GroupKFold(5).split(y, y, legs))
        ev = {"cnn": logit(cnn_oof)}
        for name, cols in COLUMNS.items():
            X, oof = table[cols].values, np.zeros(len(y))
            for a, b in folds:
                oof[b] = boosted(leaves=8).fit(X[a], y[a]).predict_proba(X[b])[:, 1]
            ev[name] = logit(oof)
            self.tool_models[name] = boosted(leaves=8).fit(X, y)

        value = {}  # value[state] = expected cost from here on if the agent acts optimally
        for state in STATES:
            Z = np.c_[tuple(ev[n] for n in self._order(state))]
            p = np.zeros(len(y))
            for a, b in folds:
                p[b] = LogisticRegression().fit(Z[a], y[a]).predict_proba(Z[b])[:, 1]
            self.belief[state] = LogisticRegression().fit(Z, y)
            best = stop_costs(p).min(1)
            for tool in TOOLS:
                if tool in state:
                    continue
                target, est = value[state | {tool}], np.zeros(len(y))
                for a, b in folds:  # cross fitted, so the backup is not optimistic
                    est[b] = self._regressor().fit(Z[a], target[a]).predict(Z[b])
                self.future[state, tool] = self._regressor().fit(Z, target)
                best = np.minimum(best, TOOL_COST[tool] + est)
            value[state] = best
        return self

    @staticmethod
    def _regressor():
        return HistGradientBoostingRegressor(max_iter=80, learning_rate=0.08, max_leaf_nodes=8, min_samples_leaf=60)

    @staticmethod
    def _order(state):
        return ["geometry"] + [t for t in TOOLS if t in state]

    # ---------- acting ----------
    def call_tool(self, name, row, chip, net):
        """Run one model on one object. This is where the agent actually touches the ML system."""
        if name == "cnn":
            return float(predict_cnn(net, chip[None])[0])
        X = np.array([[row[c] for c in COLUMNS[name]]], dtype="float64")
        return float(self.tool_models[name].predict_proba(X)[0, 1])

    def run(self, row, chip, net, say=None):
        """Work on one object until a decision is made. Returns the decision, belief and full trace."""
        say = say or (lambda *_: None)
        seen, state, trace = {"geometry": self.call_tool("geometry", row, chip, net)}, frozenset(), []
        step = 0
        while True:
            step += 1
            z = np.array([[logit(seen[n]) for n in self._order(state)]])
            p = float(self.belief[state].predict_proba(z)[0, 1])
            stops = stop_costs(np.array(p))
            options = {DECISIONS[i]: float(stops[i]) for i in range(3)}
            for t in TOOLS:
                if t not in state:
                    options["use " + t] = TOOL_COST[t] + float(self.future[state, t].predict(z)[0])
            act = min(options, key=options.get)
            trace.append(dict(step=step, belief=p, options=options, action=act))
            say(f"   step {step}: P(wreck) = {p:.3f}   expected cost: " +
                ", ".join(f"{k} {v:.2f}" for k, v in sorted(options.items(), key=lambda kv: kv[1])))
            if act in DECISIONS:
                say(f"           decision -> {act}")
                return dict(decision=act, belief=p, tools=list(state), trace=trace,
                            tool_cost=sum(TOOL_COST[t] for t in state))
            tool = act[4:]
            seen[tool] = self.call_tool(tool, row, chip, net)
            state = state | {tool}
            say(f"           calls {tool} -> model says {seen[tool]:.3f}")


def load_cnn():
    import torch
    net = CNN()
    net.load_state_dict(torch.load(MODELS / "cnn.pt", map_location="cpu"))
    return net.eval()


def load_agent():
    return joblib.load(MODELS / "agent.joblib")


def summarise(name, y, dec, tool_cost, n_tools):
    dec = np.asarray(dec)
    flag, human, gone = dec == "FLAG", dec == "HUMAN", dec == "DISMISS"
    cost = FALSE_FLAG * (flag & (y == 0)) + MISS * (gone & (y == 1)) + REVIEW * human + tool_cost
    return {"strategy": name, "total cost per object": cost.mean(), "wrecks kept (flag or human)": (~gone)[y == 1].mean(),
            "precision of flags": y[flag].mean() if flag.any() else np.nan, "sent to human": human.mean(),
            "tools per object": np.mean(n_tools), "CNN runs": np.nan}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", action="store_true")
    train = ap.parse_args().train
    table, chips = load()
    test = test_mask(table)
    y = table.label.values
    if train:
        dev = pd.read_csv(RESULTS / "scores_dev.csv")
        assert (dev.object_id.values == table.object_id[~test].values).all()
        agent = SurveyAgent().fit(table[~test].reset_index(drop=True), y[~test], table.leg.values[~test], dev["CNN"].values)
        joblib.dump(agent, MODELS / "agent.joblib")
        print("agent trained on", int((~test).sum()), "objects")

    agent, net = load_agent(), load_cnn()
    T, C, yt = table[test].reset_index(drop=True), chips[test], y[test]
    runs = [agent.run(T.iloc[i], C[i], net) for i in range(len(T))]
    rows = [summarise("agent", yt, [r["decision"] for r in runs], np.array([r["tool_cost"] for r in runs]),
                      [len(r["tools"]) for r in runs])]
    rows[0]["CNN runs"] = np.mean(["cnn" in r["tools"] for r in runs])

    # fixed strategies: always use the same tools, then take the cheapest decision
    ev = {n: logit(agent.tool_models[n].predict_proba(T[c].values)[:, 1]) for n, c in COLUMNS.items()}
    ev["cnn"] = logit(predict_cnn(net, C))
    for name, state in {"measurements only": [], "always all 3 tools": TOOLS}.items():
        state = frozenset(state)
        p = agent.belief[state].predict_proba(np.c_[tuple(ev[n] for n in agent._order(state))])[:, 1]
        dec = np.array(DECISIONS)[stop_costs(p).argmin(1)]
        rows.append(summarise(name, yt, dec, sum(TOOL_COST[t] for t in state), [len(state)]))
        rows[-1]["CNN runs"] = float("cnn" in state)
    out = pd.DataFrame(rows).round(3)
    out.to_csv(RESULTS / "agent_comparison.csv", index=False)
    pd.DataFrame([dict(object_id=T.object_id[i], label=yt[i], decision=r["decision"], belief=round(r["belief"], 4),
                       tools=" > ".join(s["action"][4:] for s in r["trace"][:-1])) for i, r in enumerate(runs)]
                 ).to_csv(RESULTS / "agent_decisions_test.csv", index=False)
    print(out.T.to_string(header=False))


if __name__ == "__main__":
    # so the saved agent can be loaded from other scripts (pickle stores the module name)
    from agent import main as run_main
    run_main()

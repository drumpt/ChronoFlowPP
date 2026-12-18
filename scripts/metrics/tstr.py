"""tstr.py OUT.jsonl LABEL=NPZ ... : Train-on-Synthetic, Test-on-Real predictive score for irregular records (TimeGAN's predictive score,
adapted to occasions). From an eval's events.npz (grid values + masks).

Task: next-occasion values. A record = its occasions in time order; occasion j's input = [values of the observed features (0 elsewhere),
the observation mask, log1p(gap to the previous occasion in minutes)]. A 1-layer GRU (hidden 64) reads occasions 1..j and predicts the
values of the features observed at occasion j+1 (the target mask is given: what is measured next is not part of the task).
Loss / score = mean squared error over observed target entries. Trained on the GENERATED records of the npz (TSTR), and, as the reference,
on the train-control records (TRTR), 12 epochs, Adam 1e-3, batch 64, the last 20% of the training records held out to pick the epoch;
always tested on the real test records. Seeds fixed (12345). Prints / appends one JSON line per npz."""
import sys, json, numpy as np, torch, torch.nn as nn
torch.set_num_threads(16)
def occs(values, mask, maxlen=256):
    out = []
    for v, m in zip(values, mask):
        t = np.flatnonzero(m.any(1))[:maxlen]
        if len(t) < 2: continue
        x = np.concatenate([v[t] * m[t], m[t].astype(np.float32), np.log1p(np.diff(t, prepend=t[0]))[:, None]], 1)
        out.append(x.astype(np.float32))
    return out
def batch(recs, F):
    L = max(len(r) for r in recs); x = np.zeros((len(recs), L, 2 * F + 1), np.float32); n = np.array([len(r) for r in recs])
    for i, r in enumerate(recs): x[i, :len(r)] = r
    x = torch.from_numpy(x); return x[:, :-1], x[:, 1:, :F], x[:, 1:, F:2 * F], torch.from_numpy(n - 1)
class Net(nn.Module):
    def __init__(self, F): super().__init__(); self.g = nn.GRU(2 * F + 1, 64, batch_first=True); self.o = nn.Linear(64 + F, F)
    def forward(self, x, tmask): h, _ = self.g(x); return self.o(torch.cat([h, tmask], -1))
def mse(net, recs, F):
    se = cnt = 0.
    with torch.no_grad():
        for i in range(0, len(recs), 256):
            x, y, tm, n = batch(recs[i:i + 256], F); valid = (torch.arange(x.shape[1])[None] < n[:, None]).unsqueeze(-1) & (tm > 0)
            p = net(x, tm); se += float(((p - y) ** 2)[valid].sum()); cnt += float(valid.sum())
    return se / max(cnt, 1)
def fit(train, test, F, seed=12345):
    torch.manual_seed(seed); rng = np.random.default_rng(seed); idx = rng.permutation(len(train)); cut = int(.8 * len(idx))
    tr, va = [train[i] for i in idx[:cut]], [train[i] for i in idx[cut:]]
    net = Net(F); opt = torch.optim.Adam(net.parameters(), 1e-3); best = (1e9, None)
    for ep in range(12):
        order = rng.permutation(len(tr))
        for i in range(0, len(order), 64):
            x, y, tm, n = batch([tr[j] for j in order[i:i + 64]], F); valid = (torch.arange(x.shape[1])[None] < n[:, None]).unsqueeze(-1) & (tm > 0)
            loss = ((net(x, tm) - y) ** 2)[valid].mean(); opt.zero_grad(); loss.backward(); opt.step()
        v = mse(net, va, F)
        if v < best[0]: best = (v, {k: t.clone() for k, t in net.state_dict().items()})
    net.load_state_dict(best[1]); return mse(net, test, F)
out = open(sys.argv[1], "a")
for arg in sys.argv[2:]:
    lab, p = arg.split("=", 1); z = np.load(p); F = z["real_values"].shape[2]
    test = occs(z["real_values"], z["real_mask"]); gen = occs(z["generated_values"], z["generated_mask"])
    row = {"label": lab, "npz": p, "TSTR-MSE": fit(gen, test, F)}
    if "trtr" in lab: row["TRTR-MSE"] = fit(occs(z["control_values"], z["control_mask"]), test, F)
    print(json.dumps(row), flush=True); out.write(json.dumps(row) + "\n"); out.flush()

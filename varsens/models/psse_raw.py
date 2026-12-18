"""Minimal PSS/E v33/v34 RAW + PSLF DYD reader and Newton power flow (for the PNNL IEEE 39-bus data)."""
import re
import numpy as np


def _split(line):
    line = line.split("/")[0] if "/" in line and "'" not in line.split("/")[0][-1:] else line
    toks = re.findall(r"'[^']*'|[^,\s]+", line)
    return [t.strip("'").strip() for t in toks]


def read_raw(path):
    lines = open(path, encoding="latin-1").read().splitlines()
    sbase = float(_split(lines[1])[1])
    sections = {}
    cur = "bus"
    sections[cur] = []
    for ln in lines[3:]:
        s = ln.strip()
        if not s or s.startswith("@!") or s.startswith("GENERAL") or s.startswith("GAUSS") \
                or s.startswith("NEWTON") or s.startswith("ADJUST") or s.startswith("TYSL") \
                or s.startswith("SOLVER") or s.startswith("RATING") or s.startswith("ENGLAND") \
                or s.startswith("LOAD LEVEL"):
            continue
        if s.startswith("0 /") or s == "0":
            m = re.search(r"BEGIN (.*) DATA", s)
            cur = m.group(1).lower() if m else None
            if cur:
                sections[cur] = []
            continue
        if s == "Q":
            break
        if cur:
            sections[cur].append(ln)
    buses = []
    for ln in sections["bus"]:
        t = _split(ln)
        buses.append(dict(id=int(t[0]), name=t[1], kv=float(t[2]), ide=int(t[3]),
                          vm=float(t[7]), va=float(t[8])))
    loads = []
    for ln in sections["load"]:
        t = _split(ln)
        if int(t[2]) == 1:
            loads.append(dict(bus=int(t[0]), P=float(t[5]) / sbase, Q=float(t[6]) / sbase))
    gens = []
    for ln in sections["generator"]:
        t = _split(ln)
        gens.append(dict(bus=int(t[0]), P=float(t[2]) / sbase, Q=float(t[3]) / sbase,
                         Qmax=float(t[4]) / sbase, Qmin=float(t[5]) / sbase,
                         Vs=float(t[6]), mbase=float(t[8]), zx=float(t[10]), stat=int(t[14])))
    branches = []
    for ln in sections["branch"]:
        t = _split(ln)
        branches.append(dict(i=int(t[0]), j=int(t[1]), R=float(t[3]), X=float(t[4]), B=float(t[5]),
                             tap=1.0, shift=0.0))
    tl = sections.get("transformer", [])
    k = 0
    while k < len(tl):
        t1 = _split(tl[k]); t2 = _split(tl[k + 1]); t3 = _split(tl[k + 2])
        i, j, kk = int(t1[0]), int(t1[1]), int(t1[2])
        assert kk == 0, "three-winding transformers not supported"
        branches.append(dict(i=i, j=j, R=float(t2[0]), X=float(t2[1]), B=0.0,
                             tap=float(t3[0]), shift=float(t3[2])))
        k += 4
    return dict(sbase=sbase, buses=buses, loads=loads, gens=gens, branches=branches)


def read_dyd(path):
    gen = {}
    gov = {}
    for ln in open(path, encoding="latin-1"):
        s = ln.strip()
        if not s or s.startswith("#"):
            continue
        if ":" not in s:
            continue
        head, body = s.split(":", 1)
        model = head.split()[0].lower()
        bus = int(head.split()[1])
        nums = [float(v) for v in re.findall(r"-?\d+\.?\d*(?:[eE][-+]?\d+)?", body.replace("#9", ""))]
        if model == "genrou":
            gen[bus] = dict(Tpdo=nums[0], H=nums[4], D=nums[5], Ld=nums[6], Lpd=nums[8], Ll=nums[11])
        elif model == "tgov1":   # r t1 vmax vmin t2 t3 dt
            gov[bus] = dict(R=nums[0], T1=nums[1], T2=nums[4], T3=nums[5], model="tgov1")
        elif model == "hygov":   # R r Tr Tf Tg Velm Gmax Gmin Tw ...
            R, r, Tr, Tg, Tw = nums[0], nums[1], nums[2], nums[4], nums[8]
            # linear approximation: permanent droop R with transient droop r (reset Tr) as a lag-lead
            gov[bus] = dict(R=R, T1=Tg + Tw, T2=Tr, T3=Tr * (R + r) / R, model="hygov")
    return gen, gov


def ybus(net):
    ids = [b["id"] for b in net["buses"]]
    idx = {b: k for k, b in enumerate(ids)}
    n = len(ids)
    Y = np.zeros((n, n), complex)
    for br in net["branches"]:
        i, j = idx[br["i"]], idx[br["j"]]
        y = 1.0 / complex(br["R"], br["X"])
        t = br["tap"] * np.exp(1j * np.deg2rad(br["shift"]))
        Y[i, i] += (y + 1j * br["B"] / 2) / abs(t) ** 2
        Y[j, j] += y + 1j * br["B"] / 2
        Y[i, j] += -y / np.conj(t)
        Y[j, i] += -y / t
    return Y, idx


def power_flow(net, tol=1e-10, maxit=30):
    """Polar Newton-Raphson power flow; returns complex bus voltages and generator injections."""
    Y, idx = ybus(net)
    n = Y.shape[0]
    Pspec = np.zeros(n); Qspec = np.zeros(n)
    for ld in net["loads"]:
        Pspec[idx[ld["bus"]]] -= ld["P"]; Qspec[idx[ld["bus"]]] -= ld["Q"]
    V = np.ones(n); th = np.zeros(n)
    types = np.array([b["ide"] for b in net["buses"]])
    for g in net["gens"]:
        if g["stat"]:
            k = idx[g["bus"]]
            Pspec[k] += g["P"]
            V[k] = g["Vs"]
    slack = np.where(types == 3)[0]
    pv = np.where(types == 2)[0]
    pq = np.where(types == 1)[0]
    nonslack = np.r_[pv, pq]
    for it in range(maxit):
        Vc = V * np.exp(1j * th)
        S = Vc * np.conj(Y @ Vc)
        dP = Pspec[nonslack] - S.real[nonslack]
        dQ = Qspec[pq] - S.imag[pq]
        mis = np.r_[dP, dQ]
        if np.max(np.abs(mis)) < tol:
            break
        # numerical Jacobian (small system)
        def F(z):
            th2 = th.copy(); V2 = V.copy()
            th2[nonslack] = z[:len(nonslack)]; V2[pq] = z[len(nonslack):]
            Vc2 = V2 * np.exp(1j * th2)
            S2 = Vc2 * np.conj(Y @ Vc2)
            return np.r_[Pspec[nonslack] - S2.real[nonslack], Qspec[pq] - S2.imag[pq]]
        z = np.r_[th[nonslack], V[pq]]
        J = np.zeros((len(z), len(z)))
        f0 = F(z)
        for c in range(len(z)):
            dz = np.zeros(len(z)); dz[c] = 1e-7
            J[:, c] = (F(z + dz) - f0) / 1e-7
        z = z - np.linalg.solve(J, f0)
        th[nonslack] = z[:len(nonslack)]; V[pq] = z[len(nonslack):]
    Vc = V * np.exp(1j * th)
    S = Vc * np.conj(Y @ Vc)
    load = np.zeros(n, complex)
    for ld in net["loads"]:
        load[idx[ld["bus"]]] += ld["P"] + 1j * ld["Q"]
    Sgen = S + load
    return Vc, Sgen, idx, it

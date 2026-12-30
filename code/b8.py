"""b8.py - Phase 3 B wave 8 (SemiSL B, UDA B, WSL B, UNSUP B), first-pass check (S).

    python p3/b8.py --model catgan
catgan, triplegan: on frozen ImageNet ResNet-18 crop features (b5.feats50: PCA 50, standardised), 10 % labelled;
  reference logistic regression on the labelled 10 % (as b5 ladder / m2).
iomatch, mtc (open-set SemiSL): Crop36 with 30 seen classes (fixed by seed 777) and 6 unseen classes; labelled =
  10 % of the seen-class train crops, unlabelled = all other train crops of all 36 classes (about 1/6 unseen).
  Metric: closed-set test top-1 on the seen classes. Reference: the same ClsNet trained on the labelled crops only.
mme (semi-supervised domain adaptation): Crop36 -> Crop36-C (uda.py) with 3 labelled target crops per class;
  reference: source + labelled target crops, supervised only (the "S+T" baseline).
corr: partial labels as wsl_b.py (candidate set = true + 2 random); reference the classifier-consistent loss
  (wsl_b.py rule).
depict, jule: Crop36 clustering (deep_cluster.py rule: loss decreased and NMI > random assignment + 0.05).
nsf: Crop36 16 px density as unsup_b.py flows (test NLL below the independent-Gaussian reference).
anogan, rdpp, destseg: Crop36 anomaly split (Fashion normal, letters anomalous), pass AUROC >= 0.6 + loss decreased.
Compact Workshop implementations; deviations in NOTES / result.json.
"""
import argparse
import math
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from p3common import (auroc, backbone, cluster_acc, common, crop36_anomaly_split, finish,  # noqa: E402
                      loss_decreased, make_run, nmi, nmi_chance, seed)
from semisl import ClsNet, acc_of, strong_img, supervised_cls, weak_img  # noqa: E402

NOTES = {
    "catgan": "CatGAN (Springenberg 2016) on R18 features: the discriminator is a 36-way classifier; D maximises "
              "the marginal class entropy and minimises the conditional entropy on real crops, maximises the "
              "conditional entropy on generated features (+ CE on the labelled); G (MLP, noise 64) does the "
              "opposite on its samples",
    "triplegan": "Triple-GAN (Li et al. 2017) on R18 features: classifier C, conditional generator G(y, z), "
                 "discriminator D(x, y); D separates labelled pairs from (G(y,z), y) and (x_u, C(x_u)) pairs "
                 "(weights 0.5 / 0.5); C: CE + adversarial term (weight 0.3) + CE on generated pairs after 1/2 of "
                 "the steps (R_P, weight 0.1)",
    "iomatch": "IOMatch (Li et al. 2023): ClsNet with one-vs-all heads; closed-set FixMatch (0.95); the open-set "
               "target of every unlabelled crop = [p_k * q_k (inlier), 1 - sum] from the weak view (no threshold, "
               "K+1 classes), a (K+1)-way projection head trained on the strong view (weight 1); OVA heads on "
               "the labelled (OpenMatch loss)",
    "mtc": "MTC (Yu et al. 2020): OOD head (sigmoid) trained to separate labelled (1) from unlabelled (0) crops; "
           "every 500 steps the unlabelled crops whose score is below the Otsu threshold of the scores are "
           "excluded from the SSL loss (FixMatch 0.95 replaces MixMatch)",
    "mme": "MME (Saito et al. 2019): cosine classifier (T 0.05) on the shared features; CE on source + labelled "
           "target; minimax entropy on unlabelled target crops (classifier maximises, features minimise via "
           "gradient reversal, lambda 0.1)",
    "corr": "CORR (Wu et al. 2022): consistency regularisation for partial labels - per-crop label distribution "
            "restricted to the candidate set, updated each step from the geometric mean of the predictions on "
            "3 augmented views; loss = PRODEN-style supervised term + KL consistency of each view to it (weight "
            "ramped to 1 over the first half)",
    "depict": "DEPICT (Dizaji et al. 2017): convolutional autoencoder + softmax clustering head on the code; "
              "targets Q = P / sqrt(sum P) normalised (balanced), loss KL(Q || P) + reconstruction (weight 1); "
              "head initialised from k-means after 1000 autoencoder steps",
    "jule": "JULE (Yang et al. 2016) reduced: CNN embedding; every 500 steps agglomerative clustering (Ward, 36) "
            "of 3000 crops' embeddings, all crops assigned to the nearest cluster mean; the CNN is trained with "
            "a cluster-label CE head + triplet loss (margin 0.2) on those labels. Workshop: no recurrent "
            "partial merging",
    "nsf": "Neural Spline Flow (Durkan et al. 2019) coupling: 6 rational-quadratic spline coupling layers (8 bins, "
           "tail bound 4, linear tails), alternating checkerboard masks, MLP 512",
    "anogan": "AnoGAN (Schlegl et al. 2017): DCGAN on normal crops (non-saturating), then for each test crop a "
              "latent search (40 Adam steps, lr 0.05) minimising 0.9 x residual + 0.1 x discriminator-feature "
              "loss; score = that loss",
    "rdpp": "RD++ (Tien et al. 2023) reduced: RD4AD with a multi-scale projection layer between the frozen teacher "
            "and the bottleneck; projection trained so that its output on cut-paste synthetic anomalies matches "
            "that on the clean crop (reconstruction) + per-layer compactness (variance) term (weight 0.1); "
            "Workshop: optimal-transport losses replaced by these two",
    "destseg": "DeSTSeg (Zhang et al. 2023): denoising student (random ResNet-18) maps cut-paste synthetic "
               "anomalies to the teacher's clean features (cosine), segmentation head on the "
               "teacher x student product maps trained with the synthetic masks (focal + L1) after half the "
               "steps; score = mean of the top 1 % segmentation probabilities",
}
NOTES.update({
    "safe_student": "Safe-Student (He et al. 2022) reduced: EMA teacher (0.999); energy discrepancy score "
                    "(teacher energy of the weak view minus that of the strong view, scaled by the max-probability) "
                    "separates unlabelled crops: below the 0.3 quantile -> treated as unseen (uniform-target CE, "
                    "weight 0.1, 'unseen-class label distribution learning'), the rest -> teacher pseudo labels "
                    "(>= 0.95) on the strong view",
    "simmatchv2": "SimMatchV2 (Zheng et al. 2023) reduced: FixMatch (0.95) node-node consistency + node-edge "
                  "consistency (similarity distribution of the strong view to an EMA labelled embedding bank "
                  "matches the weak view's, KL, T 0.1) + label propagation (pseudo label = 0.5 p_weak + 0.5 bank "
                  "similarity-weighted labels); feature normalisation on the 128-d embeddings",
    "pico_plus": "PiCO+ (Wang et al. 2022) reduced: PRODEN-style candidate-restricted label weights + prototype "
                 "contrast (EMA class prototypes 0.99 on 128-d projections, InfoNCE T 0.1 to the prototype of the "
                 "current label) + clean-sample selection: crops whose prototype-nearest class lies outside the "
                 "candidate set are down-weighted (0.1) - here with noisy candidate sets (true label dropped for "
                 "10 % of the crops)",
    "pulda": "PULDA (Jiang et al. 2023): positive risk + label distribution alignment |E_U[sigmoid(f)] - prior| "
             "(weight 1) + entropy minimisation on U (weight 0.1); sigmoid loss",
    "wgan_gp": "WGAN-GP (Gulrajani et al. 2017): DCGAN-style G / D (no BN in D), gradient penalty 10, 5 critic "
               "steps per generator step, Adam 1e-4 (0, 0.9). Metric: Frechet distance in the features of a small "
               "Crop36 classifier trained in the job (seed 777) between 2000 samples and test crops; reference: "
               "the untrained generator's samples",
})
OPEN = ("iomatch", "mtc", "safe_student")
FEAT = ("catgan", "triplegan")
CLUS = ("depict", "jule")
ANOM = ("anogan", "rdpp", "destseg")
PREFIX = {"mme": "uab_", "corr": "wslb_", "depict": "unsb_", "jule": "unsb_", "nsf": "unsb_", "anogan": "unsb_",
          "rdpp": "unsb_", "destseg": "unsb_"}
PREFIX.update({"pico_plus": "wslb_", "pulda": "wslb_", "wgan_gp": "unsb_"})


def logger(run):
    def lg(step, loss, **kw):
        if step % 25 == 0:
            run.log(step, loss=float(loss), **kw)
    return lg


# ================================================================== feature GANs
def run_featgan(m, a, run, dev, rng, s):
    from b5 import feats50
    from sklearn.linear_model import LogisticRegression
    xtr, ytr, xte, yte = feats50()
    lab = np.random.default_rng(777).choice(len(xtr), len(xtr) // 10, replace=False)
    ref = float((LogisticRegression(max_iter=2000).fit(xtr[lab], ytr[lab]).predict(xte) == yte).mean())
    X, Xt = torch.from_numpy(xtr).to(dev), torch.from_numpy(xte).to(dev)
    Y = torch.from_numpy(ytr).long().to(dev)
    L = torch.from_numpy(lab).to(dev)
    lg = logger(run)
    mlp = lambda i, o: nn.Sequential(nn.Linear(i, 256), nn.LeakyReLU(0.2), nn.Linear(256, 256),  # noqa: E731
                                     nn.LeakyReLU(0.2), nn.Linear(256, o)).to(dev)
    nz = 64
    ent = lambda p: -(p * p.clamp_min(1e-8).log()).sum(-1)  # noqa: E731
    step = 0
    if m == "catgan":
        D, G = mlp(50, 36), mlp(nz, 50)
        od, og = torch.optim.Adam(D.parameters(), 2e-4, betas=(0.5, 0.999)), \
            torch.optim.Adam(G.parameters(), 2e-4, betas=(0.5, 0.999))
        for step in range(a.steps):
            li = L[torch.from_numpy(rng.integers(0, len(L), 64)).to(dev)]
            xu = X[torch.from_numpy(rng.choice(len(X), 128)).to(dev)]
            fake = G(torch.randn(128, nz, device=dev))
            pr, pf = F.softmax(D(xu), 1), F.softmax(D(fake.detach()), 1)
            dl = -ent(pr.mean(0)) + ent(pr).mean() - ent(pf).mean() + F.cross_entropy(D(X[li]), Y[li])
            od.zero_grad()
            dl.backward()
            od.step()
            pg = F.softmax(D(G(torch.randn(128, nz, device=dev))), 1)
            gl = ent(pg).mean() - ent(pg.mean(0))
            og.zero_grad()
            gl.backward()
            og.step()
            lg(step, dl, gen=gl.item())
            if run.out_of_time():
                break
        with torch.no_grad():
            val = float((D(Xt).argmax(1) == torch.from_numpy(yte).to(dev)).float().mean())
    else:
        C, G, D = mlp(50, 36), mlp(nz + 36, 50), mlp(50 + 36, 1)
        oc = torch.optim.Adam(C.parameters(), 3e-4)
        og = torch.optim.Adam(G.parameters(), 2e-4, betas=(0.5, 0.999))
        od = torch.optim.Adam(D.parameters(), 2e-4, betas=(0.5, 0.999))
        bce = F.binary_cross_entropy_with_logits
        for step in range(a.steps):
            li = L[torch.from_numpy(rng.integers(0, len(L), 64)).to(dev)]
            xl, yl = X[li], F.one_hot(Y[li], 36).float()
            xu = X[torch.from_numpy(rng.choice(len(X), 64)).to(dev)]
            yg = F.one_hot(torch.randint(0, 36, (64,), device=dev), 36).float()
            xg = G(torch.cat([torch.randn(64, nz, device=dev), yg], 1))
            pu = F.softmax(C(xu), 1)
            yc = F.one_hot(pu.argmax(1), 36).float()
            d_real = D(torch.cat([xl, yl], 1))
            d_g = D(torch.cat([xg.detach(), yg], 1))
            d_c = D(torch.cat([xu, yc], 1))
            dl = bce(d_real, torch.ones_like(d_real)) + 0.5 * bce(d_g, torch.zeros_like(d_g)) + \
                0.5 * bce(d_c, torch.zeros_like(d_c))
            od.zero_grad()
            dl.backward()
            od.step()
            gl = bce(D(torch.cat([xg, yg], 1)), torch.ones(64, 1, device=dev))
            og.zero_grad()
            gl.backward()
            og.step()
            # classifier: adversarial term through the soft label (REINFORCE-free relaxation)
            adv = bce(D(torch.cat([xu, pu], 1)), torch.ones(64, 1, device=dev))
            cl = F.cross_entropy(C(xl), Y[li]) + 0.3 * adv
            if step >= a.steps // 2:
                cl = cl + 0.1 * F.cross_entropy(C(xg.detach()), yg.argmax(1))
            oc.zero_grad()
            cl.backward()
            oc.step()
            lg(step, cl, disc=dl.item(), gen=gl.item())
            if run.out_of_time():
                break
        with torch.no_grad():
            val = float((C(Xt).argmax(1) == torch.from_numpy(yte).to(dev)).float().mean())
    return val, ref, "test top-1 (36 classes, R18 features)", \
        f"; {len(lab)} labelled / {len(X)} crops (R18 features, PCA 50), {step + 1} steps"


# ================================================================== open-set SemiSL
def run_open(m, a, run, dev, rng, s):
    data, _ = common.load_crops(dev)
    xtr, ytr = data["train"]
    xte, yte = data["test"]
    seen = torch.from_numpy(np.sort(np.random.default_rng(777).permutation(36)[:30])).to(dev)
    remap = torch.full((36,), -1, dtype=torch.long, device=dev)
    remap[seen] = torch.arange(30, device=dev)
    is_seen = torch.isin(ytr, seen)
    seen_idx = torch.where(is_seen)[0].cpu().numpy()
    lab = np.random.default_rng(777).choice(seen_idx, len(seen_idx) // 10, replace=False)
    xl, yl = xtr[lab], remap[ytr[lab]]
    uidx = np.setdiff1d(np.arange(len(xtr)), lab)
    xu, u_seen = xtr[uidx], is_seen[uidx]
    te = torch.isin(yte, seen)
    xt, yt = xte[te], remap[yte[te]]
    ref_net = supervised_cls(xl, yl, 30, a.steps, a.bs, dev, np.random.default_rng(s + 1))
    ref = acc_of(ref_net, xt, yt)
    del ref_net
    K = 30
    net = ClsNet(K, ova=True).to(dev)
    proj = nn.Linear(128, K + 1).to(dev)
    ood = nn.Linear(128, 1).to(dev)
    params = list(net.parameters()) + list(proj.parameters()) + list(ood.parameters())
    opt = torch.optim.SGD(params, 0.03, momentum=0.9, nesterov=True, weight_decay=5e-4)
    keep_u = torch.ones(len(xu), dtype=torch.bool, device=dev)
    if m == "safe_student":
        import copy
        teacher = copy.deepcopy(net)
    lg = logger(run)
    step = 0
    for step in range(a.steps):
        if m == "mtc" and step % 500 == 0 and step > 0:
            net.eval()
            with torch.no_grad():
                sc = torch.cat([torch.sigmoid(ood(net.f(xu[k:k + 1024])))[:, 0] for k in range(0, len(xu), 1024)])
            net.train()
            v = sc.cpu().numpy()
            best, thr = -1, 0.5
            for t in np.quantile(v, np.linspace(0.05, 0.95, 37)):               # Otsu threshold
                w0, w1 = (v < t).mean(), (v >= t).mean()
                if w0 == 0 or w1 == 0:
                    continue
                bv = w0 * w1 * (v[v < t].mean() - v[v >= t].mean()) ** 2
                if bv > best:
                    best, thr = bv, t
            keep_u = sc >= float(thr)
        i = torch.from_numpy(rng.choice(len(xl), a.bs)).to(dev)
        j = torch.from_numpy(rng.choice(len(xu), a.bs * 4)).to(dev)
        hl = net.f(weak_img(xl[i]))
        loss = F.cross_entropy(net.head(hl), yl[i])
        hw, hs = net.f(weak_img(xu[j])), net.f(strong_img(xu[j]))
        with torch.no_grad():
            pw = F.softmax(net.head(hw), 1)
            conf, yh = pw.max(1)
            mask = (conf >= 0.95).float()
        if m == "safe_student":
            with torch.no_grad():
                teacher.eval()
                tw = teacher(weak_img(xu[j]))[0]
                ts = teacher(strong_img(xu[j]))[0]
                teacher.train()
                ed = (torch.logsumexp(tw, 1) - torch.logsumexp(ts, 1)).abs() * F.softmax(tw, 1).max(1).values
                ed = -ed + torch.logsumexp(tw, 1)                       # high = in-distribution
                thr = torch.quantile(ed, 0.3)
                ind = (ed >= thr).float()
                pt = F.softmax(tw, 1)
                tconf, tlab = pt.max(1)
            ls_ = net.head(hs)
            lu = (F.cross_entropy(ls_, tlab, reduction="none") * (tconf >= 0.95).float() * ind).mean()
            unif = -(F.log_softmax(ls_, 1).mean(1) * (1 - ind)).mean()
            loss = loss + 0.1 * unif
        elif m == "iomatch":
            ol = net.ova(hl).view(-1, 2, K)
            po = F.softmax(ol, 1)
            oh = F.one_hot(yl[i], K).float()
            loss = loss + (-(oh * po[:, 1].clamp_min(1e-8).log()).sum(1).mean()
                           - ((1 - oh) * po[:, 0].clamp_min(1e-8).log()).max(1).values.mean())
            with torch.no_grad():
                qin = F.softmax(net.ova(hw).view(-1, 2, K), 1)[:, 1]
                pin = pw * qin
                tgt = torch.cat([pin, (1 - pin.sum(1, keepdim=True)).clamp_min(0)], 1)
            loss = loss + (-(tgt * F.log_softmax(proj(hs), 1)).sum(1)).mean()
            lu = (F.cross_entropy(net.head(hs), yh, reduction="none") * mask).mean()
        else:
            kk = keep_u[j].float()
            lu = (F.cross_entropy(net.head(hs), yh, reduction="none") * mask * kk).mean()
            ho = torch.cat([hl.detach(), hw.detach()])
            to = torch.cat([torch.ones(len(hl)), torch.zeros(len(hw))]).to(dev)
            loss = loss + F.binary_cross_entropy_with_logits(ood(ho)[:, 0], to)
        loss = loss + lu
        opt.zero_grad()
        loss.backward()
        opt.step()
        if m == "safe_student":
            from sslkit import ema
            ema(teacher, net, 0.999)
        lg(step, loss)
        if run.out_of_time():
            break
    extra = f"; 30 seen classes, {len(xl)} labelled, {len(xu)} unlabelled ({float((~u_seen).float().mean()):.3f} " \
            f"unseen), {step + 1} steps"
    if m == "mtc":
        extra += f"; final kept unlabelled {float(keep_u.float().mean()):.3f} (unseen among excluded " \
                 f"{float((~u_seen[~keep_u]).float().mean()) if (~keep_u).any() else 0:.3f})"
    return acc_of(net, xt, yt), ref, "closed-set test top-1 (30 seen classes)", extra


# ================================================================== SimMatchV2
def run_simmatchv2(a, run, dev, rng, s):
    data, _ = common.load_crops(dev)
    xtr, ytr = data["train"]
    xte, yte = data["test"]
    lab = np.random.default_rng(777).choice(len(xtr), len(xtr) // 10, replace=False)
    xl, yl = xtr[lab], ytr[lab]
    xu = xtr[np.setdiff1d(np.arange(len(xtr)), lab)]
    ref_net = supervised_cls(xl, yl, 36, a.steps, a.bs, dev, np.random.default_rng(s + 1))
    ref = acc_of(ref_net, xte, yte)
    del ref_net
    net = ClsNet(36).to(dev)
    proj = nn.Sequential(nn.Linear(128, 128), nn.ReLU(), nn.Linear(128, 64)).to(dev)
    opt = torch.optim.SGD(list(net.parameters()) + list(proj.parameters()), 0.03, momentum=0.9, nesterov=True,
                          weight_decay=5e-4)
    bank = F.normalize(torch.randn(len(xl), 64, device=dev), dim=1)
    bank_y = F.one_hot(yl, 36).float()
    lg = logger(run)
    step = 0
    for step in range(a.steps):
        i = torch.from_numpy(rng.choice(len(xl), a.bs)).to(dev)
        j = torch.from_numpy(rng.choice(len(xu), a.bs * 4)).to(dev)
        hl = net.f(weak_img(xl[i]))
        zl = F.normalize(proj(hl), dim=1)
        loss = F.cross_entropy(net.head(hl), yl[i])
        hw, hs = net.f(weak_img(xu[j])), net.f(strong_img(xu[j]))
        zs = F.normalize(proj(hs), dim=1)
        with torch.no_grad():
            pw = F.softmax(net.head(hw), 1)
            zw = F.normalize(proj(hw), dim=1)
            qw = F.softmax(zw @ bank.T / 0.1, 1)
            prop = qw @ bank_y
            pl = 0.5 * pw + 0.5 * prop
            conf, yh = pl.max(1)
        ls_ = (F.cross_entropy(net.head(hs), yh, reduction="none") * (conf >= 0.95).float()).mean()
        ne = F.kl_div(F.log_softmax(zs @ bank.T / 0.1, 1), qw, reduction="batchmean")
        loss = loss + ls_ + ne
        opt.zero_grad()
        loss.backward()
        opt.step()
        with torch.no_grad():
            bank[i] = F.normalize(0.7 * bank[i] + 0.3 * zl.detach(), dim=1)
        lg(step, loss)
        if run.out_of_time():
            break
    return acc_of(net, xte, yte), ref, "test top-1 (36 classes)", f"; {len(xl)} labelled, {step + 1} steps"


# ================================================================== PiCO+ / PULDA
def run_pico_plus(a, run, dev, rng, s):
    data, _ = common.load_crops(dev)
    xtr, ytr = data["train"]
    xte, yte = data["test"]
    fix = np.random.default_rng(777)
    cand = F.one_hot(ytr, 36).float()
    for _ in range(2):
        cand[torch.arange(len(ytr), device=dev), torch.from_numpy(fix.integers(0, 36, len(ytr))).to(dev)] = 1
    drop = torch.from_numpy(fix.random(len(ytr)) < 0.1).to(dev)                  # noisy partial labels
    cand[drop, ytr[drop]] = 0
    cand[drop, torch.from_numpy(fix.integers(0, 36, int(drop.sum()))).to(dev)] = 1
    cand = cand.clamp(max=1)
    empty = cand.sum(1) == 0
    cand[empty] = 1
    g = np.random.default_rng(s + 1)
    ref_net = ClsNet(36).to(dev)
    ro = torch.optim.SGD(ref_net.parameters(), 0.02, momentum=0.9, weight_decay=5e-4)
    for _ in range(a.steps):
        i = torch.from_numpy(g.choice(len(xtr), a.bs)).to(dev)
        p = F.softmax(ref_net(weak_img(xtr[i]))[0], 1)
        loss = -torch.log((p * cand[i]).sum(1) + 1e-8).mean()
        ro.zero_grad()
        loss.backward()
        ro.step()
    ref = acc_of(ref_net, xte, yte)
    del ref_net
    net = ClsNet(36).to(dev)
    proj = nn.Sequential(nn.Linear(128, 128), nn.ReLU(), nn.Linear(128, 64)).to(dev)
    opt = torch.optim.SGD(list(net.parameters()) + list(proj.parameters()), 0.02, momentum=0.9, weight_decay=5e-4)
    w = cand / cand.sum(1, keepdim=True)
    protos = F.normalize(torch.randn(36, 64, device=dev), dim=1)
    lg = logger(run)
    step = 0
    for step in range(a.steps):
        i = torch.from_numpy(rng.choice(len(xtr), a.bs)).to(dev)
        h1, h2 = net.f(weak_img(xtr[i])), net.f(strong_img(xtr[i]))
        z1, z2 = F.normalize(proj(h1), dim=1), F.normalize(proj(h2), dim=1)
        logp = F.log_softmax(net.head(h1), 1)
        with torch.no_grad():
            near = (z1 @ protos.T).argmax(1)
            clean = cand[i].gather(1, near[:, None])[:, 0]
            wt = torch.where(clean > 0, torch.ones_like(clean), torch.full_like(clean, 0.1))
            lab_ = w[i].argmax(1)
        sup = (-(w[i] * logp).sum(1) * wt).mean()
        con = (F.cross_entropy(z2 @ protos.T / 0.1, lab_, reduction="none") * wt).mean()
        loss = sup + 0.5 * con
        opt.zero_grad()
        loss.backward()
        opt.step()
        with torch.no_grad():
            pc = logp.exp() * cand[i]
            w[i] = pc / pc.sum(1, keepdim=True).clamp_min(1e-8)
            for c in lab_.unique():
                protos[c] = F.normalize(0.99 * protos[c] + 0.01 * z1[lab_ == c].mean(0), dim=0)
        lg(step, loss)
        if run.out_of_time():
            break
    return acc_of(net, xte, yte), ref, "test top-1 (36 classes)", \
        f"; candidate set = true + 2 random, true label dropped for {float(drop.float().mean()):.3f} of the crops " \
        f"(reference: classifier-consistent loss on the same noisy sets), {step + 1} steps"


def run_pulda(a, run, dev, rng, s):
    data, meta = common.load_crops(dev)
    xtr, ytr = data["train"]
    xte, yte = data["test"]
    fix = np.random.default_rng(777)
    pos_c = int(torch.bincount(ytr).argmax())
    pidx = np.where(ytr.cpu().numpy() == pos_c)[0]
    lp = fix.choice(pidx, len(pidx) // 2, replace=False)
    ul = np.setdiff1d(np.arange(len(xtr)), lp)
    xp, xun = xtr[lp], xtr[ul]
    prior = float((ytr[ul] == pos_c).float().mean())
    yb = (yte == pos_c).long()
    sig = lambda z, t: torch.sigmoid(-t * z)  # noqa: E731
    bi = lambda g_, n, k: torch.from_numpy(g_.choice(n, k)).to(dev)  # noqa: E731

    def score(net_):
        net_.eval()
        with torch.no_grad():
            z = torch.cat([net_(xte[i:i + 1024])[0][:, 0] for i in range(0, len(xte), 1024)])
        net_.train()
        pred = z > 0
        tp = (pred & (yb == 1)).sum().item()
        return 2 * tp / max(1, pred.sum().item() + (yb == 1).sum().item())
    g = np.random.default_rng(s + 1)
    ref_net = ClsNet(1).to(dev)
    ro = torch.optim.Adam(ref_net.parameters(), 1e-3)
    for _ in range(a.steps):
        zp = ref_net(weak_img(xp[bi(g, len(xp), 32)]))[0][:, 0]
        zu = ref_net(weak_img(xun[bi(g, len(xun), 128)]))[0][:, 0]
        loss = sig(zp, 1).mean() + sig(zu, -1).mean()
        ro.zero_grad()
        loss.backward()
        ro.step()
    ref = score(ref_net)
    del ref_net
    net = ClsNet(1).to(dev)
    opt = torch.optim.Adam(net.parameters(), 1e-3)
    lg = logger(run)
    step = 0
    for step in range(a.steps):
        zp = net(weak_img(xp[bi(rng, len(xp), 32)]))[0][:, 0]
        zu = net(weak_img(xun[bi(rng, len(xun), 128)]))[0][:, 0]
        pu = torch.sigmoid(zu)
        ent = -(pu * pu.clamp_min(1e-6).log() + (1 - pu) * (1 - pu).clamp_min(1e-6).log()).mean()
        loss = prior * sig(zp, 1).mean() + (pu.mean() - prior).abs() + 0.1 * ent
        opt.zero_grad()
        loss.backward()
        opt.step()
        lg(step, loss)
        if run.out_of_time():
            break
    return score(net), ref, "test F1 (positive class)", \
        f"; positive class {meta['classes'][pos_c]}, prior {prior:.3f}, {step + 1} steps"


# ================================================================== WGAN-GP
def run_wgan(a, run, dev, rng, s):
    from scipy import linalg
    data, _ = common.load_crops(dev)
    xtr, ytr = data["train"]
    xte = data["test"][0]
    torch.manual_seed(777)                                                      # fixed feature network
    c = lambda i, o: nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(),  # noqa: E731
                                   nn.MaxPool2d(2))
    fd = nn.Sequential(c(1, 32), c(32, 64), c(64, 128), c(128, 128), nn.AdaptiveAvgPool2d(1), nn.Flatten()).to(dev)
    fh = nn.Linear(128, 36).to(dev)
    fo = torch.optim.Adam(list(fd.parameters()) + list(fh.parameters()), 1e-3)
    g7 = np.random.default_rng(777)
    for _ in range(1000):
        i = torch.from_numpy(g7.choice(len(xtr), 128)).to(dev)
        lf = F.cross_entropy(fh(fd(xtr[i])), ytr[i])
        fo.zero_grad()
        lf.backward()
        fo.step()
    fd.eval()
    torch.manual_seed(s)

    def feats(x):
        with torch.no_grad():
            return torch.cat([fd(x[k:k + 500]) for k in range(0, len(x), 500)]).double().cpu().numpy()

    def frechet(a_, b_):
        m1, m2 = a_.mean(0), b_.mean(0)
        s1, s2 = np.cov(a_, rowvar=False), np.cov(b_, rowvar=False)
        cm = linalg.sqrtm(s1 @ s2)
        cm = cm[0] if isinstance(cm, tuple) else cm
        return float(((m1 - m2) ** 2).sum() + np.trace(s1 + s2 - 2 * cm.real))
    fte = feats(xte)
    nz = 100
    G = nn.Sequential(nn.ConvTranspose2d(nz, 256, 4), nn.BatchNorm2d(256), nn.ReLU(),
                      nn.ConvTranspose2d(256, 128, 4, 2, 1), nn.BatchNorm2d(128), nn.ReLU(),
                      nn.ConvTranspose2d(128, 64, 4, 2, 1), nn.BatchNorm2d(64), nn.ReLU(),
                      nn.ConvTranspose2d(64, 32, 4, 2, 1), nn.BatchNorm2d(32), nn.ReLU(),
                      nn.ConvTranspose2d(32, 1, 4, 2, 1), nn.Tanh()).to(dev)
    D = nn.Sequential(nn.Conv2d(1, 64, 4, 2, 1), nn.LeakyReLU(0.2), nn.Conv2d(64, 128, 4, 2, 1), nn.LeakyReLU(0.2),
                      nn.Conv2d(128, 256, 4, 2, 1), nn.LeakyReLU(0.2), nn.Conv2d(256, 1, 8)).to(dev)

    def sample(n):
        G.eval()
        with torch.no_grad():
            out = torch.cat([G(torch.randn(500, nz, 1, 1, device=dev)) for _ in range(n // 500)])
        G.train()
        return out
    ref = frechet(feats(sample(2000)), fte)
    og = torch.optim.Adam(G.parameters(), 1e-4, betas=(0.0, 0.9))
    od = torch.optim.Adam(D.parameters(), 1e-4, betas=(0.0, 0.9))
    lg = logger(run)
    step = 0
    for step in range(a.steps):
        for _ in range(5):
            x = xtr[torch.from_numpy(rng.choice(len(xtr), 64)).to(dev)]
            fake = G(torch.randn(64, nz, 1, 1, device=dev)).detach()
            eps = torch.rand(64, 1, 1, 1, device=dev)
            xi = (eps * x + (1 - eps) * fake).requires_grad_(True)
            gr = torch.autograd.grad(D(xi).sum(), xi, create_graph=True)[0]
            gp = ((gr.flatten(1).norm(dim=1) - 1) ** 2).mean()
            dl = D(fake).mean() - D(x).mean() + 10 * gp
            od.zero_grad()
            dl.backward()
            od.step()
        gl = -D(G(torch.randn(64, nz, 1, 1, device=dev))).mean()
        og.zero_grad()
        gl.backward()
        og.step()
        lg(step, dl.item(), gen=gl.item())
        if run.out_of_time():
            break
    val = frechet(feats(sample(2000)), fte)
    return -val, -ref, "negative Frechet distance (in-job Crop36 classifier features; higher is better)", \
        f"; FD {val:.2f} vs untrained generator {ref:.2f}; logged loss = critic loss (Wasserstein estimate + GP); " \
        f"{step + 1} generator steps"


# ================================================================== MME
def run_mme(a, run, dev, rng, s):
    from uda import K, Feat, GRL, corrupt, sample
    data, _ = common.load_crops(dev)
    xs, ys = data["train"]
    xt_all = corrupt(xs)
    xte, yte = corrupt(data["test"][0]), data["test"][1]
    fix = np.random.default_rng(777)
    ysn = ys.cpu().numpy()
    tl = np.concatenate([fix.choice(np.where(ysn == c)[0], min(3, int((ysn == c).sum())), replace=False)
                         for c in range(K) if (ysn == c).any()])
    xtl, ytl = xt_all[torch.from_numpy(tl).to(dev)], ys[torch.from_numpy(tl).to(dev)]
    xtu = xt_all[torch.from_numpy(np.setdiff1d(np.arange(len(xs)), tl)).to(dev)]

    class Cos(nn.Module):
        def __init__(self):
            super().__init__()
            self.W = nn.Parameter(torch.randn(K, 128) * 0.05)

        def forward(self, h):
            return F.normalize(h, dim=1) @ F.normalize(self.W, dim=1).T / 0.05

    def acc(f, h):
        f.eval()
        h.eval()
        with torch.no_grad():
            p = torch.cat([h(f(xte[k:k + 1024])).argmax(1) for k in range(0, len(xte), 1024)])
        f.train()
        h.train()
        return float((p == yte).float().mean())

    def train(minimax, g):
        f, h = Feat().to(dev), Cos().to(dev)
        opt = torch.optim.Adam(list(f.parameters()) + list(h.parameters()), 1e-3)
        st = 0
        for st in range(a.steps):
            x, y = sample(xs, 64, g, ys)
            j = torch.from_numpy(g.choice(len(xtl), 32)).to(dev)
            loss = F.cross_entropy(h(f(torch.cat([x, xtl[j]]))), torch.cat([y, ytl[j]]))
            if minimax:
                p = F.softmax(h(GRL.apply(f(sample(xtu, 128, g)), 1.0)), 1)
                hent = -(p * p.clamp_min(1e-8).log()).sum(1).mean()
                loss = loss - 0.1 * hent          # classifier maximises H; reversed gradient -> features minimise H
            opt.zero_grad()
            loss.backward()
            opt.step()
            if minimax and st % 25 == 0:
                run.log(st, loss=float(loss))
            if minimax and run.out_of_time():
                break
        return acc(f, h), st
    ref, _ = train(False, np.random.default_rng(s + 1))
    val, st = train(True, rng)
    return val, ref, "target test accuracy (Crop36-C)", \
        f"; 3 labelled target crops per class ({len(xtl)}), {st + 1} steps; logged loss = CE - 0.1 H"


# ================================================================== CORR
def run_corr(a, run, dev, rng, s):
    data, _ = common.load_crops(dev)
    xtr, ytr = data["train"]
    xte, yte = data["test"]
    fix = np.random.default_rng(777)
    cand = F.one_hot(ytr, 36).float()
    for _ in range(2):
        cand[torch.arange(len(ytr), device=dev), torch.from_numpy(fix.integers(0, 36, len(ytr))).to(dev)] = 1
    g = np.random.default_rng(s + 1)
    ref_net = ClsNet(36).to(dev)
    ro = torch.optim.SGD(ref_net.parameters(), 0.02, momentum=0.9, weight_decay=5e-4)
    for _ in range(a.steps):
        i = torch.from_numpy(g.choice(len(xtr), a.bs)).to(dev)
        p = F.softmax(ref_net(weak_img(xtr[i]))[0], 1)
        loss = -torch.log((p * cand[i]).sum(1) + 1e-8).mean()
        ro.zero_grad()
        loss.backward()
        ro.step()
    ref = acc_of(ref_net, xte, yte)
    del ref_net
    net = ClsNet(36).to(dev)
    opt = torch.optim.SGD(net.parameters(), 0.02, momentum=0.9, weight_decay=5e-4)
    w = cand / cand.sum(1, keepdim=True)
    lg = logger(run)
    step = 0
    for step in range(a.steps):
        i = torch.from_numpy(rng.choice(len(xtr), a.bs)).to(dev)
        views = [weak_img(xtr[i]), weak_img(xtr[i]), strong_img(xtr[i])]
        logp = [F.log_softmax(net(v)[0], 1) for v in views]
        sup = -(w[i] * logp[0]).sum(1).mean()
        with torch.no_grad():
            gm = torch.exp(sum(lp for lp in logp) / 3) * cand[i]
            w[i] = gm / gm.sum(1, keepdim=True).clamp_min(1e-8)
        lam = min(1.0, step / (0.5 * a.steps))
        cons = sum(F.kl_div(lp, w[i], reduction="batchmean") for lp in logp) / 3
        loss = sup + lam * cons
        opt.zero_grad()
        loss.backward()
        opt.step()
        lg(step, loss)
        if run.out_of_time():
            break
    return acc_of(net, xte, yte), ref, "test top-1 (36 classes)", \
        f"; mean candidate set size {cand.sum(1).mean():.2f}, {step + 1} steps"


# ================================================================== clustering
def conv_ae(dev, code=10):
    enc = nn.Sequential(nn.Conv2d(1, 32, 5, 2, 2), nn.ReLU(), nn.Conv2d(32, 64, 5, 2, 2), nn.ReLU(),
                        nn.Conv2d(64, 128, 3, 2, 1), nn.ReLU(), nn.Flatten(), nn.Linear(128 * 8 * 8, code)).to(dev)
    dec = nn.Sequential(nn.Linear(code, 128 * 8 * 8), nn.ReLU(), nn.Unflatten(1, (128, 8, 8)),
                        nn.ConvTranspose2d(128, 64, 4, 2, 1), nn.ReLU(), nn.ConvTranspose2d(64, 32, 4, 2, 1),
                        nn.ReLU(), nn.ConvTranspose2d(32, 1, 4, 2, 1), nn.Tanh()).to(dev)
    return enc, dec


def run_clus(m, a, run, dev, rng, s):
    from sklearn.cluster import AgglomerativeClustering, KMeans
    data, _ = common.load_crops(dev)
    xtr = data["train"][0]
    xte, yte = data["test"]
    lg = logger(run)
    bidx = lambda n, k: torch.from_numpy(rng.choice(n, k)).to(dev)  # noqa: E731
    step = 0
    if m == "depict":
        enc, dec = conv_ae(dev, 32)
        head = nn.Linear(32, 36).to(dev)
        opt = torch.optim.Adam(list(enc.parameters()) + list(dec.parameters()), 1e-3)
        pre = min(1000, a.steps // 3)
        for step in range(pre):
            x = xtr[bidx(len(xtr), 256)]
            loss = F.mse_loss(dec(enc(x)), x)
            opt.zero_grad()
            loss.backward()
            opt.step()
            lg(step, loss)
        with torch.no_grad():
            z = torch.cat([enc(xtr[k:k + 1024]) for k in range(0, len(xtr), 1024)])
        km = KMeans(36, n_init=5, random_state=s).fit(z.cpu().numpy())
        with torch.no_grad():
            c = torch.tensor(km.cluster_centers_, dtype=torch.float32, device=dev)
            head.weight.copy_(c / c.norm(dim=1, keepdim=True) * 5)
            head.bias.zero_()
        opt = torch.optim.Adam(list(enc.parameters()) + list(dec.parameters()) + list(head.parameters()), 1e-4)
        for k in range(a.steps - pre):
            step = pre + k
            x = xtr[bidx(len(xtr), 256)]
            xn = x + 0.1 * torch.randn_like(x)                                  # DEPICT corrupted pathway
            z = enc(xn)
            p = F.softmax(head(z), 1)
            with torch.no_grad():
                pc = F.softmax(head(enc(x)), 1)
                q = pc / pc.sum(0, keepdim=True).sqrt()
                q = q / q.sum(1, keepdim=True)
            loss = F.kl_div(p.clamp_min(1e-8).log(), q, reduction="batchmean") + F.mse_loss(dec(z), x)
            opt.zero_grad()
            loss.backward()
            opt.step()
            lg(step, loss)
            if run.out_of_time():
                break
        with torch.no_grad():
            pred = torch.cat([head(enc(xte[k:k + 1024])).argmax(1) for k in range(0, len(xte), 1024)]).cpu().numpy()
    else:                                                                         # jule
        emb = nn.Sequential(nn.Conv2d(1, 32, 3, 2, 1), nn.BatchNorm2d(32), nn.ReLU(), nn.Conv2d(32, 64, 3, 2, 1),
                            nn.BatchNorm2d(64), nn.ReLU(), nn.Conv2d(64, 128, 3, 2, 1), nn.BatchNorm2d(128),
                            nn.ReLU(), nn.AdaptiveAvgPool2d(2), nn.Flatten(), nn.Linear(512, 64)).to(dev)
        head = nn.Linear(64, 36).to(dev)
        opt = torch.optim.Adam(list(emb.parameters()) + list(head.parameters()), 1e-3)
        labels = None

        def embed_all(x):
            emb.eval()
            with torch.no_grad():
                e = torch.cat([F.normalize(emb(x[k:k + 1024]), dim=1) for k in range(0, len(x), 1024)])
            emb.train()
            return e
        for step in range(a.steps):
            if step % 500 == 0:
                e = embed_all(xtr) if step > 0 else F.normalize(
                    F.avg_pool2d(xtr, 4).flatten(1), dim=1)                     # first round: pixels
                sub = rng.choice(len(e), min(3000, len(e)), replace=False)
                ag = AgglomerativeClustering(36, linkage="ward").fit(e[sub].cpu().numpy())
                lab_s = torch.from_numpy(ag.labels_).to(dev)
                mu = torch.stack([e[sub][lab_s == c].mean(0) for c in range(int(lab_s.max()) + 1)])
                labels = torch.cat([torch.cdist(e[k:k + 4096], mu).argmin(1) for k in range(0, len(e), 4096)])
                with torch.no_grad():
                    head.reset_parameters()
            i = bidx(len(xtr), 256)
            z = F.normalize(emb(weak_img(xtr[i])), dim=1)
            y = labels[i]
            loss = F.cross_entropy(head(z * 5), y)
            d = torch.cdist(z, z)
            same = (y[:, None] == y[None]).float() - torch.eye(len(y), device=dev)
            if same.sum() > 0:
                pos = (d * same).sum(1) / same.sum(1).clamp_min(1)
                neg = (d + 1e3 * (same + torch.eye(len(y), device=dev))).min(1).values
                loss = loss + F.relu(pos - neg + 0.2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            lg(step, loss)
            if run.out_of_time():
                break
        emb.eval()
        with torch.no_grad():
            pred = torch.cat([head(5 * F.normalize(emb(xte[k:k + 1024]), dim=1)).argmax(1)
                              for k in range(0, len(xte), 1024)]).cpu().numpy()
    yt = yte.cpu().numpy()
    v, ch = nmi(yt, pred), nmi_chance(yt, pred)
    return v, ch, "NMI", f"; ACC {cluster_acc(yt, pred):.3f}, {len(np.unique(pred))} clusters used, {step + 1} steps"


# ================================================================== Neural Spline Flow
def rq_spline(x, W, H, D, B=4.0):
    """monotone rational-quadratic spline on [-B, B] with linear tails; W, H [N, d, K], D [N, d, K-1]."""
    inside = (x > -B) & (x < B)
    Kb = W.shape[-1]
    w = F.softmax(W, -1) * 2 * B
    h = F.softmax(H, -1) * 2 * B
    d = F.pad(F.softplus(D) + 1e-3, (1, 1), value=1.0)
    cw = F.pad(torch.cumsum(w, -1), (1, 0)) - B
    ch = F.pad(torch.cumsum(h, -1), (1, 0)) - B
    xc = x.clamp(-B + 1e-6, B - 1e-6)
    k = torch.searchsorted(cw[..., 1:].contiguous(), xc[..., None].contiguous()).clamp(max=Kb - 1)
    gat = lambda t: t.gather(-1, k)[..., 0]  # noqa: E731
    xk, wk, yk, hk = gat(cw), gat(w), gat(ch), gat(h)
    dk, dk1 = gat(d), d.gather(-1, k + 1)[..., 0]
    sk = hk / wk
    t = (xc - xk) / wk
    num = hk * (sk * t ** 2 + dk * t * (1 - t))
    den = sk + (dk1 + dk - 2 * sk) * t * (1 - t)
    y = yk + num / den
    dnum = sk ** 2 * (dk1 * t ** 2 + 2 * sk * t * (1 - t) + dk * (1 - t) ** 2)
    ld = torch.log(dnum) - 2 * torch.log(den)
    return torch.where(inside, y, x), torch.where(inside, ld, torch.zeros_like(ld))


class RQSCoupling(nn.Module):
    def __init__(self, mask, d, K=8):
        super().__init__()
        self.register_buffer("m", mask)
        self.K = K
        self.net = nn.Sequential(nn.Linear(d, 512), nn.ReLU(), nn.Linear(512, 512), nn.ReLU(),
                                 nn.Linear(512, d * (3 * K - 1)))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x):
        p = self.net(x * self.m).view(len(x), x.shape[1], 3 * self.K - 1)
        W, H, D = p[..., :self.K], p[..., self.K:2 * self.K], p[..., 2 * self.K:]
        y, ld = rq_spline(x, W, H, D)
        tr = 1 - self.m
        return x * self.m + y * tr, (ld * tr).sum(1)


def run_nsf(a, run, dev, rng, s):
    from unsup_b import to16
    data, _ = common.load_crops(dev)
    xtr, xte = data["train"][0], data["test"][0]

    def prep(x, g=None):
        v = to16(x).flatten(1)
        return v + torch.rand(v.shape, device=v.device, generator=g) / 256
    g = torch.Generator(device=dev).manual_seed(1)
    vtr, vte = prep(xtr, g), prep(xte, g)
    mu, sd = vtr.mean(0), vtr.std(0).clamp_min(1e-3)
    ref = float((0.5 * ((vte - mu) / sd) ** 2 + sd.log() + 0.5 * math.log(2 * math.pi)).mean())
    dd = vtr.shape[1]
    side = int(math.isqrt(dd))
    ii, jj = torch.meshgrid(torch.arange(side), torch.arange(side), indexing="ij")
    cb = ((ii + jj) % 2).flatten().float()
    layers = nn.ModuleList([RQSCoupling(cb if k % 2 == 0 else 1 - cb, dd) for k in range(6)]).to(dev)

    def nll(v):
        z, ld = v, torch.zeros(len(v), device=dev)
        for layer in layers:
            z, l_ = layer(z)
            ld = ld + l_
        logp = -0.5 * (z ** 2).sum(1) - 0.5 * dd * math.log(2 * math.pi)
        return -(logp + ld) / dd
    std = lambda v: (v - mu) / sd  # noqa: E731
    opt = torch.optim.Adam(layers.parameters(), 3e-4)
    lg = logger(run)
    step = 0
    for step in range(a.steps):
        v = vtr[torch.from_numpy(rng.choice(len(vtr), 128)).to(dev)]
        loss = nll(std(v)).mean() + float(sd.log().mean())
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(layers.parameters(), 5.0)
        opt.step()
        lg(step, loss)
        if run.out_of_time():
            break
    with torch.no_grad():
        val = float(torch.cat([nll(std(vte[k:k + 1024])) for k in range(0, len(vte), 1024)]).mean()
                    + sd.log().mean())
    return val, ref, "test NLL (nats / dim, 16 x 16 dequantised)", f"; {step + 1} steps"


# ================================================================== anomaly
def run_anom(m, a, run, dev, rng, s):
    xn, xte, lab = crop36_anomaly_split(dev)
    lg = logger(run)
    bidx = lambda k: torch.from_numpy(rng.choice(len(xn), k)).to(dev)  # noqa: E731
    step = 0
    if m == "anogan":
        nz = 100
        G = nn.Sequential(nn.ConvTranspose2d(nz, 128, 8), nn.BatchNorm2d(128), nn.ReLU(),
                          nn.ConvTranspose2d(128, 64, 4, 2, 1), nn.BatchNorm2d(64), nn.ReLU(),
                          nn.ConvTranspose2d(64, 32, 4, 2, 1), nn.BatchNorm2d(32), nn.ReLU(),
                          nn.ConvTranspose2d(32, 1, 4, 2, 1), nn.Tanh()).to(dev)
        Df = nn.Sequential(nn.Conv2d(1, 32, 4, 2, 1), nn.LeakyReLU(0.2), nn.Conv2d(32, 64, 4, 2, 1),
                           nn.BatchNorm2d(64), nn.LeakyReLU(0.2), nn.Conv2d(64, 128, 4, 2, 1),
                           nn.BatchNorm2d(128), nn.LeakyReLU(0.2)).to(dev)
        Dh = nn.Conv2d(128, 1, 8).to(dev)
        og = torch.optim.Adam(G.parameters(), 2e-4, betas=(0.5, 0.999))
        od = torch.optim.Adam(list(Df.parameters()) + list(Dh.parameters()), 2e-4, betas=(0.5, 0.999))
        for step in range(a.steps):
            x = xn[bidx(64)]
            fake = G(torch.randn(64, nz, 1, 1, device=dev))
            dl = F.softplus(-Dh(Df(x))).mean() + F.softplus(Dh(Df(fake.detach()))).mean()
            od.zero_grad()
            dl.backward()
            od.step()
            gl = F.softplus(-Dh(Df(fake))).mean()
            og.zero_grad()
            gl.backward()
            og.step()
            lg(step, gl, disc=dl.item())
            if run.out_of_time():
                break
        G.eval()
        Df.eval()
        for p_ in list(G.parameters()) + list(Df.parameters()):
            p_.requires_grad_(False)
        scores = []
        for k in range(0, len(xte), 512):
            x = xte[k:k + 512]
            z = torch.randn(len(x), nz, 1, 1, device=dev, requires_grad=True)
            oz = torch.optim.Adam([z], 0.05)
            for _ in range(40):
                xr = G(z)
                ls = 0.9 * (xr - x).abs().flatten(1).sum(1) + 0.1 * (Df(xr) - Df(x)).abs().flatten(1).sum(1)
                oz.zero_grad()
                ls.sum().backward()
                oz.step()
            scores.append(ls.detach())
        sc = torch.cat(scores)
        note = "; logged loss = generator loss"
    else:
        from ind_anom import RD4AD, Student, synth_anomaly
        bb = backbone(dev)
        if m == "rdpp":
            net = RD4AD().to(dev)
            projs = nn.ModuleList([nn.Sequential(nn.Conv2d(c, c, 3, 1, 1), nn.BatchNorm2d(c), nn.ReLU(),
                                                 nn.Conv2d(c, c, 1)) for c in (64, 128, 256)]).to(dev)
            params = list(net.parameters()) + list(projs.parameters())
        else:
            stu = Student().to(dev)
            segh = nn.Sequential(nn.Conv2d(448, 128, 3, 1, 1), nn.BatchNorm2d(128), nn.ReLU(),
                                 nn.Conv2d(128, 1, 1)).to(dev)
            params = list(stu.parameters()) + list(segh.parameters())
        opt = torch.optim.AdamW(params, 2e-4, weight_decay=1e-5)

        def prod_maps(t, o):
            return torch.cat([F.interpolate(F.normalize(a_, dim=1) * F.normalize(b_, dim=1), size=32,
                                            mode="bilinear", align_corners=False) for a_, b_ in zip(t, o)], 1)
        for step in range(a.steps):
            x = xn[bidx(a.bs)]
            xa, mask = synth_anomaly(x)
            with torch.no_grad():
                t, ta = bb(x), bb(xa)
            if m == "rdpp":
                pc, pa = [p(h) for p, h in zip(projs, t)], [p(h) for p, h in zip(projs, ta)]
                o = net(*pc)
                loss = sum((1 - F.cosine_similarity(a_, b_, dim=1)).mean() for a_, b_ in zip(t, o))
                loss = loss + sum(F.mse_loss(b_, a_.detach()) for a_, b_ in zip(pc, pa))
                loss = loss + 0.1 * sum(p_.var(0).mean() for p_ in pc)
            else:
                o = stu(xa)
                loss = sum((1 - F.cosine_similarity(a_, b_, dim=1)).mean() for a_, b_ in zip(t, o))
                if step >= a.steps // 2:
                    seg = segh(prod_maps(ta, [h.detach() for h in o]))
                    mk = (F.adaptive_avg_pool2d(mask[:, :1], 32) > 0.3).float()
                    pr = torch.sigmoid(seg)
                    focal = -(mk * (1 - pr) ** 2 * pr.clamp_min(1e-6).log() +
                              (1 - mk) * pr ** 2 * (1 - pr).clamp_min(1e-6).log()).mean()
                    loss = loss + focal + (pr - mk).abs().mean()
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(params, 5.0)
            opt.step()
            lg(step, loss)
            if run.out_of_time():
                break
        for mod in ([net, projs] if m == "rdpp" else [stu, segh]):
            mod.eval()
        with torch.no_grad():
            out = []
            for k in range(0, len(xte), 256):
                x = xte[k:k + 256]
                t = bb(x)
                if m == "rdpp":
                    o = net(*[p(h) for p, h in zip(projs, t)])
                    mp = sum(F.interpolate((1 - F.cosine_similarity(a_, b_, dim=1))[:, None], size=32,
                                           mode="bilinear", align_corners=False) for a_, b_ in zip(t, o))
                    out.append(mp.flatten(1).max(1).values)
                else:
                    pr = torch.sigmoid(segh(prod_maps(t, stu(x)))).flatten(1)
                    out.append(pr.topk(max(1, pr.shape[1] // 100), 1).values.mean(1))
            sc = torch.cat(out)
        note = ""
    val = auroc(sc.cpu().numpy(), lab)
    return val, 0.5, "AUROC", f"; {len(xn)} normal train crops, test {len(xte)} ({int(lab.sum())} anomalous), " \
                              f"{step + 1} steps" + note


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(NOTES))
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--max-min", type=float, default=120)
    a = ap.parse_args()
    s = seed()
    rng = np.random.default_rng(s)
    torch.manual_seed(s)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    m = a.model
    run = make_run(PREFIX.get(m, "semib_") + m, "B8", "S-train", a.max_min)
    try:
        if m in FEAT:
            val, ref, metric, extra = run_featgan(m, a, run, dev, rng, s)
        elif m in OPEN:
            val, ref, metric, extra = run_open(m, a, run, dev, rng, s)
        elif m == "simmatchv2":
            val, ref, metric, extra = run_simmatchv2(a, run, dev, rng, s)
        elif m == "pico_plus":
            val, ref, metric, extra = run_pico_plus(a, run, dev, rng, s)
        elif m == "pulda":
            val, ref, metric, extra = run_pulda(a, run, dev, rng, s)
        elif m == "wgan_gp":
            val, ref, metric, extra = run_wgan(a, run, dev, rng, s)
        elif m == "mme":
            val, ref, metric, extra = run_mme(a, run, dev, rng, s)
        elif m == "corr":
            val, ref, metric, extra = run_corr(a, run, dev, rng, s)
        elif m in CLUS:
            val, ref, metric, extra = run_clus(m, a, run, dev, rng, s)
        elif m == "nsf":
            val, ref, metric, extra = run_nsf(a, run, dev, rng, s)
        else:
            val, ref, metric, extra = run_anom(m, a, run, dev, rng, s)
    except OSError as e:                                    # backbone weights / data missing
        return finish(run, "blocked", f"{type(e).__name__}: {e}"[:200], notes=NOTES[m])
    conv = loss_decreased(run)
    if m in CLUS:
        better, rule = val > ref + 0.05, "NMI above random assignment + 0.05"
    elif m == "nsf":
        better, rule = (val < ref and math.isfinite(val)), "below the independent-Gaussian reference"
    elif m in ANOM:
        better, rule = val >= 0.6, "AUROC >= 0.6"
        if conv and not better:
            rule = "AUROC >= 0.6 (AUROC below 0.6)"
    else:
        better, rule = val > ref, "above the reference"
    ok = conv and better
    reason = f"converged, {rule}" if ok else ("no loss decrease" if not conv else f"not {rule}")
    finish(run, "pass" if ok else "fail", reason, metric, val, ref, NOTES[m] + extra)


if __name__ == "__main__":
    main()

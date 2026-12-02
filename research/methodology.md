# Methodology and Mathematical Design (Phase 2)

Notation: landmarks $P \in \mathbb{R}^{N\times d}$ with $d\in\{2,3\}$. A frame sequence is $P_{1..T}$.

## 1. Landmark normalisation (implemented: `graph/normalize.py`)

1. **Translation:** $\tilde P = P - \mathbf{1}\bar p^\top$, where $\bar p = \frac1N\sum_i p_i$.
2. **Scale:** divide by the centroid size $s = \lVert \tilde P\rVert_F/\sqrt N$, so that $\lVert\hat P\rVert_F=\sqrt N$.
3. **Rotation (pose compensation):** solve orthogonal Procrustes against the canonical reference shape $M$, which is normalised the same way:
   $R^* = \arg\min_{R\in SO(d)} \lVert \hat P R - M\rVert_F$.
   Kabsch solution: $H=\hat P^\top M = U\Sigma V^\top$ and $R^* = U\,\mathrm{diag}(1,\dots,1,\det(UV^\top))\,V^\top$. The sign correction excludes reflections.

The raw scale $s$ and rotation $R^*$ are **removed** from identity features. They are kept only as *pose and liveness* signals.
Limitation: rigid Procrustes does not remove expression or non-rigid perspective effects.

## 2. Graph definition (implemented: `graph/builder.py`)

$G=(V,E,X,A)$ with $|V|=N$.

- $E$: an undirected topology, either **anatomical-68** (contour chains for jaw, brows, nose, eyes and lips, plus cross-region links) or **Delaunay** over the reference shape (any $N$, for example MediaPipe's 468 points).
- $A\in\{0,1\}^{N\times N}$ is symmetric with zero diagonal.
- Node features $x_i$:
  - normalised coordinates $\hat p_i$ ($d$);
  - distance to the centroid ($1$);
  - mean incident edge length ($1$);
  - local deviation from the reference, $\hat p_i - m_i$ ($d$);
  - node degree ($1$, normalised).
- Edge attributes $e_{ij}$: length $\lVert\hat p_j-\hat p_i\rVert$ and orientation. Orientation is $(\cos\theta_{ij},\sin\theta_{ij})$ in the $xy$ plane, plus elevation when $d=3$.
- **Temporal graph:** $T$ copies of $V$ with temporal edges $(i,t)\!\leftrightarrow\!(i,t{+}1)$. The edge attribute is the displacement $\hat p_i^{t+1}-\hat p_i^{t}$.

## 3. GNN layers (reference NumPy forward pass: `models/numpy_gnn.py`; PyTorch training planned for phase 5)

**GCN** (Kipf & Welling): $H^{(l+1)}=\sigma\big(\hat D^{-1/2}\hat A\hat D^{-1/2}H^{(l)}W^{(l)}\big)$ with $\hat A = A+I$.

**GAT** (Veličković et al.):
- attention logits $e_{ij}=\mathrm{LeakyReLU}\big(a^\top[Wh_i\Vert Wh_j]\big)$ for $j\in\mathcal N(i)\cup\{i\}$;
- weights $\alpha_{ij}=\mathrm{softmax}_j(e_{ij})$;
- update $h_i'=\sigma\big(\sum_j\alpha_{ij}Wh_j\big)$;
- $K$ heads are concatenated, or averaged in the last layer.

**Readout:** $z = \mathrm{normalize}_{2}\big(W_o[\mathrm{mean}_i h_i \Vert \max_i h_i]\big)$.

**Temporal extension:** ST-GCN style. Spatial GCN per frame, then 1-D temporal convolution over each node's trajectory, then temporal pooling.

**Training loss (phase 5):** ArcFace,
$\mathcal L=-\log\frac{e^{s\cos(\theta_{y}+m)}}{e^{s\cos(\theta_{y}+m)}+\sum_{j\ne y}e^{s\cos\theta_j}}$, with $s=64$ and $m=0.5$ as starting values.

**Property tested:** permutation equivariance of node embeddings and invariance of the readout.

## 4. Template protection (implemented: `biometrics/protection.py`)

All protectors share the interface `protect(z, token) → t` and `compare(t_ref, t_probe) → score ∈ [0,1]`.

- **BioHash** (Teoh et al. 2004):
  - $R\in\mathbb{R}^{n\times k}$ is drawn from $\mathcal N(0,1)$ with a seed derived from the token, then column-orthonormalised by QR ($k\le n$);
  - $t = \mathbb 1[R^\top \bar z > 0]$, where $\bar z$ is $z$ centred with a public population mean;
  - score = $1 - \mathrm{Hamming}(t_1,t_2)/k$.
- **GRP-IoM** (Jin et al. 2018):
  - for $q=1..Q$, draw $W_q\in\mathbb R^{n\times m}$ from the token;
  - $t_q=\arg\max_j (W_q^\top z)_j$;
  - score = fraction of equal indices.
  - *Note:* cryptanalysis (Atighehchi et al. 2020) applies.
- **Identity** (ablation only): returns $z$. It is flagged `insecure=True` and refused by the production store.

**Revocation:** a new token gives a new template from the same biometric.
**Cross-application unlinkability:** distinct tokens per application.

**Token derivation:**
$\text{token} = \mathrm{HKDF}(K_{\text{btp}},\ \text{info}=\text{"graphveil/v1/btp"}\Vert app\Vert user\Vert epoch)$.

$K_{\text{btp}}$ is separate from the record-encryption key. **Caveat:** whoever holds $K_{\text{btp}}$ can regenerate tokens, so a full server compromise reduces protection to the "stolen-token" scenario. A user-held token (device secure storage) is the stronger option and is listed as future work.

## 5. Encryption at rest (implemented: `cryptography/`)

- Master keys come from a `KeyProvider` (env/KMS interface). They are never stored with records and never hard-coded.
- Per-purpose keys: $K_{\text{enc}}^{(v)} = \mathrm{HKDF\text{-}SHA256}(K_{\text{master}}^{(v)}, \text{salt}=\text{app\_id}, \text{info}=\text{"graphveil/v1/record-enc"})$.
- AES-256-GCM, 96-bit random nonce, 128-bit tag.
- AAD $=$ canonical JSON of `{schema_version, record_id, user_id, app_id, key_version, protector, created_at, expires_at}`. This binds the metadata, so swapping or changing it fails authentication.
- **Rotation:** decrypt with $v$, re-encrypt with $v{+}1$. The old key version can then be retired.

## 6. Evaluation protocol and pre-registered success criterion

- **Verification:** FAR, FRR, EER, TAR@FAR ∈ {1e-2, 1e-3}, ROC-AUC. 95% CIs by subject-level bootstrap with 1,000 resamples.
- **PAD:** APCER per PAI species and BPCER as in ISO/IEC 30107-3; ACER is reported only as a secondary summary.
- **Privacy:**
  - D↔sys (Gomez-Barrero 2018) across applications;
  - EER under the stolen-token scenario;
  - inversion success (attacker's reconstructed template vs genuine, TAR@FAR=1e-3).
- **Partitions:** identity-disjoint train, val and test splits, recorded as subject-ID hash lists in `experiments/splits/`.
- **Success criterion for the research question (set before experiments):** H beats A only if all three hold:
  1. EER(H) ≤ EER(A) + 2 pp;
  2. D↔sys(H) ≤ 0.1, while A has no protection;
  3. APCER(H) < APCER(A) at BPCER = 5%.

  Otherwise the answer is reported as "no".

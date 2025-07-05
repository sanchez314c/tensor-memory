# 3. Method

We present Tensor Memory, a retrieval framework in which the similarity function adapts from contrastive feedback rather than remaining fixed at cosine similarity. The system comprises four layers, each responsible for a distinct aspect of retrieval geometry: a learned metric tensor that reshapes distance measurements, a context curvature operator that warps queries toward conversational themes, a persistent bias mechanism that encodes standing knowledge as geometric attractors, and an importance scorer that weights memories by informational salience. We describe each layer in turn, then present the composed pipeline.

The naming convention draws structural inspiration from the Einstein Field Equations of general relativity. We use this analogy as an architectural guide, not as a physical claim: the metric tensor $g_{\mu\nu}$ governs distance, the Einstein tensor $G_{\mu\nu}$ encodes context-dependent curvature, the cosmological constant $\Lambda$ introduces persistent bias, and the stress-energy tensor $T_{\mu\nu}$ quantifies informational importance. Where this analogy produces useful design constraints, we note it; where it breaks down, we say so.

## 3.1 Problem Formulation

**Memory store.** Let $\mathcal{M} = \{m_1, \ldots, m_N\}$ be a collection of $N$ memory items, where each $m_i = (t_i, \mathbf{e}_i, \tau_i)$ consists of text content $t_i$, an embedding $\mathbf{e}_i \in \mathbb{R}^d$ produced by a frozen encoder, and metadata $\tau_i$ (timestamps, category tags, role labels). All embeddings are L2-normalized: $\hat{\mathbf{e}}_i = \mathbf{e}_i / \|\mathbf{e}_i\|_2 \in \mathbb{S}^{d-1}$.

**Query.** A query $q$ with embedding $\mathbf{q} = \text{embed}(q) \in \mathbb{R}^d$ (also L2-normalized) is issued against the store.

**Retrieval function.** The retrieval function $R(q, \mathcal{M}, k)$ returns the top-$k$ memories ranked by a scoring function $S: \mathbb{R}^d \times \mathbb{R}^d \to \mathbb{R}$:

$$
R(q, \mathcal{M}, k) = \operatorname{top\text{-}k}_{m_i \in \mathcal{M}} \; S(\hat{\mathbf{q}}, \hat{\mathbf{e}}_i)
$$

**Standard cosine retrieval.** In conventional RAG systems, $S$ is cosine similarity:

$$
S_{\text{cos}}(\hat{\mathbf{q}}, \hat{\mathbf{e}}_i) = \hat{\mathbf{q}}^\top \hat{\mathbf{e}}_i
$$

This treats all directions in embedding space equally and cannot adapt to domain-specific relevance patterns or user feedback. The similarity function is frozen at inference time.

**Our formulation.** We replace the fixed cosine scorer with a learned, context-dependent scoring function that composes four transformations:

$$
S_{\text{ours}}(\mathbf{q}, \mathbf{e}_i) = \underbrace{\text{sim}_M}_{\text{learned metric}} \Big( \underbrace{\text{warp}_G}_{\text{curvature}} \big( \underbrace{\text{proj}_\Lambda}_{\text{bias}} (\hat{\mathbf{q}}) \big), \; \hat{\mathbf{e}}_i \Big) \cdot \underbrace{f(T(m_i))}_{\text{importance}}
$$

Each component is described in the following subsections. The key property is that $\text{sim}_M$ is the only learned component; it is updated online from contrastive triplet feedback, while the remaining layers are computed from context state and configuration.

## 3.2 Learned Metric Layer ($g_{\mu\nu}$)

The central contribution of this work is replacing cosine similarity with a Mahalanobis distance that learns which directions in embedding space matter for a given deployment. We parameterize this distance with a low-rank perturbation of the identity, enabling efficient computation and online gradient updates.

### 3.2.1 Mahalanobis Distance with Low-Rank Parameterization

Define the metric matrix as:

$$
M = I_d + L L^\top \in \mathbb{R}^{d \times d}
$$

where $L \in \mathbb{R}^{d \times r}$ is a learnable factor with rank $r \ll d$. At initialization, $L = \mathbf{0}$, so $M = I_d$ and the Mahalanobis distance reduces to Euclidean distance. The parameterization $M = I + LL^\top$ guarantees that $M$ is symmetric positive definite for any $L$, since $LL^\top$ is positive semi-definite.

The Mahalanobis distance between two embeddings $\mathbf{x}, \mathbf{y} \in \mathbb{R}^d$ is:

$$
d_M(\mathbf{x}, \mathbf{y}) = \sqrt{(\mathbf{x} - \mathbf{y})^\top M (\mathbf{x} - \mathbf{y})}
$$

### 3.2.2 Efficient Computation

Expanding the metric matrix yields a form that avoids materializing the full $d \times d$ matrix:

$$
d_M(\mathbf{x}, \mathbf{y}) = \sqrt{\|\mathbf{x} - \mathbf{y}\|_2^2 + \|L^\top(\mathbf{x} - \mathbf{y})\|_2^2}
$$

Let $\boldsymbol{\delta} = \mathbf{x} - \mathbf{y}$ and $\mathbf{p} = L^\top \boldsymbol{\delta} \in \mathbb{R}^r$. The computation requires one matrix-vector product of cost $O(dr)$ plus two squared norms, for a total cost of $O(dr)$ per pair. With $d = 768$ and $r = 16$, this is $48\times$ cheaper than the naive $O(d^2)$ approach. Batch computation across $N$ memories costs $O(Ndr)$ via a single matrix multiplication $L^\top \Delta$ where $\Delta \in \mathbb{R}^{d \times N}$ is the matrix of difference vectors.

We convert the Mahalanobis distance to a similarity score via inverse-distance transformation:

$$
\text{sim}_M(\mathbf{x}, \mathbf{y}) = \frac{1}{1 + d_M(\mathbf{x}, \mathbf{y})}
$$

### 3.2.3 Contrastive Triplet Loss

The metric is trained online from triplets $(\mathbf{a}, \mathbf{p}, \mathbf{n})$ where $\mathbf{a}$ is the query (anchor), $\mathbf{p}$ is a relevant memory (positive), and $\mathbf{n}$ is an irrelevant memory (negative). The loss encourages the positive to be closer than the negative by at least a margin $\alpha$:

$$
\mathcal{L}_{\text{triplet}} = \big[d_M(\mathbf{a}, \mathbf{p}) - d_M(\mathbf{a}, \mathbf{n}) + \alpha\big]_+
$$

where $[\cdot]_+ = \max(0, \cdot)$ is the hinge function. When multiple positives and negatives are available for a query, we use all-pairs triplet loss:

$$
\mathcal{L} = \frac{1}{|\mathcal{P}||\mathcal{N}|} \sum_{\mathbf{p} \in \mathcal{P}} \sum_{\mathbf{n} \in \mathcal{N}} \big[d_M(\mathbf{a}, \mathbf{p}) - d_M(\mathbf{a}, \mathbf{n}) + \alpha\big]_+
$$

Triplets are generated from three sources: (1) explicit user feedback marking retrieved memories as relevant or irrelevant, (2) implicit behavioral signals such as which retrieved memories appear in subsequent conversation turns, and (3) synonym registration, where the user declares two concepts equivalent, generating positive pairs.

### 3.2.4 Online Gradient Update

The gradient of the squared Mahalanobis distance with respect to $L$ is:

$$
\frac{\partial \, d_M^2(\mathbf{x}, \mathbf{y})}{\partial L} = 2 \, \boldsymbol{\delta} \, \mathbf{p}^\top
$$

where $\boldsymbol{\delta} = \mathbf{x} - \mathbf{y}$ and $\mathbf{p} = L^\top \boldsymbol{\delta}$. Through the square root:

$$
\frac{\partial \, d_M(\mathbf{x}, \mathbf{y})}{\partial L} = \frac{\boldsymbol{\delta} \, \mathbf{p}^\top}{d_M(\mathbf{x}, \mathbf{y})}
$$

The update rule for a single active triplet is:

$$
L \leftarrow L - \eta \left( \frac{\boldsymbol{\delta}_p \, \mathbf{p}_p^\top}{d_M(\mathbf{a}, \mathbf{p})} - \frac{\boldsymbol{\delta}_n \, \mathbf{p}_n^\top}{d_M(\mathbf{a}, \mathbf{n})} \right)
$$

where $\boldsymbol{\delta}_p = \mathbf{a} - \mathbf{p}$, $\boldsymbol{\delta}_n = \mathbf{a} - \mathbf{n}$, $\mathbf{p}_p = L^\top \boldsymbol{\delta}_p$, and $\mathbf{p}_n = L^\top \boldsymbol{\delta}_n$. Each update is a rank-1 correction to $L$, costing $O(dr)$ computation and $O(dr)$ storage. No autograd framework is required.

### 3.2.5 Saddle-Point Escape

The update rule has a degenerate fixed point at $L = \mathbf{0}$: when $L$ is near zero, the projections $\mathbf{p}_p$ and $\mathbf{p}_n$ vanish, producing near-zero gradients regardless of the triplet. This is a saddle point, not a minimum, since the loss is typically nonzero.

We detect this condition when the Frobenius norm $\|L\|_F < \epsilon$ (with $\epsilon = 10^{-6}$) and the triplet loss is active. The escape mechanism seeds the first $\min(r, 4)$ columns of $L$ with a directionally informed perturbation:

$$
L_{:,j} \leftarrow 10\eta \left( \frac{\boldsymbol{\delta}_p}{\|\boldsymbol{\delta}_p\|} - \frac{\boldsymbol{\delta}_n}{\|\boldsymbol{\delta}_n\|} + \boldsymbol{\epsilon}_j \right), \quad j = 1, \ldots, \min(r, 4)
$$

where $\boldsymbol{\epsilon}_j \sim \mathcal{N}(\mathbf{0}, 0.01 \cdot I_d)$ breaks column symmetry. The directional component $\hat{\boldsymbol{\delta}}_p - \hat{\boldsymbol{\delta}}_n$ points along the axis that most needs to distinguish positives from negatives, while the noise ensures that multiple columns explore different subspaces. After seeding, standard gradient updates take over.

### 3.2.6 SVD Rank Compression

As training proceeds, the effective rank of $L$ may grow beyond $r_{\max}$ columns (for example, if columns are appended during saddle-point escapes across multiple training episodes). We compress $L$ via truncated SVD:

$$
L = U \Sigma V^\top \implies L_{\text{compressed}} = U_{:, 1:r_{\max}} \, \text{diag}(\sigma_1, \ldots, \sigma_{r_{\max}})
$$

This retains the $r_{\max}$ most significant directions while discarding noise accumulated in minor singular values. Compression is triggered when the column count exceeds $r_{\max}$ and occurs at most once per training episode.

### 3.2.7 Hyperparameters

| Symbol | Name | Default | Description |
|--------|------|---------|-------------|
| $d$ | Embedding dimension | 768 | Determined by the encoder model |
| $r$ | Rank | 16 | Number of columns in $L$ |
| $r_{\max}$ | Max rank | 32 | SVD truncation ceiling |
| $\eta$ | Learning rate | 0.01 | Gradient step size |
| $\alpha$ | Margin | 0.5 | Triplet loss margin |

## 3.3 Context Curvature Layer ($G_{\mu\nu}$)

While the metric layer captures long-term preferences, many retrieval tasks require short-term context sensitivity. A conversation about database optimization should bias retrieval toward database-related memories even when the query itself is ambiguous. The curvature layer achieves this by warping the query toward the principal directions of the current conversational context.

### 3.3.1 Weighted Covariance

Given $n$ context embeddings $\{\mathbf{c}_1, \ldots, \mathbf{c}_n\}$ with importance weights $\{w_1, \ldots, w_n\}$ (produced by the stress-energy scorer, Section 3.5), compute:

$$
\tilde{w}_i = \frac{w_i}{\sum_{j=1}^n w_j}, \qquad \boldsymbol{\mu} = \sum_{i=1}^n \tilde{w}_i \, \mathbf{c}_i
$$

The weighted covariance matrix is:

$$
G = \sum_{i=1}^n \tilde{w}_i \, (\mathbf{c}_i - \boldsymbol{\mu})(\mathbf{c}_i - \boldsymbol{\mu})^\top
$$

### 3.3.2 Truncated SVD

Rather than operating with the full $d \times d$ covariance, we extract the top-$k$ principal directions via SVD of the weighted centered matrix $\tilde{C} = \text{diag}(\sqrt{\tilde{\mathbf{w}}}) \cdot (C - \mathbf{1}\boldsymbol{\mu}^\top)$:

$$
\tilde{C} = U \Sigma V^\top
$$

We retain $k = \min(r_c, n)$ directions with normalized eigenweights:

$$
\lambda_j = \frac{\sigma_j^2}{\max_i \sigma_i^2}, \quad j = 1, \ldots, k
$$

### 3.3.3 Query Warping

The query is displaced along the principal context directions, proportional to its alignment with each:

$$
\mathbf{q}' = \text{normalize}\!\left( \mathbf{q} + s \sum_{j=1}^{k} \lambda_j (\mathbf{q} \cdot \mathbf{v}_j) \, \mathbf{v}_j \right)
$$

In matrix form, define the projection operator $P_G = V_k \, \text{diag}(\boldsymbol{\lambda}) \, V_k^\top$:

$$
\mathbf{q}' = \text{normalize}\!\left( (I + s \cdot P_G) \, \mathbf{q} \right)
$$

This is a linear transformation followed by re-normalization to the unit sphere. When $s = 0$ or $k = 0$, the query passes through unchanged.

### 3.3.4 Coherence Gate

Warping is only beneficial when the context embeddings exhibit directional agreement. If the context is scattered (covering unrelated topics), warping toward the "average direction" would introduce noise. We gate the warping on a coherence measure:

$$
\text{coherence} = \frac{2}{n(n-1)} \sum_{i < j} \hat{\mathbf{c}}_i^\top \hat{\mathbf{c}}_j
$$

Warping is applied only when $\text{coherence} > \tau_c$. Below the threshold, the query is passed through unmodified.

| Symbol | Name | Default | Description |
|--------|------|---------|-------------|
| $r_c$ | Context rank | 16 | Maximum principal directions retained |
| $s$ | Warp strength | 0.1 | Scaling factor for displacement |
| $\tau_c$ | Coherence threshold | 0.3 | Minimum average pairwise similarity |

## 3.4 Persistent Bias Layer ($\Lambda$)

Standard practice for encoding persistent knowledge (rules, skill descriptions, user preferences) is to prepend it to the system prompt, consuming context tokens at every inference call. We propose an alternative: encode persistent knowledge as geometric deformations of the retrieval space. This imposes zero token cost and operates at the retrieval level rather than the generation level.

The Lambda layer has three mechanisms: concept anchors, category biases, and query projection.

### 3.4.1 Concept Anchors

An anchor $\mathcal{A}_j = (\mathbf{z}_j, \beta_j, \rho_j)$ consists of a center embedding $\mathbf{z}_j \in \mathbb{S}^{d-1}$, a peak boost $\beta_j$, and a Gaussian radius $\rho_j$. The anchor boost for a candidate memory with embedding $\mathbf{e}$ is:

$$
\Lambda_{\text{anchor}}(\mathbf{e}) = \sum_{j=1}^{J} \beta_j \exp\!\left( -\frac{\|\mathbf{e} - \mathbf{z}_j\|_2^2}{2\rho_j^2} \right)
$$

Each anchor creates a localized attractor in embedding space. Memories near the anchor center receive a score boost that decays with squared distance, acting as a "gravitational well" that pulls retrieval toward regions the system has been instructed to prioritize.

### 3.4.2 Category Biases

A bias map $B: \mathcal{T} \to \mathbb{R}$ assigns a scalar boost to each category tag. For a memory with tags $\{t_1, \ldots, t_m\}$:

$$
\Lambda_{\text{cat}}(\text{tags}) = \sum_{i=1}^{m} B(t_i)
$$

### 3.4.3 Query Projection

The Lambda layer also transforms the query vector via a low-rank additive perturbation:

$$
\tilde{\mathbf{q}} = \text{normalize}\!\left( (I_d + U V^\top) \, \mathbf{q} \right)
$$

where $U, V \in \mathbb{R}^{d \times r_\Lambda}$. Each encoded skill contributes a rank-1 update: $U_{:,j} = s_j \hat{\mathbf{u}}_j$ and $V_{:,j} = s_j \hat{\mathbf{v}}_j$, where $\hat{\mathbf{u}}_j$ is the normalized skill embedding, $\hat{\mathbf{v}}_j$ is the normalized mean keyword embedding (the "trigger direction"), and $s_j$ is a strength scalar. The product $V^\top \mathbf{q} \in \mathbb{R}^{r_\Lambda}$ measures how much the query aligns with each skill's keyword pattern. The result $U(V^\top \mathbf{q})$ rotates the query toward the corresponding skill embeddings, proportional to alignment.

### 3.4.4 Combined Lambda Score

The total Lambda contribution has two parts: a query transformation (applied before search) and an additive score boost (applied after):

$$
\Lambda_{\text{total}}(\mathbf{e}, \text{tags}) = \Lambda_{\text{anchor}}(\mathbf{e}) + \Lambda_{\text{cat}}(\text{tags})
$$

### 3.4.5 Distinction from System Prompt Prepending

System prompt prepending and Lambda biasing both encode persistent knowledge, but they operate at different levels and carry different costs:

| Property | System prompt | Lambda bias |
|----------|--------------|-------------|
| Token cost | $O(n_{\text{tokens}})$ per inference | Zero |
| Operates on | Generation (LLM attention) | Retrieval (vector similarity) |
| Granularity | Free-text instructions | Geometric attractors per concept |
| Adaptivity | Static per session | Can be updated without re-prompting |

The Lambda mechanism is complementary to system prompts, not a replacement. System prompts guide the generator; Lambda biases guide the retriever.

| Symbol | Name | Default | Description |
|--------|------|---------|-------------|
| $r_\Lambda$ | Projection rank | 8 | Maximum skill projection columns |
| $\beta_j$ | Anchor boost | 0.15 | Peak score boost per anchor |
| $\rho_j$ | Anchor radius | 0.3 | Gaussian decay radius |
| $s_j$ | Skill strength | 0.02 | Per-skill projection magnitude |

## 3.5 Importance Scoring ($T_{\mu\nu}$)

Each message and stored memory carries an importance score that determines its influence on curvature computation and its weight in final ranking. We compute importance as a weighted combination of five signals.

For a message $m_i$ with role $r_i$, content $c_i$, and turn number $t_i$ at current turn $T$:

$$
T(m_i) = \mathbf{w}^\top \boldsymbol{\phi}(m_i)
$$

where the feature vector $\boldsymbol{\phi}(m_i) \in [0, 1]^5$ has components:

1. **Recency decay** (exponential half-life $h$):
$$\phi_1 = 2^{-(T - t_i)/h}$$

2. **Role authority**: $\phi_2 = R(r_i)$, with $R(\text{user}) = 1.0$, $R(\text{assistant}) = 0.7$, $R(\text{system}) = 0.3$.

3. **Semantic density** (unique word ratio): $\phi_3 = |\text{unique}(c_i)| \, / \, |\text{words}(c_i)|$.

4. **Explicit markers** (binary): $\phi_4 = \mathbb{1}[\exists \, k \in \mathcal{K} : k \subset c_i]$ where $\mathcal{K}$ is a set of importance keywords (e.g., "error", "critical", "important").

5. **Length signal** (capped linear): $\phi_5 = \min(|c_i| / 500, \; 1.0)$.

The default weight vector is $\mathbf{w} = (0.35, 0.20, 0.20, 0.15, 0.10)$, emphasizing recency as the strongest signal. Scores are normalized across the message window:

$$
\hat{T}(m_i) = \frac{T(m_i)}{\max_j T(m_j)}
$$

Importance scores serve three downstream purposes: (a) as weights $w_i$ in the curvature computation (Section 3.3), (b) as a multiplicative factor in final retrieval scoring (Section 3.6), and (c) as the partitioning criterion for context compaction, where messages with $\hat{T}(m_i) < 0.1$ are identified as low-value and eligible for archival.

## 3.6 Full Pipeline

The complete retrieval pipeline composes the four layers into a single scoring function. Given query text $t_q$ and optional conversational context $\{c_1, \ldots, c_n\}$, the pipeline proceeds as follows:

**Step 1: Embed.** $\mathbf{q}_0 = \text{embed}(t_q)$, L2-normalized.

**Step 2: Lambda projection.** $\mathbf{q}_1 = \text{normalize}((I + UV^\top) \, \mathbf{q}_0)$.

**Step 3: Context curvature.** If context is provided and coherence exceeds $\tau_c$: $\mathbf{q}_2 = \text{normalize}((I + s \cdot P_G) \, \mathbf{q}_1)$. Otherwise, $\mathbf{q}_2 = \mathbf{q}_1$.

**Step 4: Metric search.** Retrieve top-$k$ candidates using $\text{sim}_M(\mathbf{q}_2, \hat{\mathbf{e}}_i)$.

**Step 5: Lambda scoring.** Apply additive boosts: $S'(m_i) = S_{\text{base}}(m_i) \cdot (1 + \Lambda_{\text{total}}(\mathbf{e}_i, \tau_i))$.

**Step 6: Importance reranking.** $S_{\text{final}}(m_i) = S'(m_i) \cdot (0.5 + 0.5 \cdot \hat{T}(m_i))$.

The composed scoring equation for the full pipeline is:

$$
\boxed{S_{\text{final}}(m_i) = \text{sim}_M\!\Big(\text{warp}_G\!\big(\text{proj}_\Lambda(\hat{\mathbf{q}})\big), \; \hat{\mathbf{e}}_i\Big) \cdot \big(1 + \Lambda_{\text{total}}(\mathbf{e}_i, \tau_i)\big) \cdot \big(\tfrac{1}{2} + \tfrac{1}{2}\hat{T}(m_i)\big)}
$$

where $\text{sim}_M$ is the learned Mahalanobis similarity, $\text{warp}_G$ is the curvature warping operator, and $\text{proj}_\Lambda$ is the Lambda query projection. When all layers are disabled ($L = \mathbf{0}$, $s = 0$, no anchors, uniform importance), the scoring function degrades to:

$$
S_{\text{baseline}}(m_i) = \hat{\mathbf{q}}^\top \hat{\mathbf{e}}_i \cdot 1 \cdot 1 = \hat{\mathbf{q}}^\top \hat{\mathbf{e}}_i
$$

recovering standard cosine similarity. This property allows controlled ablation experiments where each layer is toggled independently.

The metric layer is the only component with learnable parameters ($L \in \mathbb{R}^{d \times r}$, amounting to $dr = 12{,}288$ scalars at default settings). The curvature layer is recomputed per query from the current context window. The Lambda layer is configured via API calls that register anchors and skills. The importance scorer uses fixed heuristic weights. This separation of concerns means the system can operate with any subset of layers active, and the online learning loop touches only the metric parameters.

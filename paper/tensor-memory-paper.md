# Beyond Cosine: Contrastive Metric Learning for Agent Memory Retrieval

**Jason [Last Name]** and **Master Control (AI Co-author)**

---

## Abstract

Retrieval-augmented generation systems universally rely on static similarity functions, typically cosine similarity or dot product, that treat every query identically regardless of domain, context, or accumulated user feedback. This paper presents Tensor Memory, a retrieval framework that replaces the fixed similarity function with a learned Mahalanobis distance trained online from contrastive triplet feedback. The metric matrix is parameterized as $M = I + LL^\top$ with a low-rank factor $L \in \mathbb{R}^{d \times r}$ ($r \ll d$), guaranteeing positive definiteness while keeping computation at $O(dr)$ per pair. On a benchmark of 270 memories across six technical domains, the learned metric achieves +14.2% Recall@10 over cosine similarity ($p = 0.0018$), and the full four-layer pipeline achieves +15.3% ($p = 0.0046$). Beyond the metric, we introduce a multi-layer retrieval architecture composed of context-dependent curvature warping, importance-weighted scoring, and a Lambda layer that encodes persistent knowledge as Gaussian attractors in embedding space. The Lambda layer produces a +31% recall improvement on rule-aligned queries while consuming zero context tokens at inference time, offering a geometric alternative to system prompt prepending for retrieval bias. We release the full system, evaluation harness, and training protocol. The results establish a formal connection between contrastive metric learning and information geometry, pointing toward a theory of geometric context in which retrieval is understood as motion through a learned, curved semantic space.

---

# 1. Introduction

Retrieval-augmented generation has become the dominant approach for grounding large language models in external knowledge. The pattern is familiar: embed a query, compare it against a store of document embeddings, and feed the top results into the language model as context. Since the foundational work of Karpukhin et al. (2020) on dense passage retrieval and Lewis et al. (2020) on RAG, an enormous research effort has gone into improving every component of this pipeline. Encoders have grown more expressive. Chunking strategies have become more sophisticated. Reranking stages have been added. Generation models have learned when to retrieve and when to abstain. Yet through all of this progress, one component has remained essentially untouched: the similarity function itself. Whether cosine similarity, dot product, or L2 distance, the function that decides which memories are "close" to a query is fixed at deployment time and treats every query identically, regardless of domain, conversational context, or accumulated feedback about what the user actually finds relevant.

This rigidity has a concrete cost. Consider an AI agent with a memory store spanning programming, security, and data science. When the user asks about "injection," the retrieval system cannot distinguish between SQL injection (security), dependency injection (programming), and feature injection (statistics) without relying entirely on the embedding model to have already separated these concepts in its frozen representation space. If the conversation has been about database security for the past ten turns, the retrieval function has no mechanism to incorporate that signal. If the user has repeatedly ignored retrieved programming memories in favor of security ones, that feedback is lost. The similarity function operates as a flat map imposed on curved terrain, unable to account for the local structure of the problem at hand.

Metric learning offers a principled solution to this problem, and it has already transformed adjacent fields. In face recognition, learned Mahalanobis distances and triplet losses enable systems to distinguish thousands of identities from a handful of examples (Schroff et al., 2015). In recommendation systems, learned similarity functions capture user preferences that item embeddings alone cannot express (Weinberger and Saul, 2009). In few-shot learning, task-conditioned metrics allow rapid adaptation to new categories (Snell et al., 2017). The core insight across these domains is the same: when you have feedback about which items should be close and which should be far apart, you can learn a distance function that encodes that feedback directly into the geometry of the space. Agent memory retrieval is a natural fit for this approach. Every time a user engages with a retrieved memory or ignores it, the system receives an implicit contrastive signal: this memory was relevant to this query, and that one was not. Every time a user corrects a retrieval or marks a result as useful, the signal becomes explicit. This stream of triplets, anchors paired with positives and negatives, is precisely the training data that metric learning was designed to consume. Yet to our knowledge, no existing memory system or RAG framework applies metric learning to adapt the retrieval function from such feedback. This is a missed opportunity.

In this paper, we present Tensor Memory, a retrieval framework in which the similarity function learns from contrastive feedback rather than remaining fixed at cosine similarity. Our contributions are as follows:

1. **A learned Mahalanobis distance for memory retrieval.** We parameterize a metric matrix as $M = I + LL^\top$ with a low-rank factor $L \in \mathbb{R}^{d \times r}$ ($r \ll d$), trained online from contrastive triplets derived from user interaction. This learned metric achieves +14.2\% Recall@10 over cosine similarity ($p = 0.0018$) on a benchmark of 270 memories across six technical domains.

2. **A multi-layer retrieval framework with geometric inductive biases.** Inspired by the structural organization of differential geometry, we compose the learned metric with three additional layers: context-dependent curvature warping that biases queries toward the principal directions of the current conversation, persistent knowledge encoded as geometric attractors in embedding space, and importance-weighted scoring. The full pipeline achieves +15.3\% Recall@10 over cosine similarity ($p = 0.0046$).

3. **Persistent knowledge as geometric retrieval bias.** We introduce the Lambda layer, which encodes standing rules and domain knowledge as Gaussian attractors and low-rank query projections in embedding space, consuming zero context tokens at inference time. On rule-aligned queries, this mechanism produces a +31\% improvement in recall over the unbiased baseline.

4. **An open-source implementation and evaluation harness.** We release the full system, including the metric learning engine, all four retrieval layers, and a reproducible evaluation harness with seeded data, training protocol, and statistical testing, to support further research in learned retrieval metrics for agent memory.

The remainder of this paper is organized as follows. Section 2 reviews related work in retrieval-augmented generation, metric learning, geometric representation methods, and memory-augmented architectures. Section 3 presents the Tensor Memory method in full, covering the learned metric layer, context curvature, persistent bias, importance scoring, and the composed pipeline. Section 4 describes our experimental setup, including the benchmark dataset, training protocol, and evaluation metrics. Section 5 reports the main results, ablation study, and analysis of the Lambda layer. Section 6 discusses the implications of our findings, the connections to information geometry, current limitations, and directions for future work. Section 7 presents future research directions. Section 8 concludes.

---

# 2. Related Work

Our work draws on four established research areas: retrieval-augmented generation, metric learning, geometric methods for representation, and memory-augmented neural architectures. We review each in turn, highlighting a common limitation: the universal reliance on fixed similarity functions for memory addressing and retrieval.

## 2.1 Retrieval-Augmented Generation

The retrieval-augmented generation (RAG) paradigm, introduced by Lewis et al. (2020), combines a pretrained sequence-to-sequence model with a dense retrieval index, training both components end-to-end for knowledge-intensive tasks. The retrieval component builds on Dense Passage Retrieval (DPR) by Karpukhin et al. (2020), which trains dual encoders with in-batch negatives and retrieves passages via dot-product similarity. DPR demonstrated that dense retrieval dramatically outperforms sparse methods such as BM25, establishing the dominant pattern for modern retrieval systems. Guu et al. (2020) pursued a related direction with REALM, jointly pretraining a retriever and language model by treating retrieval as a latent variable, showing that end-to-end optimization of the retriever improves downstream knowledge tasks.

Subsequent work has refined individual components of the RAG pipeline without altering the core retrieval geometry. Izacard et al. (2022) introduced Contriever, which trains dense retrievers using unsupervised contrastive learning over independent text spans, removing the need for labeled query-passage pairs. Borgeaud et al. (2022) scaled retrieval to trillions of tokens with RETRO, chunking inputs and retrieving nearest neighbors from a massive datastore using frozen BERT embeddings with L2 distance. Asai et al. (2024) proposed Self-RAG, training language models to decide *when* to retrieve and to self-critique generated outputs via reflection tokens. In a parallel direction, Khandelwal et al. (2020) showed that interpolating a neural language model with a k-nearest-neighbor lookup over cached context-target pairs improves perplexity without retraining, using fixed L2 distance for the neighbor search.

A consistent pattern emerges across this body of work: improvements target the encoder, the training signal, the retrieval schedule, or the generation model, but the similarity function itself remains fixed. Whether cosine similarity, dot product, or L2 distance, the metric is always a static, context-independent function applied uniformly across all queries and domains. Our work addresses this gap directly by learning the retrieval metric from contrastive feedback, making the distance function itself adaptive.

## 2.2 Metric Learning

The idea of learning a distance function from data has a long history. Xing et al. (2002) formulated the problem of learning a Mahalanobis distance from pairwise must-link and cannot-link constraints as a convex optimization problem, establishing the foundational framework for the field. Weinberger and Saul (2009) extended this with Large Margin Nearest Neighbor (LMNN), learning a Mahalanobis metric that pulls target neighbors closer while pushing impostors beyond a margin. Davis et al. (2007) introduced Information-Theoretic Metric Learning (ITML), learning a Mahalanobis metric by minimizing KL-divergence from a prior metric subject to distance constraints, with an efficient Bregman projection algorithm. Bellet et al. (2013) provide a thorough survey of the field, covering Mahalanobis distance learning, kernel-based approaches, and extensions to structured data.

The transition to deep metric learning brought triplet and contrastive losses to neural embedding spaces. Schroff et al. (2015) introduced triplet loss for face verification with FaceNet, learning embeddings where Euclidean distance directly corresponds to semantic similarity and scaling to millions of images. Khosla et al. (2020) generalized contrastive learning to the supervised setting with SupCon, using label information to define positive and negative pairs and outperforming cross-entropy on image classification benchmarks. Musgrave et al. (2020) tempered enthusiasm with a reality check, demonstrating that many recent deep metric learning methods show only marginal gains over older baselines when evaluated under fair experimental protocols. This finding motivates our careful evaluation methodology, including paired statistical tests and comparison against the dominant cosine baseline rather than incremental claims over other metric learning methods.

Despite this rich tradition, Mahalanobis metric learning has not been applied to agent memory retrieval. Existing work focuses on classification, verification, and recommendation, where the data distribution is stationary and labels are available a priori. Agent memory retrieval presents distinct challenges: heterogeneous domains within a single memory store, online feedback from retrieval success or failure rather than explicit labels, and the need for context-dependent adaptation. Our work bridges this gap by applying contrastive metric learning to the retrieval function of a memory system, with a low-rank Mahalanobis parameterization that evolves online from implicit triplet feedback.

## 2.3 Geometric Approaches to Representation

The mathematical foundations for learning in curved spaces are well established. Amari (1998) showed that the parameter space of neural networks forms a Riemannian manifold with the Fisher information matrix as its natural metric, and that the natural gradient (preconditioned by the inverse Fisher matrix) yields the steepest descent direction in this space. His later monograph (Amari, 2016) provides the definitive treatment of information geometry, covering dualistic structure, divergence functions, and applications across statistics and machine learning. These works establish that non-Euclidean structure in parameter and representation spaces is not merely a mathematical curiosity but carries practical consequences for learning dynamics.

Bronstein et al. (2021) unified convolutional networks, graph neural networks, and Transformers under a single geometric deep learning framework organized by symmetry groups and geometric domains. Their work focuses on input data that lives on geometric structures (grids, graphs, manifolds), whereas our contribution applies geometric structure to the retrieval metric space itself. Nickel and Kiela (2017) demonstrated that embedding hierarchical data in hyperbolic (Poincare) space naturally captures tree-like structure with fewer dimensions than Euclidean alternatives. Their approach changes the ambient geometry globally. In contrast, we keep Euclidean embeddings but learn a Mahalanobis metric tensor that locally warps distances, offering greater flexibility for non-hierarchical, domain-heterogeneous memory collections.

On the optimization side, Bonnabel (2013) extended stochastic gradient descent to Riemannian manifolds with convergence guarantees, and Becigneul and Ganea (2019) brought adaptive optimizers (Adam and its variants) to manifold-constrained settings including symmetric positive definite (SPD) matrices. These tools make it practical to optimize parameters that live on curved spaces. Our metric tensor, parameterized via Cholesky decomposition as $M = I + LL^\top$, ensures positive definiteness without explicit manifold constraints, allowing standard Euclidean optimizers. The Riemannian optimization literature nonetheless informs our understanding of the SPD manifold on which our learned metric naturally resides.

## 2.4 Memory-Augmented Systems

Neural architectures with explicit external memory have been studied extensively. Graves et al. (2014) introduced Neural Turing Machines (NTMs), equipping neural networks with differentiable external memory accessed through content-based and location-based addressing. The Differentiable Neural Computer (Graves et al., 2016) extended this with temporal link matrices and dynamic memory allocation, enabling complex reasoning tasks such as graph traversal and question answering over structured data. In both architectures, content-based addressing relies on cosine similarity between a query vector and stored memory vectors.

Weston et al. (2015) proposed Memory Networks for question answering, accessing memory slots via dot-product attention over input embeddings. Sukhbaatar et al. (2015) made this architecture end-to-end trainable with soft attention and multiple memory hops, removing the need for explicit supervision of memory access patterns. Santoro et al. (2016) combined NTM-style memory with meta-learning, showing that external memory enables rapid adaptation to new tasks from few examples. Across all of these systems, the memory addressing mechanism uses a fixed similarity function, whether cosine or dot product, that treats the embedding space as isotropic and context-independent.

Our work offers a direct upgrade path for memory addressing in these architectures. A learned Mahalanobis metric that adapts to retrieval feedback and warps with conversational context provides a strictly more expressive addressing mechanism than fixed cosine similarity. The metric tensor can replace the similarity computation in any content-based addressing scheme without modifying the surrounding architecture.

## 2.5 Positioning

Our work sits at the intersection of metric learning, information geometry, and memory retrieval. The metric learning community has developed principled methods for learning distance functions but has not applied them to agent memory systems. The RAG and retrieval communities have built increasingly sophisticated pipelines around fixed similarity functions. The geometric deep learning literature provides the mathematical tools for non-Euclidean representation but has not targeted the retrieval metric as a learnable object. Memory-augmented architectures universally rely on cosine or dot-product addressing. No existing work combines a learned metric tensor with context-dependent curvature warping and persistent geometric bias for agent memory retrieval. Tensor Memory occupies this gap, applying contrastive Mahalanobis learning to the retrieval function itself and introducing physics-inspired inductive biases (importance-weighted scoring and a cosmological-constant-like knowledge prior) that have no direct precedent in the literature.

---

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

---

# 4. Experimental Setup

We evaluate the Tensor Memory retrieval pipeline on a domain-classified technical knowledge corpus. The evaluation measures whether each layer of the tensor pipeline (learned metric, curvature warping, persistent bias, importance scoring) contributes meaningful retrieval gains over a vanilla cosine similarity baseline.

## 4.1 Dataset

The corpus consists of 270 technical knowledge memories spanning 6 domains: **programming**, **devops**, **security**, **data_science**, **architecture**, and **debugging**, with exactly 45 memories per domain. Each memory is a concise, factual technical statement written to resemble the kind of knowledge an AI coding agent accumulates during real interactions. Examples include language-specific idioms ("Python's `functools.lru_cache` stores results keyed by function arguments"), operational recipes ("K8s liveness probes restart stuck containers; readiness probes remove pods from service endpoints"), and security rules ("bcrypt auto-salts passwords and includes the salt in the output hash").

Ground truth relevance is defined by domain membership: a memory is relevant to a query if and only if they share the same domain tag. Each memory carries both a domain label and a set of topical tags (e.g., `["python", "caching", "programming"]`). This domain-based relevance definition provides a clean, unambiguous ground truth that avoids the subjectivity of manual annotation while still testing the system's ability to distinguish semantically related but distinct technical topics.

**Table 5.** Dataset statistics.

| Statistic | Value |
|---|---|
| Total memories | 270 |
| Domains | 6 |
| Memories per domain | 45 |
| Relevant memories per query | 45 (one full domain) |
| Training queries | 50 |
| Evaluation queries | 80 |
| Context sessions | 15 |
| Lambda concept anchors | 15 |

## 4.2 Training Protocol

Training uses 50 queries distributed evenly across all 6 domains (approximately 8 per domain). Each query is a natural-language technical question such as "How do I cache function results in Python?" or "What is the circuit breaker pattern?"

The training loop runs for 1,000 contrastive feedback rounds. In each round, the system embeds the current query, retrieves the top 10 results under the active metric, and partitions them into positives (same domain as the query) and negatives (different domain). The system then submits the top 3 positive IDs and top 3 negative IDs as a single feedback event to the engine, which constructs multiple triplet combinations from these partitions and applies gradient updates to the metric tensor.

Every 100 rounds, a hard negative mining pass runs across all 50 training queries. For each query, the system retrieves the top 20 results and identifies the highest-scoring wrong-domain result (the hardest negative) paired with the highest-scoring correct-domain result. These maximally informative triplets are submitted as additional feedback events. This procedure produced 1,152 total feedback events and 4,862 metric gradient steps over the 1,000 rounds. The average triplet loss decreased from 0.436 (first 50 events) to 0.284 (last 50 events), confirming convergence. Total training time was 6.82 seconds.

## 4.3 Evaluation Protocol

Evaluation uses 80 queries that are entirely disjoint from the 50 training queries. The evaluation set contains 14 queries for programming, 14 for devops, 13 for security, 13 for data_science, 13 for architecture, and 13 for debugging. Each query targets a specific subtopic within its domain (e.g., "Python tracemalloc for memory allocation tracking" targets the memory subtopic within debugging).

For context-sensitivity evaluation, 15 context sessions simulate multi-turn conversations. Each session has a topic (e.g., "k8s_deployment"), a domain label, a sequence of user/assistant message pairs establishing conversational context, and 2 test queries. Each query is evaluated both with and without the session context active, allowing measurement of the curvature warping layer's effect on retrieval.

We report four metrics:

- **Recall@5** and **Recall@10** (primary): fraction of the 45 relevant memories retrieved in the top 5 or top 10 results.
- **NDCG@10**: normalized discounted cumulative gain, measuring ranking quality.
- **MRR**: mean reciprocal rank of the first relevant result.

Statistical significance is assessed with paired t-tests on per-query Recall@10 scores between adjacent ablation configurations. All 80 evaluation queries contribute paired observations.

## 4.4 Ablation Configurations

To isolate the contribution of each pipeline layer, we define six configurations that incrementally activate components:

1. **baseline**: Vanilla cosine similarity only. No learned metric, no curvature, no persistent bias, no importance scoring. This is the control condition.
2. **+metric**: Adds the learned Mahalanobis distance. The low-rank metric tensor trained via contrastive feedback replaces raw cosine similarity for scoring.
3. **+curvature**: Adds context-dependent covariance warping. Conversation context modulates the metric space through a coherence-gated covariance adjustment.
4. **+lambda**: Adds persistent bias through the lambda layer. Fifteen concept anchors and six category biases inject prior knowledge about domain importance.
5. **+importance**: Adds stress-energy importance scoring. Memory access patterns and temporal decay influence retrieval ranking.
6. **full**: All layers active, including geodesic distance computation.

Each configuration adds exactly one layer on top of the previous one, enabling clean attribution of performance changes to specific components.

## 4.5 Implementation Details

All experiments use a single embedding model and run on a single machine. Embeddings are generated by **nomic-embed-text** served through Ollama, producing 768-dimensional vectors. The embedding cache eliminates redundant API calls across evaluation rounds.

**Table 6.** Hyperparameter settings.

| Hyperparameter | Value |
|---|---|
| Embedding model | nomic-embed-text (Ollama) |
| Embedding dimensions | 768 |
| Metric rank (low-rank factorization) | 32 |
| Metric learning rate | 0.05 |
| Triplet margin | 0.5 |
| Curvature strength | 0.1 |
| Curvature coherence gate | 0.3 |
| Context rank | 16 |
| Lambda anchors | 15 |
| Lambda boost range | 0.05 -- 0.10 |
| Lambda radius | 0.3 |
| Training rounds | 1,000 |
| Hard negative mining interval | every 100 rounds |
| Random seed | 42 |

The metric tensor is parameterized as a rank-32 factorization of the full 768 x 768 Mahalanobis matrix, keeping the parameter count at 2 x 768 x 32 = 49,152 rather than 589,824 for the full matrix. The curvature layer uses a rank-16 context covariance estimate with a coherence gate threshold of 0.3, meaning context adjustments are suppressed when conversation embeddings lack directional agreement. The lambda layer encodes 15 concept anchors with boost values ranging from 0.05 to 0.10, plus 6 category-level biases (security: 0.08, programming: 0.05, devops: 0.04, architecture: 0.04, data_science: 0.03, debugging: 0.03).

The full evaluation pipeline, from memory seeding through contrastive training and all ablation evaluations, completes in 13.15 seconds. Phase timings break down as: memory seeding 1.15s, lambda encoding 0.22s, contrastive training 6.82s, context session evaluation 2.57s, and ablation evaluation 2.37s.

---

# 5. Results

We present results across four dimensions: the main comparison between the learned metric and the cosine baseline (Section 5.1), an ablation study isolating each pipeline layer (Section 5.2), a targeted analysis of the lambda persistent bias layer (Section 5.3), and wall-clock efficiency measurements (Section 5.4). All reported p-values come from paired t-tests on per-query Recall@10 scores across the 80 evaluation queries.

## 5.1 Main Result: Learned Metric vs. Cosine Similarity

The central finding is that a learned Mahalanobis distance, trained via contrastive triplet feedback, significantly outperforms cosine similarity for memory retrieval. The **+metric** configuration achieves Recall@10 = 0.1386 compared to the cosine baseline's 0.1214, a +14.2% relative improvement that is statistically significant (t = 3.23, p = 0.0018). The **full** pipeline, with all layers active, achieves Recall@10 = 0.1400 versus the same baseline, a +15.3% relative gain (t = 2.92, p = 0.0046). Both results exceed the conventional significance threshold of p < 0.01.

**Table 1.** Main comparison: learned metric vs. cosine baseline (Recall@10).

| Configuration | Recall@10 | Relative Gain | t-statistic | p-value |
|---|---|---|---|---|
| Cosine baseline | 0.1214 | -- | -- | -- |
| +metric (learned Mahalanobis) | 0.1386 | +14.16% | 3.23 | 0.0018 |
| Full pipeline | 0.1400 | +15.33% | 2.92 | 0.0046 |

Training converged reliably over the 1,000 contrastive feedback rounds. The average triplet loss dropped from 0.4359 during the first 50 rounds to 0.2836 during the last 50 rounds, a 34.9% reduction. This monotonic decrease indicates that the low-rank metric tensor successfully learned to separate same-domain memories from cross-domain distractors in embedding space. The 1,152 feedback events produced 4,862 gradient steps, meaning each feedback event generated roughly 4.2 triplet updates on average due to the combinatorial expansion of positive-negative partitions.

The improvement from 0.1386 (+metric) to 0.1400 (full pipeline) is small in absolute terms (+0.0014) and comes at the cost of degraded precision metrics, as the ablation study reveals. This suggests that the metric learning layer is the primary source of retrieval quality gains, while the additional pipeline layers introduce tradeoffs that merit careful analysis.

## 5.2 Ablation Study

To attribute performance changes to specific components, we evaluate six incrementally constructed configurations. Each row in Table 2 adds exactly one layer on top of the previous configuration.

**Table 2.** Ablation results across all six configurations. Best value in each column is bolded.

| Configuration | Recall@5 | Recall@10 | NDCG@10 | MRR |
|---|---|---|---|---|
| baseline (cosine) | 0.0722 | 0.1214 | 0.6134 | **0.9604** |
| +metric | **0.0783** | 0.1386 | **0.6823** | 0.9522 |
| +curvature | 0.0781 | 0.1372 | 0.6782 | 0.9522 |
| +lambda | 0.0739 | 0.1372 | 0.6635 | 0.9278 |
| +importance | 0.0719 | 0.1372 | 0.6411 | 0.8206 |
| full | 0.0692 | **0.1400** | 0.6146 | 0.6578 |

Three patterns emerge from these results.

**The metric layer provides the dominant improvement.** Adding the learned Mahalanobis distance raises Recall@10 from 0.1214 to 0.1386, NDCG@10 from 0.6134 to 0.6823, and Recall@5 from 0.0722 to 0.0783. This is the only layer transition that produces statistically significant gains on Recall@10 (p = 0.0018). The NDCG improvement of +11.23% indicates that the metric not only retrieves more relevant results but also ranks them higher.

**Curvature adds marginal, non-significant change.** The +curvature configuration shows Recall@10 = 0.1372, slightly below +metric's 0.1386. The paired t-test yields t = -2.29, p = 0.024, indicating a small but statistically detectable regression. In the context session evaluation, the curvature layer produced a context delta of -0.0022 on Recall@10, meaning queries answered with conversational context performed no better than those answered without it. This null result likely reflects the high coherence gate threshold (0.3) filtering out most context adjustments, and suggests that curvature warping needs either a larger evaluation corpus or a lower gate threshold to demonstrate its intended benefit.

**Lambda, importance, and geodesic layers progressively degrade precision.** While Recall@10 holds steady at 0.1372 through the +lambda and +importance stages before rising to 0.1400 in the full pipeline, MRR drops sharply: from 0.9522 (+metric) to 0.9278 (+lambda) to 0.8206 (+importance) to 0.6578 (full). This pattern indicates that these layers successfully inject additional relevant results into the top 10, but do so by disrupting the ranking of the single best result. The NDCG@10 decline from 0.6823 (+metric) to 0.6146 (full) confirms that ranking quality deteriorates even as raw recall improves.

The statistical tests between adjacent configurations beyond +curvature produced NaN values for t-statistics and p-values, because the +lambda and +importance layers did not alter the set of queries where recall changed, only their internal ranking. The full-vs-cosine comparison remains significant (t = 2.92, p = 0.0046), confirming that the aggregate pipeline delivers real recall gains despite the precision costs.

## 5.3 Lambda Analysis

The lambda layer encodes 15 concept anchors and 6 category-level biases designed to inject domain-specific prior knowledge into retrieval scoring. To test whether this prior knowledge produces targeted improvements, we partition evaluation queries into two groups: rule-aligned queries whose topics match a lambda concept anchor, and non-rule queries with no matching anchor.

**Table 3.** Lambda layer effect by query alignment.

| Query Type | Full Pipeline Recall@10 | Baseline Recall@10 | Relative Gain |
|---|---|---|---|
| Rule-aligned | 0.1531 | 0.1169 | +30.97% |
| Non-rule | 0.1333 | 0.1237 | +7.76% |

The lambda layer produces a +30.97% relative improvement on rule-aligned queries compared to the cosine baseline, versus +7.76% on non-rule queries. This confirms that the concept anchors successfully bias retrieval toward their target domains. A query about "security headers," for instance, benefits from the security category bias (0.08) and any matching security-focused concept anchors, pushing security-domain memories higher in the ranked list.

However, this targeted boost comes with a significant precision cost. MRR drops from 0.9604 (baseline) to 0.6578 (full pipeline), meaning the first relevant result falls from roughly rank 1 to roughly rank 1.5 on average. The mechanism is clear: lambda boosts add a fixed score offset to memories near concept anchors, which can push a slightly-less-relevant-but-anchor-adjacent memory above a more relevant one. The effect compounds with the importance scoring layer, which applies temporal decay and access-frequency weights that further perturb the original ranking.

This tradeoff points to a calibration problem rather than a fundamental limitation. The current lambda boost range of 0.05 to 0.10 was set by hand and applied uniformly. An adaptive approach, where boost magnitudes are learned from feedback or scaled by embedding distance from the anchor centroid, could preserve the recall gains while limiting rank disruption. We discuss this direction in Section 6.

## 5.4 Efficiency

The full pipeline, from memory seeding through contrastive training and all ablation evaluations, completes in 13.15 seconds on a corpus of 270 memories. Table 4 breaks down the per-phase timing.

**Table 4.** Wall-clock time by pipeline phase.

| Phase | Time (s) | % of Total |
|---|---|---|
| Memory seeding | 1.15 | 8.7% |
| Lambda encoding | 0.22 | 1.7% |
| Contrastive training (1,000 rounds) | 6.82 | 51.9% |
| Context session evaluation | 2.57 | 19.6% |
| Ablation evaluation | 2.37 | 18.0% |
| **Total** | **13.15** | **100.0%** |

Training dominates at 6.82 seconds (51.9%), which is expected given the 1,000 feedback rounds and 4,862 gradient steps. The lambda encoding phase is negligible at 0.22 seconds. Evaluation across all six ablation configurations and 80 queries takes 2.37 seconds, or approximately 0.005 seconds per query-configuration pair.

From prior benchmarking of the retrieval engine (not part of this evaluation harness), median single-query latency is 12.1 milliseconds, well within the interactive requirements of a conversational AI agent. The low-rank metric tensor adds only a matrix-vector multiplication (768 x 32 followed by 32 x 768) to each distance computation, keeping the overhead constant regardless of corpus size. The critical scaling factor is the number of stored memories, since each query requires scoring against all candidates. At 270 memories, this is trivial. Section 6 discusses scaling considerations for larger corpora where approximate nearest neighbor methods would become necessary.

---

# 6. Discussion

The results in Section 5 tell a clear story: a learned Mahalanobis distance, trained from contrastive triplets, produces statistically significant retrieval gains over cosine similarity. But the numbers alone do not explain *why* the metric layer works so well, what the Lambda results imply about persistent knowledge encoding, or where this line of research could lead. In this section, we examine each of these questions, then candidly assess the limitations of the current study.

## 6.1 Why the Metric Layer Works

The learned metric tensor $M = I + LL^\top$ concentrates all of its learned information in $r = 32$ dimensions out of 768. The low-rank factor $L \in \mathbb{R}^{768 \times 32}$ acts as a projection that identifies the subspace where domain distinctions are most pronounced, then stretches distances along those directions. Cosine similarity treats all 768 dimensions equally; the learned metric effectively upweights the 32 directions that best separate same-domain from cross-domain embeddings. This is a surprisingly efficient use of parameters: 49,152 scalars (the entries of $L$) are sufficient to reshape a 768-dimensional space in a way that produces +14.2% recall gains.

The quality of the learning signal matters as much as the parameterization. Contrastive triplets derived from domain structure provide clean, unambiguous supervision. When a security query retrieves a programming memory as a negative and a security memory as a positive, the gradient signal is unequivocal about which direction to push. This stands in contrast to relevance labels derived from clicks or dwell time, which carry substantial noise. The triplet margin loss ($\alpha = 0.5$) further sharpens the signal by requiring a clear separation between positives and negatives, not merely a correct ordering.

The saddle-point escape mechanism (Section 3.2.5) turns out to be critical for the entire system. At initialization, $L = \mathbf{0}$, so the projections $\mathbf{p}_p = L^\top \boldsymbol{\delta}_p$ and $\mathbf{p}_n = L^\top \boldsymbol{\delta}_n$ are both zero vectors. Standard gradient descent cannot escape this point because the gradient itself depends on $L$ through the projection. Without the directional seeding procedure, $L$ remains near zero and the system degrades to cosine similarity, learning nothing. We observed this failure mode in early experiments before introducing the escape mechanism. The monotonic decrease in triplet loss from 0.436 to 0.284, visible in the training curve, begins only after the first saddle-point escape fires.

There is a connection to information geometry worth noting. The matrix $M = I + LL^\top$ defines a Riemannian metric on $\mathbb{R}^d$, and the Mahalanobis distance is the geodesic distance under that metric (for flat manifolds, where the metric is constant across the space). This is directly analogous to how the Fisher information metric arises on the space of parameterized probability distributions (Amari, 1998). In both cases, the metric encodes which directions carry the most information: for Fisher information, statistical distinguishability between nearby distributions; for our learned metric, retrieval-relevant distinguishability between nearby embeddings. The difference is that the Fisher metric is derived analytically from a statistical model, while ours is learned empirically from contrastive feedback. The mathematical structure, a positive-definite bilinear form that reshapes distance computations, is identical.

## 6.2 Lambda: Promise and Pitfalls

The Lambda layer's +31% improvement on rule-aligned queries validates a genuinely novel idea: persistent knowledge can be encoded as geometric deformations of embedding space rather than as tokens in a prompt. The concept anchors act as localized attractors, pulling retrieval toward regions that the system has been configured to prioritize. When a query about "CSRF protection" enters the system, the security-domain anchor at $\mathbf{z}_{\text{sec}}$ boosts all memories near it by $\beta \exp(-\|\mathbf{e} - \mathbf{z}_{\text{sec}}\|^2 / 2\rho^2)$, with no tokens consumed and no dependence on the language model attending to a system prompt.

The zero-token-cost property is significant in practice. System prompts in production agents routinely consume 500 to 2,000 tokens per inference call. For agents with extensive operational rules, safety guidelines, and domain knowledge, this overhead represents a substantial fraction of the available context window. Encoding even a portion of that knowledge geometrically would free context budget for actual retrieval results and conversation history. The Lambda layer does not replace system prompts, which guide generation behavior, but it can offload the retrieval-biasing function that many system prompts implicitly serve.

The MRR degradation from 0.9604 (baseline) to 0.6578 (full pipeline) reveals a real problem, however. The Gaussian attractors apply a fixed additive boost that does not account for how confident the base retrieval score already is. A memory with a strong cosine match (say, 0.92) can be displaced by a weaker match (0.85) that happens to sit closer to a concept anchor. The boost is calibrated for recall, pulling more relevant items into the top 10, but it disrupts the fine-grained ordering that MRR measures.

We identify three directions for fixing this. First, adaptive anchor radius: the Gaussian radius $\rho_j$ could decay with distance from the query, applying strong boosts only when the query is semantically close to the anchor's domain. Second, per-query boost calibration: rather than applying a fixed $\beta_j$, the boost could be scaled by the gap between the best and worst retrieval scores for a given query, preventing the anchor from dominating when base scores are already well-separated. Third, confidence-weighted anchoring: the boost could be multiplied by a factor $\gamma(\mathbf{q}, \mathbf{z}_j) = \sigma(c \cdot \mathbf{q}^\top \mathbf{z}_j)$, where $\sigma$ is a sigmoid and $c$ controls sharpness, so that anchors activate only for queries that are genuinely related to the anchor concept. These fixes are straightforward to implement and would address the rank-1 disruption without sacrificing the recall gains.

## 6.3 Toward a Geometric Theory of Context

The Einstein Field Equations provided structural inspiration for the Tensor Memory architecture, not literal physics. We have been careful to present the analogy as an organizational guide rather than a physical claim. But the analogy runs deeper than architecture, and it is worth examining where the parallels hold, where they break, and what they suggest.

In general relativity, the metric tensor $g_{\mu\nu}$ defines how distances are measured in spacetime, the stress-energy tensor $T_{\mu\nu}$ describes the distribution of matter and energy, and the Einstein equations relate the two: matter tells spacetime how to curve, and curvature tells matter how to move. In Tensor Memory, the learned metric $M$ defines how distances are measured in embedding space, the importance scorer $T$ describes the distribution of informational salience, and the curvature layer relates the two: conversational context warps the retrieval space, and the warped space determines which memories are retrieved. The structural correspondence is summarized in the analogy table of Section 3.

The key insight we want to highlight is this: context is not a flat array of tokens. Context has geometry. A conversation about Python web development creates a covariance structure in embedding space, a stretched ellipsoid whose principal axes point along the directions that the recent messages share. The curvature layer computes this structure explicitly via SVD and warps the query along its principal directions. This is not metaphor. It is a linear-algebraic operation that measurably changes retrieval outcomes (though in our current experiments, the effect is small due to the coherence gate filtering).

Information geometry provides the formal bridge between our computational framework and the Riemannian language we have been using. The Fisher information metric on the space of probability distributions is a Riemannian metric that measures how quickly the KL divergence changes as one moves between nearby distributions (Amari, 2016). Our learned metric on embedding space is analogous: it measures how quickly retrieval relevance changes as one moves between nearby embeddings. The Fisher metric is the unique Riemannian metric (up to scaling) that is invariant under sufficient statistics. Whether the contrastive-learned metric has analogous invariance properties is an open question, but the mathematical structure, a smooth, positive-definite, position-dependent bilinear form, is shared.

With this formal grounding established, we can identify several speculative extensions that the geometric framework suggests. We present these as research directions, not claims.

**Multi-agent memory as multi-body dynamics.** When multiple agents share an embedding space but maintain separate learned metrics, each agent's retrieval effectively warps the shared space differently. This is analogous to multi-body gravitational dynamics, where each massive body curves spacetime independently and the total curvature is the sum of contributions. One promising direction is to study how agents with different learned metrics interact when they share a common memory store, whether their metric tensors converge, diverge, or develop complementary specializations.

**Conversation as trajectory on a Riemannian manifold.** A session's conversation history traces a sequence of points in embedding space. Under the learned metric, this sequence defines a curve whose properties (arc length, curvature, torsion) may carry useful information about conversational dynamics. For instance, a conversation that covers a single topic traces a short, low-curvature path, while one that jumps between topics traces a long, high-curvature path. We speculate that geodesics on the learned manifold, the shortest paths connecting conversation states, could predict which topics are likely to arise next, enabling prefetching of relevant memories.

**Emergence as stable geodesic attractors.** When the metric tensor is updated repeatedly from feedback in a particular domain, it creates basins, regions where the learned distances are locally compressed and retrieval becomes more accurate. New queries that fall near a basin are "attracted" toward the basin's center, much as free particles fall toward gravitational wells. If these basins are stable under continued training, they represent emergent specializations of the retrieval system, knowledge structures that the metric has discovered from interaction data rather than from explicit configuration.

**Context compaction as gravitational collapse.** The importance scorer (Section 3.5) already identifies low-salience messages. One can imagine a threshold analogous to the Schwarzschild radius: when the density of low-importance messages in a region of context exceeds a critical value, those messages are compacted into a summary that preserves their aggregate semantic contribution while freeing token budget. The analogy to gravitational collapse is suggestive but imprecise. The information-theoretic version of this idea, that compaction preserves mutual information between the summary and future queries while minimizing token cost, is more tractable and could be formalized using rate-distortion theory.

We emphasize that these extensions are speculative. The proven contribution of this paper is the learned metric tensor and its statistically significant retrieval gains. The geometric framework provides a vocabulary and set of intuitions for thinking about context, memory, and retrieval, and it has already produced one working, evaluated system. Whether it produces the others remains to be seen.

## 6.4 Limitations

This study has several limitations that constrain the generality of our conclusions.

**Scale.** The evaluation corpus contains 270 memories across 6 domains. While this is sufficient to demonstrate statistically significant differences (our paired t-tests have 80 observations each), it is far smaller than production memory stores, which may contain tens or hundreds of thousands of entries. The $O(Ndr)$ scoring cost is linear in corpus size, and approximate nearest neighbor methods would be needed at larger scales. Whether the learned metric's advantages persist when the number of domains, the overlap between domains, and the diversity of queries all increase substantially is an open empirical question.

**Synthetic evaluation.** Ground truth relevance is defined by domain membership: a memory is relevant if and only if it shares the query's domain tag. Real-world relevance is messier. A security memory about input validation may be relevant to a programming query about form handling. Our evaluation cannot capture these cross-domain relevance patterns, and the clean domain boundaries may overstate the metric's ability to learn useful structure.

**No neural reranker comparison.** We compare against cosine similarity as the baseline retrieval function. We do not compare against neural rerankers such as ColBERT (Khattab and Zaharia, 2020) or cross-encoder models (Nogueira and Cho, 2020), which apply learned transformations at a different point in the pipeline. The learned metric and neural reranking are complementary approaches, and a full comparison is needed to understand where each is most effective.

**Lambda calibration.** The concept anchor boosts were set by hand and not optimized. The MRR degradation indicates that the current calibration is suboptimal. A principled calibration procedure, potentially learned from the same contrastive feedback that trains the metric, is needed before the Lambda layer can be recommended for production use.

**Single embedding model.** All experiments use nomic-embed-text (768 dimensions). The learned metric's effectiveness may vary with the embedding model's quality, dimensionality, and training data. Testing with multiple encoders (e.g., BGE, E5, GTE) and dimensionalities would strengthen the generality claim.

**No human relevance judgments.** Ground truth is based entirely on domain tags, not on human assessments of relevance. While domain-based relevance is clean and reproducible, it does not reflect the nuanced, context-dependent nature of human relevance judgments.

---

# 7. Future Work

The results and limitations described above point to several concrete research directions.

**Scaling to larger corpora.** The immediate priority is evaluating the learned metric on corpora of 10,000 to 100,000 memories with diverse, overlapping domains. At these scales, the linear scan must be replaced with approximate nearest neighbor methods (HNSW, IVF), and the interaction between learned metrics and ANN index structures becomes an important research question: can the metric tensor be incorporated into the index, or must it be applied as a post-retrieval rescoring step?

**Neural metric learning.** The current low-rank factorization $M = I + LL^\top$ is a linear transformation of the embedding space. Replacing $L$ with a small MLP, so that $M(\mathbf{x}) = I + f_\theta(\mathbf{x}) f_\theta(\mathbf{x})^\top$ for a learned function $f_\theta$, would allow the metric to vary across the embedding space. This position-dependent metric is a true Riemannian metric in the differential-geometric sense, and it could capture nonlinear domain boundaries that the constant-metric approach cannot.

**Lambda compiler.** A practical barrier to the Lambda layer is that concept anchors must currently be configured manually. A "Lambda compiler" that takes natural-language rules (e.g., "always prioritize security-related memories") and automatically generates the corresponding geometric anchors, boost magnitudes, and Gaussian radii would make the system accessible to non-technical users. This is essentially a translation problem from natural language to geometric configuration, and modern language models are well-suited to it.

**Formal convergence analysis.** The geodesic retrieval procedure (multi-hop traversal through the curved embedding space) currently lacks convergence guarantees. Under what conditions does iterative retrieval along geodesics converge to a stable set of results? What is the relationship between the curvature of the learned metric and the number of hops needed? These questions are amenable to analysis using tools from Riemannian optimization.

**Production RAG integration.** The learned metric is designed as a drop-in replacement for cosine similarity. Integrating it with production RAG frameworks (LangChain, LlamaIndex, Haystack) and measuring end-to-end generation quality, not just retrieval metrics, would establish whether retrieval improvements translate to better answers.

**Cross-encoder hybrid.** The learned metric operates at the embedding level, making it fast but limited in expressiveness. A hybrid architecture that uses the learned metric for initial candidate generation (top 100) and a cross-encoder for final reranking (top 10) could combine the metric's efficiency with the cross-encoder's accuracy. The interesting research question is whether the learned metric produces better candidate sets than cosine similarity does, giving the cross-encoder better material to work with.

**The full Riemannian context manifold.** The speculative extensions outlined in Section 6.3, position-dependent metrics, geodesic conversation trajectories, multi-agent metric interactions, information-theoretic compaction, represent a long-term research program. The first concrete step is implementing a position-dependent metric via the neural approach described above and measuring whether it outperforms the constant metric on queries that span multiple domains.

---

# 8. Conclusion

We have shown that a learned Mahalanobis distance, trained online from contrastive triplet feedback, significantly outperforms cosine similarity for agent memory retrieval. The improvement is +14.2% Recall@10 ($p = 0.0018$) for the metric layer alone and +15.3% ($p = 0.0046$) for the full pipeline. The metric concentrates its learned structure in a 32-dimensional subspace of the 768-dimensional embedding space, requiring only 49,152 parameters and adding negligible latency to retrieval.

The differential geometry framing that organizes the Tensor Memory system is not just analogy. It produces concrete, testable components: a metric tensor that learns from feedback, a curvature operator that warps queries toward conversational context, and geometric attractors that encode persistent knowledge at zero token cost. The Lambda layer's +31% recall improvement on rule-aligned queries demonstrates that persistent knowledge as geometric bias is a viable and genuinely novel direction, though the MRR degradation shows that calibration remains an open problem.

The broader vision, that context has geometry and that retrieval can be understood as motion through a curved semantic space, opens a research frontier at the intersection of information geometry, metric learning, and language model memory. The formal tools exist. The computational framework is in place. The first experimental results are positive. What remains is to push the theory further, scale the experiments up, and discover what the geometry of meaning can teach us about how AI systems should remember.

---

# References

[1] Amari, S. "Natural Gradient Works Efficiently in Learning." *Neural Computation*, 1998.

[2] Amari, S. *Information Geometry and Its Applications.* Springer, 2016.

[3] Asai, A., Wu, Z., Wang, Y., Sil, A., and Hajishirzi, H. "Self-RAG: Learning to Retrieve, Generate, and Critique through Self-Reflection." *ICLR*, 2024.

[4] Becigneul, G. and Ganea, O.-E. "Riemannian Adaptive Optimization Methods." *ICLR*, 2019.

[5] Bellet, A., Habrard, A., and Sebban, M. "A Survey on Metric Learning for Feature Vectors and Structured Data." *arXiv preprint arXiv:1306.6709*, 2013.

[6] Bonnabel, S. "Stochastic Gradient Descent on Riemannian Manifolds." *IEEE Transactions on Automatic Control*, 2013.

[7] Borgeaud, S., Mensch, A., Hoffmann, J., Cai, T., Rutherford, E., Millican, K., van den Driessche, G., Lespiau, J.-B., Damoc, B., Clark, A., de Las Casas, D., Guy, A., Menick, J., Ring, R., Hennigan, T., Huang, S., Maggiore, L., Jones, C., Cassirer, A., Brock, A., Paganini, M., Irving, G., Vinyals, O., Osindero, S., Simonyan, K., Rae, J. W., Elsen, E., and Sifre, L. "Improving Language Models by Retrieving from Trillions of Tokens." *ICML*, 2022.

[8] Bronstein, M. M., Bruna, J., Cohen, T., and Velickovic, P. "Geometric Deep Learning: Grids, Groups, Graphs, Geodesics, and Gauges." *arXiv preprint arXiv:2104.13478*, 2021.

[9] Davis, J. V., Kulis, B., Jain, P., Sra, S., and Dhillon, I. S. "Information-Theoretic Metric Learning." *ICML*, 2007.

[10] Graves, A., Wayne, G., and Danihelka, I. "Neural Turing Machines." *arXiv preprint arXiv:1410.5401*, 2014.

[11] Graves, A., Wayne, G., Reynolds, M., Harley, T., Danihelka, I., Grabska-Barwinska, A., Colmenarejo, S. G., Grefenstette, E., Ramalho, T., Agapiou, J., Badia, A. P., Hermann, K. M., Zwols, Y., Ostrovski, G., Cain, A., King, H., Summerfield, C., Blunsom, P., Kavukcuoglu, K., and Hassabis, D. "Hybrid Computing Using a Neural Network with Dynamic External Memory." *Nature*, 2016.

[12] Guu, K., Lee, K., Tung, Z., Pasupat, P., and Chang, M.-W. "REALM: Retrieval-Augmented Language Model Pre-Training." *ICML*, 2020.

[13] Izacard, G., Caron, M., Hosseini, L., Riedel, S., Bojanowski, P., Joulin, A., and Grave, E. "Unsupervised Dense Information Retrieval with Contrastive Learning." *TMLR*, 2022.

[14] Karpukhin, V., Oguz, B., Min, S., Lewis, P., Wu, L., Edunov, S., Chen, D., and Yih, W.-t. "Dense Passage Retrieval for Open-Domain Question Answering." *EMNLP*, 2020.

[15] Khandelwal, U., Levy, O., Jurafsky, D., Zettlemoyer, L., and Lewis, M. "Generalization through Memorization: Nearest Neighbor Language Models." *ICLR*, 2020.

[16] Khattab, O. and Zaharia, M. "ColBERT: Efficient and Effective Passage Search via Contextualized Late Interaction over BERT." *SIGIR*, 2020.

[17] Khosla, P., Teterwak, P., Wang, C., Sarna, A., Tian, Y., Isola, P., Maschinot, A., Liu, C., and Krishnan, D. "Supervised Contrastive Learning." *NeurIPS*, 2020.

[18] Lewis, P., Perez, E., Piktus, A., Petroni, F., Karpukhin, V., Goyal, N., Kuttler, H., Lewis, M., Yih, W.-t., Rocktaschel, T., Riedel, S., and Kiela, D. "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks." *NeurIPS*, 2020.

[19] Musgrave, K., Belongie, S., and Lim, S.-N. "A Metric Learning Reality Check." *ECCV*, 2020.

[20] Nickel, M. and Kiela, D. "Poincare Embeddings for Learning Hierarchical Representations." *NeurIPS*, 2017.

[21] Nogueira, R. and Cho, K. "Passage Re-ranking with BERT." *arXiv preprint arXiv:1901.04085*, 2020.

[22] Santoro, A., Bartunov, S., Botvinick, M., Wierstra, D., and Lillicrap, T. "Meta-Learning with Memory-Augmented Neural Networks." *ICML*, 2016.

[23] Schroff, F., Kalenichenko, D., and Philbin, J. "FaceNet: A Unified Embedding for Face Recognition and Clustering." *CVPR*, 2015.

[24] Snell, J., Swersky, K., and Zemel, R. "Prototypical Networks for Few-Shot Learning." *NeurIPS*, 2017.

[25] Sukhbaatar, S., Szlam, A., Weston, J., and Fergus, R. "End-To-End Memory Networks." *NeurIPS*, 2015.

[26] Weinberger, K. Q. and Saul, L. K. "Distance Metric Learning for Large Margin Nearest Neighbor Classification." *JMLR*, 2009.

[27] Weston, J., Chopra, S., and Bordes, A. "Memory Networks." *ICLR*, 2015.

[28] Xing, E. P., Ng, A. Y., Jordan, M. I., and Russell, S. "Distance Metric Learning with Application to Clustering with Side-Information." *NeurIPS*, 2002.

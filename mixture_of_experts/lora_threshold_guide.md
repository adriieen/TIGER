# Guide d'Implémentation & Protocole Expérimental : Détermination du Seuil LoRA / Low-Rank Optimal sur TIGER (`small` / `tiny`) et Intégration MoE

Ce document est destiné à l'agent de code opérant sur le cluster GPU. Il décrit la procédure complète, mathématique et logicielle, pour :
1. Mettre en place une **pipeline de benchmark Low-Rank** sur des modèles `TIGER` standalone (`TIGER-small` et `TIGER-tiny`).
2. Mesurer empiriquement le **seuil de rang optimal $r^*$** (courbe de Pareto *Paramètres vs SI-SDRi*) à budget de paramètres fixé.
3. Transférer ce rang optimal vers le **Mixture of Experts (`JointMoETIGER`)** en comparant rigoureusement *experts indépendants compressés* vs *backbone TIGER partagé + 5 adaptateurs LoRA*.

---

## 1. Anatomie Exacte de `TIGER` : Ce qu'il Faut (et ne Faut PAS) Compresser

### 1.1 Observation Critique sur l'Architecture (`look2hear/models/tiger.py`)
Dans `look2hear/models/tiger.py`, le modèle **n'utilise aucun `nn.Linear`** dans son séparateur ni dans ses têtes : toutes les projections denses sont implémentées avec `nn.Conv1d(..., kernel_size=1)` et `nn.Conv2d(..., kernel_size=1)` (parfois encapsulées dans `ConvNorm`, `ConvNormAct` ou `ATTConvActNorm`).

Un script LoRA naïf qui ne cible que `isinstance(m, nn.Linear)` **ne modifiera aucune couche** de TIGER.

De plus, `Recurrent` partage ses poids sur `_iter = num_blocks` itérations (`num_blocks = 4`). Comprimer le `separator` réduit donc peu de paramètres en valeur absolue par rapport à un réseau non partagé, mais impacte la capacité des 4 passes récurrentes.

### 1.2 Répartition Réelle des Paramètres (`win=640, stride=160, upsampling_depth=5, num_blocks=4, sr=16000, nband=67`)

Mesures exactes sur les deux configurations cibles du dépôt :

| Composant / Type de couche | `TIGER-small` (`128 / 256 / b4`) | `TIGER-tiny` (`24 / 64 / b4`) | Éligible Low-Rank / LoRA ? |
| :--- | :---: | :---: | :--- |
| **Total Modèle** | **821,932** | **102,116** | — |
| `BN` (67 sous-bandes) | 92,036 (11.2%) | 18,300 (17.9%) | **Partiellement** (seulement `bw >= 10`) |
| `separator` (`Recurrent`) | **562,909 (68.5%)** | **50,365 (49.3%)** | **Oui (cœur cible), hors depthwise** |
| — dont `Mlp.fc1/fc2` (`Conv1d k=1, in_ch->in_ch`) | 262,144 (31.9%) | 16,384 (16.0%) | **OUI (Priorité 1)** |
| — dont `proj_1x1` & `res_conv` (`out<->in`) | 131,840 (16.0%) | 6,320 (6.2%) | **OUI (Priorité 1)** |
| — dont `MHSA2D` (`Conv2d k=1x1`, Q/K/V/proj) | 74,304 (9.0%) | 4,000 (3.9%) | **Oui sur `small`**, **Non sur `tiny`** ($C_{out}=4,6$) |
| — dont Depthwise Convs (`groups == C`) | 56,832 (6.9%) | 14,208 (13.9%) | **JAMAIS** (casserait le groupement) |
| `mask` (67 sous-bandes, `groups=2`) | **166,987 (20.3%)** | **33,451 (32.8%)** | **Partiellement** (seulement `bw >= 10`) |

### 1.3 Critère Mathématique Strict de Rentabilité d'un Rang $r$

Soit une couche `Conv1d(C_in, C_out, kernel_size=1, groups=g)` (ou `Conv2d` $1\times 1$).  
Son nombre de poids matriciels est :
$$P_{\text{full}} = \frac{C_{\text{in}} \cdot C_{\text{out}}}{g}$$

Si on la factorise au rang $r$ par groupe (`Conv(C_in -> g*r, groups=g)` suivi de `Conv(g*r -> C_out, groups=g)`), le nombre de poids devient :
$$P_{\text{LR}}(r) = r \cdot (C_{\text{in}} + C_{\text{out}})$$

La factorisation **n'économise des paramètres que si et seulement si** :
$$r < r_{\text{crit}} = \frac{C_{\text{in}} \cdot C_{\text{out}}}{g \cdot (C_{\text{in}} + C_{\text{out}})}$$

#### Seuils critiques $r_{\text{crit}}$ exacts par couche :

* **Pour `TIGER-small` (`out_channels=128, in_channels=256`) :**
  * `Mlp.fc1 / fc2` (`256 -> 256, g=1`) : $r_{\text{crit}} = 128$ *(à $r=16$, économie de 87.5%)*
  * `UConvBlock.proj_1x1 / res_conv` (`128 <-> 256, g=1`) : $r_{\text{crit}} = 85.3$
  * `MHSA2D.attn_concat_proj` (`128 -> 128, g=1`) : $r_{\text{crit}} = 64$
  * `MHSA2D.Values` (`128 -> 32, g=1`) : $r_{\text{crit}} = 25.6$
  * `MHSA2D.Queries / Keys` (`128 -> 4, g=1`) : $r_{\text{crit}} = 3.88$ $\rightarrow$ **Ne pas factoriser si $r \ge 4$**
  * `mask` hautes bandes `bw=20` (`128 -> 160, g=2`, soit `64 -> 80`/source) : $r_{\text{crit}} = 35.5$
  * `mask` bandes `bw=1` (`128 -> 8, g=2`, soit `64 -> 4`/source, 41 bandes) : $r_{\text{crit}} = 3.76$ $\rightarrow$ **Ne pas factoriser si $r \ge 4$**
  * `BN` bandes `bw=1` (`2 -> 128, g=1`) : $r_{\text{crit}} = 1.97$ $\rightarrow$ **Ne jamais factoriser**

* **Pour `TIGER-tiny` (`out_channels=24, in_channels=64`) :**
  * `Mlp.fc1 / fc2` (`64 -> 64, g=1`) : $r_{\text{crit}} = 32$
  * `UConvBlock.proj_1x1 / res_conv` (`24 <-> 64, g=1`) : $r_{\text{crit}} = 17.45$
  * `MHSA2D.attn_concat_proj` (`24 -> 24, g=1`) : $r_{\text{crit}} = 12$
  * `MHSA2D.Queries / Keys / Values` (`24 -> 4` et `24 -> 6`) : $r_{\text{crit}} \in \{3.4, 4.8\}$ $\rightarrow$ **Exclure par défaut**
  * `mask` hautes bandes `bw=20` (`24 -> 160, g=2`, soit `12 -> 80`/source) : $r_{\text{crit}} = 10.43$
  * `mask` bandes `bw=1` (`24 -> 8, g=2`, soit `12 -> 4`/source, 41 bandes) : $r_{\text{crit}} = 3.0$ $\rightarrow$ **Exclure**
  * `BN` bandes `bw=1` (`2 -> 24, g=1`) : $r_{\text{crit}} = 1.85$ $\rightarrow$ **Exclure**

> **Règle d'or pour le code :** Implémenter un **garde-fou automatique** dans le module de remplacement Low-Rank : une couche candidate n'est factorisée (ou adaptée à un rang fixe) que si `r < (C_in * C_out) / (g * (C_in + C_out))` (avec une marge de gain min, ex. économie d'au moins 20% : `P_LR(r) <= 0.8 * P_full`). Sinon, la couche reste inchangée !

---

## 2. Clarification Fondamentale : Factorisation Low-Rank vs Adaptateur LoRA

Avant de coder la pipeline, il faut distinguer **deux usages** complémentaires :

### 2.1 Mode 1 — Low-Rank Factorisé (`W ≈ B @ A`) pour TIGER Standalone (Phase de Benchmark)
On **remplace** la couche pleine $W \in \mathbb{R}^{C_{\text{out}} \times (C_{\text{in}}/g)}$ par deux convolutions séquentielles de rang $r$ :
$$y = B(A(x))$$
* **Usage :** mesurer le **rang intrinsèque minimal** dont un modèle `TIGER` (`small` ou `tiny`) a besoin pour séparer la parole, en réduisant activement son nombre de paramètres et ses MACs.
* **Peut s'évaluer de 2 façons :**
  1. **SVD Zéro-Shot (rapide)** sur un checkpoint pré-entraîné (décomposition spectrale des poids sans ré-entraînement).
  2. **Entraînement Low-Rank From Scratch** (recommandé pour le choix final de config).

### 2.2 Mode 2 — LoRA Additif (`W = W_0 + (alpha / r) * B_k @ A_k`) pour le MoE (`K=5` Experts)
On garde **un seul backbone partagé** $W_0$ (généraliste, ex. `TIGER-small` 822k) et l'on attache **5 paires d'adaptateurs légers** $(A_k, B_k)_{k=1..5}$ :
$$y_k = W_0(x) + \frac{\alpha}{r} B_k(A_k(x))$$
* **Pourquoi c'est crucial en MoE :**
  * Avec 5 `TIGER-small` indépendants : $5 \times 822\text{k} = 4.11\text{M}$ params.
  * Avec 1 `TIGER-small` partagé + 5 LoRA ($r=8$ sur les couches éligibles, ~40–60k params/expert) : **~1.05M–1.12M params au total**, tout en conservant la richesse spectrale de `TIGER-small` dans $W_0$ !
  * Inversement, avec 5 `TIGER-tiny` indépendants + router 175k, le MoE actuel pèse $5 \times 102\text{k} + 175\text{k} \approx 685\text{k}$ params. On peut donc comparer directement **à budget égal (~700k params)** : *5 TIGER-tiny (low-rank ou full)* vs *1 backbone intermédiaire (ex. `64/128/b4` à ~250k) + 5 LoRA*.

> **Attention piège classique :** Ne **jamais** utiliser LoRA ($W_0$ gelé + $B_k A_k$) avec un $W_0$ **aléatoire non entraîné**. Un $W_0$ aléatoire gelé ajoute du bruit et force $B_k A_k$ à apprendre un rang élevé juste pour annuler $W_0$. En Mode 2, $W_0$ doit soit être **pré-entraîné** sur tout le train set (puis gelé ou fine-tuné avec un LR plus faible), soit **co-entraîné** de bout en bout avec les adaptateurs.

---

## 3. Architecture Logicielle à Créer sur le Cluster

Créer un dossier dédié dans le dépôt (ex. `/idiap/home/adubois/project_ma1/TIGER/mixture_of_experts/low_rank_study/`) contenant :

1. `low_rank_layers.py` : modules `LowRankConv1d`, `LowRankConv2d`, `LoRAConv1d`, `LoRAConv2d`, helper `apply_low_rank_to_tiger(...)` avec filtre par groupe de couches (`scope`) et seuil de rentabilité `min_compression_ratio`.
2. `svd_sensitivity.py` : analyse spectrale + évaluation SVD zéro-shot sur un checkpoint existant (Phase 1).
3. `train_low_rank_tiger.py` : script d'entraînement & évaluation standalone sur `EchoSet_cleaned_small` (supportant DDP/AMP `bfloat16`, mesurant **Params**, **MACs**, **VRAM pic**, **val SI-SDRi / neg_sisdr**, **test SI-SDRi**).
4. `analyze_pareto.py` : agrégation des runs du sweep, calcul du Pareto front et sélection automatique du rang optimal $r^*$ pour un budget cible `P_budget`.

### 3.1 Implémentation Référence de `LowRankConv1d` / `LoRAConv1d` (avec `groups`)

```python
import math
import torch
import torch.nn as nn


class LowRankConv1d(nn.Module):
    """
    Remplace nn.Conv1d(in_ch, out_ch, k=1, groups=g) par une factorisation
    de rang r par groupe : Conv1d(in_ch, g*r, 1, groups=g) -> Conv1d(g*r, out_ch, 1, groups=g).
    Respecte strictement l'isolation entre groupes (ex. groups=2 dans TIGER.mask).
    """
    def __init__(self, conv: nn.Conv1d, rank: int):
        super().__init__()
        assert conv.kernel_size == (1,), f"LowRankConv1d attend k=1, reçu {conv.kernel_size}"
        g = conv.groups
        in_ch = conv.in_channels
        out_ch = conv.out_channels
        has_bias = conv.bias is not None

        self.rank = rank
        self.groups = g
        self.A = nn.Conv1d(in_ch, g * rank, kernel_size=1, groups=g, bias=False)
        self.B = nn.Conv1d(g * rank, out_ch, kernel_size=1, groups=g, bias=has_bias)

        # Initialisation propre : SVD si poids pré-entraînés, ou Kaiming équilibrée
        self._init_from_conv(conv)

    @torch.no_grad()
    def _init_from_conv(self, conv: nn.Conv1d):
        # Note : pour entraînement from-scratch, on peut aussi opter pour Kaiming sur A et B.
        # Pour SVD init depuis un checkpoint : décomposition par groupe j in 0..g-1.
        g = self.groups
        w = conv.weight.data.squeeze(-1)  # (out_ch, in_ch // g)
        out_per_g = conv.out_channels // g
        in_per_g = conv.in_channels // g

        wA_list, wB_list = [], []
        for j in range(g):
            wj = w[j * out_per_g : (j + 1) * out_per_g, :]  # (out_g, in_g)
            U, S, Vh = torch.linalg.svd(wj.float(), full_matrices=False)
            r_eff = min(self.rank, S.numel())
            sq_S = torch.sqrt(S[:r_eff])
            # B_j: (out_g, r), A_j: (r, in_g)
            Bj = torch.zeros(out_per_g, self.rank, dtype=wj.dtype, device=wj.device)
            Aj = torch.zeros(self.rank, in_per_g, dtype=wj.dtype, device=wj.device)
            Bj[:, :r_eff] = U[:, :r_eff] * sq_S.unsqueeze(0)
            Aj[:r_eff, :] = sq_S.unsqueeze(1) * Vh[:r_eff, :]
            wB_list.append(Bj)
            wA_list.append(Aj)

        self.A.weight.data.copy_(torch.cat(wA_list, dim=0).unsqueeze(-1))
        self.B.weight.data.copy_(torch.cat(wB_list, dim=0).unsqueeze(-1))
        if conv.bias is not None:
            self.B.bias.data.copy_(conv.bias.data)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.B(self.A(x))
```

* **Point d'attention `from scratch` :** si le modèle `conv` passé à `__init__` vient juste d'être initialisé aléatoirement, l'initialisation SVD tronquée à rang $r$ réduit la variance des activations proportionnellement à $r / \min(C_{\text{in}}, C_{\text{out}})$. Pour l'entraînement **from scratch**, ré-initialiser explicitement `A` et `B` avec `nn.init.kaiming_uniform_(..., a=math.sqrt(5))` (ou `orthogonal_` sur `A` et `B` scalée pour préserver la variance de sortie).
* **Adaptation `Conv2d` (`k=(1, 1)`) :** même logique sur `MultiHeadSelfAttention2D` (`Queries`, `Keys`, `Values`, `attn_concat_proj`) avec `nn.Conv2d(..., kernel_size=1)`.

### 3.2 Garde-fou d'Éligibilité des Couches (`should_factorize`)

L'agent doit implémenter la règle suivante lors du parcours `model.named_modules()` :

```python
def should_factorize(name: str, mod: nn.Module, rank: int, scope: str, max_ratio: float = 0.85) -> bool:
    if not isinstance(mod, (nn.Conv1d, nn.Conv2d)):
        return False
    # 1. Jamais les convolutions temporelles/fréquentielles k > 1 ni les depthwise (groups == in_channels)
    if any(k != 1 for k in mod.kernel_size):
        return False
    if mod.groups == mod.in_channels and mod.in_channels > 2:
        return False
    # 2. Filtrage selon le scope d'ablation
    if scope == "separator_only" and not name.startswith("separator."):
        return False
    if scope == "separator_no_attn" and (not name.startswith("separator.") or "Queries" in name or "Keys" in name or "Values" in name):
        return False
    if scope == "sep_and_mask" and not (name.startswith("separator.") or name.startswith("mask.")):
        return False
    # 3. Seuil mathématique strict de rentabilité paramétrique
    p_full = (mod.in_channels * mod.out_channels) / mod.groups
    p_lr = rank * (mod.in_channels + mod.out_channels)
    return p_lr <= max_ratio * p_full
```

---

## 4. Protocole Expérimental Complet en 4 Étapes

### Étape 1 — Diagnostic Spectral SVD Sans Ré-entraînement (Coût : ~2 minutes)
Avant de lancer des entraînements longs, mesurer le **rang intrinsèque** d'un `TIGER` déjà entraîné (par exemple les checkpoints dans `/idiap/home/adubois/project_ma1/TIGER/trained_models/f0_MOE/200ep/` ou un baseline sur `EchoSet_cleaned_small`).

1. Pour chaque couche `1x1` éligible (`Mlp.fc1/fc2`, `proj_1x1`, `res_conv`, `MHSA2D`, `mask`), calculer la SVD et enregistrer le rang $r_{90\%}, r_{95\%}, r_{99\%}$ nécessaire pour capturer 90%, 95%, 99% de l'énergie spectrale ($\sum_{i=1}^r \sigma_i^2 / \sum_i \sigma_i^2$).
2. Évaluer la **chute de SI-SDRi sur le validation set (zéro fine-tuning)** en remplaçant les couches par `LowRankConv1d/2d` aux rangs :
   - Sur `TIGER-small (128/256)` : $r \in \{64, 48, 32, 24, 16, 12, 8, 4\}$
   - Sur `TIGER-tiny (24/64)` : $r \in \{24, 16, 12, 8, 6, 4, 2\}$
3. **Résultat attendu :** Ce test identifie immédiatement les **couches les plus sensibles** (en général `BN`, `mask` hautes bandes et `res_conv` perdent vite en SI-SDR si $r$ est trop bas, alors que `Mlp.fc1/fc2` dans `UConvBlock` supportent des rangs très faibles).

---

### Étape 2 — Grille de Benchmark "Low-Rank TIGER Standalone" (`EchoSet_cleaned_small`)

Pour déterminer rigoureusement le seuil optimal **en apprentissage réel (from scratch)**, exécuter un sweep contrôlé sur `DataPreProcess/EchoSet_cleaned_small` (`segment=3.0`, `sample_rate=16000`, `n_src=2`, loss train/val = `PITLossWrapper(pairwise_neg_sisdr)`).

#### Paramètres communs des runs du benchmark :
* **Dataset :** `EchoSet_cleaned_small` complet (`train`: 4 054 mélanges, `val`: 4 604 mélanges, `test`: split test correspondant).
* **Hyperparamètres identiques à la baseline :** `Adam` ou `AdamW(lr=1e-3)`, `ReduceLROnPlateau(patience=10, factor=0.5)` (ou `CosineAnnealingLR` à epochs fixées pour comparer à temps d'entraînement égal), `epochs=100` (ou `150` avec `early_stop` patience 20).
* **Hardware :** `sbatch` / `torchrun` sur RTX 4000 Ada 20GB (`bfloat16` autocast, gradient clipping norm `5.0`).

#### Matrice d'expériences recommandée :

1. **Baselines pleines (références absolues) :**
   * `B1`: `TIGER-small` (`128/256/b4`, plein rang) $\rightarrow$ **821,932 params**
   * `B2`: `TIGER-mid` (`64/128/b4`, plein rang — déjà présente dans `Experiments/checkpoint/TIGER-EchoSet-small-baseline/conf.yml`) $\rightarrow$ **~275k params** *(à mesurer exactement)*
   * `B3`: `TIGER-tiny` (`24/64/b4`, plein rang) $\rightarrow$ **102,116 params**

2. **Sweep Low-Rank sur `TIGER-small` (`128/256/b4`, `scope="sep_and_mask"` puis ablation `"separator_only"`) :**
   * Rangs fixes : $r \in \{48, 32, 24, 16, 12, 8, 4\}$
   * Optionnel (*rang proportionnel par couche*) : fixer un **ratio de rang** $\rho \in \{0.50, 0.35, 0.25, 0.15, 0.10\}$ tel que $r_{\text{layer}} = \max(2, \lfloor \rho \cdot \min(C_{\text{in}}/g, C_{\text{out}}/g) \rfloor)$. Cela évite d'écraser les grosses couches (`256->256`) tout en préservant les plus petites (`128->32`).

3. **Sweep Low-Rank sur `TIGER-tiny` (`24/64/b4`, `scope="separator_no_attn"` puis `"sep_and_mask"`) :**
   * Rangs fixes : $r \in \{16, 12, 8, 6, 4, 2\}$
   * **Point de vigilance :** `TIGER-tiny` n'a que 102k paramètres dont seulement ~26k dans les `Conv1d 1x1` du séparateur (hors depthwise et petites têtes). Ce sweep permet de vérifier **jusqu'où on peut descendre** (ex. ~80k, ~70k) avant l'effondrement du SI-SDRi, et si un `TIGER-small` très compressé (ex. à ~150k params via Low-Rank) bat un `TIGER-tiny` plein à budget égal !

---

### Étape 3 — Règle Mathématique de Sélection du Seuil Optimal $r^*$

L'agent doit générer un fichier CSV récapitulatif `benchmark_results.csv` avec les colonnes :
`model_family, scope, rank_or_rho, params_total, params_pct_baseline, macs_3s, peak_vram_mb, best_val_sisdri, test_sisdri, test_snri`.

À partir de ces mesures, déterminer le seuil optimal selon **deux critères complémentaires** :

#### Critère A : Sous Budget de Paramètres Fixé $P_{\text{budget}}$ (Choix Direct)
Soit $P_{\text{budget}}$ le budget maximal autorisé par expert (ou pour le MoE complet $P_{\text{MoE}} \le P_{\text{budget}}$). On résout :
$$(M^*, r^*) = \arg\max_{(M, r) : P(M, r) \le P_{\text{budget}}} \text{SI-SDRi}_{\text{val}}(M, r)$$
En particulier, vérifier systématiquement la question clé :
> *À budget égal (par exemple **100k–150k params/modèle** ou **~700k params pour le MoE complet**), vaut-il mieux un `TIGER-tiny` plein rang (102k) ou un `TIGER-small` / `TIGER-mid` compressé Low-Rank ?*

#### Critère B : Détection du Coude ("Knee / Elbow") sur la Frontière de Pareto (Sans Budget Fixé)
1. Ne conserver que les points **Pareto-optimaux** (aucun autre modèle n'a à la fois moins de paramètres et un meilleur SI-SDRi).
2. Définir la **tolérance de perte admissible** $\Delta_{\max}$ par rapport à la baseline pleine $M_{\text{full}}$ (standard en compression de modèles audio : $\Delta_{\max} = 0.5\text{ dB}$ de SI-SDRi, ou strict $\Delta_{\max} = 0.25\text{ dB}$) :
   $$r_{\text{tol}}^* = \min \left\{ r \;\middle|\; \text{SI-SDRi}(M_{\text{full}}) - \text{SI-SDRi}(M, r) \le \Delta_{\max} \right\}$$
3. Calculer la **distance orthogonale maximale à la corde** (*Kneedle algorithm* sur le front de Pareto normalisé $(\tilde{P}, \tilde{S}) \in [0, 1]^2$) :
   $$r_{\text{knee}}^* = \arg\max_r \left( \tilde{S}(r) - \tilde{P}(r) \right)$$
   Ce point correspond au véritable **seuil d'efficacité maximale** : en dessous de $r_{\text{knee}}^*$, chaque millier de paramètres économisé coûte brutalement en dB ; au-dessus, doubler les paramètres n'apporte quasiment plus de gain.

---

### Étape 4 — Transposition dans le MoE (`JointMoETIGER`)

Une fois le rang optimal $r^*$ validé sur les modèles standalone, passer à l'architecture **Shared-Backbone + 5 LoRA Experts** dans `classifier+moe_full_model/` :

1. **Initialisation du Backbone Partagé $W_0$ :**
   * Prendre le meilleur compromis backbone (`TIGER-small 128/256` ou `TIGER-mid 64/128` ou `TIGER-tiny 24/64`).
   * **Recommandé :** pré-entraîner $W_0$ 50–100 epochs sur tout `EchoSet_cleaned_small` (ou co-entraîner $W_0$ + LoRA avec un learning rate différencié : `lr_backbone = 2e-4`, `lr_lora = 1e-3`).
2. **Branchement des 5 Adaptateurs LoRA $(A_k, B_k)_{k=1..5}$ :**
   * Chaque couche ciblée calcule :
     $$y_k(x) = W_0(x) + \frac{\alpha}{r^*} B_k(A_k(x)), \qquad \alpha = 2 r^*$$
   * `A_k` initialisé Kaiming/Normal, `B_k` initialisé à **zéro** (donc à l'epoch 0, tous les experts démarrent exactement à la performance du backbone $W_0$ sans déstabiliser le routeur).
3. **Optimisation Mémoire / Vitesse en Training MoE (Méthode B) :**
   * Comme le MoE actuel (`model.py`) exécute les 5 experts sur chaque batch pendant l'entraînement, partager $W_0$ permet en plus d'économiser des activations/poids si l'on réutilise les buffers des sous-bandes non adaptées (`BN`, depthwise, normes), et réduit massivement la taille des checkpoints (`5` adaptateurs au lieu de `5` modèles complets).
4. **Plan d'Ablation Final MoE à Budget Égal :**
   Comparer sur `EchoSet_cleaned_small` (même split, même `DeltaF0Router`, même seed et mêmes 6 GPUs DDP) :
   * **Baseline MoE actuelle :** 5 × `TIGER-tiny` (`24/64`) indépendants + Router 175k $\rightarrow$ **~686k params totaux**
   * **LoRA-MoE S :** 1 × `TIGER-small` (`128/256`) partagé + 5 × LoRA ($r = r^*$) + Router 175k
   * **LoRA-MoE M :** 1 × `TIGER-mid` (`64/128`) partagé + 5 × LoRA ($r = r^*$) + Router 175k
   * **Low-Rank MoE Tiny :** 5 × `TIGER-tiny` compressés Low-Rank ($r = r^*$) + Router 175k

---

## 5. Checklist d'Exécution pour l'Agent sur le Cluster

1. **Vérification rapide (CPU/1 GPU) :** calculer le tableau exact `(scope, r) -> (params_total, MACs_3s)` pour `TIGER-small`, `TIGER-mid (64/128)` et `TIGER-tiny` **sans lancer de training**, et vérifier que `P_LR < P_full` sur chaque couche modifiée.
2. **Phase 1 (SVD) :** exécuter `svd_sensitivity.py` sur un checkpoint entraîné existant pour tracer `Énergie SVD & SI-SDRi zéro-shot vs rang r`.
3. **Phase 2 (Sweep Standalone) :** lancer en `sbatch` / `torchrun` les runs Low-Rank sur `EchoSet_cleaned_small` (`segment=3.0`, `bfloat16`), logger `params`, `MACs`, `VRAM`, `val_SI-SDRi`, `test_SI-SDRi`.
4. **Phase 3 (Pareto & Seuil $r^*$) :** exécuter `analyze_pareto.py`, produire la courbe **Pareto (`Params` vs `SI-SDRi`)**, identifier $r_{\text{knee}}^*$ et $r_{\text{tol}}^*$ ($\Delta \le 0.5\text{ dB}$) pour chaque budget cible.
5. **Phase 4 (MoE LoRA) :** intégrer le vainqueur dans `JointMoETIGER` (`SharedBackbone + 5 LoRA`) et comparer directement contre la baseline `5 × TIGER-tiny`.

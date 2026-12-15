# A Study on a Method for Improving the Learning Efficiency of a Translation Model Using Improved Semi-Supervised Learning and Fuzzy Adjustment of Parallel Corpora

Jiahui Lin^a^, Haoming Zhou^b,\*^, Shuyi Chen^c^, Wenbo Xu^b^

^a^ School of Translation and Interpreting, Dongou University of Foreign Studies, Wenzhou 325035, China\
^b^ School of Information Science and Engineering, Dongou University of Foreign Studies, Wenzhou 325035, China\
^c^ Ouyue Language Technology Co., Ltd., Yiwu 322000, China

\* Corresponding author. E-mail address: zhouhm@dofsu.edu.cn (H. Zhou).

**Teaching example: the authors, institutions, dataset and results in this paper are fictional.**

## Abstract

Small teams that train domain translation models depend on parallel corpora mined from web pages, catalogues and translation memories, in which clean translations are mixed with partly parallel and non-parallel pairs. This paper studies a method that identifies such fuzzy data inside a Chinese-English parallel corpus and uses the identification, together with an improved semi-supervised learning scheme, to raise the learning efficiency of a translation model. Fuzzy feature adjustment describes every pair by a length deviation, two adequacy scores from IBM model 1, number and script checks, and the mean and peak confident disagreement of an exponential-moving-average teacher with the target; it fuzzifies each feature with good, doubtful and bad membership functions anchored to the current clean core of the corpus, weights the features by their fuzzy entropy and combines them in a weighted rule base into clean, fuzzy and noisy memberships, which are re-adjusted whenever the teacher is refreshed. The training method maps this three-way decision onto three training signals: accepted pairs are trained on their own targets, deferred pairs on their targets under a token-level trust that lowers the weight and raises the label smoothing of words the teacher disputes and the lexicon does not support, and rejected pairs on pseudo-targets of the teacher weighted by a self-adaptive soft threshold. Both methods were implemented in a PyTorch toolkit and evaluated with real training runs on five calibrated Chinese-English e-commerce and logistics corpora of 6,000 pairs, 45% of them defective, whose labels are known by construction. The identification reached a macro-F1 of 0.88 without labelled pairs of the corpus, against at most 0.72 for rule-and-score filtering and for mixture models on adequacy scores or training losses. The translation model trained with the method ended at 90.6 BLEU, above two self-training baselines and 2.4 points above training on the raw corpus, but slightly below plain filtering (90.9) and weighting (91.1) on most corpora, and it needed more updates than either to reach the quality of raw training. With 65% defective pairs it led filtering on two of three corpora and by 0.2 point in the mean over the three, a difference within the variation between runs. An ablation showed that the pseudo-targets lowered BLEU within the fixed budget of updates and that routing the deferred pairs to self-training is harmful, while the teacher features and the token-level adjustment each added a few tenths of a point. The results indicate that fuzzy identification is a useful tool for grading and reviewing a mined corpus, but that its training gains over simple filtering are small on corpora of this kind, and that self-training on the doubtful sources should be kept only where it helps on held-out data.

*Keywords:* Neural machine translation; Parallel corpus; Noisy data; Fuzzy sets; Three-way decision; Semi-supervised learning; Self-training; Learning efficiency

## 1. Introduction

Small Chinese exporters, cross-border e-commerce sellers and the language-service teams that work for them increasingly train their own neural machine translation (NMT) models for product listings, logistics notices and customer-service messages. A general-purpose engine handles everyday text well, but it renders measure words, product names, order numbers and delivery conditions inconsistently, and in these messages a wrong price or date has a direct cost. A compact Transformer [1] trained on a few thousand in-domain sentence pairs is within the reach of a small team and runs on an ordinary server. Its quality, however, depends almost entirely on the parallel corpus behind it.

That corpus is rarely clean. Pairs are mined from bilingual web pages and catalogues, exported from translation memories or aligned from old customer-service records, and each route adds its own defects. Some pairs are not translations at all: the sentences were misaligned, the target was left in Chinese, or the "translation" is a navigation string from the page template. Many more pairs are only partly parallel. The English drops a clause, adds a phrase the Chinese does not contain, names the wrong product or date, or keeps the Chinese word order. Khayrallah and Koehn found that neural models are generally more harmed by noise of this kind than statistical ones, and that untranslated targets can teach a model to copy its input [2]. The shared tasks on parallel corpus filtering produced strong scoring systems, including those of Alibaba and of ByteDance's Volctrans team [3, 4], but a filter ends in a cut: every pair is either kept with all its errors or discarded with all its correct words.

For a small domain corpus this binary choice is expensive. A partly parallel pair, which this paper calls fuzzy data, still carries most of its content correctly. Discarding it removes rare terms the model has few other chances to see; keeping it teaches the model to omit, to add and to mistranslate. Semi-supervised learning offers a third way. It lets a translation model learn from sentences without a trusted translation [5], most simply by self-training, which pairs a source sentence with the model's own translation [6]; Jiao et al. select such sentences by their uncertainty [7], and Pang et al. compare how back-translation and self-supervised objectives exploit monolingual data in low-resource translation [8]. In a noisy corpus the source side of a doubtful pair is still a valid in-domain sentence, so it can become a pseudo-labelled example instead of being lost. Two things are missing. Self-training must know which targets to distrust, and it needs a rule for how far to trust its own outputs as they improve; in classification, fixed confidence thresholds have been shown to trade the quantity of pseudo-labels against their quality and to adapt poorly to the model's learning status [9, 10].

This paper treats the quality of a sentence pair as a matter of degree. Every pair receives memberships in three fuzzy sets [11], clean, fuzzy and noisy, and the training signal it contributes is adjusted to those memberships, in the spirit of three-way decisions that accept, reject or defer [12]. The study answers three questions: how fuzzy data can be identified inside a parallel corpus by adjusting fuzzy features, how the identified memberships and an improved semi-supervised learning scheme can raise the learning efficiency of a translation model, and how well the two methods work once implemented. The contributions are as follows.

(1) A fuzzy data identification method based on fuzzy feature adjustment. Five inexpensive pair features and two features read from the model under training are fuzzified by membership functions whose centres and scales are re-estimated from the current clean core of the corpus, weighted by their fuzzy entropy and combined by a weighted rule base into clean, fuzzy and noisy memberships. The adjustment is repeated whenever the teacher model is refreshed, so the identification improves as the model learns.
(2) A learning-efficiency method that couples fuzzy signal adjustment with improved semi-supervised learning. Pair memberships set how often each pair is sampled, token-level trust values scale the loss and the label smoothing of each target word, and the sources of rejected pairs are trained on pseudo-targets produced by an exponential-moving-average (EMA) teacher and weighted by a self-adaptive soft threshold and by the noisy membership of the pair.
(3) An implementation of both methods in a compact PyTorch toolkit and an evaluation on five calibrated Chinese-English e-commerce and logistics corpora of 6,000 pairs each, whose labels are known by construction. The identification reaches a macro-F1 of 0.88 against at most 0.72 for the baseline detectors. The training method ends ahead of two self-training baselines and 2.4 BLEU above training on the raw corpus, but slightly below plain filtering and weighting, and an ablation and a sensitivity study show which of its parts help and which do not.

Section 2 reviews related work. Section 3 states the problem and gives an overview. Sections 4 and 5 present the identification method and the training method. Section 6 describes the implementation and the experimental setup, Section 7 reports the results, Section 8 discusses them and their limitations, and Section 9 concludes.

## 2. Related work

### 2.1 Noise in parallel corpora and corpus filtering

Khayrallah and Koehn created five kinds of artificial noise (misaligned sentences, misordered words, wrong language, untranslated sentences and short segments) and found that neural models are generally more harmed than statistical ones, with untranslated targets as the most damaging kind, which teaches the model to copy its input [2]. Corpus filtering systems therefore score each pair and keep the best part. The Alibaba submission to the WMT 2020 filtering task combined a dual bilingual GPT-2 model, dual conditional cross-entropy and IBM word-alignment scores through positive-unlabelled learning, together with simple rules [3]; the Volctrans system mined candidate pairs with a word-alignment model and scored them with an XLM-based scorer, reranking and an ensemble [4]. Wang et al. used a small trusted corpus and a denoising curriculum based on online data selection, so that noisy pairs are seen less as training proceeds [13]. All of these produce a ranking or a schedule. None of them distinguishes a pair that is wrong from a pair that is mostly right.

### 2.2 Weighting, curricula and learning efficiency in NMT

A second line of work makes training more efficient by weighting or reordering data that are assumed to be correct. Instance weighting assigns sentence weights and domain weights, the latter learned dynamically during training [14], and token-level adaptive training raises the weight of informative low-frequency target words [15]. Data rejuvenation identifies inactive training examples by their sentence-level output probabilities and re-labels them by forward translation with a model trained on the active examples, which stabilises and accelerates training [16]. Curriculum methods order examples from easy to hard, using the cross-entropy of an example and the model's uncertainty [17] or, for low-resource translation, difficulty measures derived from the data [18]. These methods decide how much each example should count; they do not ask whether its target can be trusted.

### 2.3 Semi-supervised learning and self-training for NMT

Cheng et al. reconstructed monolingual Chinese and English corpora with an autoencoder built from the two translation directions [5]. He et al. showed that self-training helps sequence generation mainly through perturbation, and that injecting noise into the input of pseudo-parallel pairs makes it markedly more effective [6]. Jiao et al. sampled monolingual sentences for self-training by their translation uncertainty, measured with a bilingual dictionary extracted from the parallel data [7], and Pang et al. examined how back-translation and self-supervised objectives exploit monolingual data for low-resource translation across bitexts of different sizes [8]. Lu and Zhang went one step further for pseudo-parallel data: they detect mis-translated tokens of a pseudo pair through token alignments and replace them during training [19]. In classification, FreeMatch adjusts the confidence threshold to the model's learning status [9], and SoftMatch replaces the hard threshold by a truncated Gaussian weight so that more pseudo-labels are used without lowering their quality [10]. NMT self-training has mostly drawn its unlabelled sentences from external monolingual data. The closest work to ours is data rejuvenation (Section 2.2), which re-labels inactive examples of the parallel corpus itself by forward translation [16]; it selects them by their output probability, not by whether their targets are defective, and treats them as one group.

### 2.4 Noisy labels, fuzzy memberships and three-way decisions

Methods for learning with noisy labels exploit the observation that networks fit clean examples before noisy ones, so that a noisy example keeps a high loss for longer. DivideMix fits a mixture model to the per-sample loss, treats the high-loss part as unlabelled and trains on both parts in a semi-supervised way, with two networks that divide the data for each other [20]. Fuzzy methods express the same doubt as a degree. Fuzzy support vector machines give each training point a membership that scales its contribution [21], a tightness-based fuzzy support vector data description detects noisy labels [22], and feature-weight learning improves fuzzy clustering when features are not equally informative [23]. Three-way decision theory gives the formal basis for accepting, rejecting or deferring a decision on an object [12], and Three-teaching applies a three-way framework to noisy labels [24]. These methods target classification, where a label is either right or wrong. A target sentence can be partly right, which calls for memberships at both the pair and the token level.

### 2.5 Summary and research gap

Filtering decides per pair and discards partial information; weighting and curricula assume correct targets; self-training on parallel data re-labels examples without asking whether their targets are defective; and noisy-label methods are built for single labels. What is missing is a method that grades the trustworthiness of every pair into accepted, deferred and rejected pairs, adjusts the training signal of a deferred pair down to the token, and turns the rejected sources into pseudo-labelled data under a threshold that follows the model. This paper develops such a method and measures whether it makes training more efficient.

## 3. Problem formulation and overview

### 3.1 Clean, fuzzy and noisy pairs

Let $\mathcal{D}=\{(x_i,y_i)\}_{i=1}^{N}$ be a Chinese-English parallel corpus, where $x_i$ is a segmented Chinese sentence and $y_i$ its English counterpart. A pair is clean when $y_i$ is an adequate translation of $x_i$, noisy when $y_i$ is not a translation of $x_i$ at all, and fuzzy when $y_i$ translates most of $x_i$ but contains a local defect. Table 1 lists the defects considered in this study with an example of each. The five fuzzy defects, namely under-translation, over-translation, a wrong term, a wrong number or name and literal word order, leave most target words correct; the four noisy defects, namely misalignment, a neighbouring sentence, an untranslated target and a web fragment, leave none or almost none. The boundary between the classes is not sharp. A pair that drops one adjective is almost clean, a pair that drops a clause is closer to noise, and a wrong date is a small defect of the text but a serious one for the customer who reads it. For this reason the study describes the quality of a pair by memberships rather than by a label.

Table 1. Defects of the sentence pairs, with the first example of each type in the reported training corpus (seed 101) whose source has at most nine words and whose reference has at most twelve tokens (for the neighbouring sentence, the first that shares a content word with the reference).

| Type (class) | Defect | Chinese source | English side |
|-----------------|-------------------|---------------------|---------------------------------|
| Clean (clean) | adequate translation | 前天买家再次撤销了理赔申请。 | The buyer withdrew the insurance claim again the day before yesterday. |
| Under-translation (fuzzy) | a constituent of the source is missing | 请您下个月确认您的订单。 | Please confirm your order. |
| Over-translation (fuzzy) | content not in the source is added | 请您打印这份原产地证书。 | Please print this certificate of origin, and the tracking number has been updated. |
| Wrong term (fuzzy) | a content word is translated wrongly | 客服不会更换五台进口电子秤。 | Customer service will not replace five second-hand electronic scales. |
| Wrong number or name (fuzzy) | a number, date, city or name is wrong | 店主本周日将把集装箱寄到天津。 | The store owner will send the container to Jinan this Sunday. |
| Literal word order (fuzzy) | one constituent keeps the Chinese order | 这三张床垫没有被供应商维修。 | These three mattresses were not by the supplier repaired. |
| Misaligned (noisy) | translation of an unrelated sentence | 请支付保险费。 | Please change order J9976. |
| Neighbouring sentence (noisy) | translation of a related sentence | 那张不锈钢床垫重57公斤。 | Liang Ping has not ordered our second-hand mattress yet. |
| Untranslated (noisy) | target left in Chinese | 请在两个工作日内收到发电机。 | 请在两个工作日内收到发电机。 |
| Fragment (noisy) | boilerplate or a truncated target | 谢先生将撤销这份理赔申请。 | Mr. Xie |

### 3.2 Problem statement

The identification task is to compute for every pair a membership vector $\boldsymbol{\mu}_i=(\mu_{C,i},\mu_{F,i},\mu_{N,i})$ with $\mu_{C,i}+\mu_{F,i}+\mu_{N,i}=1$ without any labelled pairs, and to derive from it a three-way decision: accept the pair as clean, defer it as fuzzy or reject it as noisy. The training task is to learn the parameters $\theta$ of a translation model $p_\theta(y\mid x)$ from $\mathcal{D}$ and $\boldsymbol{\mu}$ so that the model reaches a given quality on clean held-out data in as few updates as possible, and the highest quality within a fixed budget of $M$ updates. We call this property learning efficiency and measure it by the number of updates and the wall-clock time needed to reach a target BLEU score and by the mean BLEU over the learning curve.

### 3.3 Overview of the method

Fig. 1 shows the method. Five inexpensive features describe every pair before training. Fuzzy feature adjustment (Section 4) turns them into memberships with membership functions that adapt to the corpus, weights the features by their fuzzy entropy and combines them in a rule base. The translation model is then trained by sampling pairs according to their memberships and by adjusting the loss of every target token (Sections 5.1 and 5.2). An exponential moving average (EMA) of the model serves as its teacher. Every $R$ updates the teacher reads all pairs, which adds two model-based features and triggers a new adjustment of the memberships, and translates the sources of all doubtful pairs. These translations become the pseudo-targets of the improved semi-supervised learning of Section 5.3, weighted by a soft threshold that follows the teacher's confidence. Identification and training are thus coupled: the teacher sharpens the identification, and the identification decides what the student learns from each pair.

![](figures/fig1_framework.png)

Fig. 1. Framework of the proposed method. The refresh loop (orange) feeds the EMA teacher back into the features, the memberships and the pseudo-targets.

## 4. Fuzzy data identification based on fuzzy feature adjustment

### 4.1 Pair features

Every feature is oriented so that a larger value means a worse pair. The first five are computed once, before training. IBM model 1 [25] is trained by five rounds of expectation maximization on the corpus itself, in both directions, which gives lexical translation tables $t_f(v\mid u)$ for an English word $v$ given a Chinese word $u$, and $t_b(u\mid v)$, with an empty word NULL on the conditioning side. The static features are
$$e_{1,i}=\big|\ell_i-\operatorname{med}_j \ell_j\big|,\qquad \ell_i=\ln\frac{|y_i|+1}{|x_i|+1},\qquad(1)$$
$$e_{2,i}=-\frac{1}{|x_i|}\sum_{u\in x_i}\ln\Bigg(\frac{1}{|y_i|+1}\sum_{v\in y_i\cup\{\mathrm{NULL}\}}t_b(u\mid v)\Bigg),\qquad(2)$$
$$e_{3,i}=-\frac{1}{|y_i|}\sum_{v\in y_i}\ln\Bigg(\frac{1}{|x_i|+1}\sum_{u\in x_i\cup\{\mathrm{NULL}\}}t_f(v\mid u)\Bigg),\qquad(3)$$
$$e_{4,i}=1-\frac{|\mathcal{N}(x_i)\cap\mathcal{N}(y_i)|}{\max\big(|\mathcal{N}(x_i)|,|\mathcal{N}(y_i)|\big)},\qquad(4)$$
$$e_{5,i}=\frac{\big|\{v\in y_i:\ v\ \text{contains a Chinese character}\}\big|}{|y_i|}.\qquad(5)$$
The length deviation $e_1$ catches fragments and gross additions or omissions. The source adequacy $e_2$ rises when Chinese words are not explained by the English side, as in under-translation and misalignment, and the target adequacy $e_3$ rises when English words are not explained by the Chinese side, as in over-translation and wrong terms. The number mismatch $e_4$ compares the multisets $\mathcal{N}(\cdot)$ of digit strings on both sides, with month numbers removed on the Chinese side because they become month names in English; it is zero when neither side has a number. The script feature $e_5$ catches untranslated targets.

Two more features are read from the teacher model $\bar\theta$ once training has started. Let $p_{it}=p_{\bar\theta}(y_{it}\mid x_i,y_{i,<t})$ be the teacher-forced probability of the $t$-th target word and $q^{\max}_{it}=\max_{v} p_{\bar\theta}(v\mid x_i,y_{i,<t})$ the probability of the teacher's own best guess at that position. Their difference $\delta_{it}=q^{\max}_{it}-p_{it}$, the confident disagreement of the teacher with the target, is close to zero where the teacher agrees with the target word or is itself unsure, and close to one where it is sure of a different word. The two teacher features are its mean and its peak over the target,
$$e_{6,i}=\frac{1}{|y_i|}\sum_{t=1}^{|y_i|}\delta_{it},\qquad e_{7,i}=\max_{t}\ \delta_{it}.\qquad(6)$$
The mean disagreement measures how far the whole target is from what the teacher expects; the peak points to a single word the teacher would not have produced, which is the signature of a wrong term, a wrong number or a word out of place. Disagreement is used rather than the surprisal $-\ln p_{it}$ because a correct rare word, a romanised name the teacher has not yet learned or a legitimate synonym has a high surprisal but a low disagreement: the teacher spreads its probability over several candidates instead of preferring one. The choice was made on the development corpus, and the floor of Section 4.2 matters as much as the feature. After the first refresh the surprisal features reached a macro-F1 of 0.73 and rejected 3% of the clean pairs, but found few fuzzy ones; the disagreement features with the same floors as the other features reached only 0.67, because they rejected 40% of the clean pairs, and with the floor of 0.15 for bounded features they reached 0.86 and rejected 11%. A floor of this kind needs a bounded feature, which surprisal is not, and at a later refresh (update 2,500) the surprisal features rejected 19% of the clean pairs. The features fall into two roles. Global features ($e_1$, $e_2$, $e_3$, $e_5$, $e_6$) can show that a pair is not a translation; local features ($e_4$, $e_7$) can only show that a translation contains a defect, since one wrong number does not make a pair non-parallel. We write $\mathcal{G}$ for the set of global features.

### 4.2 Adjustable membership functions

The features have different scales, and their typical values depend on the corpus, the segmenter and the state of the teacher. Each feature is therefore fuzzified relative to the current clean core of the corpus. Given clean memberships $\mu_{C,i}$, the centre and scale of feature $k$ are the weighted median and the weighted median absolute deviation,
$$m_k=\operatorname{wmed}_i\big(e_{k,i};\mu_{C,i}\big),\qquad s_k=\max\Big(1.4826\,\operatorname{wmed}_i\big(|e_{k,i}-m_k|;\mu_{C,i}\big),\ f_k\Big).\qquad(7)$$
Both statistics tolerate the large share of defective pairs that the core contains in the first round of the adjustment, when every pair starts with $\mu_{C,i}=1$; scales built from upper quantiles, which we also tried on the development corpus, were inflated by the defective pairs to the point that the teacher features detected nothing. The weakness of the median absolute deviation is that it is zero for a feature that is zero on most clean pairs, which is why a floor $f_k$ is needed. For the four features bounded in [0, 1] ($e_4$ to $e_7$) the floor is 0.15, so that a feature has to exceed the centre of the clean core by 0.3 before a pair begins to lose its good membership; for the other features it is 2% of the range between their 1st and 99th percentiles, and at least $10^{-3}$. In the main comparison of Section 7 the median absolute deviation of the four bounded features stayed below the floor in 100% of the adjustments, so their membership functions were in effect set by the floor and the re-estimation acted on $e_1$ to $e_3$; only with a much higher share of defective pairs (Section 7.5) did the teacher's disagreement acquire a wider scale of its own. The one-sided robust deviation $z_{k,i}=\max\big(0,(e_{k,i}-m_k)/s_k\big)$ is then mapped to three linguistic terms of a fuzzy set [11], good ($G$), doubtful ($D$) and bad ($B$), with the standard S-shaped membership function $S(z;a,b)$, which is 0 below $a$, 1 above $b$ and quadratic in between:
$$G_{k,i}=1-S(z_{k,i};a,b),\qquad B_{k,i}=S(z_{k,i};b,c),\qquad D_{k,i}=1-G_{k,i}-B_{k,i},\qquad(8)$$
with breakpoints $(a,b,c)=(2,4,8)$ in units of the robust scale. A feature value within two robust deviations of the clean centre is fully good, a value beyond eight is fully bad, and the doubtful term peaks at four. Because $m_k$ and $s_k$ are recomputed from the clean core, the membership functions of the unbounded features move with the corpus rather than with a hand-set threshold. This re-estimation is the first part of the fuzzy feature adjustment.

### 4.3 Feature weights from fuzzy entropy

Not every feature is equally decisive. A feature that puts many pairs in its transition zones gives ambiguous evidence, while a feature whose memberships are close to 0 or 1 separates the pairs clearly. The second part of the adjustment weights each feature by one minus its normalized fuzzy entropy,
$$H_k=\frac{1}{N\ln 3}\sum_{i=1}^{N}\ \sum_{X\in\{G,D,B\}}-X_{k,i}\ln X_{k,i},\qquad w_k=\frac{1-H_k}{\max_{j}(1-H_j)},\qquad(9)$$
so that the most decisive feature has weight 1. The weights are recomputed together with the centres and scales, in the manner of feature-weight learning in fuzzy clustering [23].

### 4.4 Weighted rule base and three-way decision

Three rules combine the features. A pair is clean if every feature is good; it is noisy if any global feature is bad; it is fuzzy if any feature is doubtful or any local feature is bad, unless it is noisy. With the product t-norm and the probabilistic sum, each weighted by raising its argument to the feature weight, the rule strengths are
$$\tilde\mu_{C,i}=\prod_{k}G_{k,i}^{\,w_k},\qquad \tilde\mu_{N,i}=1-\prod_{k\in\mathcal{G}}\big(1-B_{k,i}\big)^{w_k},\qquad(10)$$
$$\tilde\mu_{F,i}=\Big(1-\prod_{k}\big(1-\eta_{k,i}\big)^{w_k}\Big)\big(1-\tilde\mu_{N,i}\big),\qquad \eta_{k,i}=\begin{cases}D_{k,i}, & k\in\mathcal{G},\\ D_{k,i}+B_{k,i}, & k\notin\mathcal{G},\end{cases}\qquad(11)$$
and the memberships are their normalized values, $\mu_{Q,i}=\tilde\mu_{Q,i}/(\tilde\mu_{C,i}+\tilde\mu_{F,i}+\tilde\mu_{N,i})$ for $Q\in\{C,F,N\}$. A weight of zero makes a feature neutral in every rule, since $x^0=1$. The three-way decision assigns each pair to the class of largest membership,
$$\hat{Q}_i=\underset{Q\in\{C,F,N\}}{\arg\max}\ \mu_{Q,i},\qquad(12)$$
which corresponds to accepting, deferring or rejecting the pair in the sense of three-way decisions [12]. The training method of Section 5 uses the memberships themselves, not only the decision.

### 4.5 Iterative adjustment

The clean core used in Eq. (7) depends on the memberships, which depend on the core. Algorithm 1 resolves this by fixed-point iteration. It starts from $\mu_{C,i}=1$ for all pairs, so that the first centres are ordinary medians, and alternates Eqs. (7) to (11) until no membership changes by more than $10^{-3}$ or ten rounds have passed. On the development corpus it stopped after 5 rounds. Each round costs $O(NK\log N)$ for the weighted quantiles, well under a second for 6,000 pairs. During training the procedure is repeated at every refresh with the two model-based features added; the iteration then starts again from $\mu_{C,i}=1$, so that the earlier result cannot lock in its own errors. Listing 1 shows the core of the computation.

```
Algorithm 1. Fuzzy feature adjustment (FFA)
Input:  feature matrix E (N x K), feature roles (global / local), breakpoints a < b < c
Output: memberships mu (N x 3) for clean, fuzzy, noisy; three-way decision
1:  mu_C <- 1; f_k <- 0.15 (bounded k) or max(0.02 (q99_k - q01_k), 1e-3)
2:  repeat (at most 10 rounds)
3:      m_k <- weighted median of E[:,k] with weights mu_C              Eq. (7)
4:      s_k <- max(1.4826 * weighted median |E[:,k] - m_k|, f_k)       Eq. (7)
5:      z <- max(0, (E - m) / s); G, D, B <- membership terms of z      Eq. (8)
6:      w_k <- 1 - normalized fuzzy entropy of (G, D, B)[:,k]; w <- w / max(w)   Eq. (9)
7:      mu_C, mu_F, mu_N <- weighted rule base, then normalize          Eqs. (10)-(11)
8:  until max change of mu < 1e-3
9:  decision <- argmax(mu_C, mu_F, mu_N)                                Eq. (12)
```

**Listing 1.** Fuzzy feature adjustment (NumPy).

```python
import numpy as np


def s_curve(x, a, b):
    """Zadeh S-function: 0 below a, 1 above b, quadratic in between."""
    m = 0.5 * (a + b)
    lo = 2 * ((x - a) / (b - a)) ** 2
    hi = 1 - 2 * ((x - b) / (b - a)) ** 2
    return np.where(x <= a, 0.0, np.where(x <= m, lo, np.where(x <= b, hi, 1.0)))


def wmedian(x, w):
    o = np.argsort(x)
    c = np.cumsum(w[o])
    return float(np.interp(0.5 * c[-1], c, x[o]))


def ffa(E, is_global, bounded, breaks=(2.0, 4.0, 8.0), rounds=10, tol=1e-3):
    """E: N x K features (larger = worse). Returns N x 3 memberships C, F, N."""
    a, b, c = breaks
    N, K = E.shape
    q01, q99 = np.quantile(E, [0.01, 0.99], axis=0)
    floor = np.where(bounded, 0.15, np.maximum(0.02 * (q99 - q01), 1e-3))
    mu_c, prev = np.ones(N), None
    for _ in range(rounds):
        cen = np.array([wmedian(E[:, k], mu_c) for k in range(K)])   # Eq. (7)
        mad = np.array([wmedian(np.abs(E[:, k] - cen[k]), mu_c) for k in range(K)])
        z = np.maximum(0.0, (E - cen) / np.maximum(1.4826 * mad, floor))
        G, B = 1 - s_curve(z, a, b), s_curve(z, b, c)          # Eq. (8)
        D = np.clip(1 - G - B, 0, 1)
        P = np.stack([G, D, B], 2).clip(1e-12, 1)
        H = -(P * np.log(P)).sum(2).mean(0) / np.log(3)        # Eq. (9)
        w = (1 - H) / (1 - H).max()
        clean = np.prod(np.clip(G, 1e-12, 1) ** w, 1)          # Eq. (10)
        noisy = 1 - np.prod((1 - B[:, is_global]) ** w[is_global], 1)
        eta = np.where(is_global, D, np.clip(D + B, 0, 1))     # Eq. (11)
        fuzzy = (1 - np.prod((1 - eta) ** w, 1)) * (1 - noisy)
        mu = np.stack([clean, fuzzy, noisy], 1)
        mu /= mu.sum(1, keepdims=True)
        if prev is not None and np.abs(mu - prev).max() < tol:
            break
        prev, mu_c = mu, mu[:, 0]
    return mu
```

## 5. Improving learning efficiency with fuzzy signal adjustment and improved semi-supervised learning

### 5.1 Pair-level adjustment

The memberships first decide how often a pair is seen. A labelled mini-batch is drawn with probabilities proportional to
$$\omega_i=\mu_{C,i}+\gamma\,\mu_{F,i},\qquad(13)$$
where $\gamma$ sets how much a deferred pair counts relative to an accepted one. We use $\gamma=1$, so that $\omega_i=1-\mu_{N,i}$: the pair level only keeps noise out, and the defects of a fuzzy pair, which are local, are handled word by word by the token trust of Section 5.2. Halving the deferred pairs as well ($\gamma=0.5$) penalizes them twice and discards the correct words that make up most of them; on the development corpus it lowered test BLEU by 0.6 points, and Section 7.5 repeats the comparison on a test corpus, where it is confounded with a larger share of pseudo pairs. Sampling in proportion to $\omega_i$ is equivalent in expectation to weighting the loss of every pair by $\omega_i$, but it spends no computation on pairs with weights near zero. During the first $W$ updates, before the teacher has been read for the first time, the weights are $\omega_i=\mu_{C,i}$, a clean-first warm-up that keeps the doubtful pairs away from a model that cannot yet judge them.

### 5.2 Token-level fuzzy signal adjustment

A fuzzy pair is mostly correct, so its target should not be trusted or distrusted as a whole. Each target word receives a trust value from two sources. The lexical support of word $y_{it}$ is the strength of its best explanation in the source sentence relative to the best translation of that source word,
$$\sigma_{it}=\max_{u\in x_i\cup\{\mathrm{NULL}\}}\frac{t_f(y_{it}\mid u)}{\max_{v}t_f(v\mid u)},\qquad(14)$$
and the teacher's evidence is the disagreement $\delta_{it}$ of Section 4.1. A word loses trust only where the teacher confidently prefers another word and the lexicon does not support the word, which is what a wrong term or an added phrase looks like; a correct rare word keeps its trust through its lexical support, and a synonym keeps it because the teacher's preference is weak. The trust of the word is scaled by the distrust of the pair,
$$g_{it}=1-\delta_{it}\,\big(1-\sigma_{it}\big),\qquad a_{it}=\mu_{C,i}+\big(1-\mu_{C,i}\big)\,g_{it},\qquad(15)$$
with $g_{it}=\sigma_{it}$ before the first refresh, when there is no teacher yet. The supervision signal of the word becomes a fuzzy label: the one-hot target is mixed with the uniform distribution $u$ over the vocabulary by a smoothing rate that grows as the trust falls, and the word's loss is weighted by its trust,
$$q_{it}=(1-\varepsilon_{it})\,\mathbf{1}[y_{it}]+\varepsilon_{it}\,u,\qquad \varepsilon_{it}=\varepsilon_0+(\varepsilon_1-\varepsilon_0)(1-a_{it}),\qquad(16)$$
$$\mathcal{L}_{\mathrm{lab}}=\frac{1}{T}\sum_{i\in\mathcal{B}_{\mathrm{lab}}}\ \sum_{t=1}^{|y_i|+1}a_{it}\ \mathrm{CE}\big(q_{it},\,p_\theta(\cdot\mid x_i,y_{i,<t})\big),\qquad(17)$$
where $\varepsilon_0=0.1$ is the usual label smoothing, $\varepsilon_1=0.3$, $T$ is the number of target tokens in the whole batch and the end-of-sentence token keeps $a=1$ and $\varepsilon=\varepsilon_0$. A clean pair ($\mu_C=1$) is trained exactly as in standard label-smoothed training, so the adjustment only acts where the corpus is in doubt.

### 5.3 Improved semi-supervised learning

The source sentence of a doubtful pair is a valid in-domain sentence even when its target is wrong. All pairs with $\mu_{C,i}<0.5$ form the unlabelled set $\mathcal{U}$, and at every refresh the teacher translates their sources by greedy decoding. The pseudo-target $\hat y_i$ comes with a confidence $\kappa_i$, the geometric mean of its token probabilities. Standard self-training would use all pseudo-targets, or those above a fixed threshold. The improved scheme differs in four ways.

First, the threshold follows the teacher. In the spirit of FreeMatch [9] and SoftMatch [10], the mean and variance of the confidences are tracked across refreshes,
$$\tau_r=\lambda\tau_{r-1}+(1-\lambda)\operatorname{mean}_{i\in\mathcal{U}}\kappa_i,\qquad \varsigma_r^2=\lambda\varsigma_{r-1}^2+(1-\lambda)\operatorname{var}_{i\in\mathcal{U}}\kappa_i,\qquad(18)$$
with $\lambda=0.5$ and $\tau_1$, $\varsigma_1^2$ set to the mean and variance at the first refresh, and a pseudo-target is gated softly: fully above the threshold and with a Gaussian decay below it,
$$\phi_i=\begin{cases}1, & \kappa_i\ge\tau_r,\\ \exp\!\big(-(\kappa_i-\tau_r)^2/(2\varsigma_r^2)\big), & \kappa_i<\tau_r.\end{cases}\qquad(19)$$
Second, the weight of a pseudo-target is the noisy membership of the original pair, $\nu_i=\mu_{N,i}\,\phi_i$. This turns the three-way decision into three training signals: an accepted pair is trained on its own target, a deferred pair on its own target under the token trust of Section 5.2, and a rejected pair only through the teacher's translation of its source. Giving pseudo-targets to the deferred pairs as well was worse on the development corpus: about 2,800 doubtful sources then supplied 38% of every mini-batch with targets of lower quality than the clean data, and test BLEU fell by 1.1 points (both runs with $\gamma=0.5$). Third, the pseudo-targets are refreshed every $R$ updates by the EMA teacher,
$$\bar\theta\leftarrow\rho\,\bar\theta+(1-\rho)\,\theta,\qquad(20)$$
with $\rho=0.995$, so that they improve with the model instead of freezing an early error. Fourth, following He et al. [6], the source of a pseudo pair is perturbed by dropping and blanking words with probability 0.1 each and by shuffling words within a distance of three. Labelled and pseudo-labelled pairs are drawn from one pool, in which a source contributes its own target with weight $\omega_i$ and its pseudo-target with weight $\nu_i$. The expected share of pseudo pairs in a mini-batch is therefore $\sum_i\nu_i/(\sum_i\omega_i+\sum_i\nu_i)$: it is large when much of the corpus is in doubt and the teacher is confident, and close to zero for a clean corpus, so no mixing ratio has to be tuned. The total loss is
$$\mathcal{L}=\mathcal{L}_{\mathrm{lab}}+\frac{1}{T}\sum_{i\in\mathcal{B}_{\mathrm{ps}}}\ \sum_{t=1}^{|\hat y_i|+1}\mathrm{CE}\big((1-\varepsilon_0)\mathbf{1}[\hat y_{it}]+\varepsilon_0 u,\ p_\theta(\cdot\mid\tilde x_i,\hat y_{i,<t})\big),\qquad(21)$$
where $\tilde x_i$ is the perturbed source and $\mathcal{B}_{\mathrm{ps}}$ the pseudo part of the batch.

### 5.4 Training procedure and cost

Algorithm 2 puts the parts together. The first refresh happens after the warm-up of $W$ updates, the next ones every $R$ updates. A refresh runs the teacher over all $N$ pairs once with teacher forcing and decodes the $|\mathcal{U}|$ doubtful sources greedily; with a cached decoder the cost is about that of $(N+|\mathcal{U}|\bar n)/n_b$ forward passes, where $\bar n$ is the mean target length and $n_b$ the batch size, and on our hardware it took 11 s against 286 s for the $R$ training updates between two refreshes. Listing 2 shows the loss of Eqs. (16), (17) and (21) and the soft threshold of Eqs. (18) and (19).

```
Algorithm 2. Training with fuzzy signal adjustment and improved semi-supervised learning
Input:  corpus D, static features E, budget M, warm-up W, refresh period R
Output: translation model theta
1:  mu <- FFA(E)  (Algorithm 1); omega_i <- mu_C,i; a_it from sigma_it, Eq. (15)
2:  initialise theta; theta_bar <- theta; U <- empty
3:  for s = 1 .. M:
4:      if s in {W, W + R, W + 2R, ...} and s <= M - R/2:              refresh
5:          delta_it <- disagreement of theta_bar with every target word     Eq. (6)
6:          mu <- FFA([E, e6, e7])                                      Eqs. (6)-(12)
7:          omega_i <- mu_C,i + gamma mu_F,i; a_it, eps_it              Eqs. (13)-(16)
8:          U <- {i : mu_C,i < 0.5}; y_hat_i, kappa_i <- greedy decoding by theta_bar
9:          update tau, varsigma; nu_i <- mu_N,i phi_i                  Eqs. (18)-(19)
10:     draw n_b items: pair i with weight omega_i, pseudo pair i with weight nu_i
11:     perturb the pseudo sources; loss L, Eq. (21); Adam step on theta
12:     theta_bar <- rho theta_bar + (1 - rho) theta                    Eq. (20)
```

**Listing 2.** Fuzzy-signal loss and soft adaptive threshold (PyTorch).

```python
import numpy as np
import torch.nn.functional as F


def token_trust(mu_c, support, disagree=None):
    """Eq. (15) for one pair; support and disagree hold one value per target word."""
    g = support if disagree is None else 1.0 - disagree * (1.0 - support)
    return mu_c + (1.0 - mu_c) * g


def fuzzy_signal_loss(logits, tout, trust, eps0=0.1, eps1=0.3, pad=0):
    """Eqs. (16), (17) and (21): logits B x T x V, tout B x T, trust B x T in [0, 1].
    Pseudo pairs and end-of-sentence tokens enter with trust 1."""
    logp = F.log_softmax(logits, -1)
    nll = -logp.gather(-1, tout.unsqueeze(-1)).squeeze(-1)
    eps = eps0 + (eps1 - eps0) * (1.0 - trust)
    ce = (1.0 - eps) * nll - eps * logp.mean(-1)
    mask = tout.ne(pad).float()
    return (trust * ce * mask).sum() / mask.sum()


class SoftThreshold:
    """Eqs. (18) and (19): self-adaptive soft gate for pseudo-targets."""

    def __init__(self, lam=0.5):
        self.lam, self.tau, self.var = lam, None, None

    def weights(self, conf, mu_n):
        m, v = float(conf.mean()), float(conf.var())
        if self.tau is None:
            self.tau, self.var = m, v
        else:
            self.tau = self.lam * self.tau + (1 - self.lam) * m
            self.var = self.lam * self.var + (1 - self.lam) * v
        gap = np.minimum(conf - self.tau, 0.0)
        gate = np.exp(-gap ** 2 / (2 * max(self.var, 1e-6)))
        return mu_n * gate
```

## 6. Implementation and experimental setup

### 6.1 Implementation

Both methods were implemented in a toolkit of about 2,700 lines of Python built on NumPy, scikit-learn and PyTorch, in four parts. The corpus part, about 1,700 lines with its lexicon, generates the calibrated corpus of Section 6.2. The identification part trains IBM model 1 in both directions with vectorized expectation maximization, computes Eqs. (1) to (5) and (14) and implements Algorithm 1 and the baseline detectors; for 6,000 pairs the static features and Algorithm 1 take about 1.5 s. The model part holds the Transformer and its cached greedy decoder, and the training part implements the Transformer, the cached greedy decoder, the sampler of Eq. (13), the loss of Eqs. (16), (17) and (21), the EMA teacher, the refresh of Algorithm 2 and the evaluation with sacreBLEU; every system compared in Section 7 is a configuration of this part, so all systems share the model, the optimizer, the data pipeline and the decoder. The target vocabulary, shared by all systems, also contains the words that occur only in the reference translations, so that Oracle-gold can be trained; the other systems never see these words as targets. Runs are described by a seed and a configuration and write a JSON log of the learning curve, the class shares and identification scores at every refresh, the full memberships at the first and last refresh and the time spent in each phase.

The translation model is a pre-norm Transformer [1] with two encoder and two decoder layers, model width 128, four attention heads, feed-forward width 512 and dropout 0.1, about 1.2 million parameters with tied target embeddings. It is deliberately small: a domain model of this size trains on a CPU, which is the hardware a small language-service team usually has. Training uses Adam with $(\beta_1,\beta_2)=(0.9,0.98)$, a peak learning rate of $10^{-3}$ with 400 warm-up updates and inverse square-root decay, gradient clipping at 1.0, label smoothing $\varepsilon_0=0.1$ and mini-batches of 64 sentence pairs, for a budget of $M=$ 3,000 updates. Translations are produced by greedy decoding. All experiments ran on a desktop computer with a six-core AMD Ryzen 5 3600 processor and 64 GB of memory, without a GPU, six runs at a time with two threads each; the times in Section 7.6 come from a separate run on an otherwise idle machine.

### 6.2 Calibrated corpus

Measuring identification requires knowing which pairs are defective, which no real web-mined corpus provides. The experiments therefore use a calibrated synthetic corpus of cross-border e-commerce and logistics messages whose labels are known by construction. A synchronous grammar generates a Chinese sentence and its reference English translation from one semantic frame. It has 14 frame types: simple clauses with five tense and aspect forms, negation and questions, the 把 and 被 constructions, relative clauses, requests, prices, weights, stock reports, conditionals, causal clauses, coordination, two-clause messages and customs notices. The lexicon holds 150 products with their measure words, 36 attributes, 18 colours, 80 Chinese and foreign cities, 10 kinds of facility, 30 surnames and 61 verbs, each drawn with Zipf-distributed frequencies from a ranking that changes with the seed. Names give the corpus the long tail of real trade text. Each seed has an inventory of 1,200 two-character brand names built from 108 characters, used for companies, flagship stores and branded products, and person names combine a surname with one or two of 95 given-name characters. Names are segmented into characters on the Chinese side and romanised into pinyin syllables on the English side, so that a translation model has to learn the transliteration of each character from the data. The grammar reproduces the reorderings that make Chinese-English translation hard, such as time and place adverbials before the verb, pre-nominal relative clauses, measure words, dates and the agreement of English verbs and articles, and five frequent entries have two acceptable English translations. Fuzzy pairs are made by realizing a perturbed frame on the English side only, so that the English stays grammatical except for literal word order; noisy pairs pair a source with an unrelated or unusable target. The proportions of Table 2 were set by us: 55% clean, 30% fuzzy and 15% noisy, drawn as 6% for each fuzzy type and 3% to 5% for each noisy type, with a sentence that cannot carry the drawn defect redrawn within the same class, which is why the realised shares in Table 2 differ slightly. For comparison, a manual audit of the raw ParaCrawl German-English corpus found only 23% of the pairs acceptable, 41% misaligned and 4% untranslated [2], so our corpora lie between curated translation memories and raw web crawls. Section 7.5 varies the proportions. Each seed draws a new lexicon ranking, a new brand inventory and a new corpus of 6,000 training pairs, 500 development pairs and 2,000 test pairs; development and test sentences are clean and never occur as training sources. On average 38% of the pairs contain a romanised name, and 19% of the names in a test set never occur in its training corpus, so they can only be translated character by character. The corpus was revised once. A first version of the grammar, without names and with 16,000 pairs, was too easy: on the development corpus a model trained on its clean pairs alone reached 96.2 BLEU, Raw reached 94.9, and a pilot of an early version of the proposed method reached 92.5. We then added the names and the two-clause frame and fixed the size of the training corpus from a probe with the oracles and the two simplest systems only, before the proposed method was run on the revised grammar. With 16,000 pairs, discarding the defective pairs lost only 0.5 BLEU against training on their correct targets, so little was left to gain over filtering; with 6,000 pairs this gap was 2.7 BLEU and the defects cost Raw 5.6 BLEU, which is the situation of a small team with a domain corpus that this study addresses.

Table 2. Composition of the training corpora (means over the five reported corpora).

| Pair type | Class | Pairs | Share (%) |
|--------------------------|----------|--------:|----------:|
| Clean | clean | 3,299 | 55.0 |
| Under-translation | fuzzy | 330 | 5.5 |
| Over-translation | fuzzy | 461 | 7.7 |
| Wrong term | fuzzy | 458 | 7.6 |
| Wrong number or name | fuzzy | 312 | 5.2 |
| Literal word order | fuzzy | 240 | 4.0 |
| Misaligned | noisy | 329 | 5.5 |
| Neighbouring sentence | noisy | 160 | 2.7 |
| Untranslated | noisy | 203 | 3.4 |
| Fragment | noisy | 209 | 3.5 |
| **All fuzzy** |  | **1,800** | **30.0** |
| **All noisy** |  | **901** | **15.0** |

### 6.3 Compared systems

All systems use the same model, budget and batch size. Raw trains on all pairs as they are. Filter removes the pairs flagged by common cleaning rules (fewer than three words, a length ratio outside [0.45, 2.2], Chinese characters in more than 30% of the target words, a number mismatch, or identical sides) and the pairs that a two-component Gaussian mixture on the adequacy features $e_2$ and $e_3$ assigns to the worse component, in the style of the score-and-cut filters of Section 2.1. Weighting keeps all pairs but samples them in proportion to the clean posterior of the same mixture, set to zero for pairs flagged by the rules, which is the sampling form of instance weighting [14]. Filter+NST adds noisy self-training [6] to Filter: from update $W$ on, the sources of the removed pairs receive pseudo-targets from the current model every $R$ updates, all with equal weight, and their sources are perturbed as in Section 5.3. Loss-GMM+NST follows the division idea of DivideMix [20]: it trains on all pairs for $W$ updates, then at every refresh fits a two-component Gaussian mixture to the per-pair loss, samples labelled pairs in proportion to the clean posterior and applies noisy self-training to the pairs whose posterior is below 0.5. The proposed method is denoted FFA-FSA-ISSL. Two oracles serve as references: Oracle-clean trains only on the pairs that are clean by construction, which is what a filter with a perfect detector would keep, and Oracle-gold trains on all 6,000 sources with their reference translations, as if the corpus had no defects at all. Unless stated otherwise $W=1000$, $R=750$, $\gamma=1$, $(a,b,c)=(2,4,8)$, $\varepsilon_1=0.3$, $\lambda=0.5$ and $\rho=0.995$. The values of $W$, $R$, $\varepsilon_1$, $\lambda$ and $\rho$ were set before the experiments and not varied; the teacher features, the floors, the scope of the pseudo-targets and $\gamma$ were chosen on a development corpus (seed 100) that is not part of the reported results.

### 6.4 Measures

Identification is scored against the construction labels by the precision, recall and F1 of each class, their macro average and the share of each defect type assigned to each class. Translation quality is measured on the 2,000 test pairs by case-sensitive BLEU [26] and chrF [27] computed with sacreBLEU after detokenization. Learning efficiency is measured on the development set every 250 updates: the mean BLEU over all evaluation points, the number of updates a system needs to reach the final development BLEU of Raw, taken as the mean of its last three evaluation points so that a single noisy evaluation does not set the target, and the wall-clock time this takes. An error analysis counts, over content words, the share of reference words missing from the output (omission), the share of output words not in the reference (addition), the share of outputs containing Chinese words (copying), the share of sentences with numbers whose numbers are all correct and the share of romanised names translated exactly. The eight systems were run on the five corpora (seeds 101 to 105), the ablation on corpora 101 and 102 and the sensitivity study on corpus 101, which has the median share of defective pairs of the five; tables report means and standard deviations, and differences between systems are paired by corpus.

## 7. Results

### 7.1 Identification of fuzzy data

Table 3 scores the detectors against the construction labels. The cleaning rules combined with a two-component mixture on the adequacy features, which is the detector inside Filter, separate the noisy pairs well, with an F1 of 0.87 for the noisy class, but by design they cannot name a fuzzy pair, so their macro-F1 over the three classes is 0.56. Three-component mixtures, on the adequacy features before training or on the per-pair loss after 1,000 updates, do produce a middle class; the loss-based one finds the most fuzzy pairs among the baselines, with a fuzzy F1 of 0.63, but it also puts 41% of the clean pairs outside the clean class, because a pair that the young model has not yet learned has a high loss whether or not it is correct. Fuzzy feature adjustment with the five static features is on a par with the three-component lexical mixture (macro-F1 0.66 against 0.66) and keeps 99% of the clean pairs in the clean class, which is what the clean-first warm-up needs. The teacher features change the picture: after the first refresh the macro-F1 rises to 0.86, and after the last to 0.88, with a fuzzy F1 of 0.81, 18 points above the best baseline. Over the three refreshes it went 0.86, 0.89, 0.88, so most of the gain comes with the first reading of the teacher and the identification then holds.

Table 3. Identification against the construction labels (F1 of each class, macro F1 and the precision and recall of non-clean pairs; means over the five corpora; two-way detectors have no fuzzy class).

| Detector | Classes | When | F1 clean | F1 fuzzy | F1 noisy | Macro F1 | P non-clean | R non-clean |
|--------------------------|---------|-------------|------:|------:|------:|------:|-------:|-------:|
| Rules + lexical GMM (Filter) | two-way | before training | 0.806 | – | 0.871 | 0.559 | 0.987 | 0.420 |
| Lexical GMM, three components | three-way | before training | 0.803 | 0.241 | 0.923 | 0.656 | 0.950 | 0.435 |
| Loss GMM (as in DivideMix) | two-way | update 1,000 | 0.794 | – | 0.781 | 0.525 | 0.936 | 0.407 |
| Loss GMM, three components | three-way | update 1,000 | 0.711 | 0.627 | 0.818 | 0.718 | 0.650 | 0.915 |
| FFA, static features | three-way | before training | 0.817 | 0.272 | 0.891 | 0.660 | 0.969 | 0.474 |
| FFA with teacher features | three-way | update 1,000 | 0.891 | 0.766 | 0.919 | 0.859 | 0.861 | 0.878 |
| FFA with teacher features | three-way | update 2,500 | 0.924 | 0.807 | 0.918 | 0.883 | 0.935 | 0.870 |

Fig. 2 shows why. On the target adequacy $e_3$ the clean and fuzzy pairs overlap almost completely, since a fuzzy pair differs from its reference in one word or one constituent, and only the noisy pairs stand apart; the membership functions place the doubtful zone between the two groups. The peak disagreement $e_7$ of the teacher at the last refresh separates the classes much better: for 88% of the clean pairs the teacher's first choice is the target word at every position, so that $e_7=0$, while 73% of the fuzzy pairs contain a word on which the teacher prefers another word by a margin of more than 0.6. The adjustment of Algorithm 1 converged in 5.7 rounds on average, and the entropy weights stayed between 0.78 and 1, so that no feature was switched off. The work is done by the rule base, the robust centres and scales of $e_1$ to $e_3$ and the floor of the bounded features, which in Fig. 2(b) puts the start of the doubtful zone at a disagreement of 0.3 and the peak of the doubtful term at 0.6.

![](figures/fig2_memberships.png)

Fig. 2. Distributions of two features on the reported corpus (seed 101) at the last refresh, by construction label, with the good (solid), doubtful (dashed) and bad (dotted) membership functions that fuzzy feature adjustment fitted to them. (a) Target adequacy $e_3$. (b) Peak disagreement of the teacher $e_7$, on a logarithmic count scale.

Fig. 3 breaks the decisions down by defect type. The detector of Filter rejects the noisy types and lets 87% of the fuzzy pairs through as clean. With the teacher features, fuzzy feature adjustment no longer accepts 92% of the over-translations, 89% of the wrong terms and 85% of the wrong numbers and names, which are the defects of a single word or phrase; most of these are deferred rather than rejected, for example 83% and 8% of the over-translations. Under-translation and literal word order are harder: 44% and 28% of them are still accepted as clean, because a missing time adverbial leaves every remaining word correct and a constituent in the Chinese order leaves the words themselves supported by the lexicon. Fig. 5(a) follows the identification over the refreshes. The share of clean pairs that are not accepted rises to 12% at the first refresh and falls to 5% by the last. At the first refresh the young teacher is often confidently wrong: on the reported corpus the 399 clean pairs it did not accept have a median peak disagreement of 0.59, 88% of them above the start of the doubtful zone, and 50% of them contain a romanised name, against 37% of all clean pairs. Over the same refreshes the macro-F1 of the loss-based mixture falls from 0.72 at the first refresh to 0.60 at the last, as the model whose losses it reads begins to fit the defective pairs it is trained on.

![](figures/fig3_identification.png)

Fig. 3. Classes assigned to the pairs of each type (means over the five corpora). From top to bottom: the detector of Filter, the three-component loss mixture at update 1000, fuzzy feature adjustment before training, and fuzzy feature adjustment with the teacher features at update 2500.

### 7.2 Translation quality and learning efficiency

Table 4 lists the test scores of the eight systems and two measures of learning efficiency taken from the development curves of Fig. 4. The defects cost the model trained on the raw corpus 5.7 BLEU against Oracle-gold, and its development BLEU was still rising in the last quarter of the budget, by 0.8 points between updates 2,250 and 3,000. Filtering, weighting and the proposed method all helped: they ended 2.7, 2.9 and 2.4 points above Raw, and they reached the final development BLEU of Raw after 1,600, 1,600 and 1,850 updates on average, while Raw itself first reached that level after 2,800. Self-training on the removed or doubtful sources did not help. Filter+NST ended 0.8 points below Filter, lower on all five corpora, and Loss-GMM+NST, which first trains on all pairs to read their losses, was no better than Raw.

Table 4. Translation quality and learning efficiency (test BLEU and chrF as means ± standard deviations over the five corpora; mean development BLEU over the twelve evaluation points; updates needed to reach the final development BLEU of Raw, taken as the mean of its last three evaluation points).

| System | Test BLEU | Test chrF | Mean dev BLEU | Updates to Raw final |
|----------------------|----------:|----------:|--------:|----------:|
| Raw | 88.2 ± 0.5 | 93.4 ± 0.3 | 73.9 | 2,800 |
| Filter | 90.9 ± 0.4 | 95.2 ± 0.2 | 78.2 | 1,600 |
| Weighting | 91.1 ± 0.5 | 95.3 ± 0.3 | 78.2 | 1,600 |
| Filter+NST | 90.1 ± 0.4 | 94.7 ± 0.2 | 77.6 | 2,000 |
| Loss-GMM+NST | 88.1 ± 0.7 | 93.6 ± 0.4 | 73.9 | 2,650 |
| FFA-FSA-ISSL (ours) | 90.6 ± 0.5 | 95.2 ± 0.2 | 77.8 | 1,850 |
| Oracle-clean | 91.0 ± 0.6 | 95.3 ± 0.3 | 78.6 | 1,600 |
| Oracle-gold | 93.9 ± 0.3 | 97.0 ± 0.2 | 81.1 | 1,300 |

The proposed method ended at 90.6 BLEU, 0.5 points above Filter+NST, ahead of it on every corpus but by as little as 0.1 on one, and 2.5 points above Loss-GMM+NST. It ended slightly below Filter (90.9) and Weighting (91.1), by 0.3 and 0.5 points, and it was below each of them on four of the five corpora. The differences are not significant in a paired t-test over five corpora (p = 0.21 and 0.17), but they point the same way on most corpora, and the method was also the least efficient of the three: it needed 62% of the budget to reach the final quality of Raw, against 53% for Filter and 53% for Weighting, and its mean development BLEU was below Filter's on five corpora and below Weighting's on five. None of the systems came close to Oracle-gold, which shows how much the defective pairs would be worth if their targets were correct. Fig. 4 shows the curves. The proposed method trailed Filter by a few tenths of a point through most of the budget: by 0.4 at update 750, during the clean-first warm-up, in which the token trust of the lexical support already discounts some correct words, by 0.8 at update 1,750, after the deferred pairs and the first pseudo-targets had entered, and by 0.1 at the end.

![](figures/fig4_curves.png)

Fig. 4. Development BLEU during training, means over the five corpora; the bands show the range over corpora for Raw, Filter and the proposed method. (a) Whole budget. (b) From update 1,500 on.

Fig. 5(b) follows the pseudo-targets of the proposed method, decoded by the EMA teacher for the 2,640 sources with $\mu_C<0.5$ at each refresh. Their quality against the hidden references improved from 80.8 BLEU at the first refresh to 91.9 at the last, and the soft threshold and the noisy memberships kept them at 14% of a mini-batch. They remained worse than the references, and every pseudo pair takes the place of a real one in the fixed budget.

![](figures/fig5_refresh.png)

Fig. 5. Behaviour of the proposed method over the refreshes (means over the five corpora). (a) Identification: macro F1, F1 of the fuzzy class and share of clean pairs not accepted, with the macro F1 of the three-component loss mixture for comparison. (b) BLEU of the pseudo-targets against the references of their sources (band: range over corpora) and share of pseudo pairs in a mini-batch.

### 7.3 Error analysis

Table 5 counts the errors of the test translations. Filter, Weighting and the proposed method reduced both the content words that the translation omitted and those it added, against Raw, and the two self-training baselines added more words than these three systems, a sign that the teacher's errors were learned back. Hardly any output contained Chinese words, at most 0.2% on any corpus. Khayrallah and Koehn found untranslated targets harmful already at the smallest amount they added, 5% of the clean corpus, where the BLEU of their neural model fell from 27.2 to 17.6 and the model learned to copy [2]; our corpora contain untranslated pairs at 6.1% of their clean part, yet no model learned to copy. One possible reason is that our model keeps separate source and target embeddings, so that copying is not an identity mapping it can pick up from a few hundred pairs, but we did not test this.

Table 5. Errors of the test translations (content words omitted from or added to the reference, sentences with all numbers right, romanised names right over corpora 102 to 105, outputs with Chinese words; percentages, means over the corpora).

| System | Omitted | Added | Numbers right | Names right | Copied |
|----------------------|-------:|-------:|--------:|--------:|-------:|
| Raw | 9.8 | 9.0 | 65.8 | 69.7 | 0.1 |
| Filter | 7.6 | 7.2 | 74.1 | 75.9 | 0.0 |
| Weighting | 7.5 | 6.9 | 74.1 | 76.3 | 0.0 |
| Filter+NST | 8.2 | 8.6 | 70.5 | 72.7 | 0.0 |
| Loss-GMM+NST | 9.5 | 10.6 | 63.8 | 68.7 | 0.0 |
| FFA-FSA-ISSL (ours) | 7.9 | 7.4 | 70.1 | 74.3 | 0.0 |
| Oracle-clean | 7.9 | 7.3 | 71.7 | 72.5 | 0.0 |
| Oracle-gold | 5.3 | 5.2 | 81.6 | 81.6 | 0.0 |

Numbers did not follow BLEU. The share of sentences whose numbers were all correct was 70% for the proposed method, against 74% for Filter and 74% for Weighting, and the method was below Filter on four of the five corpora. Most pairs with a wrong number or name are deferred, 85% at the last refresh, so they stay in training at nearly full weight, and the token trust does not catch a wrong digit that occurs elsewhere in the source; Filter's rules drop every pair whose numbers disagree. Since a wrong price or date is the kind of error that costs a trader money, this is the clearest case in which the graded treatment did harm. Romanised names, the long tail of the corpus, were translated correctly 74.3% of the time by the proposed method, against 75.9% for Filter, 76.3% for Weighting, 72.7% for Filter+NST and 81.6% for Oracle-gold (Fig. 6).

![](figures/fig6_errors.png)

Fig. 6. Errors of the test translations (means over the five corpora; names over corpora 102 to 105).

### 7.4 Ablation study

Table 6 and Fig. 7 remove one part of the method at a time on corpora 101 and 102. These corpora were chosen before the runs, but they turned out to be the two on which the method did best against Filter (ranks 1 and 2 of five), so the ablation shows the contribution of each part under favourable conditions. The two-way variant was by far the worst. It merges the deferred pairs into the rejected ones, so that they lose their own targets and enter training only through pseudo-targets, which then made up 47% of a mini-batch, and test BLEU fell by 3.8 points, below that of Raw on the same corpora. The cause is the flood of pseudo-targets, not the loss of the fuzzy targets: Oracle-clean, which drops the fuzzy pairs altogether, scored 91.2 on these corpora against 91.2 for the full method. Removing the teacher features changed BLEU by −0.4 and removing the token-level adjustment by −0.4. Removing the adjustment of the membership functions, which then keep the centres and scales of the whole corpus and equal weights, changed it by −0.5 on average, −0.9 on corpus 101 but 0.0 on corpus 102, while the macro-F1 fell from 0.88 to 0.81. Without the soft adaptive threshold, every pseudo-target counts with its noisy membership alone, and BLEU changed by −0.6. Without pseudo-targets at all, however, BLEU changed by +0.3, and the share of correctly translated names rose from 75.4% to 78.2%. The improved semi-supervised learning therefore limits the harm that self-training does, compared with an ungated stream, but on these corpora it did not add to the result. With one run per corpus, differences of a few tenths of a point are within the variation between runs.

Table 6. Ablation on corpora 101 and 102 (mean test BLEU and its change against the full method, computed from the rounded means; macro F1 of the identification at the last refresh; mean share of pseudo pairs in a mini-batch).

| Variant | Test BLEU | Change | Macro F1 | Pseudo share (%) |
|----------------------------------------|--------:|-------:|--------:|---------:|
| Full method (FFA-FSA-ISSL) | 91.2 | – | 0.879 | 13.2 |
| Without membership adjustment (one pass, equal weights) | 90.7 | −0.5 | 0.808 | 8.8 |
| Without teacher features in the identification | 90.8 | −0.4 | 0.659 | 12.8 |
| Two-way instead of three-way partition | 87.4 | −3.8 | 0.444 | 46.5 |
| Without token-level signal adjustment | 90.8 | −0.4 | 0.869 | 13.1 |
| Without pseudo-targets | 91.5 | +0.3 | 0.872 | 0.0 |
| Pseudo-targets without the soft adaptive threshold | 90.6 | −0.6 | 0.881 | 14.4 |

![](figures/fig7_ablation.png)

Fig. 7. Change of test BLEU when one part of the method is removed (bars: change of the mean over corpora 101 and 102; dots: the two corpora).

### 7.5 Sensitivity

Fig. 8 varies the share of defective pairs and two parameters of the method. Panel (a) scales the fuzzy and noisy rates of Table 2 together, keeping their mix; the 65% setting was run on corpora 101 to 103, compared with the main runs of the same corpora at 45%, and the 25% setting on corpus 101 only. Training on the raw corpus degraded steeply as the defects grew: on corpora 101 to 103 it lost 4.0 BLEU between 45% and 65%, ending at 84.4, while Filter ended at 88.8 and the proposed method at 89.0. On these corpora the difference between the method and Filter was −0.2 points at 45% and +0.2 at 65%; corpus by corpus it went from +0.2, 0.0 and −0.7 to +0.7, +0.3 and −0.6, so that at 65% the method led Filter on two of the three. The difference rose on all three corpora, by 0.1 to 0.5 points, which suggests that the graded treatment gains ground as defects become frequent; but a mean margin of 0.2 point over three corpora is within the variation between runs, and the method still trailed Filter on one of them. Its identification held up, with a macro-F1 of 0.84 at 65% against 0.51 for the detector of Filter, which still kept 4,450 of the 6,000 pairs. On corpus 101 at 25% the three systems reached 91.0, 92.2 and 92.2 BLEU.

Panel (b) moves the breakpoints of the membership functions on corpus 101. Narrower breakpoints, (1.5, 3, 6), accepted fewer pairs at the last refresh, 51% against 59% with the default, and gave 90.7 BLEU with a macro-F1 of 0.83; wider ones, (3, 6, 12), accepted 65% and gave 90.3 BLEU with a macro-F1 of 0.70; the default gave 91.0 and 0.88. Panel (c) varies the weight $\gamma$ of the deferred pairs in Eq. (13): halving it gave 90.8 BLEU and quartering it 90.6, against 91.0 for $\gamma=1$. These differences are small for single runs, and they are confounded: a smaller $\gamma$ shrinks the labelled part of the pool but not the pseudo part, so the share of pseudo pairs rose from 13% to 16% and 18%, and the ablation of Section 7.4 found pseudo pairs harmful. The comparison therefore cannot show whether down-weighting a deferred pair as a whole discards useful words, only that it did not help.

![](figures/fig8_sensitivity.png)

Fig. 8. Sensitivity. (a) Test BLEU against the share of defective pairs: means over corpora 101 to 103 at 45% and 65% (dots: single corpora) and corpus 101 at 25%. (b) Breakpoints $(a,b,c)$ of the membership functions and (c) weight $\gamma$ of deferred pairs, one run each on corpus 101. The default settings are marked in red.

### 7.6 Cost

Table 7 gives the cost of each system, measured in a separate run on an otherwise idle machine with two threads per run, as in the experiments. The six systems needed between 350 and 407 ms per update. All of them do the same work per update apart from the token weights of the proposed method, so differences of this size reflect the measurement as much as the systems: the first timing runs of Raw and Filter, made right after the main experiments, were 21% slower than their repeats on the cooled machine, which are the values reported. A refresh of the proposed method, with its teacher-forced pass over all pairs, the adjustment of the memberships and the decoding of the doubtful sources, took 11 s, as long as about 29 updates. With these unit costs a whole run of 3,000 updates comes to about 20 min for the proposed method, 18 min for Filter and 20 min for Raw, and the proposed method reaches the final quality of Raw after about 12.1 min, against 9.6 min for Filter and 19.0 min for Raw itself.

Table 7. Cost on an otherwise idle machine with two threads per run (time per update, detection before training, one refresh, a whole run of 3,000 updates, and the time to reach the final development BLEU of Raw, averaged over the corpora that reached it).

| System | ms per update | Detection (s) | Refresh (s) | Run (min) | To Raw final (min) |
|--------------------|--------:|--------:|--------:|--------:|----------:|
| Raw | 406.5 | – | – | 20.3 | 19.0 |
| Filter | 357.8 | 2.1 | – | 17.9 | 9.6 |
| Weighting | 369.8 | 4.0 | – | 18.6 | 9.9 |
| Filter+NST | 349.9 | 2.0 | 2.5 | 17.6 | 11.8 |
| Loss-GMM+NST | 377.0 | – | 9.5 | 19.3 | 17.1 |
| FFA-FSA-ISSL (ours) | 380.9 | 1.5 | 11.1 | 19.6 | 12.1 |

## 8. Discussion

### 8.1 What the method achieves and what it does not

The study set out to raise the learning efficiency of a translation model by identifying fuzzy data in its parallel corpus and adjusting the training signal accordingly, and the results separate the two halves of that aim. The identification works. With the teacher features, fuzzy feature adjustment names the fuzzy pairs far better than score-and-cut filtering or mixture models on adequacy scores or on the training loss, with a macro-F1 of 0.88 against at most 0.72, and it needs no labelled pairs of the corpus at hand, although its features and floors were chosen on a labelled development corpus. It gains most at the first reading of the teacher and then holds, while the loss-based alternative degrades, and its errors lie where they are expected, on defects that leave every remaining word correct.

The training method did not deliver the efficiency gain it was designed for. Against training on the raw corpus it improved both quality and efficiency, and it did better than two self-training baselines, but it ended slightly below filtering and weighting on most corpora and needed more updates than either to reach the quality of Raw. Three observations explain this. First, in these corpora the fuzzy pairs are worth little either way. Weighting keeps most of them, at a mean sampling weight of 0.85 against 0.99 for clean pairs, with all their defects, and it ended level with Oracle-clean, which drops them; Filter even beat Oracle-clean on two of the five corpora. With little to gain from the fuzzy pairs, a better treatment of them cannot gain much. Second, pseudo-targets compete with real pairs for a fixed budget of updates: the method did 0.3 points better without them in the ablation, both self-training baselines lost to Filter on every corpus, and the two-way ablation shows how harmful pseudo-targets become when they fill half of a mini-batch. The teacher's translations add little that the corpus does not already contain, and they carry the teacher's own errors, as the lower name accuracy of the self-training baselines shows. Third, the graded treatment keeps in training some defects that a filter drops, and for numbers this did harm: the method kept 85% of the wrong-number pairs as deferred pairs at nearly full weight and translated fewer sentences with all numbers right than Filter.

The ablation also points to a simpler configuration. Without pseudo-targets the method ended at 91.5 BLEU on corpora 101 and 102, against 91.1 for Filter and 91.1 for Weighting on the same corpora. Two corpora, chosen before the runs but favourable to the method, are too few to claim a difference, and this variant was not part of the planned comparison, so it is a hypothesis for further work rather than a finding.

Where defects are frequent the picture shifts a little. With 65% defective pairs the method led Filter on two of three corpora, and its difference to Filter rose on all three compared with 45%, but the mean margin of 0.2 point is within the variation between runs. Whether the graded treatment pays off at the much higher defect rates of raw web crawls remains to be shown.

For a team that trains a domain model, the evidence suggests the following. Fuzzy feature adjustment is worth running as a tool for grading a mined corpus: it separates clean, fuzzy and noisy pairs well, and its deferred pairs, ordered by peak disagreement, form a review queue. For training at moderate defect rates, a plain filter or a weighting by a lexical adequacy score is as good as the proposed method and cheaper, pairs whose numbers disagree should be rejected rather than deferred, and self-training on the doubtful sources should be kept only where it helps on held-out data.

### 8.2 Deployment

The method needs nothing beyond the parallel corpus at run time: no trusted seed set, no pretrained model and no external dictionary, although its features and floors were chosen on a labelled development corpus. Its static part, IBM model 1 in both directions and Algorithm 1, took 1.5 s for 6,000 pairs. Each round of Algorithm 1 costs $O(NK\log N)$, and the lexical tables of IBM model 1 grow with the product of the two vocabularies, so a corpus with a vocabulary of tens of thousands of words would need sparse tables, which our implementation does not have. The output is useful on its own. The pairs rejected as noisy can be dropped or kept as monolingual material, and the pairs deferred as fuzzy, about 1,600 or 27% of a corpus here, can be handed to a post-editor ordered by their peak disagreement, which points to the doubtful word; this is a long list, but a shorter one than the whole corpus, and the deferred pairs with a number mismatch could go first, given the error analysis of Section 7.3. The training part adds one teacher pass and one decoding pass over the doubtful sources per refresh; with the unit costs of Table 7, a whole training run comes to about 20 min on a six-core desktop processor, against 18 min for Filter.

### 8.3 Limitations and threats to validity

The evaluation rests on a synthetic corpus, which is both its strength and its main limitation. Labels known by construction make identification measurable, but the defects are produced by rules, and real corpora contain defects the grammar does not, such as paraphrases that are correct but loose, pairs aligned across sentence boundaries, mixed-language segments and machine-translated text with its own systematic errors. The grammar is also more regular than real language, which is why every system reaches BLEU scores in the high 80s and low 90s; the differences between systems, not the absolute levels, carry the findings. The corpus size was chosen so that the clean part alone is not enough. Section 6.2 showed that with 16,000 pairs of this grammar the clean part alone came within 0.5 BLEU of a defect-free corpus, so that the defective pairs had little left to offer; on a larger or easier corpus the gains of any treatment of defective pairs shrink accordingly.

Several design choices were made on one development corpus after pilot runs: the disagreement features, the floor of the bounded features, the restriction of pseudo-targets to rejected pairs and the weight of deferred pairs. The reported corpora were not used for these decisions, but a different development corpus might have led to different choices. The model is small, the budget is 3,000 updates and translations are greedy, all to keep the experiment within the reach of a CPU; larger models fit noisy targets more easily, which may raise the value of identification, and pretrained or large language models change the starting point altogether. Finally, five corpora give a usable but limited estimate of the spread, and differences of a few tenths of a BLEU point between the strongest systems should be read with that in mind.

## 9. Conclusion

This paper studied how to identify fuzzy data inside a Chinese-English parallel corpus and how to use the identification, together with semi-supervised learning, to train a translation model efficiently. Fuzzy feature adjustment describes each pair by five static features and two features read from an EMA teacher, fuzzifies them with membership functions anchored to the clean core of the corpus, weights them by fuzzy entropy and combines them in a weighted rule base into clean, fuzzy and noisy memberships, which are re-adjusted at every refresh of the teacher. The training method turns the resulting three-way decision into three training signals: accepted pairs are trained on their targets, deferred pairs on their targets under a token-level trust that discounts words the teacher disputes and the lexicon does not support, and rejected pairs on pseudo-targets of the teacher under a self-adaptive soft threshold.

On five calibrated corpora of 6,000 pairs, 45% of them defective, the identification reached a macro-F1 of 0.88 against at most 0.72 for the baseline detectors. The translation model trained with the method ended above two self-training baselines and 2.4 BLEU above training on the raw corpus, but 0.3 and 0.5 points below plain filtering and weighting, and it needed more updates than either to reach the quality of raw training. With 65% defective pairs its difference to Filter rose on all three corpora tested, to a mean of +0.2 point, a weak tendency within the variation between runs. The ablation showed that the pseudo-targets lowered BLEU within the fixed budget, that routing the deferred pairs to self-training is harmful, and that the teacher features and the token-level adjustment each added a few tenths of a point.

Four directions follow. The identification should be tested on real mined corpora with a small audited sample, where defects are less regular than in a grammar. Pairs whose numbers disagree should be rejected outright, as the error analysis suggests. The token-level trust could be extended from discounting doubtful words to replacing them by the teacher's choice when the teacher is confident, which would turn the deferred pairs into corrected training data. And pseudo-targets should be added to the budget rather than drawn from it, so that self-training can be judged without the cost of displaced real pairs.

## Acknowledgements

The authors thank the translators and customer-service staff of Ouyue Language Technology Co., Ltd. for describing the defects they meet in bilingual product listings and logistics messages, which shaped the defect types of Table 1, and two anonymous reviewers for comments that improved the presentation of the experiments.

## Funding

This work was supported in part by the Language Intelligence Research Program of Dongou University of Foreign Studies under Grant DOFSU-YZ2025-08 and by a research contract with Ouyue Language Technology Co., Ltd. under Grant OY-2025-RD-031.

## References

[1] Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A.N., Kaiser, Ł., Polosukhin, I., 2017. Attention is all you need. In: Advances in Neural Information Processing Systems 30 (NeurIPS 2017), pp. 5998–6008.

[2] Khayrallah, H., Koehn, P., 2018. On the impact of various types of noise on neural machine translation. In: Proceedings of the 2nd Workshop on Neural Machine Translation and Generation, pp. 74–83.

[3] Lu, J., Ge, X., Shi, Y., Zhang, Y., 2020. Alibaba submission to the WMT20 parallel corpus filtering task. In: Proceedings of the Fifth Conference on Machine Translation, pp. 979–984.

[4] Xu, R., Zhi, Z., Cao, J., Wang, M., Li, L., 2020. Volctrans parallel corpus filtering system for WMT 2020. In: Proceedings of the Fifth Conference on Machine Translation, pp. 985–990.

[5] Cheng, Y., Xu, W., He, Z., He, W., Wu, H., Sun, M., Liu, Y., 2016. Semi-supervised learning for neural machine translation. In: Proceedings of the 54th Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers), pp. 1965–1974.

[6] He, J., Gu, J., Shen, J., Ranzato, M., 2020. Revisiting self-training for neural sequence generation. In: International Conference on Learning Representations (ICLR 2020).

[7] Jiao, W., Wang, X., Tu, Z., Shi, S., Lyu, M., King, I., 2021. Self-training sampling with monolingual data uncertainty for neural machine translation. In: Proceedings of the 59th Annual Meeting of the Association for Computational Linguistics and the 11th International Joint Conference on Natural Language Processing (Volume 1: Long Papers), pp. 2840–2850.

[8] Pang, J., Yang, B., Wong, D.F., Wan, Y., Liu, D., Chao, L.S., Xie, J., 2024. Rethinking the exploitation of monolingual data for low-resource neural machine translation. Computational Linguistics 50 (1), 25–47.

[9] Wang, Y., Chen, H., Heng, Q., Hou, W., Fan, Y., Wu, Z., Wang, J., Savvides, M., Shinozaki, T., Raj, B., Schiele, B., Xie, X., 2023. FreeMatch: self-adaptive thresholding for semi-supervised learning. In: International Conference on Learning Representations (ICLR 2023).

[10] Chen, H., Tao, R., Fan, Y., Wang, Y., Wang, J., Schiele, B., Xie, X., Raj, B., Savvides, M., 2023. SoftMatch: addressing the quantity-quality trade-off in semi-supervised learning. In: International Conference on Learning Representations (ICLR 2023).

[11] Zadeh, L.A., 1965. Fuzzy sets. Information and Control 8 (3), 338–353.

[12] Yao, Y., 2010. Three-way decisions with probabilistic rough sets. Information Sciences 180 (3), 341–353.

[13] Wang, W., Watanabe, T., Hughes, M., Nakagawa, T., Chelba, C., 2018. Denoising neural machine translation training with trusted data and online data selection. In: Proceedings of the Third Conference on Machine Translation: Research Papers, pp. 133–143.

[14] Wang, R., Utiyama, M., Liu, L., Chen, K., Sumita, E., 2017. Instance weighting for neural machine translation domain adaptation. In: Proceedings of the 2017 Conference on Empirical Methods in Natural Language Processing, pp. 1482–1488.

[15] Gu, S., Zhang, J., Meng, F., Feng, Y., Xie, W., Zhou, J., Yu, D., 2020. Token-level adaptive training for neural machine translation. In: Proceedings of the 2020 Conference on Empirical Methods in Natural Language Processing (EMNLP), pp. 1035–1046.

[16] Jiao, W., Wang, X., He, S., King, I., Lyu, M., Tu, Z., 2020. Data rejuvenation: exploiting inactive training examples for neural machine translation. In: Proceedings of the 2020 Conference on Empirical Methods in Natural Language Processing (EMNLP), pp. 2255–2266.

[17] Zhou, Y., Yang, B., Wong, D.F., Wan, Y., Chao, L.S., 2020. Uncertainty-aware curriculum learning for neural machine translation. In: Proceedings of the 58th Annual Meeting of the Association for Computational Linguistics, pp. 6934–6944.

[18] Wang, J., Yang, L., Wang, J., Guan, Y., Bai, L., Luo, H., 2025. A data-guided curriculum towards low-resource neural machine translation. Expert Systems with Applications 283, 127673.

[19] Lu, J., Zhang, J., 2024. Improving unsupervised neural machine translation via training data self-correction. In: Proceedings of the 2024 Joint International Conference on Computational Linguistics, Language Resources and Evaluation (LREC-COLING 2024), pp. 8942–8954.

[20] Li, J., Socher, R., Hoi, S.C.H., 2020. DivideMix: learning with noisy labels as semi-supervised learning. In: International Conference on Learning Representations (ICLR 2020).

[21] Lin, C.-F., Wang, S.-D., 2002. Fuzzy support vector machines. IEEE Transactions on Neural Networks 13 (2), 464–471.

[22] Wu, X., Liu, S., Bai, Y., 2024. The fuzzy support vector data description based on tightness for noisy label detection. Complex & Intelligent Systems 10 (3), 4157–4174.

[23] Wang, X., Wang, Y., Wang, L., 2004. Improving fuzzy c-means clustering based on feature-weight learning. Pattern Recognition Letters 25 (10), 1123–1132.

[24] Chao, G., Zhang, K., Wang, X., Chu, D., 2024. Three-teaching: a three-way decision framework to handle noisy labels. Applied Soft Computing 154, 111400.

[25] Brown, P.F., Della Pietra, S.A., Della Pietra, V.J., Mercer, R.L., 1993. The mathematics of statistical machine translation: parameter estimation. Computational Linguistics 19 (2), 263–311.

[26] Papineni, K., Roukos, S., Ward, T., Zhu, W.-J., 2002. BLEU: a method for automatic evaluation of machine translation. In: Proceedings of the 40th Annual Meeting of the Association for Computational Linguistics, pp. 311–318.

[27] Popović, M., 2015. chrF: character n-gram F-score for automatic MT evaluation. In: Proceedings of the Tenth Workshop on Statistical Machine Translation, pp. 392–395.
